"""
Inference script for Qwen2Audio on VoxParadox MCQ benchmark.

Each rank loads the full model on its own GPU and processes its shard of the
dataset. All ranks write to the same output_dir — no coordination needed since
each sample maps to a unique filename.

Single-GPU:
    python -m qwen2audio.eval.run_eval \
        --model_path <local ckpt or HF id> \
        --data_path  <path to dataset.json> \
        --audio_base <root dir for relative audio_path fields> \
        --output_dir runs/eval/<run-name>

Multi-GPU (torchrun):
    torchrun --nproc_per_node=8 -m qwen2audio.eval.run_eval \
        --model_path <ckpt> \
        --data_path  <dataset>.json \
        --audio_base <audio_root> \
        --output_dir runs/eval/<run-name>
"""

import argparse
import json
import os

import librosa
import torch
import torch.distributed as dist
from tqdm import tqdm
from transformers import AutoProcessor

from qwen2audio.modeling_qwen2audio import Qwen2AudioForConditionalGeneration

SYSTEM_PROMPT = "You are a helpful assistant."


def expand_audio_tokens(inputs: dict, model) -> dict:
    """
    Replace each single <|AUDIO|> placeholder in input_ids with the correct
    number of consecutive <|AUDIO|> tokens based on actual audio length.
    Required for transformers < 4.47 where the processor does not do this.
    """
    input_ids = inputs["input_ids"]          # [B, T]
    feat_mask = inputs["feature_attention_mask"]  # [B, T_mel]
    audio_token_id = model.config.audio_token_id

    # Number of audio tokens per sample after avg-pool
    _, n_audio_tokens = model.audio_tower._get_feat_extract_output_lengths(
        feat_mask.sum(-1)
    )  # [B]

    new_ids_list, new_mask_list = [], []
    for b in range(input_ids.shape[0]):
        ids = input_ids[b].tolist()
        n = int(n_audio_tokens[b].item())
        expanded = []
        for tok in ids:
            if tok == audio_token_id:
                expanded.extend([audio_token_id] * n)
            else:
                expanded.append(tok)
        new_ids_list.append(expanded)
        new_mask_list.append([1] * len(expanded))

    max_len = max(len(x) for x in new_ids_list)
    pad_id = getattr(model.config, "pad_token_id", None) or 0
    device = input_ids.device
    padded_ids  = torch.full((input_ids.shape[0], max_len), pad_id, dtype=torch.long, device=device)
    padded_mask = torch.zeros((input_ids.shape[0], max_len), dtype=torch.long, device=device)
    for b, (ids, mask) in enumerate(zip(new_ids_list, new_mask_list)):
        padded_ids[b, :len(ids)]  = torch.tensor(ids,  dtype=torch.long, device=device)
        padded_mask[b, :len(mask)] = torch.tensor(mask, dtype=torch.long, device=device)

    out = dict(inputs)
    out["input_ids"]      = padded_ids
    out["attention_mask"] = padded_mask
    return out


def build_conversation(question: str, choice_a: str, choice_b: str,
                       choice_c: str, choice_d: str,
                       letter_only_suffix: bool = False) -> list:
    """
    Build a Qwen2Audio conversation dict for processor.apply_chat_template.

    When ``letter_only_suffix`` is True, appends an instruction asking for the
    answer letter only. Use this for off-the-shelf base models, which otherwise
    emit free-form responses that the MCQ parser must guess at. PCLM/DPO
    checkpoints are trained to emit ``(L): text`` and should be called with
    ``letter_only_suffix=False`` to stay in-distribution with training.
    """
    labeled = [('A', choice_a), ('B', choice_b), ('C', choice_c), ('D', choice_d)]
    choices_str = ' '.join(f'({L}): {t}.' for L, t in labeled if t)
    text = f"{question} {choices_str}"
    if letter_only_suffix:
        text += "\nReply with only the letter of the correct option: (A), (B), (C), or (D)."
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "audio", "audio_url": "placeholder"},  # replaced by audios= arg
            {"type": "text",  "text": text},
        ]},
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--audio_base", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    args = parser.parse_args()

    # ---- Distributed setup ----
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group("nccl")
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(device)
    is_main = (local_rank == 0)

    if is_main:
        os.makedirs(args.output_dir, exist_ok=True)

    # ---- Load model + processor (each rank loads independently) ----
    if is_main:
        print(f"[eval] Loading model from {args.model_path}")
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    model.eval()
    model.set_llm_tokenizer(processor.tokenizer)
    sr = processor.feature_extractor.sampling_rate

    # ---- Load + shard dataset ----
    with open(args.data_path) as f:
        all_samples = json.load(f)

    # Each rank takes its own slice
    my_samples = all_samples[local_rank::world_size]

    # Resume: skip samples whose ids appear in `predictions.jsonl` (completed
    # prior run) or any `predictions_rank*.jsonl` (partial prior run). Reading
    # both covers world_size changes between runs and post-merge resumption.
    import glob
    processed_ids = set()
    for pattern in ("predictions.jsonl", "predictions_rank*.jsonl"):
        for f in glob.glob(os.path.join(args.output_dir, pattern)):
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    try:
                        processed_ids.add(json.loads(line)["id"])
                    except Exception:
                        pass
    my_samples = [s for s in my_samples if s["id"] not in processed_ids]

    print(f"[eval rank{local_rank}] {len(my_samples)} samples to process")

    # Base models need a letter-only instruction to give clean MCQ answers;
    # PCLM/DPO checkpoints are trained to emit "(L): text" and should not be
    # nudged off-distribution. Decide once from the loaded model config.
    letter_only_suffix = not bool(getattr(model.config, "use_pclm", False))
    if is_main:
        print(f"[eval] letter_only_suffix={letter_only_suffix} "
              f"(use_pclm={getattr(model.config, 'use_pclm', False)})")

    # ---- Inference ----
    rank_jsonl_path = os.path.join(args.output_dir, f"predictions_rank{local_rank}.jsonl")
    rank_jsonl = open(rank_jsonl_path, "a", encoding="utf-8")  # append so resume works
    try:
        for sample in tqdm(my_samples, desc=f"rank{local_rank}", position=local_rank):
            audio_path = os.path.join(args.audio_base, sample["audio_path"])
            if not os.path.exists(audio_path):
                print(f"[eval rank{local_rank}] WARNING: audio not found: {audio_path}")
                continue

            try:
                audio, _ = librosa.load(audio_path, sr=sr)
            except Exception as e:
                print(f"[eval rank{local_rank}] WARNING: failed to load {audio_path}: {e}")
                continue

            conversation = build_conversation(
                sample["question"],
                sample["choice_a"], sample["choice_b"],
                sample["choice_c"], sample["choice_d"],
                letter_only_suffix=letter_only_suffix,
            )
            text = processor.apply_chat_template(
                conversation, add_generation_prompt=True, tokenize=False
            )

            inputs = processor(text=text, audios=[audio], return_tensors="pt", sampling_rate=sr)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            inputs = expand_audio_tokens(inputs, model)

            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )

            input_len = inputs["input_ids"].shape[1]
            new_tokens = generated_ids[0, input_len:]
            response = processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

            rank_jsonl.write(json.dumps({"id": sample["id"], "response": response},
                                        ensure_ascii=False) + "\n")
            rank_jsonl.flush()
    finally:
        rank_jsonl.close()

    print(f"[eval rank{local_rank}] Done.")

    # ---- Finalize: rank 0 reads all per-rank JSONLs and writes a single
    # `predictions.jsonl` in the format consumed by the VoxParadox evaluator at
    # `IHP-Lab/VoxParadox/eval.py` (one `{id, response}` record per line).
    if world_size > 1:
        dist.barrier()

    if is_main:
        merged_path = os.path.join(args.output_dir, "predictions.jsonl")
        # Aggregate all per-rank files (plus any existing predictions.jsonl
        # from a prior partial merge), indexed by id.
        records = {}
        sources = sorted(glob.glob(os.path.join(args.output_dir, "predictions_rank*.jsonl")))
        if os.path.exists(merged_path):
            sources = [merged_path] + sources  # keep prior records, overwrite with newer per-rank
        for f in sources:
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                        records[r["id"]] = r["response"]
                    except Exception:
                        pass
        # Emit in dataset (input) order so the JSONL aligns with `all_samples`
        # and missing samples are obvious to the evaluator.
        n_written = n_missing = 0
        with open(merged_path, "w", encoding="utf-8") as out:
            for s in all_samples:
                sid = s["id"]
                if sid not in records:
                    n_missing += 1
                    continue
                out.write(json.dumps({"id": sid, "response": records[sid]},
                                     ensure_ascii=False) + "\n")
                n_written += 1
        # Successful merge — drop the per-rank shards so users see a single file.
        for f in glob.glob(os.path.join(args.output_dir, "predictions_rank*.jsonl")):
            try:
                os.remove(f)
            except OSError:
                pass
        print(f"[eval] wrote {n_written} records → {merged_path}"
              + (f" ({n_missing} missing)" if n_missing else ""))


if __name__ == "__main__":
    main()
