"""
Forward-pass probing for Qwen2Audio on VoxParadox (or any MCQ dataset with the same format).

Saves intermediate representations in the same .pt shard format as AF3, so the downstream
build_probe_cache.py / train_probe.py / plot_curves.py scripts work unchanged.

Three types of tensors are saved per sample:
  enc    - Qwen2AudioEncoder hidden states, every `enc_stride` layers (+ final)
  pre_llm - projector output (audio_features) before the LLM
  llm    - LLM (Qwen2) hidden states at audio-token positions, every `llm_stride` layers (+ final)

Encoder note: layers 0..L-2 are pre-avg-pool (shape [T_full, H_enc]);
              layer L-1 (final) is post-avg-pool+layernorm (shape [T_pooled, H_enc]).

Usage (single GPU):
  python build_probe_tensors.py \
      --model_path Qwen/Qwen2-Audio-7B-Instruct \
      --data_json  /path/to/voxparadox_v3.json \
      --output_dir probing_output_qwen2audio \
      --task all
"""

import argparse
import itertools
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import librosa
import torch
from tqdm import tqdm
from transformers import AutoProcessor

from qwen2audio import Qwen2AudioForConditionalGeneration
from qwen2audio.probing.probe_saver import ProbeSaver


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def load_json_list(path: str) -> List[Dict[str, Any]]:
    with open(path) as f:
        obj = json.load(f)
    assert isinstance(obj, list), f"Expected a JSON list at {path}"
    return obj


def load_processed_ids(jsonl_path: str) -> set:
    if not os.path.exists(jsonl_path):
        return set()
    s = set()
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                j = json.loads(line)
                if "example_id" in j:
                    s.add(str(j["example_id"]))
            except Exception:
                pass
    return s


def parse_gt(gt_value: str) -> Tuple[Optional[str], Optional[str]]:
    if not gt_value:
        return None, None
    m = re.search(r"\(([A-Z])\)\s*:?\s*(.*)$", gt_value.strip())
    if m:
        return m.group(1), m.group(2).strip()
    m2 = re.search(r"\(([A-Z])\)", gt_value.strip())
    return (m2.group(1) if m2 else None), None


# ---------------------------------------------------------------------------
# Core: single-sample forward pass with hidden-state collection
# ---------------------------------------------------------------------------

@torch.no_grad()
def probing_forward(
    model: Qwen2AudioForConditionalGeneration,
    processor: AutoProcessor,
    audio_array: Any,          # numpy array, sampling_rate must match processor
    text: str,                 # formatted prompt string (with <|AUDIO|> tokens already expanded)
    device: torch.device,
    enc_stride: int = 2,
    llm_stride: int = 2,
) -> Dict[str, Any]:
    """
    Returns:
        enc_items  : list of dicts ready for ProbeSaver.add_encoder
        pre_llm    : dict ready for ProbeSaver.add_pre_llm
        llm_items  : list of dicts ready for ProbeSaver.add_llm
        logits     : [1, T_lm, vocab] (for greedy decode if desired)
    """
    # ----- Prepare inputs -----
    inputs = processor(
        text=text,
        audio=audio_array,
        return_tensors="pt",
        padding=True,
        sampling_rate=processor.feature_extractor.sampling_rate,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    input_ids            = inputs["input_ids"]                    # [1, T]
    input_features       = inputs.get("input_features")          # [1, n_mels, T_mel]
    feature_attention_mask = inputs.get("feature_attention_mask") # [1, T_mel]
    attention_mask       = inputs["attention_mask"]               # [1, T]

    assert input_features is not None, "Processor did not return input_features — check audio input."

    B = input_ids.shape[0]  # == 1 for single-sample probing

    # ----- Stage 1: audio encoder -----
    audio_feat_lengths, audio_output_lengths = model.audio_tower._get_feat_extract_output_lengths(
        feature_attention_mask.sum(-1)
    )
    _, _, max_mel_seq_len = input_features.shape
    max_seq_len = (max_mel_seq_len - 2) // 2 + 1

    seq_range = (
        torch.arange(0, max_seq_len, dtype=audio_feat_lengths.dtype, device=device)
        .unsqueeze(0)
        .expand(B, max_seq_len)
    )
    padding_mask = seq_range >= audio_feat_lengths.unsqueeze(1)
    audio_attn_mask_ = padding_mask.view(B, 1, 1, max_seq_len).expand(B, 1, max_seq_len, max_seq_len)
    audio_attn_mask = audio_attn_mask_.to(
        dtype=model.audio_tower.conv1.weight.dtype, device=device
    )
    audio_attn_mask[audio_attn_mask_] = float("-inf")

    enc_out = model.audio_tower(
        input_features,
        attention_mask=audio_attn_mask,
        output_hidden_states=True,
        return_dict=True,
    )
    # enc_states: tuple of L+1 tensors
    #   [0 .. L-1]: pre-avg-pool, shape [B, T_full, H_enc]
    #   [L]:        post-avg-pool+layernorm, shape [B, T_pooled, H_enc]
    enc_states = enc_out.hidden_states
    L_enc = len(enc_states)  # = num_encoder_layers + 1

    # ----- Stage 2: projector → pre_llm -----
    audio_features_tensor = model.multi_modal_projector(enc_out.last_hidden_state)
    # audio_features_tensor: [B, T_pooled, H_llm]

    # ----- Stage 3: build merged embeddings -----
    inputs_embeds = model.get_input_embeddings()(input_ids)  # [B, T_text, H_llm]

    # Non-legacy path: audio tokens are already pre-expanded in input_ids by the processor
    max_audio_tokens = audio_features_tensor.shape[1]
    afmask = (
        torch.arange(max_audio_tokens, device=device)[None, :]
        < audio_output_lengths[:, None]
    )  # [B, T_pooled] — valid audio tokens per sample
    audio_features_flat = audio_features_tensor[afmask]  # [total_valid_audio_tokens, H_llm]

    # Positions in the merged sequence that are audio tokens
    audio_positions = (input_ids == model.config.audio_token_id)  # [B, T_text]

    # Scatter audio embeddings into text embedding sequence
    audio_mask_3d = audio_positions.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
    inputs_embeds = inputs_embeds.masked_scatter(audio_mask_3d, audio_features_flat)

    # ----- Stage 4: LLM forward -----
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)

    lm_out = model.language_model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
        output_hidden_states=True,
        return_dict=True,
    )
    llm_states = lm_out.hidden_states  # tuple of L_llm+1 tensors [B, T_lm, H_llm]
    L_llm = len(llm_states)

    # ----- Package encoder items -----
    # Sample every enc_stride layers; always include the final layer.
    # Layers 0..L_enc-2 are pre-pool; L_enc-1 is post-pool.
    enc_sample = list(range(0, L_enc, enc_stride))
    if (L_enc - 1) not in enc_sample:
        enc_sample.append(L_enc - 1)

    enc_items = []
    for li in enc_sample:
        hs = enc_states[li]                 # [B, T_enc, H_enc]
        for b in range(B):
            if li < L_enc - 1:
                # pre-avg-pool: valid up to audio_feat_lengths[b]
                valid = int(audio_feat_lengths[b].item())
            else:
                # post-avg-pool: valid up to audio_output_lengths[b]
                valid = int(audio_output_lengths[b].item())
            valid = min(valid, hs.shape[1])
            feat = hs[b, :valid, :].detach().cpu().to(torch.float16).contiguous()
            enc_items.append({
                "modality": "sound",
                "layer": li,
                "audio": feat,
                "meta": {
                    "example_id": None,   # filled in by caller
                    "batch_index": b,
                    "T": int(hs.shape[1]),
                    "H": int(hs.shape[2]),
                    "num_audio_rows": valid,
                },
            })

    # ----- Package pre_llm item -----
    pre_llm_items = []
    for b in range(B):
        valid = int(audio_output_lengths[b].item())
        valid = min(valid, audio_features_tensor.shape[1])
        feat = audio_features_tensor[b, :valid, :].detach().cpu().to(torch.float16).contiguous()
        pre_llm_items.append({
            "pre_llm": feat,
            "meta": {
                "example_id": None,
                "valid_len": valid,
                "Tmax": int(audio_features_tensor.shape[1]),
                "hidden": int(audio_features_tensor.shape[2]),
            },
        })

    # ----- Package LLM items -----
    llm_sample = list(range(0, L_llm, llm_stride))
    if (L_llm - 1) not in llm_sample:
        llm_sample.append(L_llm - 1)

    # Row indices in the LLM sequence that are audio tokens (per batch elem)
    audio_row_indices = [
        torch.where(audio_positions[b])[0].cpu()
        for b in range(B)
    ]

    llm_items = []
    for li in llm_sample:
        hs = llm_states[li]              # [B, T_lm, H_llm]
        for b in range(B):
            idx = audio_row_indices[b].to(hs.device)
            idx = idx[(idx >= 0) & (idx < hs.shape[1])]
            if idx.numel() == 0:
                continue
            feat = hs[b].index_select(0, idx).detach().cpu().to(torch.float16).contiguous()
            llm_items.append({
                "layer": li,
                "audio": feat,
                "meta": {
                    "example_id": None,
                    "batch_index": b,
                    "layer": li,
                    "T": int(hs.shape[1]),
                    "H": int(hs.shape[2]),
                    "num_audio_rows": int(idx.numel()),
                },
            })

    return {
        "enc_items": enc_items,
        "pre_llm_items": pre_llm_items,
        "llm_items": llm_items,
        "logits": lm_out.logits,
    }


def fill_example_id(items: List[Dict], ex_id: str) -> None:
    for item in items:
        item["meta"]["example_id"] = ex_id


# ---------------------------------------------------------------------------
# Greedy decode (for outputs.jsonl)
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_decode(model, processor, audio_array, text, device, max_new_tokens=32) -> str:
    inputs = processor(
        text=text,
        audio=audio_array,
        return_tensors="pt",
        padding=True,
        sampling_rate=processor.feature_extractor.sampling_rate,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    # Strip prompt tokens
    prompt_len = inputs["input_ids"].shape[1]
    new_tokens = generated[:, prompt_len:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


# ---------------------------------------------------------------------------
# Prompt formatting for Qwen2Audio-Instruct
# ---------------------------------------------------------------------------

def format_prompt(question: str) -> str:
    """
    Qwen2Audio-Instruct chat format.
    The processor expects <|audio_bos|><|AUDIO|><|audio_eos|> inside the user turn.
    """
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n"
        "Audio 1: <|audio_bos|><|AUDIO|><|audio_eos|>\n"
        f"{question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="Qwen/Qwen2-Audio-7B-Instruct",
                    help="HF model ID or local path to Qwen2Audio checkpoint")
    ap.add_argument("--data_json", required=True,
                    help="Path to VoxParadox (or compatible) dataset JSON")
    ap.add_argument("--output_dir", default="probing_output_qwen2audio",
                    help="Root output directory")
    ap.add_argument("--task", default="all",
                    help="Task name to run, or 'all'")
    ap.add_argument("--task_field", default="task")
    ap.add_argument("--enc_stride", type=int, default=2,
                    help="Save every N encoder layers")
    ap.add_argument("--llm_stride", type=int, default=2,
                    help="Save every N LLM layers")
    ap.add_argument("--shard_size", type=int, default=128)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    # ---- Load model ----
    print(f"[probing] Loading model from {args.model_path} ...")
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    model.eval()
    sr = processor.feature_extractor.sampling_rate
    print(f"[probing] Model loaded. Sampling rate: {sr}")

    # ---- Load dataset ----
    items = load_json_list(args.data_json)
    by_task: Dict[str, List] = {}
    for ex in items:
        t = ex.get(args.task_field)
        if t is None:
            continue
        by_task.setdefault(str(t), []).append(ex)

    tasks = sorted(by_task.keys()) if args.task == "all" else [args.task]
    print(f"[probing] Tasks to run: {tasks}")

    base_run_id = f"probe_{int(time.time())}"

    for task_name in tasks:
        print(f"\n[probing] ===== task={task_name} =====")

        tensor_dir = ensure_dir(os.path.join(args.output_dir, "probing_tensors", task_name))
        pred_dir   = ensure_dir(os.path.join(args.output_dir, "paralinguistic_probe_eval", task_name))
        outputs_jsonl = os.path.join(pred_dir, "outputs.jsonl")

        run_id = f"{base_run_id}_{task_name}"
        saver = ProbeSaver(tensor_dir, run_id, rank=0, shard_size=args.shard_size)

        processed = load_processed_ids(outputs_jsonl)
        task_items = by_task[task_name]

        buffer_out = []
        for ex in tqdm(task_items, desc=task_name):
            ex_id = str(ex["id"])
            if ex_id in processed:
                continue

            sound_path = ex["sound"]
            question   = ex["conversations"][0]["value"].replace("<sound>", "").strip()
            gt_value   = ex["conversations"][1]["value"]
            gt_letter, gt_text = parse_gt(gt_value)

            # Load audio
            try:
                audio_array, _ = librosa.load(sound_path, sr=sr)
            except Exception as e:
                print(f"[probing][skip] {ex_id}: failed to load audio: {e}")
                continue

            prompt = format_prompt(question)

            # --- Probing forward pass ---
            try:
                result = probing_forward(
                    model, processor, audio_array, prompt, device,
                    enc_stride=args.enc_stride,
                    llm_stride=args.llm_stride,
                )
            except Exception as e:
                print(f"[probing][skip] {ex_id}: forward pass failed: {e}")
                continue

            fill_example_id(result["enc_items"], ex_id)
            fill_example_id(result["pre_llm_items"], ex_id)
            fill_example_id(result["llm_items"], ex_id)

            for item in result["enc_items"]:
                saver.add_encoder(item)
            for item in result["pre_llm_items"]:
                saver.add_pre_llm(item)
            for item in result["llm_items"]:
                saver.add_llm(item)

            # --- Greedy decode for outputs.jsonl ---
            try:
                pred = greedy_decode(model, processor, audio_array, prompt, device, args.max_new_tokens)
            except Exception as e:
                pred = f"[ERROR: {e}]"

            buffer_out.append({
                "example_id": ex_id,
                "task": task_name,
                "sound": sound_path,
                "question": question,
                "gt_answer": gt_value,
                "gt_letter": gt_letter,
                "gt_text": gt_text,
                "pred": pred,
            })

            if len(buffer_out) >= 50:
                with open(outputs_jsonl, "a") as f:
                    for o in buffer_out:
                        f.write(json.dumps(o) + "\n")
                for o in buffer_out:
                    processed.add(str(o["example_id"]))
                buffer_out = []

        # Final flush
        if buffer_out:
            with open(outputs_jsonl, "a") as f:
                for o in buffer_out:
                    f.write(json.dumps(o) + "\n")

        saver.finalize()
        print(f"[probing] Done task={task_name}  outputs -> {outputs_jsonl}  tensors -> {tensor_dir}")


if __name__ == "__main__":
    main()
