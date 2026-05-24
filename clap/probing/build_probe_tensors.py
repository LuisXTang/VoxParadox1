#!/usr/bin/env python3
"""
CLAP encoder-only probing (laion/larger_clap_general or similar).
Saves enc hidden states (one per HTSAT stage, mean-pooled over spatial dims)
and pre_llm (final stage) in AF3-compatible shard format.
No LLM involved — only enc and pre_llm shards are produced.

Compatible with the same build_probe_cache.py / train_probe.py / plot_curves.py
pipeline as the Qwen2Audio probing scripts.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import librosa
import numpy as np
import torch
from tqdm import tqdm
from transformers import ClapModel, ClapProcessor

from clap.probing.probe_saver import ProbeSaver


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def parse_gt(answer_text: str):
    """Parse '(C): Elderly adult.' → letter='C', text='Elderly adult.'"""
    m = re.match(r"\(([A-Z])\)\s*:?\s*(.*)", answer_text.strip())
    if m:
        return m.group(1), m.group(2).strip()
    return None, answer_text.strip()


def clean_question(text: str) -> str:
    """Strip audio placeholder tokens left from VoxParadox format."""
    text = re.sub(r"<\|audio_bos\|>.*?<\|audio_eos\|>", "", text, flags=re.S)
    text = re.sub(r"<sound>", "", text)
    return text.strip()


def load_audio(path: str, target_sr: int) -> np.ndarray:
    audio, sr = librosa.load(path, sr=None, mono=True)
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return audio.astype(np.float32)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="laion/larger_clap_general")
    parser.add_argument("--data_json", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--enc_stride", type=int, default=1,
                        help="Save every Nth HTSAT stage (default 1 = all 5 stages)")
    parser.add_argument("--shard_size", type=int, default=128)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- load model ----
    print(f"[clap_probing] Loading {args.model_name} ...")
    model = ClapModel.from_pretrained(args.model_name)
    model = model.to(device).eval()
    processor = ClapProcessor.from_pretrained(args.model_name)
    sample_rate = processor.feature_extractor.sampling_rate  # 48000
    print(f"[clap_probing] Model loaded. Sample rate: {sample_rate}")

    # ---- probe number of HTSAT stages via dummy forward ----
    dummy = np.zeros(sample_rate, dtype=np.float32)
    dummy_in = processor(audios=dummy, sampling_rate=sample_rate, return_tensors="pt")
    dummy_in = {k: v.to(device) for k, v in dummy_in.items()}
    with torch.no_grad():
        dummy_out = model.audio_model(**dummy_in, output_hidden_states=True)
    n_stages = len(dummy_out.hidden_states)
    enc_layers = list(range(0, n_stages, args.enc_stride))
    print(f"[clap_probing] HTSAT stages: {n_stages}  probing enc layers: {enc_layers}")
    for i, h in enumerate(dummy_out.hidden_states):
        print(f"  stage {i}: shape={tuple(h.shape)}")

    # ---- load dataset ----
    with open(args.data_json) as f:
        data = json.load(f)
    samples = [s for s in data if s.get("task") == args.task]
    if not samples:
        print(f"[clap_probing] No samples for task={args.task}")
        return
    print(f"[clap_probing] Tasks to run: ['{args.task}']")
    print(f"[clap_probing] ===== task={args.task} =====")

    # ---- paths ----
    out_dir = Path(args.output_dir)
    tensor_dir = out_dir / "probing_tensors" / args.task
    jsonl_dir = out_dir / "paralinguistic_probe_eval" / args.task
    tensor_dir.mkdir(parents=True, exist_ok=True)
    jsonl_dir.mkdir(parents=True, exist_ok=True)

    # ---- resume: skip already-done samples ----
    jsonl_path = jsonl_dir / "outputs.jsonl"
    done_ids = set()
    if jsonl_path.exists():
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    done_ids.add(json.loads(line)["example_id"])
    if done_ids:
        print(f"[clap_probing] Resuming: {len(done_ids)} already done")

    # ---- saver ----
    run_id = f"{int(time.time())}_{args.task}"
    saver = ProbeSaver(
        save_dir=str(tensor_dir),
        run_id=run_id,
        rank=args.rank,
        shard_size=args.shard_size,
    )

    jsonl_buf = []

    for item in tqdm(samples, desc=args.task):
        example_id = f"{args.task}__{item['id']}"
        if example_id in done_ids:
            continue

        # parse question / ground truth
        human_turn = next((t["value"] for t in item["conversations"] if t["from"] == "human"), "")
        gpt_turn   = next((t["value"] for t in item["conversations"] if t["from"] == "gpt"), "")
        question   = clean_question(human_turn)
        gt_letter, gt_text = parse_gt(gpt_turn)
        gt_answer  = gpt_turn.strip()

        # load audio
        try:
            audio = load_audio(item["sound"], sample_rate)
        except Exception as e:
            print(f"[clap_probing] Failed to load {item['sound']}: {e}")
            continue

        # forward
        inputs = processor(audios=audio, sampling_rate=sample_rate, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.audio_model(**inputs, output_hidden_states=True)

        meta = {"example_id": example_id}

        # enc: mean-pool each stage's 2D feature map [1, C, H, W] → [1, C]
        for layer_idx in enc_layers:
            h = out.hidden_states[layer_idx]       # [1, C, H, W]
            vec = h.float().mean(dim=[2, 3])        # [1, C]
            saver.add_encoder({"audio": vec.cpu(), "layer": layer_idx, "meta": meta})

        # pre_llm: final stage, mean-pooled → [1, C]
        final_h = out.hidden_states[-1]             # [1, C, H, W]
        pre_vec = final_h.float().mean(dim=[2, 3])  # [1, C]
        saver.add_pre_llm({"pre_llm": pre_vec.cpu(), "meta": meta})

        # outputs.jsonl entry
        jsonl_buf.append(json.dumps({
            "example_id": example_id,
            "task": args.task,
            "sound": item["sound"],
            "question": question,
            "gt_answer": gt_answer,
            "gt_letter": gt_letter,
            "gt_text": gt_text,
        }))
        if len(jsonl_buf) >= 50:
            with open(jsonl_path, "a") as f:
                f.write("\n".join(jsonl_buf) + "\n")
            jsonl_buf = []

    if jsonl_buf:
        with open(jsonl_path, "a") as f:
            f.write("\n".join(jsonl_buf) + "\n")

    saver.finalize()
    print(f"[clap_probing] Done task={args.task}  "
          f"outputs -> {jsonl_path}  tensors -> {tensor_dir}")


if __name__ == "__main__":
    main()
