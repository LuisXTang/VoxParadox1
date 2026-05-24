#!/usr/bin/env python3
"""
HuBERT encoder-only probing (facebook/hubert-large-ll60k or similar).
Saves enc hidden states (one per transformer layer, mean-pooled over time)
and pre_llm (final layer) in AF3-compatible shard format.

HuBERT-large: 25 hidden states (layer 0 = CNN features + 24 transformer layers),
all shape [B, T, 1024]. T varies with audio length; mean-pooled to [1, 1024].

Compatible with build_probe_cache.py / train_probe.py / plot_curves.py.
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
from transformers import HubertModel, Wav2Vec2FeatureExtractor

from hubert.probing.probe_saver import ProbeSaver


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
    parser.add_argument("--model_name", default="facebook/hubert-large-ll60k")
    parser.add_argument("--data_json", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--enc_stride", type=int, default=2,
                        help="Save every Nth layer (default 2 → layers 0,2,4,...,24)")
    parser.add_argument("--shard_size", type=int, default=128)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- load model ----
    print(f"[hubert_probing] Loading {args.model_name} ...")
    model = HubertModel.from_pretrained(args.model_name)
    model = model.to(device).eval()
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.model_name)
    sample_rate = extractor.sampling_rate  # 16000
    print(f"[hubert_probing] Model loaded. Sample rate: {sample_rate}")

    # ---- determine layers via dummy forward ----
    dummy = np.zeros(sample_rate, dtype=np.float32)
    dummy_in = extractor(dummy, sampling_rate=sample_rate, return_tensors="pt")
    dummy_in = {k: v.to(device) for k, v in dummy_in.items()}
    with torch.no_grad():
        dummy_out = model(**dummy_in, output_hidden_states=True)
    n_layers = len(dummy_out.hidden_states)
    enc_layers = list(range(0, n_layers, args.enc_stride))
    print(f"[hubert_probing] Layers: {n_layers}  probing enc layers: {enc_layers}")
    print(f"  Example shape: {tuple(dummy_out.hidden_states[0].shape)}")

    # ---- load dataset ----
    with open(args.data_json) as f:
        data = json.load(f)
    samples = [s for s in data if s.get("task") == args.task]
    if not samples:
        print(f"[hubert_probing] No samples for task={args.task}")
        return
    print(f"[hubert_probing] Tasks to run: ['{args.task}']")
    print(f"[hubert_probing] ===== task={args.task} =====")

    # ---- paths ----
    out_dir = Path(args.output_dir)
    tensor_dir = out_dir / "probing_tensors" / args.task
    jsonl_dir = out_dir / "paralinguistic_probe_eval" / args.task
    tensor_dir.mkdir(parents=True, exist_ok=True)
    jsonl_dir.mkdir(parents=True, exist_ok=True)

    # ---- resume ----
    jsonl_path = jsonl_dir / "outputs.jsonl"
    done_ids = set()
    if jsonl_path.exists():
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    done_ids.add(json.loads(line)["example_id"])
    if done_ids:
        print(f"[hubert_probing] Resuming: {len(done_ids)} already done")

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

        human_turn = next((t["value"] for t in item["conversations"] if t["from"] == "human"), "")
        gpt_turn   = next((t["value"] for t in item["conversations"] if t["from"] == "gpt"), "")
        question   = clean_question(human_turn)
        gt_letter, gt_text = parse_gt(gpt_turn)
        gt_answer  = gpt_turn.strip()

        try:
            audio = load_audio(item["sound"], sample_rate)
        except Exception as e:
            print(f"[hubert_probing] Failed to load {item['sound']}: {e}")
            continue

        inputs = extractor(audio, sampling_rate=sample_rate, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)

        meta = {"example_id": example_id}

        # enc: mean-pool over time [1, T, H] → [1, H]
        for layer_idx in enc_layers:
            h = out.hidden_states[layer_idx]          # [1, T, H]
            vec = h.float().mean(dim=1)               # [1, H]
            saver.add_encoder({"audio": vec.cpu(), "layer": layer_idx, "meta": meta})

        # pre_llm: final layer mean-pooled → [1, H]
        final_h = out.hidden_states[-1]               # [1, T, H]
        pre_vec = final_h.float().mean(dim=1)         # [1, H]
        saver.add_pre_llm({"pre_llm": pre_vec.cpu(), "meta": meta})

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
    print(f"[hubert_probing] Done task={args.task}  "
          f"outputs -> {jsonl_path}  tensors -> {tensor_dir}")


if __name__ == "__main__":
    main()
