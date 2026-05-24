"""Inference entrypoint for AF3 (with PCLM) on the VoxParadox public dataset.

This is the canonical eval script for the public release: it reads the
distributed-on-HuggingFace dataset format directly (records with
`id`, `audio_path`, `question`, `choice_a..d`) and writes a single
`predictions.jsonl` (`{id, response}` per line) that can be fed straight to
the VoxParadox evaluator at `IHP-Lab/VoxParadox/eval.py`.

It does NOT depend on `llava.data.builder` or the training-time data registry.

Single-GPU:
    python -m llava.eval.eval_voxparadox \
        --model-base <checkpoint> \
        --data-path /path/to/VoxParadox_public_release/voxparadox.json \
        --audio-base /path/to/VoxParadox_public_release \
        --output-dir runs/eval/<run-name>

Multi-GPU (torchrun):
    torchrun --nproc-per-node=8 -m llava.eval.eval_voxparadox \
        --model-base <checkpoint> ...
"""

import argparse
import glob
import json
import os

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError
from tqdm import tqdm

import llava
from llava.utils import distributed as dist


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    if v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected (true/false).")


def resolve_model_base(model_base: str) -> str:
    if os.path.isdir(model_base):
        return os.path.abspath(model_base)
    try:
        return snapshot_download(model_base)
    except HFValidationError:
        if os.path.exists(model_base):
            return os.path.abspath(model_base)
        raise


def build_question(instance: dict) -> str:
    """Render the AF3 prompt for a public-release VoxParadox record.

    The model was trained on a `<sound>\\n{question} (A): ... (D): ...` template.
    Public records keep the question and choices in separate fields, so we
    assemble the same string here.
    """
    choices = " ".join(
        f"({L}): {instance[f'choice_{L.lower()}']}."
        for L in "ABCD"
        if instance.get(f"choice_{L.lower()}")
    )
    return f"<sound>\n{instance['question']} {choices}"


def load_processed_ids(output_dir: str) -> set:
    """Read every id that has already been written to either the merged
    `predictions.jsonl` or any in-progress per-rank shard."""
    ids = set()
    for pattern in ("predictions.jsonl", "predictions_rank*.jsonl"):
        for p in glob.glob(os.path.join(output_dir, pattern)):
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        ids.add(json.loads(line)["id"])
                    except Exception:
                        pass
    return ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-base", "-m", required=True,
                        help="Local checkpoint dir or a HuggingFace model id.")
    parser.add_argument("--data-path", required=True,
                        help="Path to the public voxparadox.json.")
    parser.add_argument("--audio-base", default=None,
                        help="Root prefix for the records' `audio_path` field. "
                             "Defaults to the directory containing --data-path, "
                             "which matches the public-release layout.")
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--generation-config", type=json.loads, default=None,
                        help='JSON dict, e.g. \'{"max_new_tokens": 64, "do_sample": false}\'.')

    # PCLM overrides (defaults: None means inherit from the checkpoint's
    # saved config.json, which already encodes the trained settings).
    parser.add_argument("--expose-layers", type=str, default=None,
                        help="Comma-separated encoder layer indices (e.g. '5,15,25,30').")
    parser.add_argument("--use_sound_pclm", type=str2bool, default=None)
    parser.add_argument("--pclm_exclude_final", type=str2bool, default=None)
    args = parser.parse_args()

    # ---- Distributed setup (same convention as eval_audio_bench.py) ----
    dist.init()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # ---- Resolve paths ----
    model_path = resolve_model_base(args.model_base)
    audio_base = args.audio_base or os.path.dirname(os.path.abspath(args.data_path))

    # ---- Load model ----
    if not args.expose_layers:
        expose_layers = None
    else:
        expose_layers = args.expose_layers.split(",")

    model = llava.load(
        model_path,
        devices=devices,
        expose_layers=expose_layers,
        use_sound_pclm=args.use_sound_pclm,
        pclm_exclude_final=args.pclm_exclude_final,
    )
    model = model.to("cuda")

    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

    # ---- Load + shard dataset ----
    with open(args.data_path, "r", encoding="utf-8") as f:
        all_samples = json.load(f)
    my_samples = all_samples[dist.rank() :: dist.size()]

    # Resume: skip ids already written
    os.makedirs(args.output_dir, exist_ok=True)
    processed_ids = load_processed_ids(args.output_dir)
    my_samples = [s for s in my_samples if s["id"] not in processed_ids]

    if dist.is_main():
        print(f"[eval] dataset:    {args.data_path}  ({len(all_samples)} samples)")
        print(f"[eval] audio_base: {audio_base}")
        print(f"[eval] resuming:   skipped {len(processed_ids)} already-processed id(s)")
    print(f"[eval rank{dist.rank()}] {len(my_samples)} samples to process")

    # ---- Inference: each rank appends to its own per-rank shard ----
    rank_path = os.path.join(args.output_dir, f"predictions_rank{dist.rank()}.jsonl")
    rank_jsonl = open(rank_path, "a", encoding="utf-8")
    try:
        for instance in tqdm(my_samples, disable=not dist.is_main()):
            uuid = instance["id"]
            sound_path = os.path.join(audio_base, instance["audio_path"])
            question = build_question(instance)

            sound = llava.Sound(sound_path)
            response = model.generate_content(
                [sound, question], generation_config=generation_config
            )
            rank_jsonl.write(json.dumps({"id": uuid, "response": response or ""},
                                        ensure_ascii=False) + "\n")
            rank_jsonl.flush()
    finally:
        rank_jsonl.close()

    # ---- Finalize: rank 0 merges per-rank shards into `predictions.jsonl`
    # in dataset order, then drops the shards. ----
    if dist.size() > 1:
        torch.distributed.barrier()

    if dist.is_main():
        merged_path = os.path.join(args.output_dir, "predictions.jsonl")
        records = {}
        sources = sorted(glob.glob(os.path.join(args.output_dir, "predictions_rank*.jsonl")))
        if os.path.exists(merged_path):
            sources = [merged_path] + sources
        for src in sources:
            with open(src, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        records[r["id"]] = r["response"]
                    except Exception:
                        pass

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
        # Successful merge — drop the shards.
        for p in glob.glob(os.path.join(args.output_dir, "predictions_rank*.jsonl")):
            try:
                os.remove(p)
            except OSError:
                pass
        msg = f"[eval] wrote {n_written} records → {merged_path}"
        if n_missing:
            msg += f"  ({n_missing} missing)"
        print(msg)


if __name__ == "__main__":
    main()
