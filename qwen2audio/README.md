# Qwen2-Audio + PCLM

PCLM-enabled fork of [Qwen2-Audio](https://github.com/QwenLM/Qwen2-Audio). The
files at the package root (`modeling_qwen2audio.py`, `configuration_qwen2audio.py`,
`processing_qwen2audio.py`) are modified runtime modules — the layer mixer plus
the hooks needed to load PCLM checkpoints.

## Layout

```
qwen2audio/
├── configuration_qwen2audio.py   # adds PCLM config fields
├── modeling_qwen2audio.py        # adds PCLM forward path
├── processing_qwen2audio.py
├── load.py                       # model + processor loader
├── eval/
│   ├── run_eval.py               # VoxParadox inference (writes predictions.jsonl)
│   └── eval_qwen2audio.sh        # convenience wrapper
└── probing/
    ├── build_probe_tensors.py    # stage-1 probing: dumps per-layer activations
    └── probe_saver.py            # ProbeSaver mixin
```

## Environment

```bash
conda create -n qwen2audio python=3.10 -y
conda activate qwen2audio
pip install torch torchaudio transformers accelerate librosa soundfile
```

## Inference

```bash
# Single GPU
python -m qwen2audio.eval.run_eval \
    --model_path <local ckpt OR HF id> \
    --data_path <data_path.json> \
    --audio_base <audio_root_dir> \
    --output_dir runs/eval/<run-name>

# Multi-GPU
torchrun --nproc_per_node=8 -m qwen2audio.eval.run_eval ...
```

* `--model_path` works for both the **base Qwen2-Audio** (e.g.
  `Qwen/Qwen2-Audio-7B-Instruct`) and PCLM / PCLM+DPO checkpoints. PCLM
  activation is decided by the checkpoint's config.
* `--data_path` is any JSON with records in the public VoxParadox schema
  (`id`, `audio_path`, `question`, `choice_a..d`). The VoxParadox dataset
  follows this schema; MMSU / custom benchmarks just need to be shaped the same way.
* `--audio_base` is the root for the records' relative `audio_path`.

The script writes a single `<output_dir>/predictions.jsonl` (`{id, response}`
per line). Feed it to the dataset repo's `eval.py`:

```bash
python eval.py --predictions runs/eval/<run-name>/predictions.jsonl
```

Resume: re-running with the same `--output_dir` skips ids already in
`predictions.jsonl` or any in-progress per-rank shard.

## Probing

`probing/build_probe_tensors.py` runs a forward pass and dumps per-layer audio
representations + LLM hidden states. The downstream cache + MLP-probe stages
are shared with AF3 — see `../af3/audio-flamingo/probing/run_probing.sh`.

## Checkpoints

PCLM and PCLM+DPO checkpoints will be released on HuggingFace. See the
top-level README.
