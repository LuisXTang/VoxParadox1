# HuBERT probing

Encoder-only layer-wise probing on
[HuBERT-large](https://huggingface.co/facebook/hubert-large-ll60k).

HuBERT has no LLM head — this folder only produces `enc` and `pre_llm` shards
(25 hidden states: layer 0 = CNN features + 24 transformer layers,
mean-pooled over time to `[1, 1024]`). The downstream cache + MLP-probe stages
are shared with the AF3 pipeline.

## Layout

```
hubert/probing/
├── build_probe_tensors.py   # forward pass + dump per-layer activations
└── probe_saver.py           # AF3-compatible sharded .pt writer
```

## Usage

Three stages, same as AF3. Run from the repo root with the AF3 environment
active (`conda activate af3`).

```bash
# Stage 1: forward pass over each task; dumps activation shards.
TASKS=$(python -c "import json,sys;print('\n'.join(sorted({x['task_name'] \
        for x in json.load(open('<data_json>'))})))")

for T in $TASKS; do
    python -m hubert.probing.build_probe_tensors \
        --model_name facebook/hubert-large-ll60k \
        --data_json <data_json> \
        --task "$T" \
        --output_dir hubert/probing/probing_output \
        --enc_stride 2     # probe every other layer (12 of 24) to halve disk
done

# Stage 2 + 3: reuse the AF3 cache + train scripts.
python af3/audio-flamingo/probing/build_probe_cache.py \
    --probing_root hubert/probing/probing_output --task all
python af3/audio-flamingo/probing/train_probe.py \
    --task all --probing_root hubert/probing/probing_output --num_layers 5
```

`<data_json>` is any JSON in the public VoxParadox schema (`id`, `audio_path`,
`question`, `choice_a..d`, plus `task_name` — one probe trained per task).

## Plot

```bash
python af3/audio-flamingo/probing/plot_depths_side_by_side_enc.py \
    --hubert_root hubert/probing/probing_output \
    --clap_root   clap/probing/probing_output \
    --out hubert_vs_clap
```