#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=/root/autodl-tmp
envdir="$root/envs/vox-qwen"
export HF_HOME="$root/hf-cache" PIP_CACHE_DIR="$root/pip-cache"
export TMPDIR="$root/vox-tmp"
mkdir -p "$TMPDIR" "$root/vox-logs"
log=$(mktemp "$root/vox-logs/qwen-XXXXXX.log")
echo "Log: $log"
exec > >(tee -a "$log") 2>&1
py="$envdir/bin/python"
case "${1:-}" in
  setup)
    if [[ ! -x "$py" ]]; then
      /root/miniconda3/bin/python -m venv --system-site-packages "$envdir"
    fi
    printf '%s\n' 'torch==2.8.0+cu128' > "$TMPDIR/qwen-torch-constraint.txt"
    "$py" -m pip install -c "$TMPDIR/qwen-torch-constraint.txt" \
      transformers==4.46.3 accelerate==0.34.2 librosa==0.10.2.post1 soundfile==0.12.1 \
      'huggingface-hub>=0.23.2,<1'
    "$py" - <<'PY'
import torch, librosa, soundfile
from qwen2audio.eval.run_eval import Qwen2AudioForConditionalGeneration
assert torch.__version__ == "2.8.0+cu128"
print("GPU:", torch.cuda.get_device_name(), "torch:", torch.__version__)
print("PASS Qwen entry import")
PY
    ;;
  one)
    test -x "$py" || { echo "Run setup first"; exit 1; }
    out=$(mktemp -d "$root/vox-logs/qwen-one-XXXXXX")
    export OUT="$out"
    "$py" - <<'PY'
import hashlib, json, os
from pathlib import Path
import librosa
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoProcessor
from qwen2audio.eval.run_eval import build_conversation
from qwen2audio.configuration_qwen2audio import Qwen2AudioConfig

out = Path(os.environ["OUT"])
def data(name):
    return Path(hf_hub_download("IHP-Lab/VoxParadox", name, repo_type="dataset",
                                revision="49e3119ff4ce73ad879ab8d8924f0b7a7532222e"))

raw = data("voxparadox.json").read_bytes()
assert hashlib.sha256(raw).hexdigest() == "6fb4da8739347d7c046bf9b23302c8d510e250bd6f3745f3a80cc388c944e77b"
row = json.loads(raw)[0]
audio = data(row["audio_path"])
scorer = data("eval.py")
(out / "one.json").write_text(json.dumps([row]), encoding="utf-8")
(out / "data-root").write_text(str(scorer.parent))
model = dict(repo_id="Qwen/Qwen2-Audio-7B-Instruct", revision="0a095220c30b7b31434169c3086508ef3ea5bf0a")
meta = snapshot_download(**model, allow_patterns=["*.json", "*.txt"])
proc = AutoProcessor.from_pretrained(meta)
sr = proc.feature_extractor.sampling_rate
wave, _ = librosa.load(audio, sr=sr)
conv = build_conversation(row["question"], *(row["choice_" + l] for l in "abcd"), letter_only_suffix=True)
prompt = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
inputs = proc(text=prompt, audios=[wave], return_tensors="pt", sampling_rate=sr)
count = (inputs.input_ids == Qwen2AudioConfig.from_pretrained(meta).audio_token_id).sum().item()
if count != 1 or "feature_attention_mask" not in inputs:
    raise ValueError(f"Unexpected processor output: audio placeholders={count}, keys={list(inputs)}")
print("Single audio placeholder verified", flush=True)
path = os.environ.get("QWEN_MODEL_DIR")
if not path:
    print("Fetching model shards", flush=True)
    path = snapshot_download(**model, allow_patterns=["*.json", "*.txt", "*.safetensors"])
(out / "model-path").write_text(path)
PY
    data=$(cat "$out/data-root")
    "$py" -m qwen2audio.eval.run_eval --model_path "$(cat "$out/model-path")" \
      --data_path "$out/one.json" --audio_base "$data" --output_dir "$out"
    "$py" - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
assert len(rows) == 1 and rows[0]["id"] == json.loads((out / "one.json").read_text())[0]["id"]
assert isinstance(rows[0]["response"], str)
print(rows[0])
PY
    "$py" "$data/eval.py" --dataset "$out/one.json" --predictions "$out/predictions.jsonl" --report "$out/report.json"
    echo "Run output: $out"
    ;;
  *) echo "Usage: bash scripts/g54_qwen_one.sh {setup|one}"; exit 2 ;;
esac
