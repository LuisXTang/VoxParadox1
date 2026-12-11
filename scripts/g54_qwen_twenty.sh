#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

root=/root/autodl-tmp
py="$root/envs/vox-qwen/bin/python"
test -x "$py" || { echo 'Run g54_qwen_one.sh setup first'; exit 1; }
test -d "${QWEN_MODEL_DIR:-}" || { echo 'Set QWEN_MODEL_DIR to the verified checkpoint'; exit 1; }
export HF_HOME="$root/hf-cache" TMPDIR="$root/vox-tmp"
mkdir -p "$TMPDIR" "$root/vox-logs"
out=$(mktemp -d "$root/vox-logs/qwen-twenty-XXXXXX")
echo "Run output: $out"
exec > >(tee -a "$out/run.log") 2>&1
export OUT="$out"

"$py" - <<'PY'
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

from scripts.prepare_voxparadox import prepare

out = Path(os.environ['OUT'])
revision = '49e3119ff4ce73ad879ab8d8924f0b7a7532222e'
def data(name):
    return Path(hf_hub_download('IHP-Lab/VoxParadox', name, repo_type='dataset', revision=revision))

source = data('voxparadox.json')
assert hashlib.sha256(source.read_bytes()).hexdigest() == '6fb4da8739347d7c046bf9b23302c8d510e250bd6f3745f3a80cc388c944e77b'
scorer = data('eval.py')
(out / 'audio-root').write_text(str(scorer.parent))
prepare(source, out / 'subsets', scorer.parent, include_full=False)
rows = json.loads((out / 'subsets/twenty.eval.json').read_text())
assert len(rows) == 20 and set(Counter(row['task_name'] for row in rows).values()) == {2}
for row in rows:
    data(row['audio_path'])
print('PASS downloaded 20 audio files, two per task', flush=True)
PY

"$py" -m qwen2audio.eval.run_eval \
  --model_path "$QWEN_MODEL_DIR" \
  --data_path "$out/subsets/twenty.eval.json" \
  --audio_base "$(cat "$out/audio-root")" \
  --output_dir "$out"

"$py" - "$out" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

out = Path(sys.argv[1])
rows = json.loads((out / 'subsets/twenty.eval.json').read_text())
predictions = [json.loads(line) for line in (out / 'predictions.jsonl').read_text().splitlines()]
expected = {row['id'] for row in rows}
actual = [row['id'] for row in predictions]
assert len(actual) == len(expected) == 20 and set(actual) == expected
assert Counter(row['task_name'] for row in rows) == {task: 2 for task in {row['task_name'] for row in rows}}
print('PASS 20 unique predictions with complete ID coverage', flush=True)
PY

scorer="$($py - <<'PY'
from huggingface_hub import hf_hub_download
print(hf_hub_download('IHP-Lab/VoxParadox', 'eval.py', repo_type='dataset', revision='49e3119ff4ce73ad879ab8d8924f0b7a7532222e'))
PY
)"
"$py" "$scorer" --dataset "$out/subsets/twenty.eval.json" \
  --predictions "$out/predictions.jsonl" --report "$out/report.json"
echo "PASS Qwen 20-sample smoke test: $out"
