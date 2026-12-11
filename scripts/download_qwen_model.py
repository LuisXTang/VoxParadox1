"""Download Qwen from ModelScope and verify every file against pinned HF metadata."""

import hashlib
from pathlib import Path

from huggingface_hub import HfApi
from modelscope_hub.compat.snapshot_download import snapshot_download

REPO = "Qwen/Qwen2-Audio-7B-Instruct"
REVISION = "0a095220c30b7b31434169c3086508ef3ea5bf0a"
DESTINATION = Path("/root/autodl-tmp/models/qwen2-audio-7b-instruct")

metadata = HfApi(endpoint="https://hf-mirror.com").model_info(
    REPO, revision=REVISION, files_metadata=True
)
expected = {
    item.rfilename: item.lfs.sha256 if item.lfs else item.blob_id
    for item in metadata.siblings
    if item.rfilename.endswith((".safetensors", ".json", ".txt"))
}
if len([name for name in expected if name.endswith(".safetensors")]) != 5:
    raise RuntimeError("Expected five safetensors shards")

snapshot_download(
    REPO,
    local_dir=str(DESTINATION),
    allow_patterns=["*.safetensors", "*.json", "*.txt"],
    max_workers=5,
)

for name, digest in expected.items():
    path = DESTINATION / name
    size = path.stat().st_size
    hasher = hashlib.sha256() if len(digest) == 64 else hashlib.sha1()
    if len(digest) == 40:
        hasher.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    if hasher.hexdigest() != digest:
        raise RuntimeError(f"Hash mismatch for {name}")
    print(f"Verified {name}: {size} bytes", flush=True)

print(f"PASS verified Qwen model: {DESTINATION}", flush=True)
