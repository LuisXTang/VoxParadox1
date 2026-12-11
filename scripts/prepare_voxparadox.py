"""Prepare paired public E1 and legacy AF3 probe inputs from VoxParadox JSON."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory


def probe_record(row, root):
    sample_id = row["id"]
    required = ["id", "task_name", "audio_path", "question", "answer_gt"]
    required += [f"choice_{letter}" for letter in "abcd"]
    for field in required:
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"{sample_id}: missing or empty {field}")
    path = PurePosixPath(row["audio_path"])
    if path.is_absolute() or ".." in path.parts or "\\" in str(path) or ":" in str(path):
        raise ValueError(f"{sample_id}: expected a relative POSIX audio path")
    choices = {letter: row[f"choice_{letter.lower()}"] for letter in "ABCD"}
    matches = [letter for letter, value in choices.items() if value == row["answer_gt"]]
    if len(matches) != 1:
        raise ValueError(f"{sample_id}: ground truth matches {len(matches)} choices")
    # Same punctuation and choice order as AF3 eval_voxparadox.build_question.
    options = " ".join(f"({letter}): {value}." for letter, value in choices.items())
    question = f"<sound>\n{row['question']} {options}"
    answer = f"({matches[0]}): {row['answer_gt']}"
    return {
        "id": sample_id,
        "task_name": row["task_name"],
        "sound": str(root / path),
        "conversations": [
            {"from": "human", "value": question},
            {"from": "gpt", "value": answer},
        ],
    }


def prepare(source, destination, root, include_full=False):
    if not root.is_absolute() or ".." in root.parts or "\\" in str(root):
        raise ValueError("audio root must be an absolute Linux directory")
    if destination.exists():
        raise FileExistsError(f"Choose a fresh output directory: {destination}")
    raw = source.read_bytes()
    rows = json.loads(raw)
    probes = [probe_record(row, root) for row in rows]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("duplicate input IDs")
    counts = Counter(row["task_name"] for row in rows)
    if len(counts) != 10 or set(counts.values()) != {200}:
        raise ValueError(f"expected full release (10 tasks x 200), got {counts}")
    seen = Counter()
    twenty = []
    for i, row in enumerate(rows):
        task = row["task_name"]
        if seen[task] < 2:
            twenty.append(i)
            seen[task] += 1
    subsets = {"one": [0], "twenty": twenty}
    if include_full:
        subsets["full"] = range(len(rows))
    manifest = {"source_sha256": hashlib.sha256(raw).hexdigest(),
                "audio_root": str(root), "task_counts": dict(counts), "files": {}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "output"
        stage.mkdir()
        for name, indices in subsets.items():
            for kind, records in [("eval", rows), ("probe", probes)]:
                filename = f"{name}.{kind}.json"
                data = json.dumps([records[i] for i in indices], ensure_ascii=False,
                                  indent=2).encode("utf-8")
                (stage / filename).write_bytes(data)
                manifest["files"][filename] = hashlib.sha256(data).hexdigest()
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio-root", type=PurePosixPath, required=True,
                        help="Absolute server directory containing audio/")
    parser.add_argument("--include-full", action="store_true")
    args = parser.parse_args()
    prepare(args.source, args.output, args.audio_root, args.include_full)
