"""Offline CPU acceptance check against the official AF3 prompt and label readers."""

import argparse
import ast
import hashlib
import json
import re
import runpy
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Optional, Tuple

from prepare_voxparadox import prepare, probe_record


AF = Path(__file__).resolve().parents[1] / "af3/audio-flamingo"


def official_function(path, name):
    # Isolate pure functions from entrypoints that import the GPU model at module scope.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {"re": re, "Optional": Optional, "Tuple": Tuple}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(source, output):
    cache = runpy.run_path(str(AF / "probing/build_probe_cache.py"))
    question = official_function(AF / "llava/eval/eval_voxparadox.py", "build_question")
    parse_gt = official_function(AF / "probing/probing_mcq_dataset.py", "parse_gt_letter_and_text")
    manifest = json.loads((output / "manifest.json").read_bytes())
    check(hashlib.sha256(source.read_bytes()).hexdigest() == manifest["source_sha256"], "source hash")
    original = json.loads(source.read_bytes())
    root = PurePosixPath(manifest["audio_root"])
    subsets = {"one": 1, "twenty": 20}
    if "full.eval.json" in manifest["files"]:
        subsets["full"] = 2000
    by_id = {r["id"]: r for r in original}
    with TemporaryDirectory() as temporary:
        fixture = Path(temporary) / "outputs.jsonl"
        for name, size in subsets.items():
            paired = []
            for kind in ["eval", "probe"]:
                filename = f"{name}.{kind}.json"
                raw = (output / filename).read_bytes()
                check(hashlib.sha256(raw).hexdigest() == manifest["files"][filename], filename)
                paired.append(json.loads(raw))
            public, probes = paired
            ids = [r["id"] for r in public]
            check(len(set(ids)) == len(public) == len(probes) == size, name)
            if size > 1:
                counts = Counter(r["task_name"] for r in public)
                check(len(counts) == 10 and set(counts.values()) == {size // 10}, "task counts")
            lines = []
            for row, probe in zip(public, probes):
                sid = row["id"]
                check(row == by_id[sid] and probe["id"] == sid, sid)
                check(probe["sound"] == str(root / row["audio_path"]), sid)
                check(row["task_name"] == probe["task_name"], sid)
                q, answer = [turn["value"] for turn in probe["conversations"]]
                letter, text = parse_gt(answer)
                check(q == question(row) and text == row["answer_gt"] == row["choice_" + letter.lower()], sid)
                lines.append(json.dumps(dict(example_id=sid, question=q, gt_answer=answer, gt_letter=letter)))
            fixture.write_text("\n".join(lines), encoding="utf-8")
            actual, y, _, mapping = cache["load_labels_from_outputs"](fixture)
            check(actual == ids, "cache ID coverage")
            check(y.tolist() == [mapping[cache["normalize_choice_text"](r["answer_gt"])] for r in public],
                  "cache label mismatch")
            print(f"PASS {name}: {size} paired records, prompts and cache labels")

        for change in [{"choice_a": original[0]["answer_gt"]}, {"question": ""},
                       {"audio_path": "../bad.wav"}]:
            try:
                probe_record({**original[0], **change}, root)
            except ValueError:
                continue
            raise ValueError(f"invalid input accepted: {change}")
        bad = Path(temporary) / "duplicate.json"
        bad.write_text(json.dumps([original[0], original[0]]), encoding="utf-8")
        try:
            prepare(bad, Path(temporary) / "rejected", root)
        except ValueError as e:
            check("duplicate" in str(e), str(e))
        else:
            raise ValueError("duplicate IDs accepted")
        print("PASS negative cases: ambiguous GT, empty question, unsafe path, duplicate IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.source, args.output)
