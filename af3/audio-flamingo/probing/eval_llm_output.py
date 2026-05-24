"""
Eval AF3/LLaVA outputs.jsonl and compute raw accuracy.

Assumptions:
  llm_output_root = 'probing_output/paralinguistic_probe_eval'
  file path: {llm_output_root}/{task}/outputs.jsonl   (note plural)

Usage:
  python eval_llm_outputs.py --task age
  python eval_llm_outputs.py --task all
  python eval_llm_outputs.py --task all --llm_output_root /abs/path/to/probing_output/paralinguistic_probe_eval
"""

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from typing import Dict, Optional


PRED_LETTER_RE = re.compile(
    r"(?:^|\b)(?:answer|option|choice)?\s*[:\-]?\s*\(?([A-Z])\)?(?:\b|:|\))",
    flags=re.IGNORECASE,
)

def parse_choices_from_question(q: str) -> Dict[str, str]:
    """
    Parse choices like: "(A): ... (B): ... (C): ... (D): ..."
    """
    if not q:
        return {}
    pat = r"\(([A-Z])\)\s*:\s*(.+?)(?=\s*\([A-Z]\)\s*:|$)"
    return {m.group(1).upper(): m.group(2).strip() for m in re.finditer(pat, q, flags=re.S)}

def normalize_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" \t\r\n.,;:!?")
    return s

def parse_gt_letter(item: dict) -> Optional[str]:
    gt_letter = item.get("gt_letter")
    if isinstance(gt_letter, str) and len(gt_letter.strip()) == 1:
        return gt_letter.strip().upper()
    gt = item.get("gt_answer", "") or ""
    m = re.search(r"\(([A-Z])\)", gt.strip())
    return m.group(1).upper() if m else None

def parse_pred_letter(pred: str, valid_letters: Optional[set] = None) -> Optional[str]:
    if not pred:
        return None
    m = PRED_LETTER_RE.search(pred)
    if m:
        L = m.group(1).upper()
        if valid_letters is None or L in valid_letters:
            return L

    # fallback: scan standalone letters if they match valid letters
    toks = re.findall(r"\b([A-Z])\b", pred.upper())
    for t in toks:
        if valid_letters is None or t in valid_letters:
            return t
    return None

def match_pred_by_text(pred: str, choices: Dict[str, str]) -> Optional[str]:
    if not pred or not choices:
        return None
    pred_n = normalize_text(pred)
    # strip leading "(a)"-style prefix if present
    pred_n = re.sub(r"^\(?[a-z]\)?\s*[:\)\-]\s*", "", pred_n)

    choice_norm = {L: normalize_text(t) for L, t in choices.items()}

    # exact
    for L, t in choice_norm.items():
        if t and pred_n == t:
            return L

    # contains
    for L, t in choice_norm.items():
        if not t:
            continue
        if t in pred_n or pred_n in t:
            return L

    return None

def eval_outputs_jsonl(path: str, seed: int = 0, max_rows: Optional[int] = None) -> dict:
    rng = random.Random(seed)

    total = 0
    correct = 0
    skipped = 0

    mode_counts = Counter()  # letter|text|random|unmatched_no_choices
    conf = defaultdict(lambda: defaultdict(int))

    with open(path, "r") as f:
        for i, line in enumerate(f):
            if max_rows is not None and i >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except Exception:
                skipped += 1
                continue

            gtL = parse_gt_letter(item)
            if gtL is None:
                skipped += 1
                continue

            q = item.get("question", "")
            pred = item.get("pred", "")
            choices = parse_choices_from_question(q)
            valid_letters = set(choices.keys()) if choices else None

            predL = parse_pred_letter(pred, valid_letters=valid_letters)
            if predL is not None:
                mode = "letter"
            else:
                predL = match_pred_by_text(pred, choices)
                if predL is not None:
                    mode = "text"
                else:
                    if choices:
                        predL = rng.choice(sorted(list(choices.keys())))
                        mode = "random"
                    else:
                        predL = None
                        mode = "unmatched_no_choices"

            mode_counts[mode] += 1
            total += 1

            if predL is not None:
                conf[gtL][predL] += 1
                if predL == gtL:
                    correct += 1

    acc = (correct / total * 100.0) if total else 0.0
    return {
        "path": path,
        "total": total,
        "correct": correct,
        "acc": acc,
        "skipped": skipped,
        "modes": dict(mode_counts),
        "confusion": {g: dict(p) for g, p in conf.items()},
    }

def pretty_print(rep: dict, show_confusion: bool = True):
    print("=" * 80)
    print(f"File:   {rep['path']}")
    print(f"Total:  {rep['total']}   Skipped(bad/missing gt): {rep['skipped']}")
    print(f"Acc:    {rep['acc']:.2f}%   ({rep['correct']}/{rep['total']})")

    if rep["total"] > 0:
        def pct(n): return 100.0 * n / rep["total"]
        print("Match modes:")
        for k in ["letter", "text", "random", "unmatched_no_choices"]:
            if k in rep["modes"]:
                n = rep["modes"][k]
                print(f"  {k:20s}: {n:6d}  ({pct(n):6.2f}%)")

    if show_confusion and rep["total"] > 0:
        letters = sorted(set(rep["confusion"].keys()) | {p for d in rep["confusion"].values() for p in d.keys()})
        if len(letters) <= 12:
            print("\nConfusion (rows=GT, cols=Pred):")
            header = "GT\\Pred " + " ".join([f"{c:>6s}" for c in letters])
            print(header)
            for g in letters:
                row = [rep["confusion"].get(g, {}).get(p, 0) for p in letters]
                print(f"{g:>7s} " + " ".join([f"{v:6d}" for v in row]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm_output_root", default="probing_output/paralinguistic_probe_eval")
    ap.add_argument("--task", required=True, help="task name, or 'all'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_rows", type=int, default=None)
    ap.add_argument("--no_confusion", default=True)
    args = ap.parse_args()

    root = args.llm_output_root
    if args.task == "all":
        tasks = []
        for d in sorted(os.listdir(root)):
            p = os.path.join(root, d, "outputs.jsonl")
            if os.path.isfile(p):
                tasks.append(d)
        if not tasks:
            raise FileNotFoundError(f"No task folders with outputs.jsonl found under: {root}")
    else:
        tasks = [args.task]

    results = []
    for t in tasks:
        p = os.path.join(root, t, "outputs.jsonl")
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Missing outputs.jsonl for task '{t}': {p}")
        rep = eval_outputs_jsonl(p, seed=args.seed, max_rows=args.max_rows)
        pretty_print(rep, show_confusion=(not args.no_confusion))
        results.append((t, rep["acc"], rep["total"]))

    if len(results) > 1:
        print("\n" + "=" * 80)
        print("Summary:")
        for t, acc, n in results:
            print(f"  {t:20s}  acc={acc:6.2f}%  n={n}")
        wacc = sum(acc * n for _, acc, n in results) / max(1, sum(n for _, _, n in results))
        print(f"Weighted avg acc: {wacc:.2f}%")

if __name__ == "__main__":
    main()
