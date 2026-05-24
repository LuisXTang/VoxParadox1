import os, re, json, glob
import numpy as np
import torch
from collections import defaultdict
from typing import Dict
import argparse

LETTER2ID = {c:i for i,c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}

def parse_gt_letter(gt_value: str):
    if not gt_value:
        return None
    m = re.search(r"\(([A-Z])\)", gt_value.strip())
    return m.group(1) if m else None

def extract_choices_from_question(question: str) -> Dict[str, str]:
    """
    Supports BOTH:
      (A): foo   (B): bar
      (A) foo    (B) bar
    Also has a fallback for line-based formats like:
      A) foo
      B: bar
      C. baz
    Returns dict letter -> text.
    """
    if not question:
        return {}

    q = question

    # 1) Primary: "(A) ... (B) ...", with optional ":" after )
    pat = r"\(([A-Z])\)\s*:?\s*(.+?)(?=\s*\([A-Z]\)\s*:?\s*|$)"
    out = {m.group(1): m.group(2).strip() for m in re.finditer(pat, q, flags=re.S)}
    if out:
        return out

    # 2) Fallback: line-based, e.g. "A) foo", "B: bar", "C. baz"
    out2 = {}
    for line in q.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^([A-Z])\s*[\)\.:,-]\s*(.+)$", line)
        if m:
            out2[m.group(1)] = m.group(2).strip()
    return out2

def normalize_choice_text(s: str) -> str:
    # aggressive normalization to make labels stable
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" .,:;!?\n\t")
    return s

def load_labels_from_outputs(outputs_jsonl: str):
    """
    returns:
      ids: List[str]
      y: np.int64 (class id derived from correct choice *text*)
      id2idx: dict
      label2id: dict[str,int]  (saved for reproducibility)
    """
    ids = []
    labels = []  # string labels (choice text)
    with open(outputs_jsonl, "r") as f:
        for line in f:
            if not line.strip():
                continue
            j = json.loads(line)
            exid = str(j["example_id"])

            gt = j.get("gt_answer", "")
            letter = j.get("gt_letter") or parse_gt_letter(gt)
            if letter is None:
                continue

            q = j.get("question", "")
            choices = extract_choices_from_question(q)
            if letter not in choices:
                # can't map letter -> text, skip
                continue

            label = normalize_choice_text(choices[letter])
            if not label:
                continue

            ids.append(exid)
            labels.append(label)

    # map label strings -> consecutive ids (stable ordering)
    uniq = sorted(set(labels))
    label2id = {lab:i for i, lab in enumerate(uniq)}
    y = np.asarray([label2id[lab] for lab in labels], dtype=np.int64)

    id2idx = {exid:i for i,exid in enumerate(ids)}
    return ids, y, id2idx, label2id

def pick_run_id(tensor_dir: str, kind: str):
    # kind in {"enc","llm","pre_llm"}; pick the run_id with most shards
    pat = os.path.join(tensor_dir, f"{kind}_*.pt")
    files = [p for p in glob.glob(pat) if not p.endswith(".tmp")]
    rx = re.compile(rf"^{kind}_(.+)_r\d+_s\d+\.pt$")
    counts = defaultdict(int)
    for p in files:
        m = rx.match(os.path.basename(p))
        if m:
            counts[m.group(1)] += 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]

def iter_shards(tensor_dir: str, kind: str, run_id: str):
    files = sorted([p for p in glob.glob(os.path.join(tensor_dir, f"{kind}_{run_id}_r*_s*.pt"))
                    if not p.endswith(".tmp")])
    for p in files:
        yield p

def ensure_dir(p): os.makedirs(p, exist_ok=True); return p

def build_cache_for_task(
    task_name: str,
    tensor_dir: str,         # e.g., probing_output/probing_tensors/age
    outputs_jsonl: str,      # e.g., probing_output/paralinguistic_probe_eval/age/outputs.jsonl
    out_cache: str,          # e.g., cache/age
    dtype=np.float16,
    include_pre_llm=True,
):
    out_cache = ensure_dir(out_cache)

    # labels / ordering
    ids, y, id2idx, label2id = load_labels_from_outputs(outputs_jsonl)
    with open(os.path.join(out_cache, "label2id.json"), "w") as f:
        json.dump(label2id, f, indent=2, ensure_ascii=False)
    N = len(ids)
    print(f"[cache] task={task_name} N={N}")

    with open(os.path.join(out_cache, "ids.json"), "w") as f:
        json.dump(ids, f)
    np.save(os.path.join(out_cache, "y.npy"), y)

    # choose run_id for each kind (they should match, but we don’t assume)
    enc_run = pick_run_id(tensor_dir, "enc")
    llm_run = pick_run_id(tensor_dir, "llm")
    pre_run = pick_run_id(tensor_dir, "pre_llm") if include_pre_llm else None
    print(f"[cache] run_id enc={enc_run} llm={llm_run} pre={pre_run}")

    # ---------- helpers to lazily allocate per-layer arrays ----------
    llm_X = {}     # layer -> np.ndarray (N,H)
    llm_seen = {}  # layer -> np.ndarray bool (N,)
    enc_X = {}
    enc_seen = {}
    pre_X = None
    pre_seen = None

    def get_llm_arr(layer: int, H: int):
        if layer not in llm_X:
            llm_X[layer] = np.zeros((N, H), dtype=dtype)
            llm_seen[layer] = np.zeros((N,), dtype=np.bool_)
        return llm_X[layer], llm_seen[layer]

    def get_enc_arr(layer: int, H: int):
        if layer not in enc_X:
            enc_X[layer] = np.zeros((N, H), dtype=dtype)
            enc_seen[layer] = np.zeros((N,), dtype=np.bool_)
        return enc_X[layer], enc_seen[layer]

    # ---------- stream LLM shards ----------
    if llm_run is not None:
        for shard_path in iter_shards(tensor_dir, "llm", llm_run):
            payload = torch.load(shard_path, map_location="cpu")
            items = payload.get("items", [])
            for it in items:
                meta = it.get("meta", {})
                exid = str(meta.get("example_id", ""))
                if exid not in id2idx:
                    continue
                idx = id2idx[exid]
                layer = int(it["layer"])
                a = it["audio"]  # [Na, H] fp16 cpu
                if not torch.is_tensor(a) or a.numel() == 0:
                    continue
                feat = a.float().mean(dim=0)  # [H]
                H = int(feat.numel())
                X, seen = get_llm_arr(layer, H)
                X[idx] = feat.numpy().astype(dtype, copy=False)
                seen[idx] = True
        print(f"[cache] llm layers cached: {sorted(llm_X.keys())}")

    # ---------- stream ENC shards ----------
    if enc_run is not None:
        for shard_path in iter_shards(tensor_dir, "enc", enc_run):
            payload = torch.load(shard_path, map_location="cpu")
            items = payload.get("items", [])
            for it in items:
                meta = it.get("meta", {})
                exid = str(meta.get("example_id", ""))
                if exid not in id2idx:
                    continue
                idx = id2idx[exid]
                layer = int(it["layer"])
                a = it["audio"]  # [Na, H_enc]
                if not torch.is_tensor(a) or a.numel() == 0:
                    continue
                feat = a.float().mean(dim=0)
                H = int(feat.numel())
                X, seen = get_enc_arr(layer, H)
                X[idx] = feat.numpy().astype(dtype, copy=False)
                seen[idx] = True
        print(f"[cache] enc layers cached: {sorted(enc_X.keys())}")

    # ---------- stream PRE-LLM shards (optional) ----------
    if include_pre_llm and pre_run is not None:
        # pre_llm shards store per-sample items (no layer)
        # item: {"pre_llm": Tensor[Na,H], "meta":{example_id,...}}
        # We pool to [H] like others
        for shard_path in iter_shards(tensor_dir, "pre_llm", pre_run):
            payload = torch.load(shard_path, map_location="cpu")
            items = payload.get("items", [])
            for it in items:
                meta = it.get("meta", {})
                exid = str(meta.get("example_id", ""))
                if exid not in id2idx:
                    continue
                idx = id2idx[exid]
                a = it.get("pre_llm", None)
                if not torch.is_tensor(a) or a.numel() == 0:
                    continue
                feat = a.float().mean(dim=0)
                H = int(feat.numel())
                if pre_X is None:
                    pre_X = np.zeros((N, H), dtype=dtype)
                    pre_seen = np.zeros((N,), dtype=np.bool_)
                pre_X[idx] = feat.numpy().astype(dtype, copy=False)
                pre_seen[idx] = True

    # ---------- write out ----------
    # sort layers for stable naming
    llm_layers = sorted(llm_X.keys())
    enc_layers = sorted(enc_X.keys())
    with open(os.path.join(out_cache, "llm_layers.json"), "w") as f:
        json.dump(llm_layers, f)
    with open(os.path.join(out_cache, "enc_layers.json"), "w") as f:
        json.dump(enc_layers, f)

    for L in llm_layers:
        np.save(os.path.join(out_cache, f"llm_layer_{L}.npy"), llm_X[L])
        np.save(os.path.join(out_cache, f"seen_llm_layer_{L}.npy"), llm_seen[L])

    for L in enc_layers:
        np.save(os.path.join(out_cache, f"enc_layer_{L}.npy"), enc_X[L])
        np.save(os.path.join(out_cache, f"seen_enc_layer_{L}.npy"), enc_seen[L])

    if include_pre_llm and pre_X is not None:
        np.save(os.path.join(out_cache, "pre_llm.npy"), pre_X)
        np.save(os.path.join(out_cache, "seen_pre_llm.npy"), pre_seen)

    # quick coverage report
    def cov(seen_arr): return float(seen_arr.mean()) * 100.0
    if llm_layers:
        print("[cache] llm coverage min/mean:",
              min(cov(llm_seen[L]) for L in llm_layers),
              sum(cov(llm_seen[L]) for L in llm_layers)/len(llm_layers))
    if enc_layers:
        print("[cache] enc coverage min/mean:",
              min(cov(enc_seen[L]) for L in enc_layers),
              sum(cov(enc_seen[L]) for L in enc_layers)/len(enc_layers))
    if include_pre_llm and pre_seen is not None:
        print("[cache] pre_llm coverage:", cov(pre_seen))

def discover_tasks(probing_root: str):
        tensor_root = os.path.join(probing_root, "probing_tensors")
        if not os.path.isdir(tensor_root):
            raise FileNotFoundError(f"Missing tensor root: {tensor_root}")
        tasks = []
        for name in sorted(os.listdir(tensor_root)):
            p = os.path.join(tensor_root, name)
            if os.path.isdir(p):
                tasks.append(name)
        return tasks

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probing_root", default="probing_output_vp")
    ap.add_argument("--task", required=True, help="'all' or a single task name")
    ap.add_argument("--no_pre_llm", action="store_true")
    args = ap.parse_args()

    probing_root = args.probing_root
    include_pre = (not args.no_pre_llm)

    if args.task == "all":
        tasks_to_run = discover_tasks(probing_root)
    else:
        tasks_to_run = [args.task]

    print(f"[cache] tasks_to_run: {tasks_to_run}")

    for task in tasks_to_run:
        tensor_dir = os.path.join(probing_root, "probing_tensors", task)
        outputs_jsonl = os.path.join(probing_root, "paralinguistic_probe_eval", task, "outputs.jsonl")
        out_cache = os.path.join(probing_root, "probe_caches", task)

        if not os.path.isdir(tensor_dir):
            print(f"[cache][skip] missing tensor_dir: {tensor_dir}")
            continue
        if not os.path.exists(outputs_jsonl):
            print(f"[cache][skip] missing outputs_jsonl: {outputs_jsonl}")
            continue

        print(f"\n[cache] ===== building task={task} =====")
        build_cache_for_task(
            task_name=task,
            tensor_dir=tensor_dir,
            outputs_jsonl=outputs_jsonl,
            out_cache=out_cache,
            include_pre_llm=include_pre,
        )

