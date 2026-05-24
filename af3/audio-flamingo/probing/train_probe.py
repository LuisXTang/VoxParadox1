import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import List, Tuple, Optional
import argparse

class MLPProbe(nn.Module):
    """
    N-layer MLP.  num_layers=1 → single Linear (linear probe).
    num_layers=N → (N-1) hidden layers + output layer.
    Each hidden block: Linear → ReLU → Dropout.
    """
    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 1024,
                 dropout: float = 0.0, num_layers: int = 3):
        super().__init__()
        assert num_layers >= 1, "num_layers must be >= 1"
        drop = lambda: nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        layers = []
        if num_layers == 1:
            layers.append(nn.Linear(in_dim, num_classes))
        else:
            layers += [nn.Linear(in_dim, hidden_dim), nn.ReLU(), drop()]
            for _ in range(num_layers - 2):
                layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), drop()]
            layers.append(nn.Linear(hidden_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# -------------------------
# stratified k-fold
# -------------------------
def stratified_kfold_indices(y: np.ndarray, k: int, seed: int = 0) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Returns list of (train_idx, val_idx) over indices [0..len(y)-1],
    stratified by class distribution.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    classes = np.unique(y)

    per_class = {c: np.where(y == c)[0] for c in classes}
    for c in classes:
        rng.shuffle(per_class[c])

    # split each class into k chunks
    class_folds = {c: np.array_split(per_class[c], k) for c in classes}

    folds = []
    for fi in range(k):
        val_idx = np.concatenate([class_folds[c][fi] for c in classes], axis=0)
        train_idx = np.setdiff1d(np.arange(len(y)), val_idx, assume_unique=False)
        folds.append((train_idx, val_idx))
    return folds

# -------------------------
# utils
# -------------------------
def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p

def load_seen_array(path: str) -> Optional[np.ndarray]:
    if not os.path.exists(path):
        return None
    arr = np.load(path)
    return arr.astype(bool)

def standardize_train_apply(Xtr: torch.Tensor, Xva: torch.Tensor, eps: float = 1e-6):
    mu = Xtr.mean(dim=0, keepdim=True)
    sig = Xtr.std(dim=0, keepdim=True).clamp_min(eps)
    return (Xtr - mu) / sig, (Xva - mu) / sig

@dataclass
class ProbeConfig:
    k: int = 10
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    epochs: int = 80
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 256  # use minibatch for speed; set 0 for full-batch
    patience: int = 10     # early stop on val acc

    hidden_dim: int = 512
    dropout: float = 0.0
    num_layers: int = 3

def train_one_fold_linear_probe(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    cfg: ProbeConfig,
) -> float:
    # materialize fold data (N is small: 2k)
    Xtr = torch.from_numpy(X[train_idx].astype(np.float32, copy=False))
    Xva = torch.from_numpy(X[val_idx].astype(np.float32, copy=False))
    ytr = torch.from_numpy(y[train_idx].astype(np.int64, copy=False))
    yva = torch.from_numpy(y[val_idx].astype(np.int64, copy=False))

    # standardize using train statistics only
    Xtr, Xva = standardize_train_apply(Xtr, Xva)

    device = torch.device(cfg.device)
    Xtr = Xtr.to(device)
    Xva = Xva.to(device)
    ytr = ytr.to(device)
    yva = yva.to(device)

    C = int(y.max()) + 1
    H = Xtr.shape[1]
    model = MLPProbe(
        in_dim=H,
        num_classes=C,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        num_layers=cfg.num_layers,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_acc = -1.0
    best_state = None
    bad_epochs = 0

    # batching
    if cfg.batch_size and cfg.batch_size > 0:
        def batches():
            idx = torch.randperm(Xtr.size(0), device=device)
            for i in range(0, idx.numel(), cfg.batch_size):
                b = idx[i:i+cfg.batch_size]
                yield Xtr.index_select(0, b), ytr.index_select(0, b)
    else:
        def batches():
            yield Xtr, ytr

    for ep in range(cfg.epochs):
        model.train()
        for xb, yb in batches():
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        # eval
        model.eval()
        with torch.no_grad():
            pred = model(Xva).argmax(dim=-1)
            acc = (pred == yva).float().mean().item()

        if acc > best_acc + 1e-6:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    # restore best
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred = model(Xva).argmax(dim=-1)
        acc = (pred == yva).float().mean().item()
    return float(acc)

def compute_valid_indices(cache_dir: str, kind: str, layers: List[int]) -> np.ndarray:
    """
    kind: 'llm' or 'enc'
    layers: list of layer ids
    Intersect all seen masks so folds are identical across layers.
    """
    seen_all = None
    for L in layers:
        seen_path = os.path.join(cache_dir, f"seen_{kind}_layer_{L}.npy")
        seen = load_seen_array(seen_path)
        if seen is None:
            continue
        seen_all = seen if seen_all is None else (seen_all & seen)
    if seen_all is None:
        raise RuntimeError(f"No seen masks found for kind={kind} in {cache_dir}")
    return np.where(seen_all)[0]

def run_task_kfold(task: str, probing_root: str = "probing_output", cfg: ProbeConfig = ProbeConfig(), include_pre_llm: bool = True, results_dir_name: str = "probe_results", labels_file: str = "y.npy"):
    cache_dir = os.path.join(probing_root, "probe_caches", task)
    out_dir = ensure_dir(os.path.join(probing_root, results_dir_name, task))
    out_json = os.path.join(out_dir, "kfold_results.json")

    y = np.load(os.path.join(cache_dir, labels_file)).astype(np.int64)
    # exclude samples with label -1 (e.g. missing pretend labels) by zeroing the seen masks later
    # remap labels to 0..C-1 (safer if letters skip), ignoring -1
    valid_mask = y >= 0
    uniq = np.unique(y[valid_mask])
    remap = {int(v): i for i, v in enumerate(uniq)}
    y_remapped = np.full_like(y, -1)
    y_remapped[valid_mask] = np.asarray([remap[int(v)] for v in y[valid_mask]], dtype=np.int64)
    y = y_remapped

    results = {
        "task": task,
        "k": cfg.k,
        "seed": cfg.seed,
        "device": cfg.device,
        "probe_cfg": cfg.__dict__,
        "modalities": {},
    }

    # ---------- LLM ----------
    llm_layers_path = os.path.join(cache_dir, "llm_layers.json")
    llm_layers_path = os.path.join(cache_dir, "llm_layers.json")
    if os.path.exists(llm_layers_path):
        llm_layers = load_json(llm_layers_path)
    else:
        llm_layers = []
    if llm_layers:
        llm_valid = compute_valid_indices(cache_dir, "llm", llm_layers)
        llm_valid = llm_valid[y[llm_valid] >= 0]  # exclude -1 labels (e.g. missing pretend labels)
        folds = stratified_kfold_indices(y[llm_valid], k=cfg.k, seed=cfg.seed)
        # folds are over [0..len(llm_valid)-1], map to global indices
        folds_global = [(llm_valid[tr], llm_valid[va]) for (tr, va) in folds]

        llm_out = {}
        for L in llm_layers:
            X_path = os.path.join(cache_dir, f"llm_layer_{L}.npy")
            seen_path = os.path.join(cache_dir, f"seen_llm_layer_{L}.npy")
            if not os.path.exists(X_path) or not os.path.exists(seen_path):
                continue

            X = np.load(X_path, mmap_mode="r")  # (N,H) float16
            seen = np.load(seen_path).astype(bool)

            # enforce same valid set (intersection already ensured), but still guard:
            use_mask = seen.copy()
            use_mask[~np.isin(np.arange(len(y)), llm_valid)] = False
            if use_mask.sum() != len(llm_valid):
                # something off; fall back to strict intersection for this layer
                valid = np.where(use_mask)[0]
                folds2 = stratified_kfold_indices(y[valid], k=cfg.k, seed=cfg.seed)
                folds_use = [(valid[tr], valid[va]) for (tr, va) in folds2]
            else:
                folds_use = folds_global

            accs = []
            for tr_idx, va_idx in folds_use:
                accs.append(train_one_fold_linear_probe(X, y, tr_idx, va_idx, cfg))
            llm_out[int(L)] = {
                "mean_acc": float(np.mean(accs)),
                "std_acc": float(np.std(accs)),
                "fold_accs": [float(a) for a in accs],
                "num_examples": int(len(llm_valid)),
                "hidden": int(X.shape[1]),
            }
            print(f"[LLM] layer={L:>3} acc={llm_out[int(L)]['mean_acc']*100:.2f} ± {llm_out[int(L)]['std_acc']*100:.2f}")

        results["modalities"]["llm"] = {
            "valid_examples": int(len(llm_valid)),
            "layers": llm_out,
        }

    # ---------- ENC ----------
    enc_layers_path = os.path.join(cache_dir, "enc_layers.json")
    if os.path.exists(enc_layers_path):
        enc_layers = load_json(enc_layers_path)
        enc_valid = compute_valid_indices(cache_dir, "enc", enc_layers)
        enc_valid = enc_valid[y[enc_valid] >= 0]  # exclude -1 labels
        folds = stratified_kfold_indices(y[enc_valid], k=cfg.k, seed=cfg.seed)
        folds_global = [(enc_valid[tr], enc_valid[va]) for (tr, va) in folds]

        enc_out = {}
        for L in enc_layers:
            X_path = os.path.join(cache_dir, f"enc_layer_{L}.npy")
            seen_path = os.path.join(cache_dir, f"seen_enc_layer_{L}.npy")
            if not os.path.exists(X_path) or not os.path.exists(seen_path):
                continue

            X = np.load(X_path, mmap_mode="r")
            seen = np.load(seen_path).astype(bool)

            use_mask = seen.copy()
            use_mask[~np.isin(np.arange(len(y)), enc_valid)] = False
            if use_mask.sum() != len(enc_valid):
                valid = np.where(use_mask)[0]
                folds2 = stratified_kfold_indices(y[valid], k=cfg.k, seed=cfg.seed)
                folds_use = [(valid[tr], valid[va]) for (tr, va) in folds2]
            else:
                folds_use = folds_global

            accs = []
            for tr_idx, va_idx in folds_use:
                accs.append(train_one_fold_linear_probe(X, y, tr_idx, va_idx, cfg))
            enc_out[int(L)] = {
                "mean_acc": float(np.mean(accs)),
                "std_acc": float(np.std(accs)),
                "fold_accs": [float(a) for a in accs],
                "num_examples": int(len(enc_valid)),
                "hidden": int(X.shape[1]),
            }
            print(f"[ENC] layer={L:>3} acc={enc_out[int(L)]['mean_acc']*100:.2f} ± {enc_out[int(L)]['std_acc']*100:.2f}")

        results["modalities"]["enc"] = {
            "valid_examples": int(len(enc_valid)),
            "layers": enc_out,
        }

    # ---------- PRE-LLM ----------
    if include_pre_llm:
        pre_path = os.path.join(cache_dir, "pre_llm.npy")
        pre_seen_path = os.path.join(cache_dir, "seen_pre_llm.npy")
        if os.path.exists(pre_path) and os.path.exists(pre_seen_path):
            X = np.load(pre_path, mmap_mode="r")
            seen = np.load(pre_seen_path).astype(bool)
            valid = np.where(seen)[0]
            valid = valid[y[valid] >= 0]  # exclude -1 labels
            folds = stratified_kfold_indices(y[valid], k=cfg.k, seed=cfg.seed)
            folds_use = [(valid[tr], valid[va]) for (tr, va) in folds]
            accs = []
            for tr_idx, va_idx in folds_use:
                accs.append(train_one_fold_linear_probe(X, y, tr_idx, va_idx, cfg))
            results["modalities"]["pre_llm"] = {
                "valid_examples": int(len(valid)),
                "hidden": int(X.shape[1]),
                "mean_acc": float(np.mean(accs)),
                "std_acc": float(np.std(accs)),
                "fold_accs": [float(a) for a in accs],
            }
            print(f"[PRE_LLM] acc={results['modalities']['pre_llm']['mean_acc']*100:.2f} ± {results['modalities']['pre_llm']['std_acc']*100:.2f}")

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] {out_json}")

def discover_tasks_from_probe_caches(probing_root: str) -> List[str]:
    cache_root = os.path.join(probing_root, "probe_caches")
    if not os.path.isdir(cache_root):
        return []
    tasks = []
    for name in sorted(os.listdir(cache_root)):
        p = os.path.join(cache_root, name)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "y.npy")):
            tasks.append(name)
    return tasks

def task_cache_exists(probing_root: str, task: str) -> bool:
    cache_dir = os.path.join(probing_root, "probe_caches", task)
    return os.path.isdir(cache_dir) and os.path.exists(os.path.join(cache_dir, "y.npy"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="'all' or a task name")
    ap.add_argument("--probing_root", default="probing_output_vp")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--no_pre_llm", action="store_true")
    ap.add_argument("--hidden_dim", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--num_layers", type=int, default=3)
    ap.add_argument("--results_dir_name", type=str, default="probe_results",
                    help="Subdirectory name under probing_root where results are saved (default: probe_results)")
    ap.add_argument("--labels_file", type=str, default="y.npy",
                    help="Filename of label array in each task's probe_cache dir (default: y.npy). "
                         "Use y_pretend.npy for control task probing with adversarial labels.")
    args = ap.parse_args()

    cfg = ProbeConfig(
        k=args.k, seed=args.seed, device=args.device,
        epochs=args.epochs, lr=args.lr, weight_decay=args.wd,
        batch_size=args.bs, patience=args.patience,
        hidden_dim=args.hidden_dim, dropout=args.dropout, num_layers=args.num_layers,
    )

    include_pre = (not args.no_pre_llm)

    if args.task == "all":
        tasks = discover_tasks_from_probe_caches(args.probing_root)
        if not tasks:
            raise FileNotFoundError(
                f"No tasks found under {os.path.join(args.probing_root, 'probe_caches')} "
                f"(did you run build_probe_cache.py first?)"
            )
        print(f"[ALL] found {len(tasks)} tasks: {tasks}")

        for t in tasks:
            if not task_cache_exists(args.probing_root, t):
                print(f"[skip] missing cache for task={t}")
                continue
            print(f"\n==================== TASK {t} ====================")
            run_task_kfold(t, probing_root=args.probing_root, cfg=cfg, include_pre_llm=include_pre, results_dir_name=args.results_dir_name, labels_file=args.labels_file)

            # optional: reduce fragmentation between tasks on GPU
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
    else:
        if not task_cache_exists(args.probing_root, args.task):
            raise FileNotFoundError(
                f"Cache missing for task={args.task}. Expected: "
                f"{os.path.join(args.probing_root, 'probe_caches', args.task)}"
            )
        run_task_kfold(args.task, probing_root=args.probing_root, cfg=cfg, include_pre_llm=include_pre, results_dir_name=args.results_dir_name, labels_file=args.labels_file)
