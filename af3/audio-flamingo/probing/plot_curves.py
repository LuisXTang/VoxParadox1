import os, json, re, glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import PercentFormatter, MultipleLocator

def set_icml_style():
    mpl.rcParams.update({
        # Export / embedding (important for paper PDFs)
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,

        # Typography
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,

        # Lines / axes
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.3,
        "lines.markersize": 3.2,

        # Grid (subtle)
        "axes.grid": False,
    })

# -------------------------
# helpers: load probe results
# -------------------------
def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

def discover_tasks_from_probe_results(probing_root: str, results_dir_name: str = "probe_results"):
    pr = os.path.join(probing_root, results_dir_name)
    if not os.path.isdir(pr):
        return []
    tasks = []
    for name in sorted(os.listdir(pr)):
        p = os.path.join(pr, name, "kfold_results.json")
        if os.path.exists(p):
            tasks.append(name)
    return tasks

def get_layer_curve(kfold_json: dict, kind: str):
    """
    kind: 'enc' or 'llm'
    returns: (layers_sorted, accs_sorted)  (layers are ints)
    """
    mods = (kfold_json.get("modalities") or {})
    if kind not in mods:
        return [], []
    layers_dict = (mods[kind].get("layers") or {})
    pairs = []
    for k, v in layers_dict.items():
        try:
            L = int(k)
        except Exception:
            continue
        acc = float(v.get("mean_acc", np.nan))
        if np.isfinite(acc):
            pairs.append((L, acc))
    pairs.sort(key=lambda x: x[0])
    if not pairs:
        return [], []
    return [p[0] for p in pairs], [p[1] for p in pairs]

# -------------------------
# helpers: compute LLM raw accuracy
# -------------------------
def parse_first_letter(s: str):
    if not s:
        return None
    s = s.strip()
    m = re.search(r"\(([A-Z])\)", s)
    if m:
        return m.group(1)
    m = re.match(r"^\s*([A-Z])\s*[\)\.:]?\s*", s)
    if m:
        return m.group(1)
    return None

def parse_gt_letter(gt_value: str, gt_letter_field: str = None):
    if gt_letter_field:
        gt_letter_field = str(gt_letter_field).strip()
        if re.fullmatch(r"[A-Z]", gt_letter_field):
            return gt_letter_field
    if not gt_value:
        return None
    m = re.search(r"\(([A-Z])\)", gt_value.strip())
    return m.group(1) if m else None

def normalize_text(s: str):
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" .,:;!?\n\t")
    return s

def extract_choices(question: str):
    # supports (A): foo ... and (A) foo ...
    if not question:
        return {}
    pat = r"\(([A-Z])\)\s*:?\s*(.+?)(?=\s*\([A-Z]\)\s*:?\s*|$)"
    return {m.group(1): m.group(2).strip() for m in re.finditer(pat, question, flags=re.S)}

def llm_accuracy_from_outputs(probing_root: str, task: str):
    cand = [
        os.path.join(probing_root, "paralinguistic_probe_eval", task, "outputs.jsonl"),
        os.path.join(probing_root, "paralinguistic_probe_eval", task, "output.jsonl"),
    ]
    path = next((p for p in cand if os.path.exists(p)), None)
    if path is None:
        return None

    correct = 0
    total = 0

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            j = json.loads(line)

            q = j.get("question", "")
            choices = extract_choices(q)
            if not choices:
                continue

            gt = j.get("gt_answer", "")
            gt_letter = parse_gt_letter(gt, j.get("gt_letter"))
            if gt_letter is None or gt_letter not in choices:
                continue

            pred = j.get("pred", "")
            pred_letter = parse_first_letter(pred)

            # 1) letter match preferred
            if pred_letter is not None and pred_letter in choices:
                is_correct = (pred_letter == gt_letter)
            else:
                # 2) fallback: match by choice text containment
                pnorm = normalize_text(pred)
                matched = None
                for L, t in choices.items():
                    tnorm = normalize_text(t)
                    if tnorm and (tnorm in pnorm):
                        matched = L
                        break
                if matched is None:
                    # 3) cannot match -> deterministic "treat as wrong"
                    is_correct = False
                else:
                    is_correct = (matched == gt_letter)

            total += 1
            correct += int(is_correct)

    return (correct / total) if total > 0 else None

# -------------------------
# main plot: single combined graph
# -------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--probing_root", default="probing_output_vp")
    ap.add_argument("--out_dir", default=None, help="default: probing_root/plots")
    ap.add_argument("--task", default="all", help="'all' or a single task")
    ap.add_argument("--results_dir_name", default="probe_results",
                    help="Subdirectory under probing_root containing per-task results (default: probe_results)")
    ap.add_argument("--main_title", default=None, help="Optional suptitle above the plot")
    args = ap.parse_args()

    probing_root = args.probing_root
    out_dir = args.out_dir or os.path.join(probing_root, "plots")
    os.makedirs(out_dir, exist_ok=True)

    tasks = discover_tasks_from_probe_results(probing_root, args.results_dir_name) if args.task == "all" else [args.task]
    if not tasks:
        raise FileNotFoundError(f"No tasks found under {os.path.join(probing_root, args.results_dir_name)}")

    # Load all curves first so we can compute global enc/llm "last layer"
    per_task = {}
    all_enc_nonneg = []
    all_llm = []

    for t in tasks:
        res_path = os.path.join(probing_root, args.results_dir_name, t, "kfold_results.json")
        if not os.path.exists(res_path):
            print(f"[skip] missing {res_path}")
            continue
        res = load_json(res_path)

        enc_L, enc_A = get_layer_curve(res, "enc")
        llm_L, llm_A = get_layer_curve(res, "llm")
        llm_acc = llm_accuracy_from_outputs(probing_root, t)

        per_task[t] = {
            "enc_L": enc_L, "enc_A": enc_A,
            "llm_L": llm_L, "llm_A": llm_A,
            "llm_out_acc": llm_acc,
        }

        all_enc_nonneg += [L for L in enc_L if L >= 0]
        all_llm += llm_L

    if not per_task:
        raise RuntimeError("No tasks had readable kfold_results.json")

    global_enc_last = max(all_enc_nonneg) if all_enc_nonneg else 0
    global_llm_last = max(all_llm) if all_llm else 0
    llm_offset = global_enc_last + 1
    llm_out_x = llm_offset + global_llm_last + 1

    set_icml_style()

    # 2-column figure: ~6.8–7.0 inches wide is standard
    fig, ax = plt.subplots(figsize=(6.9, 2.7), constrained_layout=True)

    for t, d in per_task.items():
        enc_L, enc_A = d["enc_L"], d["enc_A"]
        llm_L, llm_A = d["llm_L"], d["llm_A"]

        enc_pairs = []
        for L, A in zip(enc_L, enc_A):
            x = global_enc_last if L == -1 else L
            enc_pairs.append((int(x), float(A)))
        enc_pairs.sort(key=lambda x: x[0])

        llm_pairs = []
        for L, A in zip(llm_L, llm_A):
            x = llm_offset + int(L)
            llm_pairs.append((int(x), float(A)))
        llm_pairs.sort(key=lambda x: x[0])

        xy = enc_pairs + llm_pairs
        if not xy:
            continue

        xs = [p[0] for p in xy]
        ys = [p[1] for p in xy]

        mark_every = max(1, len(xs) // 12)
        task_name = t.replace('_', ' ').capitalize()
        (line,) = ax.plot(xs, ys, marker="o", markevery=mark_every, alpha=0.95, label=task_name)

        if d["llm_out_acc"] is not None:
            ax.scatter(
                [llm_out_x], [d["llm_out_acc"]],
                marker="x",
                s=52,
                color=line.get_color(),
                linewidths=1.8,
                zorder=3,
            )
    ax.annotate(
        "LLM output",
        xy=(llm_out_x, 0.02), xycoords=("data", "axes fraction"),
        xytext=(0, -18), textcoords="offset points",
        ha="center", va="top",
        fontsize=8,
    )

    ax.set_axisbelow(True)

    boundary_x = global_enc_last + 0.5
    # subtle region shading (grayscale)
    ax.axvspan(-0.5, boundary_x, color="0.95", zorder=0)                 # Encoder region
    ax.axvspan(boundary_x, llm_out_x + 0.8, color="0.99", zorder=0)      # LLM region

    # highlight the LLM-output x position (a faint vertical band)
    ax.axvspan(llm_out_x - 0.35, llm_out_x + 0.35, color="0.94", zorder=0)

    # boundary line
    ax.axvline(boundary_x, linestyle="--", linewidth=0.9, alpha=0.6, zorder=1)

    ax.set_xlabel("Layer index (Encoder → LLM; LLM performance shown as ×)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.02)
    ax.margins(y=0.01)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))

    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_title("Probe accuracy across Encoder → LLM layers (× = LLM output)", pad=6)

    # ---- Legend INSIDE (bottom-left), compact 2 columns ----
    # loc="upper left", bbox_to_anchor=(0.005, 1.0),  # top-left variant
    leg = ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.015, 0.02),   # inside axes coords
        ncol=2,
        frameon=True,
        fancybox=True,
        framealpha=0.85,
        borderpad=0.3,
        handlelength=1.6,
        handletextpad=0.6,
        columnspacing=0.9,
        labelspacing=0.35,
    )
    leg.get_frame().set_linewidth(0.6)

    if args.main_title:
        fig.suptitle(args.main_title, fontsize=11, y=1.06)

    # Save
    out_png = os.path.join(out_dir, "enc_to_llm_probe_acc.png")
    out_pdf = os.path.join(out_dir, "enc_to_llm_probe_acc.pdf")
    fig.savefig(out_png, dpi=300, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    print(f"[saved] {out_png}")
    print(f"[saved] {out_pdf}")
    plt.close(fig)

if __name__ == "__main__":
    main()
