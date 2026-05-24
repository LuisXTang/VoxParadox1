"""
Side-by-side depth-combined probing plot:
  Panel 1: AF3   — 1-, 3-, 5-layer probes overlaid (linestyle = depth)
  Panel 2: Qwen2-Audio — same

One legend (tasks by color, depths by linestyle), one shared x-axis label.

Usage:
    python plot_depths_side_by_side.py --out /tmp/depths_combined
"""
import argparse, json, os, re
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D


def set_icml_style():
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.8, "lines.linewidth": 1.3, "lines.markersize": 2.5,
    })


def get_layer_curve(kfold, kind):
    mods = kfold.get("modalities") or {}
    if kind not in mods:
        return [], []
    pairs = []
    for k, v in (mods[kind].get("layers") or {}).items():
        try:
            L = int(k); acc = float(v.get("mean_acc", float("nan")))
            if acc == acc:
                pairs.append((L, acc))
        except Exception:
            pass
    pairs.sort()
    return [p[0] for p in pairs], [p[1] for p in pairs]


def parse_first_letter(s):
    if not s: return None
    s = s.strip()
    m = re.search(r"\(([A-Z])\)", s)
    if m: return m.group(1)
    m = re.match(r"^\s*([A-Z])\s*[\)\.:]?\s*", s)
    return m.group(1) if m else None


def parse_gt_letter(gt_value, gt_letter_field=None):
    if gt_letter_field:
        gt_letter_field = str(gt_letter_field).strip()
        if re.fullmatch(r"[A-Z]", gt_letter_field):
            return gt_letter_field
    if not gt_value: return None
    m = re.search(r"\(([A-Z])\)", gt_value.strip())
    return m.group(1) if m else None


def normalize_text(s):
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,:;!?\n\t")


def extract_choices(question):
    if not question: return {}
    pat = r"\(([A-Z])\)\s*:?\s*(.+?)(?=\s*\([A-Z]\)\s*:?\s*|$)"
    return {m.group(1): m.group(2).strip() for m in re.finditer(pat, question, flags=re.S)}


def llm_accuracy_from_outputs(probing_root, task):
    cand = [
        os.path.join(probing_root, "paralinguistic_probe_eval", task, "outputs.jsonl"),
        os.path.join(probing_root, "paralinguistic_probe_eval", task, "output.jsonl"),
    ]
    path = next((p for p in cand if os.path.exists(p)), None)
    if path is None: return None

    correct = total = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            j = json.loads(line)
            q = j.get("question", "")
            choices = extract_choices(q)
            if not choices: continue
            gt_letter = parse_gt_letter(j.get("gt_answer", ""), j.get("gt_letter"))
            if gt_letter is None or gt_letter not in choices: continue
            pred = j.get("pred", "")
            pred_letter = parse_first_letter(pred)
            if pred_letter is not None and pred_letter in choices:
                is_correct = (pred_letter == gt_letter)
            else:
                pnorm = normalize_text(pred); matched = None
                for L, t in choices.items():
                    tnorm = normalize_text(t)
                    if tnorm and tnorm in pnorm:
                        matched = L; break
                is_correct = (matched == gt_letter) if matched is not None else False
            total += 1; correct += int(is_correct)
    return (correct / total) if total > 0 else None


def discover_tasks(probing_root, results_dir):
    d = os.path.join(probing_root, results_dir)
    if not os.path.isdir(d):
        return []
    return sorted(t for t in os.listdir(d)
                  if os.path.exists(os.path.join(d, t, "kfold_results.json")))


def load_curves(probing_root, results_dir):
    out = {}
    for task in discover_tasks(probing_root, results_dir):
        kfold = json.load(open(os.path.join(probing_root, results_dir, task, "kfold_results.json")))
        eL, eA = get_layer_curve(kfold, "enc")
        lL, lA = get_layer_curve(kfold, "llm")
        out[task] = {"eL": eL, "eA": eA, "lL": lL, "lA": lA}
    return out


def plot_panel(ax, model_curves, depth_styles, task_colors, llm_out_acc=None):
    all_enc, all_llm = [], []
    for by_task in model_curves.values():
        for d in by_task.values():
            all_enc += [L for L in d["eL"] if L >= 0]
            all_llm += d["lL"]
    enc_last = max(all_enc) if all_enc else 0
    llm_offset = enc_last + 1
    has_llm = bool(all_llm)
    llm_last = max(all_llm) if all_llm else 0
    llm_out_x = llm_offset + llm_last + 1

    boundary = enc_last + 0.5
    if has_llm:
        ax.axvspan(-0.5, boundary, color="0.95", zorder=0)
        ax.axvspan(boundary, llm_out_x + 0.8, color="0.99", zorder=0)
        ax.axvspan(llm_out_x - 0.35, llm_out_x + 0.35, color="0.94", zorder=0)
        ax.axvline(boundary, ls="--", lw=0.9, alpha=0.6, zorder=1)

    for depth_label, by_task in model_curves.items():
        ls = depth_styles[depth_label]
        for t, d in by_task.items():
            color = task_colors[t]
            xs, ys = [], []
            for L, A in zip(d["eL"], d["eA"]):
                xs.append(enc_last if L == -1 else L); ys.append(A)
            for L, A in zip(d["lL"], d["lA"]):
                xs.append(llm_offset + L); ys.append(A)
            order = sorted(range(len(xs)), key=lambda i: xs[i])
            xs = [xs[i] for i in order]; ys = [ys[i] for i in order]
            if not xs:
                continue
            ax.plot(xs, ys, ls=ls, color=color, alpha=0.85,
                    marker="o", markersize=2.2, markevery=max(1, len(xs)//12))

    if has_llm and llm_out_acc:
        for t, acc in llm_out_acc.items():
            if acc is None: continue
            ax.scatter([llm_out_x], [acc], marker="x", s=42,
                       color=task_colors[t], linewidths=1.6, zorder=3)
        ax.annotate("LLM output",
                    xy=(llm_out_x, 0.0), xycoords=("data", "axes fraction"),
                    xytext=(0, -18), textcoords="offset points",
                    ha="center", va="top", fontsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--af3_root",  default="af3/audio-flamingo/probing/probing_output_vp")
    ap.add_argument("--qwen_root", default="qwen2audio/probing/probing_output")
    ap.add_argument("--out", required=True, help="output basename (no ext); writes .png and .pdf")
    args = ap.parse_args()

    set_icml_style()

    DEPTHS = [
        ("Linear (1-layer)", "probe_results_linear", ":"),
        ("MLP (3-layer)",    "probe_results",        "-"),
        ("MLP (5-layer)",    "probe_results_5layer", "--"),
    ]
    depth_styles = {label: ls for label, _, ls in DEPTHS}

    af3  = {label: load_curves(args.af3_root,  d) for label, d, _ in DEPTHS}
    qwen = {label: load_curves(args.qwen_root, d) for label, d, _ in DEPTHS}

    all_tasks = sorted({t for m in (af3, qwen) for d in m.values() for t in d})
    cmap = plt.get_cmap("tab10")
    task_colors = {t: cmap(i % 10) for i, t in enumerate(all_tasks)}

    af3_llm  = {t: llm_accuracy_from_outputs(args.af3_root,  t) for t in all_tasks}
    qwen_llm = {t: llm_accuracy_from_outputs(args.qwen_root, t) for t in all_tasks}

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.0), sharey=True)
    plot_panel(axes[0], af3,  depth_styles, task_colors, llm_out_acc=af3_llm)
    plot_panel(axes[1], qwen, depth_styles, task_colors, llm_out_acc=qwen_llm)

    axes[0].set_title("AF3", fontsize=11, pad=6)
    axes[1].set_title("Qwen2-Audio", fontsize=11, pad=6)
    for ax in axes:
        ax.set_ylim(0.0, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(True, axis="y", alpha=0.25, lw=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Accuracy")
    for ax in axes:
        ax.set_xlabel("")
    fig.text(0.5, 0.0, "Layer index (Encoder → LLM; LLM performance shown as ×)",
             ha="center", fontsize=10)

    task_handles = [Line2D([0], [0], color=task_colors[t], lw=1.4,
                           label=t.replace('_', ' ').capitalize()) for t in all_tasks]
    depth_handles = [Line2D([0], [0], color="0.3", ls=ls, lw=1.4, label=label)
                     for label, _, ls in DEPTHS]

    leg_task = axes[0].legend(handles=task_handles,
                              loc="lower left",
                              bbox_to_anchor=(0.01, 0.02),
                              ncol=2,
                              frameon=True, fancybox=True, framealpha=0.85,
                              borderpad=0.3,
                              handlelength=1.4, handletextpad=0.5,
                              columnspacing=0.7, labelspacing=0.3,
                              fontsize=6.5,
                              title="Task", title_fontsize=6.5)
    leg_task.get_frame().set_linewidth(0.6)
    axes[0].add_artist(leg_task)

    leg_depth = axes[0].legend(handles=depth_handles,
                               loc="lower right",
                               bbox_to_anchor=(0.85, 0.02),
                               ncol=1,
                               frameon=True, fancybox=True, framealpha=0.85,
                               borderpad=0.3,
                               handlelength=1.6, handletextpad=0.5,
                               labelspacing=0.3,
                               fontsize=6.5,
                               title="Probe depth", title_fontsize=6.5)
    leg_depth.get_frame().set_linewidth(0.6)

    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    fig.subplots_adjust(top=0.84)
    fig.suptitle("AF3 and Qwen2-Audio Probe Accuracy on VoxParadox with Various Probe Depths",
                 fontsize=11, y=0.97)

    base = args.out
    if base.endswith(('.png', '.pdf')):
        base = os.path.splitext(base)[0]
    os.makedirs(os.path.dirname(os.path.abspath(base)) or ".", exist_ok=True)
    for ext in (".png", ".pdf"):
        p = base + ext
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"[saved] {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
