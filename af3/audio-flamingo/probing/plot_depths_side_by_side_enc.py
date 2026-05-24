"""
Side-by-side depth-combined probing plot for ENCODER-ONLY models (HuBERT, CLAP).
Each panel: 1-, 3-, 5-layer probes overlaid (linestyle = depth, color = task).

Usage:
    python plot_depths_side_by_side_enc.py --out /tmp/hubert_clap_combined
"""
import argparse, json, os
import matplotlib as mpl
import matplotlib.pyplot as plt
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


def get_enc_curve(kfold):
    mods = kfold.get("modalities") or {}
    pairs = []
    for k, v in (mods.get("enc", {}).get("layers") or {}).items():
        try:
            L = int(k); acc = float(v.get("mean_acc", float("nan")))
            if acc == acc:
                pairs.append((L, acc))
        except Exception:
            pass
    pairs.sort()
    return [p[0] for p in pairs], [p[1] for p in pairs]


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
        eL, eA = get_enc_curve(kfold)
        out[task] = {"eL": eL, "eA": eA}
    return out


def plot_panel(ax, model_curves, depth_styles, task_colors):
    for depth_label, by_task in model_curves.items():
        ls = depth_styles[depth_label]
        for t, d in by_task.items():
            xs, ys = d["eL"], d["eA"]
            if not xs:
                continue
            ax.plot(xs, ys, ls=ls, color=task_colors[t], alpha=0.85,
                    marker="o", markersize=2.5, markevery=max(1, len(xs)//12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hubert_root", default="hubert/probing/probing_output")
    ap.add_argument("--clap_root",   default="clap/probing/probing_output")
    ap.add_argument("--out", required=True, help="output basename (no ext); writes .png and .pdf")
    args = ap.parse_args()

    set_icml_style()

    DEPTHS = [
        ("Linear (1-layer)", "probe_results_linear", ":"),
        ("MLP (3-layer)",    "probe_results",        "-"),
        ("MLP (5-layer)",    "probe_results_5layer", "--"),
    ]
    depth_styles = {label: ls for label, _, ls in DEPTHS}

    hubert = {label: load_curves(args.hubert_root, d) for label, d, _ in DEPTHS}
    clap   = {label: load_curves(args.clap_root,   d) for label, d, _ in DEPTHS}

    all_tasks = sorted({t for m in (hubert, clap) for d in m.values() for t in d})
    cmap = plt.get_cmap("tab10")
    task_colors = {t: cmap(i % 10) for i, t in enumerate(all_tasks)}

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.0), sharey=True)
    plot_panel(axes[0], hubert, depth_styles, task_colors)
    plot_panel(axes[1], clap,   depth_styles, task_colors)

    axes[0].set_title("HuBERT", fontsize=11, pad=6)
    axes[1].set_title("CLAP",   fontsize=11, pad=6)
    for ax in axes:
        ax.set_ylim(0.0, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(True, axis="y", alpha=0.25, lw=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.axvspan(*ax.get_xlim(), color="0.97", zorder=0)  # subtle background
    axes[0].set_ylabel("Accuracy")
    fig.text(0.5, 0.0, "Encoder layer index", ha="center", fontsize=10)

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
    fig.suptitle("HuBERT and CLAP Probe Accuracy on VoxParadox with Various Probe Depths",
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
