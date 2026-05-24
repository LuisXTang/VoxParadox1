"""
Plot two probing runs side-by-side for comparison.
Usage:
    python probing/plot_comparison.py
"""
import os, json, re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import PercentFormatter

# ---- config ----
# Edit these paths to point at your two probing runs. Relative paths are
# resolved against the current working directory.
CONFIGS = [
    dict(
        label="AF3 (Pre)",
        probing_root="probing/probing_output_vp",
        results_dir_name="probe_results",
    ),
    dict(
        label="AF3 + PCLM + DPO (Post)",
        probing_root="probing_output_vp_dpo",
        results_dir_name="probe_results_3layer",
    ),
]
OUT_DIR = "result_eval/probing_comparison"
TITLE   = "Probing AF3 Pre and Post PCLM + DPO Training"


# ---- helpers (from plot_curves.py) ----
def set_icml_style():
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.8, "lines.linewidth": 1.3, "lines.markersize": 3.2,
        "axes.grid": False,
    })

def load_json(path):
    with open(path) as f:
        return json.load(f)

def discover_tasks(probing_root, results_dir_name):
    pr = os.path.join(probing_root, results_dir_name)
    tasks = []
    for name in sorted(os.listdir(pr)):
        if os.path.exists(os.path.join(pr, name, "kfold_results.json")):
            tasks.append(name)
    return tasks

def get_layer_curve(res, kind):
    mods = res.get("modalities") or {}
    if kind not in mods:
        return [], []
    layers_dict = mods[kind].get("layers") or {}
    pairs = [(int(k), float(v["mean_acc"])) for k, v in layers_dict.items()
             if str(k).lstrip("-").isdigit() and np.isfinite(v.get("mean_acc", np.nan))]
    pairs.sort()
    return [p[0] for p in pairs], [p[1] for p in pairs]

def parse_first_letter(s):
    if not s: return None
    m = re.search(r"\(([A-Z])\)", s.strip())
    if m: return m.group(1)
    m = re.match(r"^\s*([A-Z])\s*[\)\.:]?\s*", s.strip())
    return m.group(1) if m else None

def normalize_text(s):
    s = (s or "").strip().lower()
    return re.sub(r"\s+", " ", s).strip(" .,:;!?\n\t")

def extract_choices(q):
    if not q: return {}
    pat = r"\(([A-Z])\)\s*:?\s*(.+?)(?=\s*\([A-Z]\)\s*:?\s*|$)"
    return {m.group(1): m.group(2).strip() for m in re.finditer(pat, q, flags=re.S)}

def llm_accuracy(probing_root, task):
    path = os.path.join(probing_root, "paralinguistic_probe_eval", task, "outputs.jsonl")
    if not os.path.exists(path): return None
    correct = total = 0
    with open(path) as f:
        for line in f:
            j = json.loads(line.strip()) if line.strip() else None
            if not j: continue
            choices = extract_choices(j.get("question", ""))
            if not choices: continue
            gt = j.get("gt_answer", ""); gt_l = j.get("gt_letter")
            gt_l = gt_l if (gt_l and re.fullmatch(r"[A-Z]", str(gt_l).strip())) else None
            if gt_l is None:
                m = re.search(r"\(([A-Z])\)", gt.strip())
                gt_l = m.group(1) if m else None
            if gt_l is None or gt_l not in choices: continue
            pred_l = parse_first_letter(j.get("pred", ""))
            if pred_l and pred_l in choices:
                is_correct = pred_l == gt_l
            else:
                pnorm = normalize_text(j.get("pred", ""))
                matched = next((L for L, t in choices.items() if normalize_text(t) and normalize_text(t) in pnorm), None)
                is_correct = (matched == gt_l) if matched else False
            total += 1; correct += int(is_correct)
    return (correct / total) if total > 0 else None

def load_run(probing_root, results_dir_name):
    tasks = discover_tasks(probing_root, results_dir_name)
    per_task = {}
    all_enc, all_llm = [], []
    for t in tasks:
        res = load_json(os.path.join(probing_root, results_dir_name, t, "kfold_results.json"))
        enc_L, enc_A = get_layer_curve(res, "enc")
        llm_L, llm_A = get_layer_curve(res, "llm")
        per_task[t] = dict(enc_L=enc_L, enc_A=enc_A, llm_L=llm_L, llm_A=llm_A,
                           llm_out_acc=llm_accuracy(probing_root, t))
        all_enc += [L for L in enc_L if L >= 0]
        all_llm += llm_L
    enc_last = max(all_enc) if all_enc else 0
    llm_last = max(all_llm) if all_llm else 0
    return per_task, enc_last, llm_last


def draw_panel(ax, per_task, enc_last, llm_last, subtitle, color_map, show_legend):
    llm_offset = enc_last + 1
    llm_out_x  = llm_offset + llm_last + 1

    for t, d in per_task.items():
        enc_pairs = sorted(
            [(enc_last if L == -1 else L, A) for L, A in zip(d["enc_L"], d["enc_A"])],
            key=lambda x: x[0])
        llm_pairs = sorted(
            [(llm_offset + L, A) for L, A in zip(d["llm_L"], d["llm_A"])],
            key=lambda x: x[0])
        xy = enc_pairs + llm_pairs
        if not xy: continue
        xs, ys = zip(*xy)
        task_label = t.replace("_", " ").capitalize()
        color = color_map.get(t)
        kw = dict(marker="o", markevery=max(1, len(xs)//12), alpha=0.95,
                  label=task_label)
        if color: kw["color"] = color
        (line,) = ax.plot(xs, ys, **kw)
        color_map[t] = line.get_color()
        if d["llm_out_acc"] is not None:
            ax.scatter([llm_out_x], [d["llm_out_acc"]], marker="x", s=52,
                       color=line.get_color(), linewidths=1.8, zorder=3)

    ax.annotate("LLM output",
                xy=(llm_out_x, 0.02), xycoords=("data", "axes fraction"),
                xytext=(0, -18), textcoords="offset points",
                ha="center", va="top", fontsize=8)

    boundary_x = enc_last + 0.5
    ax.axvspan(-0.5, boundary_x, color="0.95", zorder=0)
    ax.axvspan(boundary_x, llm_out_x + 0.8, color="0.99", zorder=0)
    ax.axvspan(llm_out_x - 0.35, llm_out_x + 0.35, color="0.94", zorder=0)
    ax.axvline(boundary_x, linestyle="--", linewidth=0.9, alpha=0.6, zorder=1)

    ax.set_xlabel("Layer index (Encoder → LLM; LLM performance shown as ×)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(subtitle, pad=5)

    if show_legend:
        leg = ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), ncol=2,
                        frameon=True, fancybox=True, framealpha=0.85,
                        borderpad=0.3, handlelength=1.6, handletextpad=0.6,
                        columnspacing=0.9, labelspacing=0.35)
        leg.get_frame().set_linewidth(0.6)


def main():
    set_icml_style()
    os.makedirs(OUT_DIR, exist_ok=True)

    runs = [load_run(c["probing_root"], c["results_dir_name"]) for c in CONFIGS]

    # Shared axis limits: use global enc_last / llm_last across both runs
    enc_last = max(r[1] for r in runs)
    llm_last = max(r[2] for r in runs)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 2.9), constrained_layout=True)
    fig.suptitle(TITLE, fontsize=11, y=1.02)

    color_map = {}   # share colors across panels for same task
    for ax, cfg, (per_task, _, _) in zip(axes, CONFIGS, runs):
        draw_panel(ax, per_task, enc_last, llm_last,
                   subtitle=cfg["label"],
                   color_map=color_map,
                   show_legend=(ax is axes[0]))

    out_png = os.path.join(OUT_DIR, "probing_pre_vs_post_pclm_dpo.png")
    out_pdf = os.path.join(OUT_DIR, "probing_pre_vs_post_pclm_dpo.pdf")
    fig.savefig(out_png, dpi=300, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    print(f"[saved] {out_png}")
    print(f"[saved] {out_pdf}")
    plt.close(fig)


if __name__ == "__main__":
    main()
