"""Make the data figures for the technical report from the committed result files.

Run with ``uv run python scripts/make_figures.py``. Every number is read from
``results/<run_id>/metrics.json`` or ``predictions.jsonl`` (test split, ``*-final`` runs);
the only constant is the published fine-tuned baseline (Sarol et al., 2024), which is also
stored in ``results/e0-test-local-final/metrics.json`` and read from there.

Each figure is written to ``report/figures/<name>.pdf`` (vector) and ``<name>.png``
(preview). No API calls.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

logging.getLogger("fontTools").setLevel(logging.ERROR)  # cmr10 timestamp noise

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "report" / "figures"

FULL_W = 6.3  # inches, A4 with ~1-inch margins
HALF_W = 3.1

# Okabe-Ito colours, one meaning per system across all figures. Markers carry the same
# identity, so the figures still read in greyscale.
GREY = "#8C8C8C"
DARK = "#333333"
SYSTEMS = {
    "abstract": {"label": "Abstract only", "color": "#E69F00", "marker": "v"},
    "fullpaper": {"label": "Whole paper", "color": "#CC79A7", "marker": "D"},
    "retrieved": {"label": "Retrieved (loop off)", "color": "#0072B2", "marker": "s"},
    "tool": {"label": "Retrieved + re-search loop", "color": "#D55E00", "marker": "o"},
    "oracle": {"label": "Gold evidence (oracle)", "color": DARK, "marker": "^"},
    "sonnet": {"label": "Sonnet, retrieved (loop off)", "color": "#009E73", "marker": "P"},
}
RUNS = {
    "abstract": "e2-test-haiku-abstract-final",
    "fullpaper": "e2-test-haiku-fullpaper-final",
    "retrieved": "e5-test-haiku-loopoff-final",
    "tool": "e5-test-haiku-loopon-final",
    "oracle": "e2-test-haiku-oracle-final",
    "sonnet": "e3-test-sonnet-final",
}
# Confidence sources in the calibration figure. The vote share is what the tool reports.
CONF_SOURCES = {
    "vote_n10": {"label": "Vote share, 10 samples", "color": "#D55E00", "marker": "o"},
    "verbal_single": {"label": "Verbal, single call", "color": "#0072B2", "marker": "s"},
    "nli": {"label": "NLI model", "color": GREY, "marker": "^"},
}

BOLD_FAMILY = "cmb10"  # bold Computer Modern, also bundled with matplotlib

ERROR_TYPES = ["OVERSIMPLIFY", "NOT_SUBSTANTIATE", "CONTRADICT", "MISQUOTE", "ETIQUETTE"]
ERROR_NAMES = {
    "OVERSIMPLIFY": "Oversimplify",
    "NOT_SUBSTANTIATE": "Not substantiated",
    "CONTRADICT": "Contradict",
    "MISQUOTE": "Misquote",
    "ETIQUETTE": "Etiquette",
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            # cmr10 ships with matplotlib, so this matches LaTeX without a TeX install.
            "font.serif": ["CMU Serif", "cmr10", "DejaVu Serif"],
            "axes.unicode_minus": False,
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": DARK,
            "axes.labelcolor": "black",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.width": 0.4,
            "xtick.minor.size": 1.5,
            "axes.grid": False,
            "grid.color": "#E6E6E6",
            "grid.linewidth": 0.5,
            "legend.frameon": False,
            "lines.linewidth": 1.0,
            "lines.markersize": 4.5,
            "errorbar.capsize": 2,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def metrics(run_id: str) -> dict:
    return load_json(RESULTS / run_id / "metrics.json")


def predictions(run_id: str) -> list[dict]:
    with (RESULTS / run_id / "predictions.jsonl").open() as f:
        return [json.loads(line) for line in f if line.strip()]


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote report/figures/{name}.pdf / .png")


def baselines() -> tuple[float, float]:
    """Majority-class macro-F1 and the published fine-tuned macro-F1 on test."""
    e0 = metrics("e0-test-local-final")
    return e0["majority_class"]["classification"]["macro_f1"], e0["published"]["macro_f1"]


def system_stats(key: str) -> dict:
    m = metrics(RUNS[key])
    v = m["verdicts"]
    # Per-draft cost includes the evidence-check calls when the run has them (loop runs).
    cost_block = m.get("cost_total") or m["llm"]["cost"]
    return {
        "n": v["classification"]["n"],
        "f1": v["macro_f1"]["estimate"],
        "f1_ci": v["macro_f1"]["ci"],
        "catch": v["catch_rate"]["estimate"],
        "catch_ci": v["catch_rate"]["ci"],
        "cost50": cost_block["per_50_citation_draft_batch_usd"],
    }


def errbar(ax, x, y, ci, *, horizontal: bool, style: dict, size: float = 4.5, **kw):
    lo, hi = ci
    if horizontal:
        err = [[x - lo], [hi - x]]
        kw.update(xerr=err)
    else:
        err = [[y - lo], [hi - y]]
        kw.update(yerr=err)
    filled = style.get("filled", True)
    ax.errorbar(
        x,
        y,
        fmt=style["marker"],
        color=style["color"],
        ecolor=style["color"],
        elinewidth=0.7,
        capthick=0.7,
        markersize=size,
        markerfacecolor=style["color"] if filled else "white",
        markeredgewidth=0.7,
        **kw,
    )


# ---------------------------------------------------------------------------------------
# Figure 1: macro-F1 and catch rate by evidence source
# ---------------------------------------------------------------------------------------
def fig_evidence() -> None:
    majority, published = baselines()
    order = ["abstract", "fullpaper", "retrieved", "tool", "oracle", "sonnet"]
    stats = {k: system_stats(k) for k in order}
    # Rows from top to bottom; a gap separates the Sonnet comparison.
    ypos = {"abstract": 6, "fullpaper": 5, "retrieved": 4, "tool": 3, "oracle": 2, "sonnet": 0.6}

    def row_label(k: str) -> str:
        lab = SYSTEMS[k]["label"]
        if k == "tool":
            lab += " (tool)"
        if k != "sonnet":
            lab = "Haiku: " + lab[0].lower() + lab[1:]
        else:
            lab = "Sonnet: retrieved (loop off)"
        n = stats[k]["n"]
        return f"{lab}  ($n$ = {n})" if n != stats["tool"]["n"] else lab

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(FULL_W, 2.3), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]}
    )
    for ax, metric in ((ax1, "f1"), (ax2, "catch")):
        for k in order:
            s = stats[k]
            errbar(
                ax,
                s[metric],
                ypos[k],
                s[f"{metric}_ci"],
                horizontal=True,
                style=SYSTEMS[k],
                size=5.5 if k == "tool" else 4.5,
                zorder=3,
            )
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)

    ax1.axvline(majority, color=GREY, lw=0.7, ls=":", zorder=1)
    ax1.axvline(published, color=GREY, lw=0.7, ls="--", zorder=1)
    ax1.text(majority + 0.006, 6.75, "Majority class", fontsize=7, color=DARK, va="center")
    ax1.text(
        published + 0.006, 6.75, "Fine-tuned (Sarol et al.)", fontsize=7, color=DARK, va="center"
    )
    ax1.set_xlim(0.2, 0.75)
    ax1.set_xlabel("Macro-F1 (95% CI)")
    ax2.set_xlim(0.3, 0.75)
    ax2.set_xlabel("Catch rate: recall of not accurate (95% CI)")
    ax1.set_ylim(0.0, 7.2)
    ax1.set_yticks([ypos[k] for k in order])
    ax1.set_yticklabels([row_label(k) for k in order])
    for lab in ax1.get_yticklabels():
        if "(tool)" in lab.get_text():
            lab.set_fontfamily(BOLD_FAMILY)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig_evidence")


# ---------------------------------------------------------------------------------------
# Figure 2: cost vs macro-F1
# ---------------------------------------------------------------------------------------
def fig_cost() -> None:
    majority, published = baselines()
    order = ["fullpaper", "abstract", "oracle", "retrieved", "tool", "sonnet"]
    stats = {k: system_stats(k) for k in order}
    short = {
        "fullpaper": "Whole paper",
        "abstract": "Abstract only",
        "oracle": "Gold (oracle)",
        "retrieved": "Retrieved",
        "tool": "Tool (+ loop)",
        "sonnet": "Sonnet",
    }
    # Label positions in data coordinates (cost, macro-F1), joined to the point by a thin
    # leader line where the label sits away from it; chosen to clear the error bars.
    label_at = {
        "fullpaper": (0.048, 0.585, "center"),
        "abstract": (0.2, 0.555, "left"),
        "oracle": (0.07, 0.69, "center"),
        "retrieved": (0.2, 0.605, "left"),
        "tool": (0.2, 0.66, "left"),
        "sonnet": (1.75, 0.715, "center"),
    }
    fig, ax = plt.subplots(figsize=(HALF_W, 2.5))

    # Pareto frontier over deployable systems (the oracle needs gold evidence).
    pts = sorted((stats[k]["cost50"], stats[k]["f1"]) for k in order if k != "oracle")
    frontier, best = [], -np.inf
    for c, f in pts:
        if f > best:
            frontier.append((c, f))
            best = f
    fx, fy = zip(*frontier, strict=True)
    ax.plot(fx, fy, color=GREY, lw=0.6, ls=":", zorder=1)

    for k in order:
        s = stats[k]
        errbar(
            ax,
            s["cost50"],
            s["f1"],
            s["f1_ci"],
            horizontal=False,
            style=SYSTEMS[k],
            size=5.5 if k == "tool" else 4.5,
            zorder=3,
        )
        tx, ty, ha = label_at[k]
        leader = k != "sonnet"
        ax.annotate(
            short[k],
            (s["cost50"], s["f1"]),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=7,
            fontfamily=BOLD_FAMILY if k == "tool" else None,
            arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.4, "shrinkA": 1, "shrinkB": 3}
            if leader
            else None,
            zorder=2,
        )

    ax.axhline(published, color=GREY, lw=0.7, ls="--", zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(0.03, 4)
    ax.set_ylim(0.47, 0.73)
    ax.text(3.8, published + 0.006, "Fine-tuned (Sarol et al.)", fontsize=7, ha="right")
    ax.text(
        3.8,
        0.478,
        f"Majority class: {majority:.2f} (off scale)",
        fontsize=7,
        ha="right",
        color=DARK,
    )
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2])
    ax.set_xticklabels(["0.05", "0.10", "0.20", "0.50", "1", "2"])
    ax.set_xlabel("Cost per 50 citations (USD, batch, log scale)")
    ax.set_ylabel("Macro-F1 (95% CI)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    save(fig, "fig_cost")


# ---------------------------------------------------------------------------------------
# Figure 3: calibration (E4)
# ---------------------------------------------------------------------------------------
MIN_BIN_N = 5  # reliability points from fewer citations are not drawn


def fig_calibration() -> None:
    run = "e4-test-haiku-final"
    m = metrics(run)
    preds = predictions(run)

    fig = plt.figure(figsize=(FULL_W, 2.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.1], wspace=0.32, hspace=0.25)
    ax = fig.add_subplot(gs[:, 0])
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls="--", zorder=1)
    handles = []
    for src, st in CONF_SOURCES.items():
        raw = m["sources"][src]["raw"]
        bins = [b for b in raw["reliability"] if b["n"] >= MIN_BIN_N]
        x = [b["confidence"] for b in bins]
        y = [b["accuracy"] for b in bins]
        ax.plot(
            x,
            y,
            marker=st["marker"],
            color=st["color"],
            lw=0.9,
            markersize=4,
            markeredgewidth=0.6,
            markerfacecolor=st["color"],
            zorder=3,
        )
        handles.append(
            Line2D(
                [],
                [],
                color=st["color"],
                marker=st["marker"],
                lw=0.9,
                markersize=4,
                label=f"{st['label']} (ECE {raw['ece_10']:.2f})",
            )
        )
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(-0.12, 1.02)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_xlabel("Stated confidence")
    ax.set_ylabel("Observed accuracy")
    ax.yaxis.grid(True)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(handles=handles, loc="lower right", handlelength=1.6, borderaxespad=0.1)

    # Histograms: share of citations per confidence bin, one row per source.
    edges = np.linspace(0.3, 1.0, 15)  # 0.05 wide
    edges[-1] = 1.0 + 1e-9  # a vote share of exactly 1.0 falls in the last bin
    hist_axes = []
    for i, (src, st) in enumerate(CONF_SOURCES.items()):
        hax = fig.add_subplot(gs[i, 1], sharex=hist_axes[0] if hist_axes else None)
        conf = np.array([p[src]["conf"] for p in preds], dtype=float)
        counts, _ = np.histogram(np.clip(conf, 0.3, 1.0), bins=edges)
        share = counts / len(conf)
        hax.bar(
            edges[:-1],
            share,
            width=np.diff(edges),
            align="edge",
            color=st["color"],
            edgecolor="white",
            linewidth=0.5,
        )
        hax.set_ylim(0, 1.0)
        hax.set_yticks([0, 0.5, 1.0])
        hax.set_yticklabels(["0", "0.5", "1"])
        at_one = float(np.mean(conf >= 1.0 - 1e-9))
        note = st["label"]
        if at_one > 0.2:
            note += f": {at_one:.0%} at 1.0"
        hax.text(0.31, 0.93, note, fontsize=7, va="top", ha="left")
        if i < 2:
            hax.tick_params(labelbottom=False)
        hist_axes.append(hax)
    hist_axes[0].set_xlim(0.3, 1.02)
    hist_axes[-1].set_xlabel("Stated confidence")
    hist_axes[1].set_ylabel("Share of citations")
    save(fig, "fig_calibration")


# ---------------------------------------------------------------------------------------
# Figure 4: catch rate by error type (A1)
# ---------------------------------------------------------------------------------------
def fig_error_types() -> None:
    a1 = metrics("a1-test")
    arms = [
        ("oracle", "e2-test-haiku-oracle-final", "Haiku, gold evidence"),
        ("retrieved", "e2-test-haiku-retrieved-final", "Haiku, retrieved"),
        ("abstract", "e2-test-haiku-abstract-final", "Haiku, abstract only"),
        ("sonnet", "e3-test-sonnet-final", "Sonnet, retrieved"),
    ]
    groups = ERROR_TYPES + ["ALL"]
    n_ref = a1["runs"]["e2-test-haiku-retrieved-final"]
    fig, ax = plt.subplots(figsize=(FULL_W, 2.3))
    width = 0.17
    xs = np.arange(len(groups), dtype=float)
    xs[-1] += 0.4  # gap before the pooled group
    for j, (key, run, label) in enumerate(arms):
        r = a1["runs"][run]
        for i, g in enumerate(groups):
            rate = r["overall"]["all_not_accurate"] if g == "ALL" else r["by_type"][g]["rate"]
            x = xs[i] + (j - 1.5) * width
            errbar(
                ax,
                x,
                rate["estimate"],
                rate["ci"],
                horizontal=False,
                style=SYSTEMS[key],
                size=4,
                zorder=3,
                label=label if i == 0 else None,
            )
    ticks = []
    for g in groups:
        if g == "ALL":
            n = n_ref["overall"]["all_not_accurate"]["n"]
            ticks.append(f"All errors\n($n$ = {n})")
        else:
            ticks.append(f"{ERROR_NAMES[g]}\n($n$ = {n_ref['by_type'][g]['n']})")
    ax.axvline((xs[-2] + xs[-1]) / 2, color="#CCCCCC", lw=0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(ticks)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Catch rate (95% CI)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        handletextpad=0.3,
        columnspacing=1.2,
        borderaxespad=0.1,
    )
    save(fig, "fig_error_types")


# ---------------------------------------------------------------------------------------
# Figure 5: retrieval recall@k (E1, appendix)
# ---------------------------------------------------------------------------------------
def fig_retrieval() -> None:
    rec = metrics("e1-test-local-final")["recall"]
    embedders = [
        ("minilm", "MiniLM\n22M"),
        ("bge-small", "bge-s\n33M"),
        ("bge-base", "bge-b\n110M"),
        ("bge-large", "bge-l\n335M"),
    ]
    methods = [
        ("dense", "Dense", {"color": "black", "marker": "o", "ls": "-", "mfc": "black"}),
        (
            "hybrid",
            "Hybrid (BM25 + dense)",
            {"color": DARK, "marker": "s", "ls": "--", "mfc": "white"},
        ),
        (
            "hybrid_rerank",
            "Hybrid + reranker",
            {"color": GREY, "marker": "^", "ls": ":", "mfc": GREY},
        ),
    ]
    ks = [1, 5, 10]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2), sharey=False)
    x = np.arange(len(embedders))
    for ax, k in zip(axes, ks, strict=True):
        key = f"recall@{k}"
        bm = rec["bm25"][key]
        ax.axhspan(bm["ci"][0], bm["ci"][1], color="#EEEEEE", lw=0, zorder=0)
        ax.axhline(bm["estimate"], color=GREY, lw=0.7, zorder=1)
        for j, (m, _lab, st) in enumerate(methods):
            est = [rec[f"{m}:{e}"][key]["estimate"] for e, _ in embedders]
            lo = [rec[f"{m}:{e}"][key]["ci"][0] for e, _ in embedders]
            hi = [rec[f"{m}:{e}"][key]["ci"][1] for e, _ in embedders]
            xx = x + (j - 1) * 0.12
            ax.errorbar(
                xx,
                est,
                yerr=[np.subtract(est, lo), np.subtract(hi, est)],
                color=st["color"],
                ls=st["ls"],
                marker=st["marker"],
                markerfacecolor=st["mfc"],
                markeredgewidth=0.7,
                markersize=3.8,
                lw=0.8,
                elinewidth=0.6,
                capsize=1.5,
                zorder=3,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in embedders], fontsize=6.5)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.4, len(embedders) - 0.6)
        ax.set_ylabel(f"Recall@{k}")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    handles = [
        Line2D(
            [],
            [],
            color=st["color"],
            ls=st["ls"],
            marker=st["marker"],
            markerfacecolor=st["mfc"],
            markersize=3.8,
            lw=0.8,
            label=lab,
        )
        for _, lab, st in methods
    ] + [Line2D([], [], color=GREY, lw=0.7, label="BM25 alone (band: 95% CI)")]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.86),
        ncol=4,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    fig.subplots_adjust(wspace=0.38, top=0.86)
    save(fig, "fig_retrieval")


def main() -> None:
    set_style()
    fig_evidence()
    fig_cost()
    fig_calibration()
    fig_error_types()
    fig_retrieval()


if __name__ == "__main__":
    main()
