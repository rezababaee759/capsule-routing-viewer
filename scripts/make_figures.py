#!/usr/bin/env python3
"""
Result figures for the paper, drawn from the summaries (results/summary.json,
summary_outcomes.json and summary_aggregation.json), results/cost.json, results/fidelity/*.json,
results/sanity/*.json, results/cache/figdata_*.npz, results/additivity/*_curves.npz and
results/gates/*_main_curves.npz.

    python scripts/make_figures.py            # all
    python scripts/make_figures.py fidelity   # one
"""

import json
import sys

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator
from matplotlib.patches import Patch

from figstyle import (BLUE, DATASET_TITLE, FULL, GOLD, GREY1, GRID, INK, INK2, METHOD, MUTED,
                      RED, ROOT, TEAL, panel_label, save)

RES = ROOT / "results"
sys.path.insert(0, str(ROOT))
from explorer import protocol as P                                           # noqa: E402

DS = list(P.DATASETS)
TOP_A = f"{100 * P.TOPK_FRACS[0]:g}%"
CI_TXT = f"{100 * P.CI_LEVEL:g}% CI"
NUM_WORD = {2: "two", 3: "three", 4: "four", 5: "five"}
SUMMARY = json.loads((RES / "summary.json").read_text())


def records(ds, variant=None, set_="main"):
    variant = variant or P.REFERENCE_VARIANT[ds]
    return json.loads((RES / "fidelity" / f"{ds}_{variant}_{set_}.json").read_text())["records"]


def figdata(ds):
    return np.load(RES / "cache" / f"figdata_{ds}.npz", allow_pickle=False)


# =========================================================================== fidelity
def fig_fidelity():
    order = ["taylor", "taylor_frozen", "coupling", "act_x_coupling", "g_C", "g_A", "activation", "random"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 3.15), sharey=True)
    y = np.arange(len(order))[::-1]
    for c, (ax, ds) in enumerate(zip(axes, DS)):
        run = SUMMARY["runs"][f"{ds}/{P.REFERENCE_VARIANT[ds]}/main"]["rank"]
        rob = SUMMARY["robustness"][ds]
        for k, yy in enumerate(y):
            if k % 2 == 0:
                ax.axhspan(yy - 0.5, yy + 0.5, color="#f6f5f2", zorder=0, lw=0)
        for m, yy in zip(order, y):
            if m not in run:
                ax.text(1.4e-3, yy, "n/a", va="center", fontsize=6.5, color=MUTED)
                continue
            lab, col, *_ = METHOD[m]
            d = run[m]["p1"]
            miss, lo, hi = 1 - d["mean"], 1 - d["mean_ci"][1], 1 - d["mean_ci"][0]
            miss, lo, hi = (max(v, 1e-3) for v in (miss, lo, hi))
            ax.plot([lo, hi], [yy, yy], color=col, lw=2.2, solid_capstyle="round", zorder=3)
            ax.scatter([miss], [yy], s=30, color=col, edgecolor="white", linewidth=0.8, zorder=4)
            # per-checkpoint means (robustness): small ticks
            per = rob.get(m, {}).get("p1", {}).get("per_checkpoint_mean", {})
            for val in per.values():
                ax.plot([max(1 - val, 1e-3)] * 2, [yy + 0.16, yy + 0.38], color=col, lw=0.9,
                        alpha=0.8, zorder=2)
            if m in ("taylor", "taylor_frozen", "coupling"):
                ax.text(min(hi * 1.35, 0.7), yy, f"{100 * d['mean']:.2f}%", va="center", fontsize=6.6,
                        color=INK2)
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1.25)
        ax.set_xticks([1e-3, 1e-2, 1e-1, 1])
        ax.set_xticklabels(["0.1%", "1%", "10%", "100%"])
        ax.grid(axis="y", visible=False)
        ax.set_title(DATASET_TITLE[ds], pad=4)
        ax.tick_params(axis="y", length=0)
        if c == 1:
            ax.set_xlabel(f"share of the true top-{TOP_A} capsules missed  (1 − P@{TOP_A}, mean and {CI_TXT}, log scale)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([METHOD[m][0] for m in order])
    for t in axes[0].get_yticklabels():
        t.set_color(INK)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    handles = [Line2D([], [], marker="o", color=INK2, lw=0, markersize=4, label=f"most accurate run (mean, {CI_TXT}); numbers give P@{TOP_A} recovered"),
               Line2D([], [], color=INK2, lw=0.8, marker="|", markersize=7, linestyle="none",
                      label=f"{NUM_WORD.get(len(P.SEED_VARIANTS), len(P.SEED_VARIANTS))} runs (means)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.6, 1.05))
    fig.tight_layout(w_pad=1.6)          # room between one panel's "100%" and the next panel's "0.1%"
    save(fig, "fig_fidelity")


# =========================================================================== routing dynamics
def fig_routing_dynamics():
    rows = [("consensus_iter", "share coupled most\nstrongly to $\\hat\\jmath$"),
            ("entropy_top1_iter", f"routing entropy / $\\log K$\n(top-{TOP_A} capsules)"),
            ("vlen_iter", r"winning length $\|v_{\hat\jmath}\|$")]
    fig, axes = plt.subplots(3, 3, figsize=(FULL, 4.6), sharex=True)
    n_iter = len(records(DS[0])[0]["vlen_iter"])
    x = np.arange(1, n_iter + 1)
    # one entropy range for every dataset, wide enough to show every image of both sets
    ent_lo = min(min(q["entropy_top1_iter"]) for ds in DS for s in ("main", "misclassified")
                 for q in records(ds, set_=s))
    for c, ds in enumerate(DS):
        main, mis = records(ds), records(ds, set_="misclassified")
        for r, (key, lab) in enumerate(rows):
            ax = axes[r, c]
            arr = np.array([q[key] for q in main])
            for line in arr:
                ax.plot(x, line, color=BLUE, alpha=0.035, lw=0.7, zorder=1)
            ax.plot(x, np.median(arr, 0), color=INK, lw=1.8, marker="o", markersize=3.5, zorder=4,
                    label="median, correct + incorrect (main set)")
            marr = np.array([q[key] for q in mis])
            ax.plot(x, np.median(marr, 0), color=RED, lw=1.4, ls="--", marker="o", markersize=3,
                    zorder=4, label="median, misclassified set")
            if key == "entropy_top1_iter":
                ax.set_ylim(max(0, ent_lo - 0.01), 1.003)
            if key == "consensus_iter":
                ax.set_ylim(-0.02, 1.0)
            if key == "vlen_iter":
                ax.set_ylim(0, 1.0)
            if c == 0:
                ax.set_ylabel(lab, fontsize=8)
            if r == 0:
                ax.set_title(DATASET_TITLE[ds], pad=4)
            if r == 2:
                ax.set_xlabel("routing iteration")
            ax.set_xticks(x)
            ax.set_xlim(0.85, n_iter + 0.15)
    # True by construction: routing logits start at zero, so iteration-1 couplings are uniform.
    c1 = SUMMARY["runs"][f"{DS[0]}/{P.REFERENCE_VARIANT[DS[0]]}/main"]["routing"]["consensus_iter"]["mean"][0]
    axes[0, 0].annotate("iteration 1: logits $b=0$,\ncouplings uniform", xy=(1.03, c1 + 0.02), xytext=(1.12, 0.78),
                        fontsize=6.5, color=INK2,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkB=2))
    n_main = len(records(DS[0]))
    handles = [Line2D([], [], color=BLUE, alpha=0.5, lw=1, label=f"one image (main set, {n_main} per dataset)"),
               Line2D([], [], color=INK, lw=1.8, marker="o", markersize=3.5, label="median, main set"),
               Line2D([], [], color=RED, lw=1.4, ls="--", marker="o", markersize=3, label="median, misclassified set")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.52, 1.03))
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    for k, ax in enumerate(axes[:, 0]):
        panel_label(ax, "abc"[k], x=-0.36, y=1.0)
    save(fig, "fig_routing_dynamics")


# =========================================================================== decision support
def fig_decision_support():
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.3), sharey=True)
    specs = [("routing_share", "relative size of the routing term in $\\partial\\varphi/\\partial u$", BLUE),
             ("concentration_top1", f"share of positive effect held by the top-{TOP_A}", TEAL)]
    rng = np.random.default_rng(0)
    for ax, (key, lab, col) in zip(axes, specs):
        for k, ds in enumerate(DS[::-1]):
            v = np.array([q[key] for q in records(ds)])
            yy = k + rng.uniform(-0.22, 0.22, len(v))
            ax.scatter(v, yy, s=3, color=col, alpha=0.28, lw=0, zorder=2)
            q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
            ax.plot([q1, q3], [k, k], color=INK, lw=3.2, solid_capstyle="butt", zorder=3, alpha=0.85)
            ax.scatter([med], [k], s=34, color="white", edgecolor=INK, lw=1.2, zorder=4)
            per = SUMMARY["robustness"][ds][key]["per_checkpoint_median"]
            seeds = list(per.values())
            ax.scatter(seeds, [k + 0.36] * len(seeds), marker="v", s=14,
                       color=INK2, zorder=4, lw=0)
            ax.text(med, k - 0.42, f"{med:.2f}", ha="center", va="top", fontsize=6.8, color=INK)
        ax.set_xlim(0, 1)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(3))
    axes[0].set_yticklabels([DATASET_TITLE[d] for d in DS[::-1]])
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_ylim(-0.7, 2.6)
    handles = [Line2D([], [], marker="o", color=INK2, lw=0, markersize=2, alpha=0.6, label="one image"),
               Line2D([], [], color=INK, lw=3, label="interquartile range"),
               Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=INK, lw=0, label="median"),
               Line2D([], [], marker="v", color=INK2, lw=0, markersize=4, label="median of each run")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.12))
    fig.tight_layout(w_pad=1.5)
    panel_label(axes[0], "a", x=-0.2, y=0.98)
    panel_label(axes[1], "b", x=-0.04, y=0.98)
    save(fig, "fig_decision_support")


# =========================================================================== deletion
def fig_deletion():
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.55), sharey=True)
    show = [("activation", 1.0, False), ("g_A", 1.3, False), ("g_C", 1.5, True),
            ("taylor", 2.2, True), ("exact", 1.4, True)]
    for c, (ax, ds) in enumerate(zip(axes, DS)):
        d = figdata(ds)
        N = int(d["N"])
        k = d["ks"] * N
        sel = k >= 1
        for m, lw, band in show:
            lab, col, _, ls, _ = METHOD[m]
            y = d[f"curve_{m}"][:, sel]
            med = np.median(y, 0)
            if band:
                ax.fill_between(k[sel], *np.quantile(y, [0.25, 0.75], 0), color=col, alpha=0.10, lw=0)
            # activation is dotted here so that it is not confused with the dashed exact curve
            ax.plot(k[sel], med, color=col, lw=lw, ls=":" if m == "activation" else ls, label=lab,
                    zorder=5 if m == "exact" else 4)
        ex = np.median(d["curve_exact"][:, sel], 0)
        kk = k[sel]
        part = kk < N
        i_min = int(np.argmin(ex[part]))
        i_max = i_min + int(np.argmax(ex[part][i_min:]))
        ax.annotate("minimum", xy=(kk[i_min], ex[i_min]), xytext=(kk[i_min] * 0.18, 0.06),
                    fontsize=7, color=INK2, arrowprops=dict(arrowstyle="->", color=INK2, lw=0.6))
        ax.annotate("", xy=(kk[i_max], ex[i_max]), xytext=(kk[i_max], ex[i_min]),
                    arrowprops=dict(arrowstyle="->", color=RED, lw=1.0))
        # the rebound label sits in a band above the curves, joined to the arrow by a leader
        ax.plot([kk[i_max]] * 2, [ex[i_max] + 0.03, 1.1], color=RED, lw=0.5, ls=(0, (1, 1.5)))
        ax.text(kk[i_max], 1.12, "rebound", fontsize=7, color=INK,
                va="bottom", ha="right" if c < 2 else "center")
        ax.set_xscale("log")
        ax.set_xlim(1, N)
        ax.set_ylim(0, 1.24)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
        ax.set_title(f"{DATASET_TITLE[ds]}  (N = {N:,})", pad=4)
        if c == 1:
            ax.set_xlabel("capsules removed together, in each method's ranking order (log scale)")
    axes[0].set_ylabel(r"confidence kept  $\varphi/\varphi_0$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=5, bbox_to_anchor=(0.53, 1.07))
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_deletion")


# =========================================================================== additivity
K_FORMAT = plt.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}")
KPLUS_BAND, KPLUS_LINE = dict(color=GRID, alpha=0.9, lw=0), dict(color=INK2, lw=0.9, ls=(0, (1, 1.6)))
TITLE_PAD = 13


def kplus_marks(column, kp):
    """Interquartile band and median line of k+ in every panel of a column, labelled above the top one."""
    for ax in column:
        ax.axvspan(kp["q25"], kp["q75"], zorder=1, **KPLUS_BAND)
        ax.axvline(kp["median"], zorder=2, **KPLUS_LINE)
    column[0].text(kp["median"], 1.012, r"$k_+$", transform=column[0].get_xaxis_transform(), ha="center", va="bottom",
                   fontsize=8, color=INK)


def kplus_handle():
    return (Patch(facecolor=GRID, alpha=KPLUS_BAND["alpha"], lw=0), Line2D([], [], **KPLUS_LINE))


def fig_additivity():
    """Deletion in descending Δ with routing re-run (a) and with the intact couplings held fixed (b),
    each against the sum of its single effects (PROTOCOL.md, "Group deletion against additivity"),
    on the additivity set: confidence (median, IQR), with the median of the other row as a thin
    line. (c) The interactions I_R and I_F (median). The last point removes every capsule."""
    fig, axes = plt.subplots(3, 3, figsize=(FULL, 5.6), sharey="row", sharex="col",
                             gridspec_kw=dict(height_ratios=[1.15, 1.15, 1]))
    dashed = (0, (4, 2))
    rows = [("route", "I_R", "frozen", INK, GOLD, 1.6), ("frozen", "I_F", "route", GOLD, INK, 1.5)]
    labels = {"mnist": [(210, 0.50, r"$I_F$", "left", "bottom"), (150, -0.22, r"$I_R$", "right", "top")],
              "fashionmnist": [(150, 0.60, r"$I_F$", "left", "bottom"), (130, 0.02, r"$I_R$", "right", "top")],
              "cifar10": [(30, 0.40, r"$I_F$", "center", "bottom"), (30, -0.33, r"$I_R$", "right", "top")]}

    def curve(ax, k, y, col, lw, ls="-", band=False, z=4):
        m = np.median(y, 0)
        if band:
            q = np.quantile(y, [0.25, 0.75], 0)
            ax.fill_between(k[:-1], q[0][:-1], q[1][:-1], color=col, alpha=0.14, lw=0, zorder=3)
        ax.plot(k[:-1], m[:-1], color=col, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
        ax.plot(k[-2:], m[-2:], color=col, lw=0.6, zorder=z)
        ax.plot(k[-1:], m[-1:], marker="o", ms=3.2, mfc="white", mec=col, mew=0.9, lw=0, zorder=z + 2, clip_on=False)

    for c, ds in enumerate(DS):
        z = np.load(RES / "additivity" / f"{ds}_{P.REFERENCE_VARIANT[ds]}_additivity_curves.npz", allow_pickle=False)
        names = list(z["names"])
        k = z["grid"]
        N = int(k[-1])
        sel = k >= 1
        k = k[sel]
        y = {n: z["curves"][:, names.index(n), :][:, sel].astype(float) for n in ("additive", "route", "frozen", "I_R", "I_F")}
        assert np.abs(y["route"] + y["I_R"] - y["additive"]).max() < 1e-5
        kplus_marks(axes[:, c], SUMMARY["additivity"][ds]["points"]["kplus"]["k"])
        for ax, (own, inter, other, col, ocol, lw) in zip(axes[:2, c], rows):
            ax.axhline(0, color=MUTED, lw=0.6, zorder=2)
            curve(ax, k, y[own] + y[inter], GREY1, 1.3, ls=dashed)
            ax.plot(k[:-1], np.median(y[other], 0)[:-1], color=ocol, lw=0.8, zorder=3)
            curve(ax, k, y[own], col, lw, band=True, z=5)
            ax.set_ylim(-0.27, 1.05)
            ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
        axes[0, c].set_title(f"{DATASET_TITLE[ds]}  (N = {N:,})", pad=TITLE_PAD)
        ax = axes[2, c]
        ax.axhline(0, color=MUTED, lw=0.6, zorder=2)
        curve(ax, k, y["I_F"], GOLD, 1.4)
        curve(ax, k, y["I_R"], INK, 1.6)
        ax.set_ylim(-1.05, 0.95)
        ax.set_yticks([-1, -0.5, 0, 0.5])
        for x0, y0, text, ha, va in labels[ds]:
            ax.text(x0, y0, text, ha=ha, va=va, fontsize=8.5, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(1, N * 1.08)
        ax.xaxis.set_major_formatter(K_FORMAT)
        if c == 1:
            ax.set_xlabel(r"capsules removed together, in descending order of $\Delta$ (log scale)")
    axes[0, 0].set_ylabel("confidence kept  $\\varphi/\\varphi_0$\nrouting run again")
    axes[1, 0].set_ylabel("confidence kept  $\\varphi/\\varphi_0$\ncouplings held fixed")
    axes[2, 0].set_ylabel(r"interaction  $I/\varphi_0$ (median)")
    fig.tight_layout(w_pad=1.2, h_pad=0.6)
    for ax, letter in zip(axes[:, 0], "abc"):
        panel_label(ax, letter, x=0.03, y=0.05, ha="left", va="bottom")
    opts = dict(loc="upper center", handlelength=2.6, columnspacing=2.2)
    fig.legend([Line2D([], [], color=INK, lw=1.6), Line2D([], [], color=GOLD, lw=1.5), Line2D([], [], color=GREY1, lw=1.3, ls=dashed)],
               ["routing run again", "couplings held fixed", r"sum of the single effects of the row"],
               ncol=3, bbox_to_anchor=(0.53, 1.075), **opts)
    other = (Line2D([], [], color=INK, lw=0.8), Line2D([], [], color=GOLD, lw=0.8))
    fig.legend([kplus_handle(), other, Line2D([], [], marker="o", ms=3.2, mfc="white", mec=INK2, mew=0.9, lw=0)],
               [r"$k_+$, last capsule with $\Delta>\delta$", "median curve of the other row", "every capsule removed"],
               ncol=3, bbox_to_anchor=(0.53, 1.037), handler_map={other: HandlerTuple(ndivide=None, pad=0.6)}, **opts)
    save(fig, "fig_additivity")


# =========================================================================== outcomes
def fig_outcomes():
    """Classification during group deletion in descending Δ on the additivity set (PROTOCOL.md,
    "Classification during group deletion"). Top: share of images predicting the class predicted
    for the intact input, and the true label; middle: margin of that class (median, IQR);
    bottom: cosine of its capsule with the intact one (median)."""
    O = json.loads((RES / "summary_outcomes.json").read_text())["runs"]
    fig, axes = plt.subplots(3, 3, figsize=(FULL, 5.33), sharey="row", sharex="col",
                             gridspec_kw=dict(height_ratios=[1.15, 1, 1]))
    for c, ds in enumerate(DS):
        C = O[f"{ds}/{P.REFERENCE_VARIANT[ds]}/additivity"]["rankings"]["exact"]["curve"]
        k = np.array(C["k"])
        sel = k >= 1
        N = int(figdata(ds)["N"])
        kp = SUMMARY["additivity"][ds]["points"]["kplus"]["k"]
        kplus_marks(axes[:, c], kp)
        y = lambda name: np.array(C[name])[sel]
        ax = axes[0, c]
        ax.plot(k[sel], y("original_class"), color=INK, lw=1.6, label="class predicted for the intact input", zorder=4)
        ax.plot(k[sel], y("correct"), color=BLUE, lw=1.3, ls="--", label="true label", zorder=5)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(f"{DATASET_TITLE[ds]}  (N = {N:,})", pad=TITLE_PAD)
        ax = axes[1, c]
        ax.axhline(0, color=MUTED, lw=0.6, zorder=2)
        ax.fill_between(k[sel], y("margin_q25"), y("margin_q75"), color=INK, alpha=0.12, lw=0, zorder=3)
        ax.plot(k[sel], y("margin"), color=INK, lw=1.6, zorder=4)
        ax = axes[2, c]
        ax.axhline(0, color=MUTED, lw=0.6, zorder=2)
        ax.plot(k[sel], y("cosine"), color=INK, lw=1.6, zorder=4)
        ax.set_ylim(-1.08, 1.08)
        ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.set_xscale("log")
        ax.set_xlim(1, N)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
        if c == 1:
            ax.set_xlabel(r"capsules removed together, in descending order of $\Delta$ (log scale)")
    axes[0, 0].set_ylabel("share of images\npredicting")
    axes[1, 0].set_ylabel("margin of the\noriginally predicted class")
    axes[2, 0].set_ylabel("cosine with the\nintact capsule")
    h, l = axes[0, 0].get_legend_handles_labels()
    h += [kplus_handle()]
    l += [r"$k_+$, last capsule with $\Delta>\delta$"]
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.04))
    fig.tight_layout(w_pad=1.2, h_pad=0.6)
    save(fig, "fig_outcomes")


def fig_aggregation():
    """Group deletion in descending Δ from vector aggregation to routing on the additivity set
    (PROTOCOL.md, "Aggregation against routing"). Top: projection, vector sum, fixed couplings
    and routing run again, each relative to its value for the intact input; bottom: length of
    the class capsule with routing run again, with one update and with uniform couplings."""
    A = json.loads((RES / "summary_aggregation.json").read_text())["datasets"]
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 4.63), sharey="row", sharex="col",
                             gridspec_kw=dict(height_ratios=[1.25, 1]))
    upper = [("projection", "projection on the intact direction", GREY1, "--", 1.3, False),
             ("sum", r"vector sum $\|s_{\hat\jmath}\|$", BLUE, "-", 1.3, False),
             ("fixed", "couplings held fixed", GOLD, "-", 1.4, True),
             ("routed", "routing run again", INK, "-", 1.6, True)]
    lower = [("uniform", "uniform couplings, no routing", RED, "-", 1.4, True),
             ("one_update", "one routing update", TEAL, "--", 1.4, False),
             ("routed", "routing run again", INK, "-", 1.6, True)]
    for c, ds in enumerate(DS):
        C = A[ds]["curves"]
        k = np.array(C["k"])
        sel = k >= 1
        N = int(figdata(ds)["N"])
        kp = SUMMARY["additivity"][ds]["points"]["kplus"]["k"]
        kplus_marks(axes[:, c], kp)
        for ax, rows, unit in ((axes[0, c], upper, "relative"), (axes[1, c], lower, "length")):
            ax.axhline(0, color=MUTED, lw=0.6, zorder=2)
            for name, lab, col, ls, lw, band in rows:
                y = {q: np.array(v)[sel] for q, v in C[unit][name].items()}
                if band:
                    ax.fill_between(k[sel], y["q25"], y["q75"], color=col, alpha=0.12, lw=0, zorder=3)
                ax.plot(k[sel], y["median"], color=col, lw=lw, ls=ls, label=lab, zorder=4)
        axes[0, c].set_ylim(-0.62, 1.05)
        axes[0, c].set_yticks([-0.5, 0, 0.5, 1.0])
        axes[0, c].set_title(f"{DATASET_TITLE[ds]}  (N = {N:,})", pad=TITLE_PAD)
        ax = axes[1, c]
        ax.set_ylim(-0.03, 1.0)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xscale("log")
        ax.set_xlim(1, N)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
        if c == 1:
            ax.set_xlabel(r"capsules removed together, in descending order of $\Delta$ (log scale)")
    axes[0, 0].set_ylabel("relative to its own\nintact value")
    axes[1, 0].set_ylabel("length of the\nfollowed capsule")
    h, l = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    h += h2[:2] + [kplus_handle()]
    l += l2[:2] + [r"$k_+$, last capsule with $\Delta>\delta$"]
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.08))
    fig.tight_layout(w_pad=1.2, h_pad=0.6)
    save(fig, "fig_aggregation")


# =========================================================================== capsule gates
def fig_gates():
    """Capsule gates f_i(α) on the reference run (experiments/run_gates.py), for the first
    FIG_GATES_PER_CLASS main-set images of each class: the response, normalised by Δ_i, and
    its slope. Δ_i is the mean slope over [0, 1] and the Taylor estimate the slope at α = 1."""
    groups = [(1, f"ranks $\\kappa$, $\\kappa+1$ (top-{TOP_A} cutoff)", BLUE), (2, None, BLUE),
              (3, f"rank {100 * P.TOP_SET_FRAC:g}% of $N$", GOLD), (0, "rank 1", INK)]
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 4.2), sharex=True, sharey="row")
    for c, ds in enumerate(DS):
        z = np.load(RES / "gates" / f"{ds}_{P.REFERENCE_VARIANT[ds]}_main_curves.npz")
        alpha = z["alpha"]
        assert len(z["f"]) % P.N_PER_CLASS == 0
        rows = [i for i in range(len(z["f"])) if i % P.N_PER_CLASS < P.FIG_GATES_PER_CLASS]
        for g, lab, col in groups:
            for n, i in enumerate(rows):
                f = z["f"][i, g]
                exact = f[-1] - f[0]
                axes[0, c].plot(alpha, (f[-1] - f) / exact, color=col, lw=0.7, alpha=0.55,
                                label=lab if n == 0 else None)
                axes[1, c].plot(alpha, np.gradient(f, alpha, edge_order=2) / exact, color=col, lw=0.7, alpha=0.55)
        axes[0, c].plot([0, 1], [1, 0], color=GREY1, lw=0.9, ls="--", label="straight gate", zorder=5)
        axes[1, c].axhline(1, color=GREY1, lw=0.9, ls="--", zorder=5)
        axes[0, c].set_title(DATASET_TITLE[ds], pad=4)
        if c == 1:
            axes[1, c].set_xlabel(r"$\alpha$ on capsule $i$ (0 removed, 1 intact)")
    axes[0, 0].set_ylabel(r"$[f_i(1)-f_i(\alpha)]/\Delta_i$")
    axes[1, 0].set_ylabel(r"$f_i'(\alpha)/\Delta_i$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.05))
    fig.tight_layout(w_pad=1.2, h_pad=0.6)
    save(fig, "fig_gates")


# =========================================================================== magnitude
def fig_magnitude():
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.55))
    diag = (0, (4, 3))
    for c, (ax, ds) in enumerate(zip(axes, DS)):
        d = figdata(ds)
        mag = SUMMARY["runs"][f"{ds}/{P.REFERENCE_VARIANT[ds]}/main"]["magnitude"]
        ex = d["mag_exact"]
        # the two series differ in marker shape as well as hue (filled dots vs crosses)
        for m, col, z, mk in (("taylor_frozen", GOLD, 2, "x"), ("taylor", BLUE, 3, "o")):
            est = d[f"mag_{m}"]
            ok = (ex > 0) & (est > 0)
            if mk == "o":
                ax.scatter(ex[ok], est[ok], s=2.2, color=col, alpha=0.32, lw=0, zorder=z, rasterized=True)
            else:
                ax.scatter(ex[ok], est[ok], s=3.2, color=col, alpha=0.45, lw=0.45, marker=mk, zorder=z,
                           rasterized=True)
            # per-panel slope legend in the empty lower-right corner, below the diagonal
            sl = mag[m]["slope_top5"]["median"]
            yk = 0.17 if m == "taylor" else 0.07
            ax.scatter([0.69], [yk], s=16, color=col, lw=0 if mk == "o" else 1.2, marker=mk,
                       transform=ax.transAxes, clip_on=False, zorder=7)
            ax.text(0.73, yk, f"slope {sl:.2f}", transform=ax.transAxes, color=INK, fontsize=7.2, va="center")
        lo, hi = ex[ex > 0].min(), max(ex.max(), d["mag_taylor"].max())
        # every drawable (positive) estimate stays inside the axes: nothing is clipped silently
        est_lo = min(d[f"mag_{m}"][(ex > 0) & (d[f"mag_{m}"] > 0)].min() for m in ("taylor", "taylor_frozen"))
        ax.plot([lo, hi], [lo, hi], color=INK, lw=0.8, ls=diag, zorder=6)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo * 0.8, hi * 1.4); ax.set_ylim(min(lo, est_lo) * 0.6, hi * 3)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, numticks=12))
        ax.set_title(DATASET_TITLE[ds], pad=4)
        ax.set_xlabel(r"exact ablation effect $\Delta_i$")
        if c == 0:
            ax.set_ylabel(r"first-order estimate $\hat\Delta_i$")
    handles = [Line2D([], [], marker="o", color=BLUE, lw=0, markersize=4, label="Taylor, through routing"),
               Line2D([], [], marker="x", color=GOLD, lw=0, markersize=4.5, markeredgewidth=1.2,
                      label="Taylor, routing frozen"),
               Line2D([], [], color=INK, lw=0.8, ls=diag, label="$y = x$")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.08))
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_magnitude")


# =========================================================================== cost
def fig_cost():
    """Time per test image: repeated timings of one image (forward pass, gradient attribution,
    exact ablation) and, from the runs of the tool, the deletion curves and the complete
    server-side response to a new image (PROTOCOL.md, "Cost")."""
    cost = json.loads((RES / "cost.json").read_text())
    gpu = cost["provenance"]["device"].replace("NVIDIA GeForce ", "")
    n_images = cost["provenance"]["app"]["images"]
    cost = cost["results"]
    timed = lambda key: (lambda r: r[key]["median_ms"])
    rows = [("forward pass", GREY1, 5.0, timed("forward"), None),
            ("gradient attributions", BLUE, 4.0, timed("gradient_attributions"), "cpu"),
            ("exact ablation", INK, 3.0, timed("exact_ablation"), "cpu"),
            ("group-deletion curves", TEAL, 1.3, lambda r: r["app"]["new_image"]["stages_ms"]["curves"]["median"], "cpu"),
            ("new image, complete", RED, 0.3, lambda r: r["app"]["new_image"]["total_without_timers_ms"]["median"], "both")]
    show = lambda t: f"{t / 1000:.1f} s" if t >= 1000 else f"{t:.0f} ms"
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.6), sharey=True)
    for c, (ax, ds) in enumerate(zip(axes, DS)):
        ax.axvspan(0.1, P.INTERACTIVE_MS, color="#eef5ec", lw=0, zorder=0)
        for lab, col, yy, value, label in rows:
            g, cpu = value(cost[ds]["cuda"]), value(cost[ds]["cpu"])
            ax.plot([g, cpu], [yy, yy], color=col, lw=1.0, alpha=0.45, zorder=2)
            ax.scatter([g], [yy], s=24, color=col, zorder=3, lw=0)
            ax.scatter([cpu], [yy], s=24, facecolor="white", edgecolor=col, lw=1.2, zorder=3)
            if label == "cpu":
                ax.text(max(g, cpu) * 1.7, yy, f"CPU {show(cpu)}", va="center", fontsize=6.4, color=INK2)
            elif label == "both":
                ax.text(min(g, cpu) / 1.7, yy, f"GPU {show(g)}, CPU {show(cpu)}", va="center", ha="right",
                        fontsize=6.4, color=INK2)
        ax.set_xscale("log"); ax.set_xlim(0.1, 6e5)
        ax.set_xticks([1, 10, 100, 1e3, 1e4, 1e5]); ax.set_xticklabels(["1", "10", "100", "1k", "10k", "100k"])
        ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
        ax.set_title(DATASET_TITLE[ds], pad=4)
        if c == 1:
            ax.set_xlabel("time for one test image in ms (medians, log scale)")
    axes[0].text(0.13, 5.62, "repeated timing of one image", fontsize=6.2, color=MUTED, va="center")
    axes[0].text(0.13, 1.92, f"inside the tool, {n_images} images", fontsize=6.2, color=MUTED, va="center")
    axes[0].set_yticks([r[2] for r in rows]); axes[0].set_yticklabels([r[0] for r in rows])
    axes[0].set_ylim(-0.3, 6.0)
    handles = [Line2D([], [], marker="o", color=INK2, lw=0, label=f"GPU ({gpu})"),
               Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=INK2, lw=0, label="CPU only"),
               Patch(facecolor="#eef5ec", edgecolor="none", label=f"under {P.INTERACTIVE_MS / 1000:g} s")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.07))
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_cost")


# =========================================================================== sanity
def fig_sanity():
    files = {ds: json.loads((RES / "sanity" / f"{ds}_{P.REFERENCE_VARIANT[ds]}.json").read_text()) for ds in DS}
    stages = ["trained"] + files[DS[0]]["provenance"]["stages"]
    show = ["exact", "taylor", "g_C", "coupling", "activation"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2), sharey=True)
    for c, (ax, ds) in enumerate(zip(axes, DS)):
        s = {st: b["fixed_class"] for st, b in files[ds]["summary"]["stages"].items()}
        x = np.arange(len(stages))
        dodge = dict(zip(show, np.linspace(-0.12, 0.12, len(show))))   # display offset only
        for m in show:
            lab, col, _, ls, mk = METHOD[m]
            y = [1.0] + [s[st]["similarity"][m]["median"] for st in stages[1:]]
            ax.plot(x + dodge[m], y, color=col, ls=ls, marker=mk, markersize=4, lw=1.3,
                    label=lab, zorder=4 if m == "taylor" else 3)
        ax.axhline(0, color=MUTED, lw=0.6)
        names = {"routing W": "routing weights", "+ primary conv": "+ primary-capsule\nconvolution", "+ conv1": "+ first\nconvolution"}
        ax.set_xticks(x)
        ax.set_xticklabels([names.get(st, st) for st in stages], rotation=35, ha="right", va="top",
                           rotation_mode="anchor", linespacing=1.05)
        ax.set_ylim(-0.25, 1.08)
        ax.set_title(DATASET_TITLE[ds], pad=24)
        tvx = s[stages[-1]]["taylor_vs_exact"]["median"]
        ax.text(0.5, 1.015, f"Taylor vs exact after the full\ncascade: $\\rho$ = {tvx:.3f}", ha="center",
                va="bottom", transform=ax.transAxes, fontsize=6.8, color=INK2, linespacing=1.1)
    axes[0].set_ylabel("Spearman $\\rho$ with the\ntrained model's attribution")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.53, 1.13))
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_sanity")


FIGS = {"fidelity": fig_fidelity, "routing": fig_routing_dynamics, "support": fig_decision_support,
        "deletion": fig_deletion, "additivity": fig_additivity, "outcomes": fig_outcomes, "aggregation": fig_aggregation, "gates": fig_gates, "magnitude": fig_magnitude, "cost": fig_cost, "sanity": fig_sanity}

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        print(name)
        FIGS[name]()
