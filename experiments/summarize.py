#!/usr/bin/env python3
"""
Statistics over the stored results, as specified in PROTOCOL.md: the fidelity and
additivity runs and the margin, outcome and aggregation results.

Unit of analysis: the image, within one checkpoint. Images are never pooled across
checkpoints; robustness is reported as the range of per-checkpoint summaries.

    python experiments/summarize.py             ->  results/summary.json, summary_margin.json,
                                                    summary_outcomes.json, summary_aggregation.json
    python experiments/summarize.py --margin    ->  results/summary_margin.json only
    python experiments/summarize.py --outcomes  ->  results/summary_outcomes.json only
    python experiments/summarize.py --aggregation  ->  results/summary_aggregation.json only
"""

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import norm, skew, wilcoxon

from common import RESULTS, md5, provenance                                  # noqa: I100

from run_aggregation import checks_pass as aggregation_checks_pass           # noqa: E402
from run_outcomes import checks_pass                                         # noqa: E402

from explorer import protocol as P                                           # noqa: E402

SEED = P.SEED
DATASETS = P.DATASETS
VARIANTS = P.VARIANTS
RANK_METRICS = ["p1", "p5", "rho", "tau", "rho_top"]
DEL_METRICS = [f"del_{int(round(b * 100))}" for b in P.BUDGETS] + ["min", "argmin_frac", "rebound", "auc_log"]
CONFIRMATORY = list(P.CONFIRMATORY)
N_BOOT = P.N_BOOT


# ------------------------------------------------------------------ bootstrap
def stratified_boot(values, strata, stat, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    values, strata = np.asarray(values, float), np.asarray(strata)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        out[b] = stat(values[idx])
    return out


def ci(values, strata, stat=np.median, level=P.CI_LEVEL):
    """Class-stratified bootstrap CI: percentile, or BCa when |skewness| > P.BCA_SKEW_THRESHOLD
    (the acceleration is estimated by an unstratified leave-one-out jackknife).
    Degenerate bootstrap distributions (e.g. a median pinned at 1.0) return [θ, θ]."""
    values = np.asarray(values, float)
    theta = float(stat(values))
    boot = stratified_boot(values, strata, stat)
    a_lo, a_hi = (1 - level) / 2, 1 - (1 - level) / 2
    if np.ptp(boot) == 0:
        return theta, [theta, theta], "degenerate"
    sk = float(skew(values)) if np.ptp(values) > 0 else 0.0
    if abs(sk) <= P.BCA_SKEW_THRESHOLD:
        return theta, [float(np.quantile(boot, a_lo)), float(np.quantile(boot, a_hi))], "percentile"
    prop = np.clip(np.mean(boot < theta), 1e-6, 1 - 1e-6)
    z0 = norm.ppf(prop)
    jack = np.array([stat(np.delete(values, i)) for i in range(len(values))])
    d = jack.mean() - jack
    acc = (d ** 3).sum() / (6 * ((d ** 2).sum() ** 1.5) + 1e-12)
    adj = lambda a: norm.cdf(z0 + (z0 + norm.ppf(a)) / (1 - acc * (z0 + norm.ppf(a))))
    return theta, [float(np.quantile(boot, adj(a_lo))), float(np.quantile(boot, adj(a_hi)))], "BCa"


def describe(values, strata, with_ci=True):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    d = {"n": int(len(v)), "median": float(np.median(v)), "mean": float(np.mean(v)),
         "q25": float(np.quantile(v, 0.25)), "q75": float(np.quantile(v, 0.75)),
         "p05": float(np.quantile(v, 0.05))}
    if with_ci:
        _, d["median_ci"], d["ci_method"] = ci(values, strata)
        # For bounded, discrete metrics at the ceiling (e.g. P@1% with k = ceil(0.01 N)) the median CI
        # collapses; the mean and its CI then carry the information.
        _, d["mean_ci"], d["mean_ci_method"] = ci(values, strata, stat=np.mean)
    return d


# ------------------------------------------------------------------ paired tests
def rank_biserial(diff):
    """Matched-pairs rank-biserial correlation, consistent with Wilcoxon's Pratt
    convention used for the p-value: |d| is ranked INCLUDING zero differences
    (average ranks for ties), zeros contribute to neither side, and the result is
    (R+ - R-) / (R+ + R- + R0), in [-1, 1]."""
    from scipy.stats import rankdata
    d = np.asarray(diff, float)
    if not np.any(d):
        return 0.0
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * pvals[i]))
        adj[i] = running
    return adj


# ------------------------------------------------------------------ main
def load(dataset, variant, set_):
    p = RESULTS / "fidelity" / f"{dataset}_{variant}_{set_}.json"
    return json.loads(p.read_text()) if p.exists() else None


def per_run(run):
    recs = run["records"]
    strata = [r["label"] for r in recs]
    methods = list(recs[0]["rank"])
    out = {"n_images": len(recs), "n_correct": int(sum(r["correct"] for r in recs)), "rank": {},
           "magnitude": {}, "deletion": {}, "routing": {}}
    for m in methods:
        out["rank"][m] = {k: describe([r["rank"][m][k] for r in recs], strata) for k in RANK_METRICS}
    for m in recs[0]["magnitude"]:
        out["magnitude"][m] = {k: describe([r["magnitude"][m][k] for r in recs], strata)
                               for k in ("rel_l1_top5", "slope_top5")}
    for m in recs[0]["deletion"]:
        out["deletion"][m] = {k: describe([r["deletion"][m][k] for r in recs], strata)
                              for k in DEL_METRICS}
    for k in ("entropy_iter", "entropy_top1_iter", "consensus_iter", "vlen_iter"):
        arr = np.array([r[k] for r in recs])
        out["routing"][k] = {"mean": arr.mean(0).tolist(), "median": np.median(arr, 0).tolist(),
                             "q25": np.quantile(arr, 0.25, 0).tolist(),
                             "q75": np.quantile(arr, 0.75, 0).tolist(),
                             "mean_ci": [ci(arr[:, i], strata, stat=np.mean)[1] for i in range(arr.shape[1])]}
        # change from the second-to-last to the last iteration, per image
        dlast = arr[:, -1] - arr[:, -2]
        out["routing"][k + "_last_change"] = describe(dlast, strata)
    for k in ("routing_share", "concentration_top1", "phi"):
        out["routing"][k] = describe([r[k] for r in recs], strata)
    out["p1_by_class"] = {}
    for m in methods:
        by_class = defaultdict(list)
        for r in recs:
            by_class[r["label"]].append(r["rank"][m]["p1"])
        out["p1_by_class"][m] = {int(c): {"mean": float(np.mean(v)), "median": float(np.median(v)), "n": len(v)}
                                 for c, v in sorted(by_class.items())}
    by_correct = defaultdict(list)
    for r in recs:
        by_correct["correct" if r["correct"] else "incorrect"].append(r["rank"]["taylor"]["p1"])
    out["taylor_p1_by_correctness"] = {k: {"mean": float(np.mean(v)), "n": len(v)} for k, v in by_correct.items()}
    return out


def confirmatory(runs):
    rows = []
    for ds in DATASETS:
        ref = P.REFERENCE_VARIANT[ds]
        run = runs.get((ds, ref, "main"))
        if run is None:
            continue
        recs = run["records"]
        strata = np.array([r["label"] for r in recs])
        for h, other in CONFIRMATORY:
            if other not in recs[0]["rank"]:
                raise KeyError(f"{other} missing in {ds}/{ref}/main: the confirmatory family must be complete")
            d = np.array([r["rank"]["taylor"][P.PRIMARY_METRIC] - r["rank"][other][P.PRIMARY_METRIC]
                          for r in recs])
            mean, mci, mth = ci(d, strata, stat=np.mean)
            try:
                p = float(wilcoxon(d, zero_method="pratt", alternative="two-sided").pvalue)
            except ValueError:            # all differences zero
                p = 1.0
            rows.append({"hypothesis": h, "dataset": ds, "comparison": f"taylor vs {other}",
                         "metric": P.PRIMARY_METRIC, "n": len(d), "mean_diff": mean, "mean_diff_ci": mci,
                         "ci_method": mth, "n_nonzero": int((d != 0).sum()), "n_taylor_better": int((d > 0).sum()),
                         "wilcoxon_p": p, "rank_biserial": rank_biserial(d)})
    adj = holm(np.array([r["wilcoxon_p"] for r in rows]))
    for r, a in zip(rows, adj):
        r["holm_p"] = float(a)
        r["reject"] = bool(a < P.ALPHA)
    return rows


def robustness(runs):
    out = {}
    for ds in DATASETS:
        out[ds] = {}
        avail = [v for v in VARIANTS if (ds, v, "main") in runs]
        if not avail:
            continue
        methods = list(runs[(ds, avail[0], "main")]["records"][0]["rank"]) if avail else []
        for m in methods:
            for k in ("p1", "rho", "tau"):
                ok = [v for v in avail if m in runs[(ds, v, "main")]["records"][0]["rank"]]
                if not ok:
                    continue
                per = {v: [r["rank"][m][k] for r in runs[(ds, v, "main")]["records"]] for v in ok}
                means = {v: float(np.mean(x)) for v, x in per.items()}
                # P@1% is discrete and sits at the ceiling, so per-checkpoint MEANS carry the
                # spread; medians are kept for completeness.
                out[ds].setdefault(m, {})[k] = {
                    "per_checkpoint_mean": means, "min": min(means.values()), "max": max(means.values()),
                    "per_checkpoint_median": {v: float(np.median(x)) for v, x in per.items()}}
        for k in ("routing_share", "concentration_top1"):
            vals = {v: float(np.median([r[k] for r in runs[(ds, v, "main")]["records"]])) for v in avail}
            out[ds][k] = {"per_checkpoint_median": vals, "min": min(vals.values()), "max": max(vals.values())}
        reb = {v: float(np.median([r["deletion"]["exact"]["rebound"] for r in runs[(ds, v, "main")]["records"]]))
               for v in avail}
        out[ds]["exact_deletion_rebound"] = {"per_checkpoint_median": reb, "min": min(reb.values()),
                                             "max": max(reb.values())}
    return out


def describe_finite(values, strata, with_ci=True):
    v, s = np.asarray(values, float), np.asarray(strata)
    ok = np.isfinite(v)
    return describe(v[ok], s[ok], with_ci) if ok.any() else {"n": 0}


def additivity_run(run, curves=None):
    """Group deletion against the sum of single effects (PROTOCOL.md, "Group deletion against additivity"). The
    sensitivity tolerances (factors other than 1) are summarised without CIs. A share of
    images leaves out images whose value is undefined, like the value itself. `curves`, the
    grid curves stored with the run, adds the direction of the vector sum under fixed couplings."""
    if run["provenance"].get("limit"):
        raise ValueError("additivity run made with --limit (debug run); not summarised")
    recs = run["records"]
    strata = [r["label"] for r in recs]
    tolerance = run["provenance"].get("tolerance")
    own_tau_c = run["calibration"]["tau_c"]
    tau_c = tolerance["tau_c"] if tolerance else own_tau_c
    get = lambda f: [f(r) for r in recs]
    above = lambda vals, tol: [float(v > tol) if np.isfinite(v) else np.nan for v in vals]
    grid_rebound = get(lambda r: r["grid"]["route"]["rebound"])
    budget = get(lambda r: r["rebound_budget"])
    out = {"n_images": len(recs), "n_correct": int(sum(r["correct"] for r in recs)),
           "calibration": run["calibration"], **({"tolerance": tolerance} if tolerance else {}),
           "n_zero_effects": int(sum(r["n_zero"] for r in recs)),
           "max_abs_phi0_route_minus_frozen": float(max(abs(r["phi0"] - r["phi0_frozen"]) for r in recs)),
           "flip_at_pre_kmin": describe(get(lambda r: float(r["flip_at_pre_kmin"])), strata),
           "cos_route_at_pre_kmin": describe_finite(get(lambda r: r["cos_route_at_pre_kmin"]), strata),
           "has_k_floor": describe(get(lambda r: float(r["k_floor"] is not None)), strata),
           "rebound_budget": describe(budget, strata),
           "grid_rebound_above_budget": describe_finite(
               [float(g > b + own_tau_c) for g, b in zip(grid_rebound, budget)], strata),
           "grid": {c: {k: describe(get(lambda r: r["grid"][c][k]), strata) for k in ("min", "argmin_frac", "rebound")}
                    for c in ("route", "frozen", "frozen_own")},
           "points": {p: {k: describe_finite(get(lambda r: r["points"][p][k]), strata)
                          for k in ("k", "I_R", "I_F", "R", "route_share", "cos_frozen")}
                      for p in recs[0]["points"]},
           "by_tau": {}}
    for f in P.ADDITIVITY_TOL_SENSITIVITY:
        t = lambda r: r["by_tau"][str(f)]
        w = f == 1.0
        frac = lambda key: describe_finite(
            get(lambda r: (np.nan if t(r)[key] is None else t(r)[key]) / r["N"]), strata, w)
        rise = {k: get(lambda r: t(r)[k]) for k in ("pre_rise", "frozen_pre_rise", "frozen_own_pre_rise")}
        out["by_tau"][str(f)] = {
            "tau_c": f * tau_c,
            **{f"{k}_frac": frac(k) for k in ("kplus", "kminus", "n_null", "pre_kmin", "frozen_prefix",
                                              "frozen_own_kplus")},
            "pre_kmin_over_kplus": describe_finite(get(lambda r: t(r)["pre_kmin"] / t(r)["kplus"]
                                                       if t(r)["kplus"] else np.nan), strata, w),
            **{k: describe_finite(v, strata, w) for k, v in rise.items()},
            **{f"{k}_above_tol": describe_finite(above(v, f * tau_c), strata, w) for k, v in rise.items()}}
    by_correct = defaultdict(lambda: defaultdict(list))
    for r in recs:
        g = by_correct["correct" if r["correct"] else "incorrect"]
        g["pre_rise"].append(r["by_tau"]["1.0"]["pre_rise"])
        g["grid_rebound"].append(r["grid"]["route"]["rebound"])
    out["by_correctness"] = {c: {k: {"median": float(np.nanmedian(v)), "n": int(np.isfinite(v).sum())}
                                 for k, v in g.items()}
                             for c, g in by_correct.items()}
    length = get(lambda r: r["by_tau"]["1.0"]["pre_min"] * r["phi0"])
    out["length_at_pre_kmin"] = {**describe_finite(length, strata, False), **low(length)}
    if curves is not None:
        names, part = list(curves["names"]), curves["grid"] < recs[0]["N"]
        phi, cos = (curves["curves"][:, names.index(k)][:, part].astype(float) for k in ("frozen", "frozen_cos_s"))
        rows, i_min = np.arange(len(recs)), phi.argmin(axis=1)
        i_peak = np.where(np.arange(phi.shape[1])[None, :] >= i_min[:, None], phi, -np.inf).argmax(axis=1)
        at = {"minimum": cos[rows, i_min], "peak": cos[rows, i_peak], "last": cos[:, -1],
              "kplus": np.array(get(lambda r: r["points"]["kplus"]["cos_frozen"]))}
        out["frozen_direction"] = {"cos": {k: {**describe_finite(v, strata, False), "max": float(np.max(v))}
                                           for k, v in at.items()},
                                   "negative": {k: share(v < 0, strata, False) for k, v in at.items()}}
    return out


def stored_curves(path, run, inputs):
    """The grid curves written with an additivity run, checked against its images."""
    q = path.with_name(path.stem + "_curves.npz")
    z = np.load(q)
    if z["idx"].tolist() != run["provenance"]["indices"]:
        raise ValueError(f"{q.name} does not cover the images of {path.name}")
    inputs[f"additivity_curves/{path.stem}"] = md5(q)
    return z


def margin_run(run):
    """Length against margin (experiments/run_margin.py), one checkpoint."""
    recs = run["records"]
    strata = [r["label"] for r in recs]
    get = lambda f: [f(r) for r in recs]
    ex = np.concatenate([r["top_set_pairs"]["exact"] for r in recs])
    ta = np.concatenate([r["top_set_pairs"]["taylor"] for r in recs])
    ratio = np.where(ex > 0, ta / np.where(ex > 0, ex, 1), np.nan)
    far = (ex <= 0) | (ta <= 0) | (ratio > P.FAR_FACTOR) | (ratio < 1 / P.FAR_FACTOR)
    return {"n_images": len(recs),
            "taylor_margin_p1": describe(get(lambda r: r["taylor_margin_vs_exact_margin"]["p1"]), strata),
            "taylor_margin_tau": describe(get(lambda r: r["taylor_margin_vs_exact_margin"]["tau"]), strata),
            "length_margin_overlap": describe(get(lambda r: r["exact_length_vs_exact_margin"]["overlap_top1"]),
                                              strata),
            "length_margin_tau": describe(get(lambda r: r["exact_length_vs_exact_margin"]["tau"]), strata),
            "taylor_length_vs_margin_p1": describe(get(lambda r: r["taylor_length_vs_exact_margin"]["p1"]), strata),
            "share_runner_up_changes": describe(get(lambda r: r["share_runner_up_changes"]), strata),
            "share_prediction_changes": describe(get(lambda r: r["share_prediction_changes"]), strata),
            "matches_stored_taylor_p1": float(np.mean(get(lambda r: r["matches_stored_taylor_p1"]))),
            "top_set_ratio": {"n_pairs": int(len(ex)), "share_far": float(far.mean()),
                              "quantiles": {str(q): float(np.nanquantile(ratio, q))
                                            for q in (0.05, 0.25, 0.5, 0.75, 0.95)}}}


def margin_summary():
    """results/summary_margin.json from results/margin/*.json."""
    out, inputs = {}, {}
    for ds in DATASETS:
        for v in VARIANTS:
            p = RESULTS / "margin" / f"{ds}_{v}_main.json"
            if p.exists():
                run = json.loads(p.read_text())
                if run["provenance"].get("limit"):
                    raise ValueError(f"{p.name} was made with --limit (debug run); not summarised")
                out[f"{ds}/{v}"] = margin_run(run)
                inputs[f"{ds}/{v}"] = md5(p)
    if out:
        dest = RESULTS / "summary_margin.json"
        dest.write_text(json.dumps({"runs": out, "provenance": provenance(inputs=inputs)}, indent=1))
        print(f"wrote {dest}  ({len(out)} runs)")


def share(flags, strata, with_ci=True):
    """Share of images for a 0/1 indicator (NaN = undefined for that image), with the count."""
    v, s = np.asarray(flags, float), np.asarray(strata)
    ok = np.isfinite(v)
    if not ok.any():
        return {"n": 0}
    d = {"n": int(ok.sum()), "count": int(v[ok].sum()), "mean": float(v[ok].mean())}
    if with_ci:
        _, d["mean_ci"], d["mean_ci_method"] = ci(v[ok], s[ok], stat=np.mean)
    return d


def middle(values, strata, with_ci=True):
    v, s = np.asarray(values, float), np.asarray(strata)
    ok = np.isfinite(v)
    if not ok.any():
        return {"n": 0}
    d = {"n": int(ok.sum()), "median": float(np.median(v[ok])),
         "q25": float(np.quantile(v[ok], 0.25)), "q75": float(np.quantile(v[ok], 0.75))}
    if with_ci:
        _, d["median_ci"], d["ci_method"] = ci(v[ok], s[ok])
    return d


def low(values):
    """Smallest value and 1% quantile."""
    v = np.asarray(values, float)
    return {"min": float(v.min()), "p01": float(np.quantile(v, 0.01))} if v.size else {}


def class_readings(lengths, pred0, label):
    """From class-capsule lengths [n, ..., K]: the length of the originally predicted class, its
    margin over the longest other class, the longest length, the predicted class (the original
    one unless another capsule is strictly longer) and whether that class is the true label."""
    shape = (len(pred0),) + (1,) * (lengths.ndim - 1)
    j = pred0.reshape(shape)
    orig = np.take_along_axis(lengths, j, axis=-1)[..., 0]
    others = lengths.copy()
    np.put_along_axis(others, j, -np.inf, axis=-1)
    margin = orig - others.max(axis=-1)
    pred = np.where(margin >= 0, j[..., 0], others.argmax(axis=-1))
    return {"orig": orig, "margin": margin, "top": lengths.max(axis=-1), "pred": pred,
            "flipped": margin < 0, "tie": margin == 0, "correct": pred == label.reshape(shape[:-1]),
            "runner_up": others.argmax(axis=-1)}


def outcomes_ranking(lengths, cosine, ks, pred0, label, extra, with_ci=True):
    """One ranking of one run. lengths [n, S, K] and cosine [n, S] on the grid ks; `extra` maps
    the name of a per-image removal count to (k [n], lengths [n, K], cosine [n])."""
    N = int(ks[-1])
    part = ks < N                                   # every capsule removed: no prediction, no direction
    ks, lengths, cosine = ks[part], lengths[:, part], cosine[:, part]
    n, S = cosine.shape
    rows, strata = np.arange(n), label
    g = class_readings(lengths, pred0, label)
    y = g["orig"] / np.maximum(g["orig"][:, :1], 1e-12)

    def point(flipped, correct, margin, top, cos, length, k=None, sel=slice(None), ci_=with_ci):
        d = {"prediction_changed": share(flipped[sel], strata[sel], ci_),
             "correct": share(correct[sel], strata[sel], ci_),
             "margin": middle(margin[sel], strata[sel], ci_), "longest": middle(top[sel], strata[sel], ci_),
             "cosine": middle(cos[sel], strata[sel], ci_),
             "length": {**middle(length[sel], strata[sel], ci_), **low(length[sel])},
             "cosine_negative": share(cos[sel] < 0, strata[sel], False)}
        if k is not None:
            d["position"] = middle(np.asarray(k)[sel] / N, strata[sel], False)
        return d

    def at_columns(cols, sel=slice(None), ci_=with_ci, position=False):
        cols = np.broadcast_to(cols, (n,))
        return point(g["flipped"][rows, cols], g["correct"][rows, cols], g["margin"][rows, cols],
                     g["top"][rows, cols], cosine[rows, cols], g["orig"][rows, cols],
                     ks[cols] if position else None, sel, ci_)

    def at_extra(name, sel=slice(None), ci_=with_ci):
        k, L, c = extra[name]
        e = class_readings(L, pred0, label)
        return point(e["flipped"], e["correct"], e["margin"], e["top"], c, e["orig"], k, sel, ci_)

    fixed = {"intact": 0, **{f"b{int(round(b * 100))}": int(np.searchsorted(ks, max(1, int(round(b * N)))))
                             for b in P.BUDGETS}, "last": S - 1}
    i_min = y.argmin(axis=1)
    after = np.where(np.arange(S)[None, :] >= i_min[:, None], y, -np.inf)
    i_peak = after.argmax(axis=1)
    extremes = {"minimum": i_min, "peak": i_peak}

    left = g["flipped"].any(axis=1)
    first = g["flipped"].argmax(axis=1)
    later = np.arange(S)[None, :] > first[:, None]
    returned = left & (~g["flipped"] & later).any(axis=1)
    takeover = g["pred"][rows, first]
    wrong0 = pred0 != label
    nan_unless = lambda flag, cond: np.where(cond, flag.astype(float), np.nan)
    paths = {"left_original": share(left, strata, with_ci),
             "returned": share(returned, strata, with_ci),
             "returned_among_left": share(nan_unless(returned, left), strata, False),
             "original_at_last": share(~g["flipped"][:, -1], strata, False),
             "distinct_classes": {str(c): int(m) for c, m in zip(*np.unique(
                 [len(set(p)) for p in g["pred"]], return_counts=True))},
             "takeover_is_intact_runner_up": share(nan_unless(takeover == g["runner_up"][:, 0], left), strata, False),
             "takeover_is_true_label": share(nan_unless(takeover == label, left & wrong0), strata, False),
             "tied_points": int(g["tie"][:, 1:].sum()),
             "rebound": middle(y[rows, i_peak] - y[rows, i_min], strata, False)}

    if "kplus" in extra:
        kplus = extra["kplus"][0]
        ek = class_readings(extra["kplus"][1], pred0, label)
        within = ks[None, :] <= kplus[:, None]
        y_in = np.where(within, y, np.inf)
        i_min_in = y_in.argmin(axis=1)
        after_in = np.where(within & (np.arange(S)[None, :] >= i_min_in[:, None]), y, -np.inf)
        extremes["minimum_within_kplus"] = i_min_in
        extremes["peak_within_kplus"] = after_in.argmax(axis=1)
        left_grid = (g["flipped"] & within).any(axis=1)
        first_in = (g["flipped"] & within).argmax(axis=1)
        later_in = within & (np.arange(S)[None, :] > first_in[:, None])
        left_in = left_grid | ek["flipped"]
        back_in = left_grid & ((~g["flipped"] & later_in).any(axis=1) | ~ek["flipped"])
        rebounds = y[rows, i_peak] > y[rows, i_min]
        paths.update(peak_after_kplus=share(nan_unless(ks[i_peak] > kplus, rebounds), strata, False),
                     left_original_within_kplus=share(left_in, strata, with_ci),
                     returned_within_kplus=share(back_in, strata, with_ci),
                     returned_within_kplus_among_left=share(nan_unless(back_in, left_in), strata, False))

    def points(sel=slice(None), ci_=with_ci):
        d = {name: at_columns(c, sel, ci_) for name, c in fixed.items()}
        d.update({name: at_extra(name, sel, ci_) for name in extra})
        d.update({name: at_columns(c, sel, ci_, position=True) for name, c in extremes.items()})
        return d

    med = lambda a: np.median(a, axis=0).tolist()
    out = {"fixed_points": list(fixed) + [e for e in extra if e == "kplus"],
           "extremes": list(extremes) + [e for e in extra if e != "kplus"],
           "points": points(), "paths": paths,
           "curve": {"k": ks.tolist(), "original_class": (1 - g["flipped"].mean(axis=0)).tolist(),
                     "correct": g["correct"].mean(axis=0).tolist(), "margin": med(g["margin"]),
                     "margin_q25": np.quantile(g["margin"], 0.25, axis=0).tolist(),
                     "margin_q75": np.quantile(g["margin"], 0.75, axis=0).tolist(),
                     "longest": med(g["top"]), "cosine": med(cosine), "kept": med(y)},
           "by_correctness": {}}
    for name, sel in (("correct", ~wrong0), ("incorrect", wrong0)):
        if sel.any():
            out["by_correctness"][name] = {"n": int(sel.sum()), "points": points(sel, False)}
    return out


def outcomes_run(stem):
    """Classification during group deletion (experiments/run_outcomes.py), one run and image set."""
    meta = json.loads(stem.with_suffix(".json").read_text())
    if meta["provenance"].get("limit"):
        raise ValueError(f"{stem.name} was made with --limit (debug run); not summarised")
    if not checks_pass(meta["checks"]):
        raise ValueError(f"{stem.name} disagrees with the stored results; not summarised")
    z = np.load(stem.with_suffix(".npz"))
    pred0, label, ks = z["pred"].astype(int), z["label"].astype(int), z["grid"]
    out = {"n_images": int(len(pred0)), "n_correct_intact": int((pred0 == label).sum()),
           "checks": meta["checks"], "rankings": {}}
    for r, name in enumerate(z["rankings"]):
        extra = {}
        if r == 0:
            extra["kplus"] = (z["kplus"], z["lengths_kplus"], z["cosine_kplus"])
            if "pre_kmin" in z.files:
                extra["pre_kmin"] = (z["pre_kmin"], z["lengths_pre_kmin"], z["cosine_pre_kmin"])
        out["rankings"][str(name)] = outcomes_ranking(z["lengths"][:, r], z["cosine"][:, r], ks, pred0, label, extra)
    return out


def outcomes_summary():
    """results/summary_outcomes.json from results/outcomes/."""
    out, inputs = {}, {}
    for ds in DATASETS:
        for v in VARIANTS:
            for s in ("main", "misclassified", "additivity"):
                stem = RESULTS / "outcomes" / f"{ds}_{v}_{s}"
                if stem.with_suffix(".npz").exists():
                    out[f"{ds}/{v}/{s}"] = outcomes_run(stem)
                    inputs[f"{ds}/{v}/{s}"] = [md5(stem.with_suffix(".npz")), md5(stem.with_suffix(".json"))]
                    print(f"  {ds}/{v}/{s}", flush=True)
    if out:
        dest = RESULTS / "summary_outcomes.json"
        dest.write_text(json.dumps({"runs": out, "provenance": provenance(inputs=inputs)}, indent=1))
        print(f"wrote {dest}  ({len(out)} runs)")


def aggregation_run(stem, tau_c):
    """Group deletion from vector aggregation to routing (experiments/run_aggregation.py), one dataset."""
    meta = json.loads(stem.with_suffix(".json").read_text())
    if meta["provenance"].get("limit"):
        raise ValueError(f"{stem.name} was made with --limit (debug run); not summarised")
    if not aggregation_checks_pass(meta["checks"]):
        raise ValueError(f"{stem.name} disagrees with the stored results; not summarised")
    z = np.load(stem.with_suffix(".npz"))
    names, ks, strata = list(z["names"]), z["grid"], z["label"]
    N, n = int(ks[-1]), len(strata)
    rows = np.arange(n)
    curve = lambda name: z["curves"][:, names.index(name)].astype(float)
    at_kplus = lambda name: z["at_kplus"][:, names.index(name)].astype(float)
    part = ks < N

    def readings(name, cosine=None):
        y = curve(name)[:, part]
        i_min = y.argmin(axis=1)
        after = np.where(np.arange(y.shape[1])[None, :] >= i_min[:, None], y, -np.inf)
        d = {"min": y[rows, i_min], "argmin_frac": ks[part][i_min] / N, "rebound": after.max(axis=1) - y[rows, i_min],
             "at_kplus": at_kplus(name)}
        if cosine:
            d["cos_at_min"] = curve(cosine)[:, part][rows, i_min]
            d["cos_at_kplus"] = at_kplus(cosine)
        return d

    per = {"projection": readings("projection"), "sum": readings("sum", "sum_cos"),
           "fixed": readings("fixed", "sum_cos"), "routed": readings("routed", "routed_cos"),
           "uniform_sum": readings("uniform_sum", "uniform_cos"), "uniform": readings("uniform", "uniform_cos"),
           "one_update": readings("one_update", "one_update_cos")}
    out = {"n_images": n, "checks": meta["checks"], "calibration_uniform": meta["calibration_uniform"],
           "kplus_frac": describe(z["kplus"] / N, strata, False), "variants": {}, "own_order": {}}
    for name, d in per.items():
        v = {k: describe_finite(x, strata, k in ("min", "rebound")) for k, x in d.items()}
        if name != "routed":
            ratio = d["rebound"] / per["routed"]["rebound"]
            v["rebound_over_routed"] = {**describe_finite(ratio, strata),
                                        "p95": float(np.nanquantile(ratio, 0.95)),
                                        "share_above_one": share(d["rebound"] > per["routed"]["rebound"], strata, False)}
            v["min_minus_routed"] = describe_finite(d["min"] - per["routed"]["min"], strata)
        out["variants"][name] = v
    out["variants"]["projection"]["changes_sign"] = share(z["projection_min"] < 0, strata)
    out["variants"]["projection"]["negative_at_kplus"] = share(at_kplus("projection") < 0, strata)

    def rise_to_kplus(name):
        y = np.column_stack([curve(name), at_kplus(name)])
        inside = np.column_stack([(ks[None, :] >= 1) & (ks[None, :] <= z["kplus"][:, None]), np.ones(n, bool)])
        low = np.minimum.accumulate(np.where(inside, y, np.inf), axis=1)
        return np.where(inside, y - low, -np.inf).max(axis=1)

    tau_uniform = meta["calibration_uniform"]["tau_c"]
    for name, d in per.items():
        tol = tau_uniform if name.startswith("uniform") else tau_c
        rise = rise_to_kplus(name)
        out["variants"][name].update(
            rise_to_kplus=describe_finite(rise, strata), rise_to_kplus_above_tol=share(rise > tol, strata),
            rebound_above_tol=share(d["rebound"] > tol, strata))

    norm0 = z["norm0"].astype(float)
    out["variants"]["sum"]["norm"] = {
        "intact": describe(norm0, strata, False),
        **{k: describe_finite(per["sum"][k] * norm0, strata, False) for k in ("min", "at_kplus")},
        "smallest": float(min((per["sum"]["min"] * norm0).min(), (per["sum"]["at_kplus"] * norm0).min()))}
    intact = {"routed": z["phi0"], "fixed": z["phi0_fixed"], "uniform": z["phi0_uniform"],
              "one_update": z["phi0_one_update"]}
    for name, phi0 in intact.items():
        v = out["variants"][name]
        v["intact_length"] = describe(phi0, strata)
        v["length"] = {k: describe_finite(per[name][k] * phi0, strata) for k in ("min", "rebound", "at_kplus")}
        if name != "routed":
            ratio = per[name]["rebound"] * phi0 / (per["routed"]["rebound"] * intact["routed"])
            v["length"]["rebound_over_routed"] = {
                **describe_finite(ratio, strata),
                "share_above_one": share(per[name]["rebound"] * phi0 > per["routed"]["rebound"] * intact["routed"],
                                         strata, False)}
            v["length"]["min_minus_routed"] = describe_finite(
                per[name]["min"] * phi0 - per["routed"]["min"] * intact["routed"], strata)

    def band(y):
        q25, q50, q75 = np.quantile(y[:, part], [0.25, 0.5, 0.75], axis=0)
        return {"median": q50.tolist(), "q25": q25.tolist(), "q75": q75.tolist()}

    out["curves"] = {"k": ks[part].tolist(),
                     "relative": {name: band(curve(name)) for name in ("projection", "sum", "fixed", "routed")},
                     "length": {name: band(curve(name) * phi0[:, None]) for name, phi0 in intact.items()}}
    for name in ("uniform", "one_update"):
        out["variants"][name]["same_prediction"] = share(z[f"pred_{name}"] == z["pred"], strata)
    out["variants"]["uniform"]["rise_before_kplus"] = describe_finite(z["uniform_rise_before_kplus"], strata)

    for name, tol in (("fixed", tau_c), ("uniform", meta["calibration_uniform"]["tau_c"])):
        own = readings(f"{name}_own")
        out["own_order"][name] = {"tau_c": tol, "by_tau": {}, "rebound_above_budget": share(
            own["rebound"] > z[f"{name}_budget"] + tol, strata)}
        for f_i, f in enumerate(z["tolerance_factors"]):
            rise, w = z[f"{name}_own_rise"][:, f_i], f == 1.0
            out["own_order"][name]["by_tau"][str(float(f))] = {
                "kplus_frac": describe(z[f"{name}_own_kplus"][:, f_i] / N, strata, False),
                "rise": describe_finite(rise, strata, w),
                "rise_above_tol": share(np.where(np.isfinite(rise), rise > f * tol, np.nan), strata, w)}
    return out


def aggregation_summary():
    """results/summary_aggregation.json from results/aggregation/."""
    out, inputs = {}, {}
    for ds in DATASETS:
        ref = P.REFERENCE_VARIANT[ds]
        stem = RESULTS / "aggregation" / f"{ds}_{ref}"
        if stem.with_suffix(".npz").exists():
            additivity = RESULTS / "additivity" / f"{ds}_{ref}_additivity.json"
            out[ds] = aggregation_run(stem, json.loads(additivity.read_text())["calibration"]["tau_c"])
            inputs[ds] = [md5(stem.with_suffix(".npz")), md5(stem.with_suffix(".json")), md5(additivity)]
            print(f"  {ds}", flush=True)
    if out:
        dest = RESULTS / "summary_aggregation.json"
        dest.write_text(json.dumps({"datasets": out, "provenance": provenance(inputs=inputs)}, indent=1))
        print(f"wrote {dest}  ({len(out)} datasets)")


def main():
    if "--margin" in sys.argv[1:]:
        margin_summary()
        return
    if "--outcomes" in sys.argv[1:]:
        outcomes_summary()
        return
    if "--aggregation" in sys.argv[1:]:
        aggregation_summary()
        return
    runs = {}
    for ds in DATASETS:
        for v in VARIANTS:
            for s in ("main", "misclassified"):
                r = load(ds, v, s)
                if r is not None:
                    runs[(ds, v, s)] = r
    summary = {"runs": {f"{d}/{v}/{s}": {"provenance": {k: r["provenance"][k] for k in
                                                         ("checkpoint", "checkpoint_md5", "n_images",
                                                          "test_accuracy_full", "timestamp")},
                                          **per_run(r)}
                        for (d, v, s), r in runs.items()},
               "confirmatory": confirmatory(runs),
               "robustness": robustness(runs),
               "settings": {"n_boot": N_BOOT, "seed": SEED, "ci_level": P.CI_LEVEL,
                            "ci": f"class-stratified bootstrap; percentile, BCa if |skew| > {P.BCA_SKEW_THRESHOLD}",
                            "alpha": P.ALPHA},
               "provenance": provenance(inputs={f"{d}/{v}/{s}": md5(RESULTS / "fidelity" / f"{d}_{v}_{s}.json")
                                                for (d, v, s) in runs})}
    additivity, additivity_runs, additivity_reference_tolerance = {}, {}, {}
    for ds in DATASETS:
        p = RESULTS / "additivity" / f"{ds}_{P.REFERENCE_VARIANT[ds]}_additivity.json"
        if p.exists():
            reference = json.loads(p.read_text())
            additivity[ds] = additivity_run(reference, stored_curves(p, reference, summary["provenance"]["inputs"]))
            summary["provenance"]["inputs"][f"additivity/{ds}"] = md5(p)
            for v in VARIANTS:
                p = RESULTS / "additivity" / f"{ds}_{v}_additivity.json"
                if v != P.REFERENCE_VARIANT[ds] and p.exists():
                    run = json.loads(p.read_text())
                    prov = run["provenance"]
                    if prov["variant"] != v or prov["indices"] != reference["provenance"]["indices"]:
                        raise ValueError(f"{p.name} does not cover the images of the reference run")
                    additivity_runs[f"{ds}/{v}"] = additivity_run(
                        run, stored_curves(p, run, summary["provenance"]["inputs"]))
                    summary["provenance"]["inputs"][f"additivity/{ds}/{v}"] = md5(p)
                    q = p.with_name(f"{ds}_{v}_additivity_reference_tolerance.json")
                    if q.exists():
                        common = json.loads(q.read_text())
                        tol, cal = common["provenance"]["tolerance"], reference["calibration"]
                        if (any(common["provenance"][k] != prov[k] for k in ("variant", "indices", "checkpoint_md5"))
                                or common["calibration"] != run["calibration"]
                                or (tol["variant"], tol["tau"], tol["tau_c"], tol["md5"])
                                != (P.REFERENCE_VARIANT[ds], cal["tau"], cal["tau_c"],
                                    summary["provenance"]["inputs"][f"additivity/{ds}"])):
                            raise ValueError(f"{q.name} does not match {p.name} and the reference result")
                        additivity_reference_tolerance[f"{ds}/{v}"] = additivity_run(common)
                        summary["provenance"]["inputs"][f"additivity_reference_tolerance/{ds}/{v}"] = md5(q)
    if additivity:
        summary["additivity"] = additivity
    if additivity_runs:
        summary["additivity_runs"] = additivity_runs
    if additivity_reference_tolerance:
        summary["additivity_reference_tolerance"] = additivity_reference_tolerance
    summary["settings"]["family"] = f"{len(summary['confirmatory'])} tests, Holm"
    out = RESULTS / "summary.json"
    out.write_text(json.dumps(summary, indent=1))
    print(f"wrote {out}  ({len(runs)} runs)")
    for r in summary["confirmatory"]:
        print(f"  {r['hypothesis']} {r['dataset']:13s} {r['comparison']:24s} Δ̄P@1% = {r['mean_diff']:+.3f} "
              f"[{r['mean_diff_ci'][0]:+.3f}, {r['mean_diff_ci'][1]:+.3f}]  r_rb = {r['rank_biserial']:+.2f}  "
              f"Holm p = {r['holm_p']:.2g}")
    margin_summary()
    outcomes_summary()
    aggregation_summary()


if __name__ == "__main__":
    main()
