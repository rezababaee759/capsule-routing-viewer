#!/usr/bin/env python3
"""
Every number printed in the manuscript, generated from the repository's artifacts.

Writes
  paper/minor_revision/generated/numbers.json  every key -> {value, text, source, path, note}
  paper/minor_revision/generated/numbers.tex   \\V{key} definitions of the keys that the LaTeX files
                                         beside it use (an undefined key is a LaTeX error)

Each entry records the file it was read from and the path inside it, so any value in
the PDF can be traced back without reading this script. Nothing here is typed by
hand except formatting choices.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from explorer import protocol as P                                           # noqa: E402
from explorer import attribution as AT                                       # noqa: E402
from explorer.registry import DATASETS, LAMBDA, M_MINUS, M_PLUS, geometry_of  # noqa: E402
from training import train as TR                                             # noqa: E402

RES = ROOT / "results"
SUBMITTED = ROOT / "paper" / "submitted" / "generated" / "numbers.json"
OUT = ROOT / "paper" / "minor_revision" / "generated"
NUMBERS = {}


# ------------------------------------------------------------------ formatting
def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def dec(x, d=3):
    t = f"{x:.{d}f}"
    return t[1:] if t.startswith("-") and float(t) == 0 else t        # no "-0.000"


def signed(x, d=3):
    t = f"{x:+.{d}f}"
    return t[1:] if float(t) == 0 else t                              # no "+0.000" / "-0.000"


def intc(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


def sci(x, d=1):
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    if f"{m:.{d}f}" == "10." + "0" * d:
        m, e = 1.0, e + 1
    return f"{m:.{d}f}\\times10^{{{e}}}"


def ms(x):
    return f"{x:,.0f}".replace(",", "{,}") if x >= 10 else f"{x:.1f}"


def put(key, value, text, source, path="", note=""):
    if key in NUMBERS:
        raise KeyError(f"duplicate number key {key}")
    NUMBERS[key] = {"value": value if not isinstance(value, (np.floating, np.integer)) else value.item(),
                    "text": text, "source": str(source), "path": path, "note": note}


def get(d, path):
    for k in path.split("/"):
        d = d[k]
    return d


def load(rel):
    return json.loads((ROOT / rel).read_text())


# ------------------------------------------------------------------ protocol constants
def protocol_numbers():
    src = "explorer/protocol.py"
    put("prot.seed", P.SEED, str(P.SEED), src, "SEED")
    put("prot.nperclass", P.N_PER_CLASS, str(P.N_PER_CLASS), src, "N_PER_CLASS")
    put("prot.nmain", P.N_PER_CLASS * 10, str(P.N_PER_CLASS * 10), src, "N_PER_CLASS*10")
    put("prot.misclassmax", P.MISCLASSIFIED_MAX, str(P.MISCLASSIFIED_MAX), src, "MISCLASSIFIED_MAX")
    put("prot.pilotn", P.PILOT_N, str(P.PILOT_N), src, "PILOT_N")
    put("prot.topkA", P.TOPK_FRACS[0], pct(P.TOPK_FRACS[0], 0), src, "TOPK_FRACS[0]")
    put("prot.topkB", P.TOPK_FRACS[1], pct(P.TOPK_FRACS[1], 0), src, "TOPK_FRACS[1]")
    put("prot.topset", P.TOP_SET_FRAC, pct(P.TOP_SET_FRAC, 0), src, "TOP_SET_FRAC")
    for i, b in enumerate(P.BUDGETS):
        put(f"prot.budget{i + 1}", b, pct(b, 0), src, f"BUDGETS[{i}]")
    put("prot.curvesteps", P.CURVE_STEPS, str(P.CURVE_STEPS), src, "CURVE_STEPS")
    put("prot.nboot", P.N_BOOT, intc(P.N_BOOT), src, "N_BOOT")
    put("prot.cilevel", P.CI_LEVEL, pct(P.CI_LEVEL, 0), src, "CI_LEVEL")
    put("prot.bcaskew", P.BCA_SKEW_THRESHOLD, f"{P.BCA_SKEW_THRESHOLD:g}", src, "BCA_SKEW_THRESHOLD")
    put("prot.alpha", P.ALPHA, f"{P.ALPHA:g}", src, "ALPHA")
    put("prot.ntests", len(P.CONFIRMATORY) * len(P.DATASETS), str(len(P.CONFIRMATORY) * len(P.DATASETS)),
        src, "len(CONFIRMATORY)*len(DATASETS)")
    put("prot.ncheckpoints", len(P.VARIANTS), str(len(P.VARIANTS)), src, "len(VARIANTS)")
    put("prot.nseeds", len(P.SEED_VARIANTS), str(len(P.SEED_VARIANTS)), src, "len(SEED_VARIANTS)")
    seeds = [v.replace("seed", "") for v in P.SEED_VARIANTS]
    put("prot.trainseeds", seeds, ", ".join(seeds[:-1]) + " and " + seeds[-1], src, "SEED_VARIANTS")
    for key, v in (("prot.nseeds", len(P.SEED_VARIANTS)), ("prot.ndatasets", len(P.DATASETS)),
                   ("prot.ntests", len(P.CONFIRMATORY) * len(P.DATASETS))):
        put(key + ".word", v, WORDS[v], src, "number word for prose")
    put("prot.ndatasets", len(P.DATASETS), str(len(P.DATASETS)), src, "len(DATASETS)")
    put("prot.nmodels", len(P.DATASETS) * len(P.VARIANTS), str(len(P.DATASETS) * len(P.VARIANTS)), src,
        "len(DATASETS)*len(VARIANTS)")
    put("prot.nmodels.word", len(P.DATASETS) * len(P.VARIANTS), WORDS[len(P.DATASETS) * len(P.VARIANTS)], src,
        "the number of runs, as a word")
    put("prot.costreps", P.COST_REPS_GPU, str(P.COST_REPS_GPU), src, "COST_REPS_GPU")
    put("prot.costwarm", P.COST_WARMUP_GPU, str(P.COST_WARMUP_GPU), src, "COST_WARMUP_GPU")
    put("prot.costrepscpu", P.COST_REPS_CPU, str(P.COST_REPS_CPU), src, "COST_REPS_CPU")
    put("prot.costwarmcpu", P.COST_WARMUP_CPU, str(P.COST_WARMUP_CPU), src, "COST_WARMUP_CPU")
    put("prot.costrepsexactgpu", P.COST_REPS_EXACT_GPU, str(P.COST_REPS_EXACT_GPU), src, "COST_REPS_EXACT_GPU")
    put("prot.costrepsexactcpu", P.COST_REPS_EXACT_CPU, str(P.COST_REPS_EXACT_CPU), src, "COST_REPS_EXACT_CPU")
    put("prot.misseed", P.SEED + P.MISCLASSIFIED_SEED_OFFSET, str(P.SEED + P.MISCLASSIFIED_SEED_OFFSET), src,
        "SEED + MISCLASSIFIED_SEED_OFFSET")
    put("prot.interactivems", P.INTERACTIVE_MS, str(P.INTERACTIVE_MS), src, "INTERACTIVE_MS")
    for name, limit in zip(("instant", "flow", "attention"), P.RESPONSE_LIMITS_MS):
        put(f"prot.limit.{name}", limit / 1e3, f"{limit / 1e3:g}", src, f"RESPONSE_LIMITS_MS ({name}), in seconds")
    put("prot.costimages", P.COST_IMAGES, str(P.COST_IMAGES), src, "COST_IMAGES")
    put("prot.costappwarm.word", P.COST_APP_WARMUP, WORDS[P.COST_APP_WARMUP], src, "COST_APP_WARMUP")
    put("prot.costfirstloads.word", P.COST_FIRST_LOADS, WORDS[P.COST_FIRST_LOADS], src, "COST_FIRST_LOADS")
    put("prot.browseridle", P.COST_BROWSER_IDLE_MS / 1e3, f"{P.COST_BROWSER_IDLE_MS / 1e3:g}", src,
        "COST_BROWSER_IDLE_MS, in seconds")
    put("prot.routemin", P.ROUTE_DRAW_MIN, f"{P.ROUTE_DRAW_MIN:g}", src, "ROUTE_DRAW_MIN")
    put("prot.figcurves", P.FIG_CURVES_PER_CLASS * 10, str(P.FIG_CURVES_PER_CLASS * 10), src,
        "FIG_CURVES_PER_CLASS*10")
    put("prot.figcurvesper", P.FIG_CURVES_PER_CLASS, str(P.FIG_CURVES_PER_CLASS), src, "FIG_CURVES_PER_CLASS")
    put("prot.figmagper", P.FIG_MAGNITUDE_PER_CLASS, str(P.FIG_MAGNITUDE_PER_CLASS), src, "FIG_MAGNITUDE_PER_CLASS")
    put("prot.figmag", P.FIG_MAGNITUDE_PER_CLASS * 10, str(P.FIG_MAGNITUDE_PER_CLASS * 10), src,
        "FIG_MAGNITUDE_PER_CLASS*10")
    put("mag.farfactor", P.FAR_FACTOR, f"{P.FAR_FACTOR:g}", src, "FAR_FACTOR")
    put("prot.addtolfactor", P.ADDITIVITY_TOL_FACTOR, f"{P.ADDITIVITY_TOL_FACTOR:g}", src, "ADDITIVITY_TOL_FACTOR")
    put("prot.addtolq", P.ADDITIVITY_TOL_QUANTILE, pct(P.ADDITIVITY_TOL_QUANTILE), src, "ADDITIVITY_TOL_QUANTILE")
    lo, hi = min(P.ADDITIVITY_TOL_SENSITIVITY), max(P.ADDITIVITY_TOL_SENSITIVITY)
    put("prot.addsenslo", lo, f"{lo:g}", src, "min(ADDITIVITY_TOL_SENSITIVITY)")
    put("prot.addsenshi", hi, f"{hi:g}", src, "max(ADDITIVITY_TOL_SENSITIVITY)")


# ------------------------------------------------------------------ architecture, read from the models
def architecture_numbers():
    src = "explorer/registry.py"
    for k, v in (("mplus", M_PLUS), ("mminus", M_MINUS), ("lambda", LAMBDA)):
        put(f"train.{k}", v, f"{v:g}", src, "margin-loss constants used in training")
    src = "training/train.py"
    for k, name in (("epochs", "EPOCHS"), ("lr", "LEARNING_RATE"), ("batch", "BATCH_SIZE"),
                    ("clip", "GRAD_CLIP_NORM"), ("recon", "RECON_WEIGHT"),
                    ("croppad", "CROP_PADDING"), ("plateau.factor", "PLATEAU_FACTOR"),
                    ("plateau.patience", "PLATEAU_PATIENCE")):
        v = getattr(TR, name)
        put(f"train.{k}", v, f"{v:g}", src, name)
    for key, spec in DATASETS.items():
        model = spec.build_model(torch.device("cpu"))
        geo = geometry_of(model)
        src = f"models/{spec.checkpoint().name} + explorer/registry.py"
        W = model.digits.routing_module.W
        K, dv, dp = W.shape[1], W.shape[3], W.shape[4]
        put(f"arch.{key}.N", geo.N, intc(geo.N), src, "geometry_of(model).N")
        put(f"arch.{key}.G", geo.G, str(geo.G), src, "geometry_of(model).G")
        put(f"arch.{key}.T", geo.T, str(geo.T), src, "geometry_of(model).T")
        kA = max(1, int(np.ceil(P.TOPK_FRACS[0] * geo.N)))         # as in run_fidelity.topk
        ks = np.unique(np.concatenate([AT.budgets(geo.N, P.CURVE_STEPS),   # as in run_fidelity.deletion_curves
                                       [max(1, int(round(b * geo.N))) for b in P.BUDGETS]]))
        last = ks[ks < geo.N][-1] / geo.N
        put(f"arch.{key}.lastbudget", last, pct(last, 1), "explorer/attribution.py + explorer/protocol.py",
            "largest partial deletion budget k < N of the deletion grid, as a share of N")
        put(f"arch.{key}.kA", kA, str(kA), src, "ceil(TOPK_FRACS[0] * N)")
        put(f"arch.{key}.img", geo.img_size, str(geo.img_size), src, "model.img_width")
        put(f"arch.{key}.cin", spec.in_channels, str(spec.in_channels), src, "conv1.in_channels")
        put(f"arch.{key}.params", sum(p.numel() for p in model.parameters()),
            intc(sum(p.numel() for p in model.parameters())), src, "sum(p.numel())")
        put(f"arch.{key}.ntest", len(spec.dataset()), intc(len(spec.dataset())), "torchvision test split",
            "len(dataset(train=False))")
        if key == "mnist":
            put("arch.K", K, str(K), src, "W.shape[1]")
            put("arch.dv", dv, str(dv), src, "W.shape[3]")
            put("arch.dp", dp, str(dp), src, "W.shape[4]")
            put("arch.iters", model.digits.routing_module.routing_iters,
                str(model.digits.routing_module.routing_iters), src, "routing_module.routing_iters")
            put("arch.iters.word", model.digits.routing_module.routing_iters,
                WORDS[model.digits.routing_module.routing_iters], src, "number word for prose")
            k1 = model.conv1.kernel_size[0]
            k2, s2 = model.primary.conv.kernel_size[0], model.primary.conv.stride[0]
            rf = k1 + (k2 - 1) * model.conv1.stride[0]
            put("arch.k1", k1, str(k1), src, "conv1.kernel_size")
            put("arch.k2", k2, str(k2), src, "primary.conv.kernel_size")
            put("arch.s2", s2, str(s2), src, "primary.conv.stride")
            put("arch.s1", model.conv1.stride[0], str(model.conv1.stride[0]), src, "conv1.stride")
            put("arch.rf", rf, str(rf), src, "k1 + (k2-1)*s1  (receptive field)")
            put("arch.rfoverlap", rf - s2 * model.conv1.stride[0], str(rf - s2 * model.conv1.stride[0]), src,
                "rf - s2*s1 (overlap of neighbouring windows)")
            put("arch.conv1ch", model.conv1.out_channels, str(model.conv1.out_channels), src, "conv1.out_channels")


# ------------------------------------------------------------------ fidelity
METHODS = list(P.METHODS)
MKEY = {"taylor": "taylor", "taylor_frozen": "frozen", "g_A": "gA", "g_C": "gC",
        "coupling": "coupling", "act_x_coupling": "actc", "activation": "activation", "random": "random"}


def fidelity_numbers(S):
    src = "results/summary.json"
    for ds in P.DATASETS:
        ref = P.REFERENCE_VARIANT[ds]
        for set_ in ("main", "misclassified"):
            run = S["runs"].get(f"{ds}/{ref}/{set_}")
            tag = "fid" if set_ == "main" else "mis"
            put(f"{tag}.{ds}.n", run["n_images"], str(run["n_images"]), src, f"runs/{ds}/{ref}/{set_}/n_images")
            if set_ == "main":
                put(f"{tag}.{ds}.ncorrect", run["n_correct"], str(run["n_correct"]), src,
                    f"runs/{ds}/{ref}/{set_}/n_correct")
            if set_ == "main":
                for v in P.VARIANTS:
                    acc = S["runs"][f"{ds}/{v}/main"]["provenance"]["test_accuracy_full"]
                    put(f"acc.{ds}.{v}", acc, pct(acc), src, f"runs/{ds}/{v}/main/provenance/test_accuracy_full",
                        "full test split")
                accs = {v: S["runs"][f"{ds}/{v}/main"]["provenance"]["test_accuracy_full"] for v in P.SEED_VARIANTS}
                assert max(accs, key=accs.get) == ref, f"{ds}: the reference run must be the most accurate"
                put(f"acc.{ds}.ref", accs[ref], pct(accs[ref]), src, f"runs/{ds}/{ref}/main/provenance/test_accuracy_full",
                    "the most accurate run")
                put(f"acc.{ds}.seedmin", min(accs.values()), pct(min(accs.values())), src, "min over the three runs")
                put(f"acc.{ds}.seedmax", max(accs.values()), pct(max(accs.values())), src, "max over the three runs")
                bc = run["taylor_p1_by_correctness"]
                for k in ("correct", "incorrect"):
                    if k in bc:
                        put(f"fid.{ds}.taylor.p1.{k}", bc[k]["mean"], pct(bc[k]["mean"]), src,
                            f"runs/{ds}/{ref}/main/taylor_p1_by_correctness/{k}/mean")
                        put(f"fid.{ds}.count.{k}", bc[k]["n"], str(bc[k]["n"]), src,
                            f"runs/{ds}/{ref}/main/taylor_p1_by_correctness/{k}/n")
            for m in METHODS:
                if m not in run["rank"]:
                    continue
                for metric in ("p1", "p5", "rho", "tau", "rho_top"):
                    d = run["rank"][m][metric]
                    base = f"{tag}.{ds}.{MKEY[m]}.{metric}"
                    path = f"runs/{ds}/{ref}/{set_}/rank/{m}/{metric}"
                    f = (lambda v: pct(v, 2)) if metric in ("p1", "p5") else (lambda v: dec(v))
                    put(base + ".mean", d["mean"], f(d["mean"]), src, path + "/mean")
                    put(base + ".lo", d["mean_ci"][0], f(d["mean_ci"][0]), src, path + "/mean_ci/0")
                    put(base + ".hi", d["mean_ci"][1], f(d["mean_ci"][1]), src, path + "/mean_ci/1")
                    put(base + ".median", d["median"], f(d["median"]), src, path + "/median")
                    put(base + ".p05", d["p05"], f(d["p05"]), src, path + "/p05")
            if set_ == "main":
                for m, d in run["magnitude"].items():
                    for k, short in (("slope_top5", "slope"), ("rel_l1_top5", "rell1")):
                        put(f"mag.{ds}.{MKEY[m]}.{short}", d[k]["median"], dec(d[k]["median"], 2), src,
                            f"runs/{ds}/{ref}/main/magnitude/{m}/{k}/median")
                ro = run["routing"]
                for k, short in (("entropy_iter", "ent"), ("entropy_top1_iter", "enttop"),
                                 ("consensus_iter", "cons"), ("vlen_iter", "vlen")):
                    for i, v in enumerate(ro[k]["mean"]):
                        put(f"route.{ds}.{short}.{i + 1}", v, dec(v, 3), src,
                            f"runs/{ds}/{ref}/main/routing/{k}/mean/{i}")
                for k, short in (("entropy_top1_iter", "enttop"), ("consensus_iter", "cons"), ("vlen_iter", "vlen")):
                    d = ro[k + "_last_change"]
                    for stat, val in (("mean", d["mean"]), ("lo", d["mean_ci"][0]), ("hi", d["mean_ci"][1])):
                        put(f"route.{ds}.{short}.last.{stat}", val, signed(val, 3), src,
                            f"runs/{ds}/{ref}/main/routing/{k}_last_change/" + ("mean" if stat == "mean" else
                                                                              f"mean_ci/{0 if stat == 'lo' else 1}"))
                for k, short in (("routing_share", "share"), ("concentration_top1", "conc")):
                    d = ro[k]
                    put(f"route.{ds}.{short}", d["median"], dec(d["median"], 2), src,
                        f"runs/{ds}/{ref}/main/routing/{k}/median")
                    put(f"route.{ds}.{short}.lo", d["median_ci"][0], dec(d["median_ci"][0], 2), src,
                        f"runs/{ds}/{ref}/main/routing/{k}/median_ci/0")
                    put(f"route.{ds}.{short}.hi", d["median_ci"][1], dec(d["median_ci"][1], 2), src,
                        f"runs/{ds}/{ref}/main/routing/{k}/median_ci/1")
                for m in ("exact", "taylor", "g_C", "g_A", "activation"):
                    d = run["deletion"][m]
                    mk = "exact" if m == "exact" else MKEY[m]
                    for k in ("del_1", "del_2", "del_5", "del_10", "min", "rebound"):
                        put(f"del.{ds}.{mk}.{k.replace('_', '')}", d[k]["median"], dec(d[k]["median"], 2), src,
                            f"runs/{ds}/{ref}/main/deletion/{m}/{k}/median")
                    put(f"del.{ds}.{mk}.argmin", d["argmin_frac"]["median"], pct(d["argmin_frac"]["median"], 1), src,
                        f"runs/{ds}/{ref}/main/deletion/{m}/argmin_frac/median")
            else:
                for i, v in enumerate(run["routing"]["entropy_top1_iter"]["mean"]):
                    put(f"mis.route.{ds}.enttop.{i + 1}", v, dec(v, 3), src,
                        f"runs/{ds}/{ref}/misclassified/routing/entropy_top1_iter/mean/{i}")
                put(f"del.{ds}.mis.exact.rebound", run["deletion"]["exact"]["rebound"]["median"],
                    dec(run["deletion"]["exact"]["rebound"]["median"], 2), src,
                    f"runs/{ds}/{ref}/misclassified/deletion/exact/rebound/median")
            # intervals for the main-vs-misclassified comparisons (one per set; the sets are disjoint)
            tag = "" if set_ == "main" else "mis."
            d = run["deletion"]["exact"]["rebound"]["median_ci"]
            for stat, i in (("lo", 0), ("hi", 1)):
                put(f"del.{ds}.{tag}exact.rebound.{stat}", d[i], dec(d[i], 2), src,
                    f"runs/{ds}/{ref}/{set_}/deletion/exact/rebound/median_ci/{i}")
            e = run["routing"]["entropy_top1_iter"]["mean_ci"][-1]
            for stat, i in (("lo", 0), ("hi", 1)):
                put(f"{tag}route.{ds}.enttop.final.{stat}", e[i], dec(e[i], 3), src,
                    f"runs/{ds}/{ref}/{set_}/routing/entropy_top1_iter/mean_ci/-1/{i}")


def additivity_numbers(S):
    """Group deletion against the sum of single effects (PROTOCOL.md, "Group deletion against additivity"). Shares
    of images with a rise or a rebound above the budget also get `.count`, for text where a
    share would round to a bound. Intervals the summary marks degenerate are not emitted."""
    src = "results/summary.json"
    sens = {f: f"tau{f:g}".replace(".", "") for f in P.ADDITIVITY_TOL_SENSITIVITY if f != 1.0}
    table = []                                   # (median, lo, hi) of every value in the I(S) table
    for ds in P.DATASETS:
        A, b, base = S["additivity"][ds], f"add.{ds}", f"additivity/{ds}"

        def stat(key, d, path, f, which="median", with_ci=True):
            if which not in d:
                return
            put(key, d[which], f(d[which]), src, f"{path}/{which}")
            ci = which + "_ci"
            method = d.get("ci_method" if which == "median" else "mean_ci_method")
            for s, i in (("lo", 0), ("hi", 1)):
                if with_ci and ci in d and method != "degenerate":
                    put(f"{key}.{s}", d[ci][i], f(d[ci][i]), src, f"{path}/{ci}/{i}")

        def count(key, d, path):
            c = d["mean"] * d["n"]
            assert abs(c - round(c)) < 1e-6, key
            put(key, int(round(c)), intc(c), src, f"{path}/mean * {path}/n")

        n = A["n_images"]
        put(f"{b}.n", n, intc(n), src, f"{base}/n_images")
        put(f"{b}.nwrong", n - A["n_correct"], intc(n - A["n_correct"]), src, f"{base}/n_images - n_correct")
        for k in ("tau", "tau_c"):
            put(f"{b}.{k.replace('_', '')}", A["calibration"][k], sci(A["calibration"][k]), src,
                f"{base}/calibration/{k}")

        tp = f"{base}/by_tau/1.0"
        T = A["by_tau"]["1.0"]
        for k, short in (("pre_rise", "rise"), ("frozen_pre_rise", "frozenrise"), ("frozen_own_pre_rise", "ownrise")):
            stat(f"{b}.{short}", T[k], f"{tp}/{k}", lambda v: dec(v, 2))
            count(f"{b}.{short}.count", T[k + "_above_tol"], f"{tp}/{k}_above_tol")
            stat(f"{b}.{short}.above", T[k + "_above_tol"], f"{tp}/{k}_above_tol", pct, "mean")
        for k, short in (("kplus_frac", "kplusfrac"), ("kminus_frac", "kminusfrac"), ("n_null_frac", "nullfrac"),
                         ("frozen_prefix_frac", "prefixfrac"), ("frozen_own_kplus_frac", "ownkplusfrac"),
                         ("pre_kmin_over_kplus", "kminrel")):
            stat(f"{b}.{short}", T[k], f"{tp}/{k}", pct)
        for f, tag in sens.items():
            Tf, pf = A["by_tau"][str(f)], f"{base}/by_tau/{f}"
            for k, short in (("pre_rise", "rise"), ("frozen_pre_rise", "frozenrise"),
                             ("frozen_own_pre_rise", "ownrise")):
                put(f"{b}.{tag}.{short}.above", Tf[k + "_above_tol"]["mean"], pct(Tf[k + "_above_tol"]["mean"]),
                    src, f"{pf}/{k}_above_tol/mean")
            put(f"{b}.{tag}.kplusfrac", Tf["kplus_frac"]["median"], pct(Tf["kplus_frac"]["median"]), src,
                f"{pf}/kplus_frac/median")

        for k, short, which, f in (("flip_at_pre_kmin", "kmin.flip", "mean", pct),
                                   ("has_k_floor", "hasfloor", "mean", pct),
                                   ("grid_rebound_above_budget", "abovebudget", "mean", pct),
                                   ("rebound_budget", "budget", "median", lambda v: dec(v, 2)),
                                   ("cos_route_at_pre_kmin", "kmin.cosroute", "median", lambda v: dec(v, 2))):
            stat(f"{b}.{short}", A[k], f"{base}/{k}", f, which)
        count(f"{b}.abovebudget.count", A["grid_rebound_above_budget"], f"{base}/grid_rebound_above_budget")

        for c, short in (("route", "route"), ("frozen", "frozen"), ("frozen_own", "frozenown")):
            for k, f in (("min", lambda v: dec(v, 3)), ("rebound", lambda v: dec(v, 2)), ("argmin_frac", pct)):
                # the location takes a few grid values only, so its bootstrap interval says nothing
                stat(f"{b}.grid.{short}.{k.split('_')[0]}", A["grid"][c][k], f"{base}/grid/{c}/{k}", f,
                     with_ci=k != "argmin_frac")

        for p, short in (("b1", "b1"), ("b2", "b2"), ("b5", "b5"), ("b10", "b10"), ("pre_kmin", "kmin"),
                         ("kplus", "kplus")):
            d, pp = A["points"][p], f"{base}/points/{p}"
            for k, sk, f in (("I_R", "IR", lambda v: dec(v, 2)), ("I_F", "IF", lambda v: dec(v, 2)),
                             ("R", "R", lambda v: signed(v, 3)), ("route_share", "share", lambda v: dec(v, 2)),
                             ("cos_frozen", "cosfrozen", lambda v: dec(v, 2))):
                stat(f"{b}.{short}.{sk}", d[k], f"{pp}/{k}", f)
                if k in ("I_R", "I_F", "R"):
                    table.append((k == "R", d[k]["median"], *d[k]["median_ci"]))
            put(f"{b}.{short}.share.n", d["route_share"]["n"], intc(d["route_share"]["n"]), src,
                f"{pp}/route_share/n")

        for c, g in A["by_correctness"].items():
            put(f"{b}.{c}.rise", g["pre_rise"]["median"], dec(g["pre_rise"]["median"], 2), src,
                f"{base}/by_correctness/{c}/pre_rise/median")
    for is_r, key, f, which in ((False, "add.table.ciwidth", lambda v: dec(v, 2), "I_R, I_F"),
                                (True, "add.table.ciwidthR", lambda v: dec(v, 3), "R")):
        w = max(max(hi - m, m - lo) for r, m, lo, hi in table if r == is_r)
        put(key, w, f(w), src, f"max |median_ci - median| of {which} over additivity/*/points/*",
            "every interval of these values in the I(S) table lies within this distance of its median")
    assert all(S["additivity"][ds]["by_tau"][str(min(P.ADDITIVITY_TOL_SENSITIVITY))]["pre_rise_above_tol"]["mean"]
               == 1.0 for ds in P.DATASETS), "the text says: every image at the smallest tolerance"
    assert S["additivity"]["mnist"]["n_correct"] == S["additivity"]["mnist"]["n_images"], \
        "the text says the MNIST additivity set holds no misclassified image"


RUN_MEASURES = (
    ("rise.above", "by_tau/1.0/pre_rise_above_tol/mean", pct),
    ("rise", "by_tau/1.0/pre_rise/median", lambda v: dec(v, 2)),
    ("hasfloor", "has_k_floor/mean", pct),
    ("abovebudget", "grid_rebound_above_budget/mean", pct),
    ("grid.route.min", "grid/route/min/median", lambda v: dec(v, 3)),
    ("grid.frozen.min", "grid/frozen/min/median", lambda v: dec(v, 3)),
    ("grid.route.rebound", "grid/route/rebound/median", lambda v: dec(v, 2)),
    ("grid.frozen.rebound", "grid/frozen/rebound/median", lambda v: dec(v, 2)),
    ("ownrise", "by_tau/1.0/frozen_own_pre_rise/median", lambda v: dec(v, 2)),
    ("kplus.cosfrozen", "points/kplus/cos_frozen/median", lambda v: dec(v, 2)),
    ("kmin.cosroute", "cos_route_at_pre_kmin/median", lambda v: dec(v, 2)),
    ("kmin.flip", "flip_at_pre_kmin/mean", pct),
    ("tau10.rise.above", "by_tau/10.0/pre_rise_above_tol/mean", pct),
)
PER_RUN = (
    ("rise.above", "by_tau/1.0/pre_rise_above_tol/mean", lambda v: pct(v, 2)),
    ("rise", "by_tau/1.0/pre_rise/median", lambda v: dec(v, 2)),
    ("kplusfrac", "by_tau/1.0/kplus_frac/median", pct),
    ("kmin.IR", "points/pre_kmin/I_R/median", lambda v: dec(v, 2)),
    ("kplus.IR", "points/kplus/I_R/median", lambda v: dec(v, 2)),
    ("grid.route.rebound", "grid/route/rebound/median", lambda v: dec(v, 2)),
    ("grid.frozen.rebound", "grid/frozen/rebound/median", lambda v: dec(v, 2)),
    ("kplus.cosfrozen", "points/kplus/cos_frozen/median", lambda v: dec(v, 2)),
    ("tau", "calibration/tau", sci),
    ("tauc", "calibration/tau_c", sci),
)


def additivity_run_numbers(S):
    """The additivity analysis on the three runs of each dataset: ranges over the runs, values
    per run, and the other runs at the tolerance of the reference run."""
    src = "results/summary.json"
    for v in P.SEED_VARIANTS:
        put(f"prot.seedlabel.{v}", int(v[4:]), v[4:], "explorer/protocol.py", "SEED_VARIANTS")
    below = total = 0
    for ds in P.DATASETS:
        ref = P.REFERENCE_VARIANT[ds]
        block = lambda v: ("additivity", ds) if v == ref else ("additivity_runs", f"{ds}/{v}")
        runs = {v: S[block(v)[0]][block(v)[1]] for v in P.SEED_VARIANTS}
        shares = [get(runs[ref], "by_tau/1.0/pre_rise_above_tol/mean")]
        for short, path, f in RUN_MEASURES:
            vals = [get(runs[v], path) for v in P.SEED_VARIANTS]
            for end, x in (("min", min(vals)), ("max", max(vals))):
                put(f"add.{ds}.{short}.seed{end}", x, f(x), src,
                    f"{end} over the three runs of {path} (additivity, additivity_runs)")
        for v in P.SEED_VARIANTS:
            for short, path, f in PER_RUN:
                x = get(runs[v], path)
                put(f"add.{ds}.{v}.{short}", x, f(x), src, "/".join(block(v)) + f"/{path}")
            if v == ref:
                continue
            T = S["additivity_reference_tolerance"][f"{ds}/{v}"]
            x = T["by_tau"]["1.0"]["pre_rise_above_tol"]["mean"]
            put(f"add.{ds}.{v}.reftol.rise.above", x, pct(x, 2), src,
                f"additivity_reference_tolerance/{ds}/{v}/by_tau/1.0/pre_rise_above_tol/mean")
            total += 1
            shares.append(x)
            below += T["tolerance"]["tau"] < T["calibration"]["tau"]
        put(f"add.{ds}.reftol.rise.above.seedmin", min(shares), pct(min(shares)), src,
            f"min over the three runs of by_tau/1.0/pre_rise_above_tol/mean (additivity, additivity_reference_tolerance)")
        for short, path, _ in PER_RUN:
            if f"add.{ds}.{short}" in NUMBERS:
                assert NUMBERS[f"add.{ds}.{ref}.{short}"]["value"] == NUMBERS[f"add.{ds}.{short}"]["value"], short
        assert all(r["by_tau"][str(min(P.ADDITIVITY_TOL_SENSITIVITY))]["pre_rise_above_tol"]["mean"] == 1.0
                   for r in runs.values()), "the text says: every image of every run at the smallest tolerance"
        assert all(get(r, "points/kplus/cos_frozen/median") < -0.8 for r in runs.values()), \
            "the text says: the median direction is reversed at k+ on every run"
        if ds == "mnist":
            assert all(get(r, "by_tau/1.0/pre_rise_above_tol/mean") == 1.0 for r in runs.values()), \
                "the text says: a rise on every MNIST image of every run"
    for key, n in (("add.reftol.below", below), ("add.reftol.runs", total)):
        put(key, n, str(n), src, "additivity_reference_tolerance/*/tolerance/tau against calibration/tau")
        put(f"{key}.word", n, WORDS[n], src, "additivity_reference_tolerance/*/tolerance/tau against calibration/tau")

    ds, v = "fashionmnist", "seed456"
    rel = f"results/additivity/{ds}_{v}_additivity_reference_tolerance.json"
    run = load(rel)
    tau_c, own_tau_c = run["provenance"]["tolerance"]["tau_c"], run["calibration"]["tau_c"]
    rest = [r for r in run["records"] if not r["by_tau"]["1.0"]["pre_rise"] > tau_c]
    T = S["additivity_reference_tolerance"][f"{ds}/{v}"]["by_tau"]["1.0"]["pre_rise_above_tol"]
    assert len(rest) == round((1 - T["mean"]) * T["n"]), "images without a rise: records against the summary"
    assert all(r["correct"] for r in rest), "the text says: all correctly classified"
    assert all(r["grid"]["route"]["rebound"] > r["rebound_budget"] + own_tau_c for r in rest), \
        "the text says: all rebound above the sum of their negative effects"
    counts = np.bincount([r["label"] for r in rest], minlength=len(DATASETS[ds].classes))
    top = np.argsort(-counts, kind="stable")[:3]
    b = f"add.{ds}.{v}.reftol.norise"
    put(b, len(rest), intc(len(rest)), rel, "records without by_tau/1.0/pre_rise > provenance/tolerance/tau_c")
    put(f"{b}.top", int(counts[top].sum()), intc(counts[top].sum()), rel,
        "of these, records in the three classes with the most such images")
    for i, c in enumerate(top, 1):
        put(f"{b}.class{i}", int(c), DATASETS[ds].classes[c], rel, "label of these records, by count", "class name")


def tolerance_numbers(S):
    """The rise before k+ with one tolerance scaled alone, the images that lose the rise at the
    largest scale, and the images with neither a rise nor a rebound above the negative effects."""
    hi = max(P.ADDITIVITY_TOL_SENSITIVITY)
    change, exceptions, before_min, neither_hi, budget_change = [], [], [], [], []
    for ds in P.DATASETS:
        ref = P.REFERENCE_VARIANT[ds]
        for v in P.SEED_VARIANTS:
            rel = f"results/additivity/{ds}_{v}_additivity.json"
            run = load(rel)
            tau_c, recs = run["calibration"]["tau_c"], run["records"]
            block = S["additivity"][ds] if v == ref else S["additivity_runs"][f"{ds}/{v}"]
            rise = {f: np.array([r["by_tau"][str(f)]["pre_rise"] for r in recs]) for f in (1.0, hi)}
            rebound = np.array([r["grid"]["route"]["rebound"] for r in recs])
            budget = np.array([r["rebound_budget"] for r in recs])
            main, both = rise[1.0] > tau_c, rise[hi] > hi * tau_c
            only_delta, only_delta_c = rise[hi] > tau_c, rise[1.0] > hi * tau_c
            for f, above in ((1.0, main), (hi, both)):
                assert abs(above.mean() - block["by_tau"][str(f)]["pre_rise_above_tol"]["mean"]) < 1e-12, (ds, v, f)
            assert not (both & ~main).any(), "the text says: no image gains a rise at the larger tolerances"
            assert not (~main & ~(rebound > budget + tau_c)).any(), \
                "the text says: on every image of every run a rise before k+ or a rebound above the negative effects"
            lost = main & ~both
            change.append(main.mean() - only_delta_c.mean())
            budget_change.append((rebound > budget + tau_c).mean() - (rebound > budget + hi * tau_c).mean())
            neither_hi.append(int((~both & ~(rebound > budget + hi * tau_c)).sum()))
            if lost.any():
                exceptions.append(int((lost & ~(rebound > budget + tau_c)).sum()))
                kplus = np.array([r["by_tau"][str(hi)]["kplus"] for r in recs])
                kmin = np.array([r["by_tau"]["1.0"]["pre_kmin"] for r in recs])
                before_min.append(float((kplus <= kmin)[lost].mean()))
                assert v != ref or exceptions[-1] == 0, "the text says: all on the most accurate runs"
            if v == ref:
                for short, share, what in (("delta", only_delta, f"by_tau/{hi}/pre_rise > calibration/tau_c"),
                                           ("deltac", only_delta_c, f"by_tau/1.0/pre_rise > {hi:g} * calibration/tau_c")):
                    put(f"add.{ds}.tau10.only.{short}", float(share.mean()), pct(share.mean()), rel, f"share of records with {what}")
                put(f"add.{ds}.tau10.lost", int(lost.sum()), intc(int(lost.sum())), rel,
                    f"records with a rise above tolerance at scale 1.0 and not at scale {hi:g}")
                if lost.any():
                    x = float(np.median(rebound[lost]))
                    put(f"add.{ds}.tau10.lost.rebound", x, dec(x, 2), rel, "median grid/route/rebound of these records")
    src = "results/additivity/*_additivity.json"
    put("add.tau10.only.deltac.maxchange", 100 * max(change), dec(100 * max(change), 1), src,
        f"largest fall of the share of images with a rise, in percentage points, over the nine runs when only tau_c is scaled by {hi:g}")
    put("add.tau10.budget.maxchange", 100 * max(budget_change), dec(100 * max(budget_change), 1), src,
        f"largest fall of the share of images with a rebound above rebound_budget + tau_c, in percentage points, "
        f"over the nine runs when tau_c is scaled by {hi:g}")
    put("add.tau10.lost.beforemin.min", min(before_min), f"{int(100 * min(before_min))}\\%", src,
        f"lowest share over the runs, among the images that lose the rise, of by_tau/{hi}/kplus <= by_tau/1.0/pre_kmin")
    put("add.tau10.lost.nobudget.max.word", max(exceptions), WORDS[max(exceptions)], src,
        "largest number on a run of images that lose the rise and do not rebound above rebound_budget + tau_c")
    put("add.tau10.neither.max.word", max(neither_hi), WORDS[max(neither_hi)], src,
        f"largest number on a run of images with neither a rise above {hi:g} tau_c before k+ at {hi:g} tau "
        f"nor a rebound above rebound_budget + {hi:g} tau_c")
    assert max(change) < 0.05 and min(before_min) > 0.5


def confirmatory_numbers(S):
    src = "results/summary.json"
    for i, r in enumerate(S["confirmatory"]):
        b = f"conf.{r['hypothesis']}.{r['dataset']}"
        pp = lambda v: f"{100 * v:.1f}"                      # percentage points of P@1%
        put(b + ".diff", r["mean_diff"], pp(r["mean_diff"]), src, f"confirmatory/{i}/mean_diff",
            "Taylor minus comparator, percentage points of P@1%")
        put(b + ".lo", r["mean_diff_ci"][0], pp(r["mean_diff_ci"][0]), src, f"confirmatory/{i}/mean_diff_ci/0",
            "percentage points")
        put(b + ".hi", r["mean_diff_ci"][1], pp(r["mean_diff_ci"][1]), src, f"confirmatory/{i}/mean_diff_ci/1",
            "percentage points")
        put(b + ".rrb", r["rank_biserial"], f"{r['rank_biserial']:+.2f}", src, f"confirmatory/{i}/rank_biserial")
        put(b + ".holm", r["holm_p"], sci(r["holm_p"]), src, f"confirmatory/{i}/holm_p")
        put(b + ".nnonzero", r["n_nonzero"], str(r["n_nonzero"]), src, f"confirmatory/{i}/n_nonzero")
        put(b + ".n", r["n"], str(r["n"]), src, f"confirmatory/{i}/n")
        put(b + ".nbetter", r["n_taylor_better"], str(r["n_taylor_better"]), src,
            f"confirmatory/{i}/n_taylor_better", "images on which Taylor has the higher P@1%")
    nrej = sum(r["reject"] for r in S["confirmatory"])
    put("conf.nreject", nrej, str(nrej), src, "sum(confirmatory/*/reject)")
    put("conf.nreject.word", nrej, WORDS[nrej], src, "number word for prose")
    rr = [r["rank_biserial"] for r in S["confirmatory"]]
    put("conf.rrb.min", min(rr), f"{min(rr):+.2f}", src, "min(confirmatory/*/rank_biserial)")
    put("conf.rrb.max", max(rr), f"{max(rr):+.2f}", src, "max(confirmatory/*/rank_biserial)")
    worst = max(r["holm_p"] for r in S["confirmatory"])
    put("conf.maxholm", worst, sci(worst), src, "max(confirmatory/*/holm_p)")


def robustness_numbers(S):
    src = "results/summary.json"
    for ds in P.DATASETS:
        R = S["robustness"][ds]
        for m in ("taylor", "taylor_frozen", "coupling", "g_C"):
            d = R[m]["p1"]
            put(f"rob.{ds}.{MKEY[m]}.p1.min", d["min"], pct(d["min"]), src, f"robustness/{ds}/{m}/p1/min")
            put(f"rob.{ds}.{MKEY[m]}.p1.max", d["max"], pct(d["max"]), src, f"robustness/{ds}/{m}/p1/max")
        for k, short in (("routing_share", "share"), ("concentration_top1", "conc"),
                         ("exact_deletion_rebound", "rebound")):
            d = R[k]
            put(f"rob.{ds}.{short}.min", d["min"], dec(d["min"], 2), src, f"robustness/{ds}/{k}/min")
            put(f"rob.{ds}.{short}.max", d["max"], dec(d["max"], 2), src, f"robustness/{ds}/{k}/max")
            seeds = [d["per_checkpoint_median"][v] for v in P.SEED_VARIANTS]
            put(f"rob.{ds}.{short}.seedmin", min(seeds), dec(min(seeds), 2), src,
                f"min over seeds of robustness/{ds}/{k}/per_checkpoint_median")
            put(f"rob.{ds}.{short}.seedmax", max(seeds), dec(max(seeds), 2), src,
                f"max over seeds of robustness/{ds}/{k}/per_checkpoint_median")
        for m in ("taylor", "taylor_frozen", "coupling", "g_C"):
            seeds = [R[m]["p1"]["per_checkpoint_mean"][v] for v in P.SEED_VARIANTS]
            put(f"rob.{ds}.{MKEY[m]}.p1.seedmin", min(seeds), pct(min(seeds), 2), src,
                f"min over seeds of robustness/{ds}/{m}/p1/per_checkpoint_mean")
            put(f"rob.{ds}.{MKEY[m]}.p1.seedmax", max(seeds), pct(max(seeds), 2), src,
                f"max over seeds of robustness/{ds}/{m}/p1/per_checkpoint_mean")


def run_range_numbers(S):
    """Ranges over the three runs."""
    src = "results/summary.json"
    rng = lambda vals: (min(vals), max(vals))
    for ds in P.DATASETS:
        R = S["robustness"][ds]
        for m in METHODS:
            if m in ("taylor", "taylor_frozen", "coupling", "g_C") or m not in R:
                continue
            lo, hi = rng([R[m]["p1"]["per_checkpoint_mean"][v] for v in P.SEED_VARIANTS])
            put(f"rob.{ds}.{MKEY[m]}.p1.seedmin", lo, pct(lo, 2), src,
                f"min over seeds of robustness/{ds}/{m}/p1/per_checkpoint_mean")
            put(f"rob.{ds}.{MKEY[m]}.p1.seedmax", hi, pct(hi, 2), src,
                f"max over seeds of robustness/{ds}/{m}/p1/per_checkpoint_mean")
        for m in ("taylor", "taylor_frozen"):
            lo, hi = rng([R[m]["tau"]["per_checkpoint_median"][v] for v in P.SEED_VARIANTS])
            put(f"rob.{ds}.{MKEY[m]}.tau.seedrange", [lo, hi], dec(lo) if dec(lo) == dec(hi) else f"{dec(lo)}\\text{{--}}{dec(hi)}",
                src, f"range over seeds of robustness/{ds}/{m}/tau/per_checkpoint_median")
            put(f"rob.{ds}.{MKEY[m]}.tau.seedmin", lo, dec(lo), src,
                f"min over seeds of robustness/{ds}/{m}/tau/per_checkpoint_median")
            put(f"rob.{ds}.{MKEY[m]}.tau.seedmax", hi, dec(hi), src,
                f"max over seeds of robustness/{ds}/{m}/tau/per_checkpoint_median")
        for other in ("taylor_frozen", "coupling"):
            gain = {v: R["taylor"]["p1"]["per_checkpoint_mean"][v] - R[other]["p1"]["per_checkpoint_mean"][v]
                    for v in P.SEED_VARIANTS}
            d = list(gain.values())
            ref, rest = gain[P.REFERENCE_VARIANT[ds]], [g for v, g in gain.items() if v != P.REFERENCE_VARIANT[ds]]
            assert min(d) > 0, "the text says: the mean gains are positive on every run"
            hyp = {o: h for h, o in P.CONFIRMATORY}[other]
            assert abs(ref - NUMBERS[f"conf.{hyp}.{ds}.diff"]["value"]) < 1e-9, "the gain of the most accurate run is the tested difference"
            where = {("mnist", "taylor_frozen"): ref > max(rest), ("mnist", "coupling"): ref < min(rest),
                     ("fashionmnist", "taylor_frozen"): min(rest) < ref < max(rest),
                     ("fashionmnist", "coupling"): min(rest) < ref < max(rest),
                     ("cifar10", "taylor_frozen"): ref < min(rest), ("cifar10", "coupling"): ref < min(rest)}
            assert where[ds, other], "the text says: where the gain of the most accurate run lies among the runs"
            pp = lambda v: f"{100 * v:.1f}"
            put(f"rob.{ds}.diff.{MKEY[other]}.seedmin", min(d), pp(min(d)), src,
                f"min over seeds of taylor minus {other} mean P@1%", "percentage points")
            put(f"rob.{ds}.diff.{MKEY[other]}.seedmax", max(d), pp(max(d)), src,
                f"max over seeds of taylor minus {other} mean P@1%", "percentage points")
        for m in P.MAGNITUDE_METHODS:
            for k, short, f in (("slope_top5", "slope", lambda v: dec(v, 2)), ("rel_l1_top5", "rell1", lambda v: dec(v, 2))):
                lo, hi = rng([S["runs"][f"{ds}/{v}/main"]["magnitude"][m][k]["median"] for v in P.SEED_VARIANTS])
                put(f"mag.{ds}.{MKEY[m]}.{short}.seedmin", lo, f(lo), src,
                    f"min over seeds of runs/{ds}/seed*/main/magnitude/{m}/{k}/median")
                put(f"mag.{ds}.{MKEY[m]}.{short}.seedmax", hi, f(hi), src,
                    f"max over seeds of runs/{ds}/seed*/main/magnitude/{m}/{k}/median")
        d10 = lambda v, m: S["runs"][f"{ds}/{v}/main"]["deletion"][m]["del_10"]["median"]
        more = sum(d10(v, "exact") > max(d10(v, "g_A"), d10(v, "g_C")) for v in P.SEED_VARIANTS)
        put(f"del.{ds}.rep.exactmore", more, str(more), src,
            "count of seeds where the exact ranking leaves more confidence at budget4 than both sensitivities")
        for k in ("min", "rebound"):
            lo, hi = rng([S["runs"][f"{ds}/{v}/main"]["deletion"]["exact"][k]["median"] for v in P.SEED_VARIANTS])
            put(f"del.{ds}.exact.{k}.seedmin", lo, dec(lo, 2), src,
                f"min over seeds of runs/{ds}/seed*/main/deletion/exact/{k}/median")
            put(f"del.{ds}.exact.{k}.seedmax", hi, dec(hi, 2), src,
                f"max over seeds of runs/{ds}/seed*/main/deletion/exact/{k}/median")


def margin_numbers():
    """Capsule length against the decision margin (results/summary_margin.json)."""
    src = "results/summary_margin.json"
    M = load(src)["runs"]
    stats = (("taylor_margin_p1", "p1", "mean", pct), ("length_margin_overlap", "overlap", "mean", pct),
             ("length_margin_tau", "tau", "median", lambda v: dec(v, 2)),
             ("taylor_length_vs_margin_p1", "lengthp1", "mean", pct),
             ("share_runner_up_changes", "runnerup", "mean", pct),
             ("share_prediction_changes", "flip", "mean", lambda v: pct(v, 2)))
    for ds in P.DATASETS:
        ref = P.REFERENCE_VARIANT[ds]
        refr, seeds = M[f"{ds}/{ref}"], [M[f"{ds}/{v}"] for v in P.SEED_VARIANTS]
        assert all(r["matches_stored_taylor_p1"] == 1.0 for r in seeds), "margin runs reproduce P@1%"
        for k, short, which, f in stats:
            d, path = refr[k], f"runs/{ds}/{ref}/{k}"
            put(f"mar.{ds}.{short}", d[which], f(d[which]), src, f"{path}/{which}")
            ci = which + "_ci"
            if ci in d and d.get("ci_method" if which == "median" else "mean_ci_method") != "degenerate":
                for s, i in (("lo", 0), ("hi", 1)):
                    put(f"mar.{ds}.{short}.{s}", d[ci][i], f(d[ci][i]), src, f"{path}/{ci}/{i}")
            vals = [r[k][which] for r in seeds]
            put(f"mar.{ds}.{short}.seedmin", min(vals), f(min(vals)), src, f"min over seeds of runs/{ds}/seed*/{k}/{which}")
            put(f"mar.{ds}.{short}.seedmax", max(vals), f(max(vals)), src, f"max over seeds of runs/{ds}/seed*/{k}/{which}")
        for q, short in (("0.05", "q05"), ("0.95", "q95")):
            v = refr["top_set_ratio"]["quantiles"][q]
            put(f"mag.{ds}.ratio.{short}", v, dec(v, 2), src, f"runs/{ds}/{ref}/top_set_ratio/quantiles/{q}")
            vals = [r["top_set_ratio"]["quantiles"][q] for r in seeds]
            put(f"mag.{ds}.ratio.{short}.seedmin", min(vals), dec(min(vals), 2), src,
                f"min over seeds of runs/{ds}/seed*/top_set_ratio/quantiles/{q}")
            put(f"mag.{ds}.ratio.{short}.seedmax", max(vals), dec(max(vals), 2), src,
                f"max over seeds of runs/{ds}/seed*/top_set_ratio/quantiles/{q}")
        v = refr["top_set_ratio"]["share_far"]
        put(f"mag.{ds}.far", v, pct(v), src, f"runs/{ds}/{ref}/top_set_ratio/share_far")
        vals = [r["top_set_ratio"]["share_far"] for r in seeds]
        put(f"mag.{ds}.far.seedmin", min(vals), pct(min(vals)), src, f"min over seeds of runs/{ds}/seed*/top_set_ratio/share_far")
        put(f"mag.{ds}.far.seedmax", max(vals), pct(max(vals)), src, f"max over seeds of runs/{ds}/seed*/top_set_ratio/share_far")


def submitted():
    """Numbers of the submitted manuscript, for comparison; empty where its copy is not present."""
    return json.loads(SUBMITTED.read_text()) if SUBMITTED.exists() else {}


def sanity_numbers():
    stages = {"routing W": "W", "+ primary conv": "primary", "+ conv1": "conv1"}
    first, last = "routing W", "+ conv1"
    aware = [m for m in P.SANITY_METHODS if m != "activation"]
    targets = {"own": "own_class", "fixed": "fixed_class"}
    before = submitted()

    def span(key, vals, f, src, path):
        lo, hi = min(vals), max(vals)
        text = f(lo) if f(lo) == f(hi) else f(lo) + "\\text{--}" + f(hi)
        put(key + ".range", [lo, hi], text, src, f"range over the three runs of {path}")

    def mean_overlap(recs, st, block):
        rows = [r["stages"][st]["controls"][block] if block == "class_only" else r["stages"][st][block] for r in recs]
        return float(np.mean([b["overlap"]["exact"] for b in rows if b is not None]))

    overall, tve_low, gap = [], [], {}
    for ds in P.DATASETS:
        src = f"results/sanity/{ds}_*.json"
        files = {v: load(f"results/sanity/{ds}_{v}.json") for v in P.SEED_VARIANTS}
        S = {v: f["summary"]["stages"] for v, f in files.items()}
        R = {v: f["records"] for v, f in files.items()}
        indices = [f["provenance"]["indices"] for f in files.values()]
        assert all(i == indices[0] and len(i) == P.N_PER_CLASS * 10 for i in indices), ds
        assert all(f["provenance"]["per_class"] == P.N_PER_CLASS for f in files.values()), ds
        for v in P.SEED_VARIANTS:
            for st in stages:
                for block, measures in S[v][st].items():
                    if isinstance(measures, dict):
                        cells = [c for q in measures.values() for c in (q.values() if "median" not in q else [q])]
                        assert all(c["undefined"] == 0 for c in cells), (ds, v, st, block)
        for short, block in targets.items():
            x = max(abs(S[v][st][block]["similarity"][m]["median"])
                    for v in P.SEED_VARIANTS for st in stages for m in aware)
            put(f"san.{ds}.{short}.absmax", x, dec(x, 3), src,
                f"max |summary/stages/*/{block}/similarity/*/median| over the three runs, the stages and {aware}")
            overall.append(x)
        act = [S[v][first][block]["similarity"]["activation"]["median"] for v in P.SEED_VARIANTS for block in targets.values()]
        assert all(abs(a - 1) < 1e-9 for a in act), ds
        put(f"san.{ds}.W.activation", min(act), dec(min(act), 2), src,
            f"min over the three runs and both target classes of summary/stages/{first}/*/similarity/activation/median")
        span(f"san.{ds}.conv1.tve.fixed", [S[v][last]["fixed_class"]["taylor_vs_exact"]["median"] for v in P.SEED_VARIANTS],
             lambda x: dec(x, 3), src, f"summary/stages/{last}/fixed_class/taylor_vs_exact/median")
        tve_low += [S[v][last][block]["taylor_vs_exact"]["median"] for v in P.SEED_VARIANTS for block in targets.values()]
        for st in (first, last):
            span(f"san.{ds}.{stages[st]}.classchange", [S[v][st]["class_changed"] for v in P.SEED_VARIANTS],
                 lambda x: pct(x, 0), src, f"summary/stages/{st}/class_changed")
        same = {v: [r for r in R[v] if r["stages"][first]["pred"] == r["pred_trained"]] for v in P.SEED_VARIANTS}
        span(f"san.{ds}.W.nsame", [len(same[v]) for v in P.SEED_VARIANTS], str, src,
             f"count(records/* with stages/{first}/pred == pred_trained)")
        x = max(abs(float(np.median([r["stages"][first]["fixed_class"]["similarity"][m] for r in same[v]])))
                for v in P.SEED_VARIANTS for m in ("exact", "taylor"))
        put(f"san.{ds}.W.samemax", x, dec(x, 2), src,
            f"max over the three runs of |median similarity| of exact and taylor, stage {first}, images whose class is unchanged")
        two = {(v, st): mean_overlap(R[v], st, "class_only") for v in P.SEED_VARIANTS for st in stages}
        fix = {(v, st): mean_overlap(R[v], st, "fixed_class") for v in P.SEED_VARIANTS for st in stages}
        assert all(fix[k] < two[k] for k in two), ds
        gap[ds] = min(two[k] - fix[k] for k in two)
        assert max(abs(S[v][st]["class_only"]["similarity"]["exact"]["median"])
                   for v in P.SEED_VARIANTS for st in stages) < 0.05, "the text says: two classes nearly uncorrelated"
        for short, vals, what in (("classonly", two, "controls/class_only"), ("fixed", fix, "fixed_class")):
            lo, hi = min(vals.values()), max(vals.values())
            path = f"mean over records of stages/*/{what}/overlap/exact, range over the three runs and the stages"
            if short == "fixed":
                put(f"san.{ds}.overlap.{short}.max", hi, pct(hi), src, path)
            put(f"san.{ds}.overlap.{short}.range", [lo, hi], pct(lo) + "\\text{--}" + pct(hi), src, path)
        lengths = [x for v in P.SEED_VARIANTS for r in R[v] for st in stages for x in r["stages"][st]["lengths"]]
        for end, x in (("min", min(lengths)), ("max", max(lengths))):
            put(f"san.{ds}.lengths.{end}", x, dec(x, 2), src,
                f"{end} of records/*/stages/*/lengths over the three runs, the stages, the images and the classes")
        for key in (f"san.{ds}.absmax", f"san.{ds}.W.classchange", f"san.{ds}.conv1.classchange") if before else ():
            put(f"submitted.{key}", before[key]["value"], before[key]["text"], "paper/submitted/generated/numbers.json", key)
    assert gap["cifar10"] > max(gap["mnist"], gap["fashionmnist"]), "the text says: most clearly on CIFAR-10"
    put("san.absmax", max(overall), dec(max(overall), 2), "results/sanity/*.json",
        "max of san.<dataset>.<target>.absmax over the datasets and both target classes")
    put("san.conv1.tve.min", min(tve_low), dec(min(tve_low), 2), "results/sanity/*.json",
        f"min over datasets, runs and both target classes of summary/stages/{last}/*/taylor_vs_exact/median")
    if before:
        put("submitted.san.conv1.tve.min", before["san.cifar10.conv1.tve"]["value"], before["san.cifar10.conv1.tve"]["text"],
            "paper/submitted/generated/numbers.json", "san.cifar10.conv1.tve")
        put("submitted.prot.nrand", before["prot.nrand"]["value"], before["prot.nrand"]["text"],
            "paper/submitted/generated/numbers.json", "prot.nrand")


def cost_numbers():
    src = "results/cost.json"
    c = load(src)["results"]
    for ds in P.DATASETS:
        for dev in ("cuda", "cpu"):
            for k, short in (("forward", "fwd"), ("gradient_attributions", "grad"), ("exact_ablation", "exact")):
                v = c[ds][dev][k]["median_ms"]
                txt = f"{v:.1f}" if short == "grad" else ms(v)        # one decimal: the ratio is checkable
                put(f"cost.{ds}.{dev}.{short}", v, txt, src, f"results/{ds}/{dev}/{k}/median_ms")
            ratio = c[ds][dev]["exact_ablation"]["median_ms"] / c[ds][dev]["gradient_attributions"]["median_ms"]
            put(f"cost.{ds}.{dev}.ratio", ratio, f"{ratio:,.0f}".replace(",", "{,}"), src,
                f"exact_ablation/gradient_attributions ({dev})")
        for dev in ("cuda", "cpu"):
            app, base = c[ds][dev]["app"], f"results/{ds}/{dev}/app"
            entries = [("first", "first_load_ms"), ("new", "new_image/total_ms"), ("rerun", "rerun_ms"),
                       ("other", "new_image/other_ms"), ("plain", "new_image/total_without_timers_ms")]
            entries += [(s, f"new_image/stages_ms/{s}") for s in app["new_image"]["stages_ms"]]
            for short, path in entries:
                d = get(app, path)
                put(f"cost.{ds}.{dev}.app.{short}", d["median"], ms(d["median"]), src, f"{base}/{path}/median")
                for end, v in zip(("min", "max"), d["range"]):
                    put(f"cost.{ds}.{dev}.app.{short}.{end}", v, ms(v), src, f"{base}/{path}/range")
                put(f"cost.{ds}.{dev}.app.{short}.s", d["median"] / 1e3, f"{d['median'] / 1e3:.1f}", src,
                    f"{base}/{path}/median, in seconds")
            v = app["new_image"]["page_mb"]["median"]
            put(f"cost.{ds}.{dev}.app.mb", v, dec(v, 1), src, f"{base}/new_image/page_mb/median")
            v = app["new_image"]["stages_ms"]["gradient"]["median"] / app["new_image"]["total_without_timers_ms"]["median"]
            put(f"cost.{ds}.{dev}.app.gradshare", v, pct(v), src,
                f"{base}/new_image: stages_ms/gradient/median over total_without_timers_ms/median")
        put(f"cost.{ds}.app.nimages", len(c[ds]["cuda"]["app"]["images"]), str(len(c[ds]["cuda"]["app"]["images"])), src,
            f"results/{ds}/cuda/app/images")
    diffs = [abs(c[ds][dev]["app"]["new_image"]["total_ms"]["median"]
                 / c[ds][dev]["app"]["new_image"]["total_without_timers_ms"]["median"] - 1)
             for ds in P.DATASETS for dev in ("cuda", "cpu")]
    put("cost.app.maxdiff", max(diffs), pct(max(diffs)), src,
        "largest |total_ms/median over total_without_timers_ms/median - 1| over datasets and devices")
    before = submitted()
    if before:
        for key in ("cost.cifar10.cpu.grad", "cost.cifar10.cpu.ratio", "cost.cifar10.cuda.exact"):
            put(f"submitted.{key}", before[key]["value"], before[key]["text"], "paper/submitted/generated/numbers.json", key)
        change = max(abs(NUMBERS[k]["value"] / before[k]["value"] - 1) for k in before
                     if k.startswith("cost.") and k in NUMBERS and isinstance(before[k]["value"], float)
                     and k.split(".")[-1] in ("fwd", "grad", "exact"))
        put("cost.remeasured.maxchange", change, pct(change, 0), src,
            "largest relative change of a repeated timing against the submitted file")
    bsrc = "results/cost_browser.json"
    b = load(bsrc)
    for ds in P.DATASETS:
        for dev in ("cuda", "cpu"):
            for short, path in (("scene", "scene_ms"), ("complete", "complete_ms")):
                v = b["results"][ds][dev][path]["median"]
                put(f"cost.{ds}.{dev}.browser.{short}", v, ms(v), bsrc, f"results/{ds}/{dev}/{path}/median")
                put(f"cost.{ds}.{dev}.browser.{short}.s", v / 1e3, f"{v / 1e3:.1f}", bsrc,
                    f"results/{ds}/{dev}/{path}/median, in seconds")
    info = b["provenance"]["browser"]
    version = info["chrome"].split("/")[1]
    put("cost.browser.chrome", version, version, bsrc, "provenance/browser/chrome")
    put("cost.browser.viewport", info["viewport"], "%d\\times%d" % tuple(info["viewport"]), bsrc,
        "provenance/browser/viewport")
    prov = load(src)["provenance"]
    put("cost.gpu", prov["device"], prov["device"].replace("NVIDIA GeForce ", ""), src, "provenance/device")
    put("env.cputhreads", prov["cpu_threads"], str(prov["cpu_threads"]), src, "provenance/cpu_threads")
    for k in ("python", "torch", "cuda"):
        v = prov["versions"][k].split("+")[0]
        put(f"env.{k}", v, v, src, f"provenance/versions/{k}")


def tie_numbers():
    orders = ("lower_index", "higher_index", "random_expected", "largest", "smallest")
    med = lambda f: lambda R: float(np.median([f(r) for r in R]))
    mean = lambda f: lambda R: float(np.mean([f(r) for r in R]))
    p2 = lambda v: pct(v, 2)
    measures = [
        ("depends", mean(lambda r: r["top1"]["depends"]), pct, "share of records with top1/depends"),
        ("single", mean(lambda r: r["top1"]["single_group"]), pct, "share of records with top1/single_group"),
        ("group", lambda R: float(np.median([r["top1"]["tied"] for r in R if r["top1"]["single_group"]] or [0])),
         lambda v: f"{v:.0f}", "median of top1/tied over the records with top1/single_group"),
        ("distinct", med(lambda r: r["distinct"]), lambda v: intc(int(v)), "median(records/*/distinct)"),
        ("atone", mean(lambda r: (r["above_one"] + r["at_one"]) / r["N"]), lambda v: pct(v, 0),
         "mean over records of (above_one + at_one) / N"),
        ("norm", med(lambda r: r["norm_before_squash"]["median"]), lambda v: intc(int(round(v))) if v >= 100 else dec(v, 1),
         "median over records of norm_before_squash/median"),
        ("p1.double", mean(lambda r: r["rank"]["double_precision"]["p1"]), p2, "mean(records/*/rank/double_precision/p1)"),
        ("p5.double", mean(lambda r: r["rank"]["double_precision"]["p5"]), p2, "mean(records/*/rank/double_precision/p5)"),
    ]
    for o in orders:
        measures.append((f"p1.{o}", mean(lambda r, o=o: r["top1"]["p"][o]), p2, f"mean(records/*/top1/p/{o})"))
        measures.append((f"p5.{o}", mean(lambda r, o=o: r["top5"]["p"][o]), pct, f"mean(records/*/top5/p/{o})"))
    val, runs = {}, {}
    for ds in P.DATASETS:
        ref = P.REFERENCE_VARIANT[ds]
        for v in P.SEED_VARIANTS:
            a = load(f"results/ties/{ds}_{v}_main.json")
            R = runs[ds, v] = a["records"]
            assert len(R) == a["provenance"]["n_images"] and a["provenance"]["limit"] is None
            assert all(r["matches_stored_rank"] and r["deletion_max_diff_stored"] <= P.OUTCOMES_CURVE_TOL for r in R), \
                "lower index first gives the values of the fidelity run"
            assert not any(r["tie_double"]["top1"] or r["tie_double"]["top5"] for r in R), \
                "the text says: no tie at the cutoff with the lengths in double precision"
            assert not any(t["top1"] for r in R for m, t in r["ties_other"].items() if m != "exact"), \
                "the text says: the scores of the other methods are not tied at the top-1% cutoff"
        src, glob = f"results/ties/{ds}_{ref}_main.json", f"results/ties/{ds}_seed*_main.json"
        for key, f, fmt, path in measures:
            vals = {v: f(runs[ds, v]) for v in P.SEED_VARIANTS}
            val[ds, key] = vals
            put(f"tie.{ds}.{key}", vals[ref], fmt(vals[ref]), src, path)
            put(f"tie.{ds}.{key}.seedmin", min(vals.values()), fmt(min(vals.values())), glob, f"min over the three runs of {path}")
            put(f"tie.{ds}.{key}.seedmax", max(vals.values()), fmt(max(vals.values())), glob, f"max over the three runs of {path}")
    hi = lambda ds, key: max(val[ds, key].values())
    lo = lambda ds, key: min(val[ds, key].values())
    small = max(hi(ds, "depends") for ds in ("mnist", "fashionmnist"))
    put("tie.small.depends.max", small, pct(small), "results/ties/*.json", "max over the MNIST and Fashion-MNIST runs of tie.<dataset>.depends")
    for ds in ("mnist", "fashionmnist"):
        for v in P.SEED_VARIANTS:
            for t in ("top1", "top5"):
                assert len({round(float(np.mean([r[t]["p"][o] for r in runs[ds, v]])), 6) for o in orders}) == 1, \
                    "the text says: on MNIST and Fashion-MNIST the reported values do not depend on the order"
    x = hi("cifar10", "p1.largest")
    put("tie.cifar10.p1.max", x, p2(x), "results/ties/cifar10_seed*_main.json", "max over the runs of mean(records/*/top1/p/largest)")
    assert hi("cifar10", "p1.double") == 0, "the text says: P@1% is zero with the lengths in double precision"
    x = max(hi("cifar10", f"p5.{o}") for o in ("lower_index", "higher_index", "random_expected"))
    y = min(lo("cifar10", f"p5.{o}") for o in ("lower_index", "higher_index", "random_expected"))
    put("tie.cifar10.p5.usual.max", x, pct(x), "results/ties/cifar10_seed*_main.json",
        "max over the runs and over lower index, higher index and the random expectation of the mean P@5%")
    put("tie.cifar10.p5.usual.min", y, pct(y), "results/ties/cifar10_seed*_main.json",
        "min over the runs and over lower index, higher index and the random expectation of the mean P@5%")
    assert hi("cifar10", "p5.double") < 1e-4, "the text says: P@5% is near zero with the lengths in double precision"
    others = ("higher_index", "norm_before_squash", "double_precision", "random")
    change, fig, rho, tau, top = [], None, [], [], []
    for v in P.SEED_VARIANTS:
        z = np.load(ROOT / "results" / "ties" / f"cifar10_{v}_main_curves.npz")
        assert len(z["lower_index"]) % P.N_PER_CLASS == 0
        m = lambda name, rows=slice(None): np.median(z[name][rows], axis=0)
        change.append(max(float(np.abs(m("lower_index") - m(o)).max()) for o in others))
        if v == P.REFERENCE_VARIANT["cifar10"]:
            rows = [i for i in range(len(z["lower_index"])) if i % P.N_PER_CLASS < P.FIG_CURVES_PER_CLASS]
            fig = max(float(np.abs(m("lower_index", rows) - m(o, rows)).max()) for o in others)
        R = runs["cifar10", v]
        q = lambda name, key: float(np.median([r["rank"][name][key] for r in R]))
        rho.append(abs(q("lower_index", "rho") - q("double_precision", "rho")))
        tau.append(abs(q("lower_index", "tau") - q("double_precision", "tau")))
        top.append(max(abs(q("lower_index", "rho_top") - q(o, "rho_top")) for o in ("higher_index", "norm_before_squash", "double_precision")))
    src = "results/ties/cifar10_seed*_main_curves.npz"
    up = lambda v: dec(np.ceil(v * 1e3) / 1e3, 3)
    put("tie.cifar10.del.max", max(change), up(max(change)), src,
        "max over the runs, the other orders and the removal counts of |median curve - median curve under lower index first|, rounded up")
    put("tie.cifar10.del.fig", fig, up(fig), f"results/ties/cifar10_{P.REFERENCE_VARIANT['cifar10']}_main_curves.npz",
        "the same on the first FIG_CURVES_PER_CLASS images of each class, most accurate run, rounded up")
    src = "results/ties/cifar10_seed*_main.json"
    put("tie.cifar10.rho.maxchange", max(rho), up(max(rho)), src, "max over the runs of |median rho, single precision - double precision|, rounded up")
    put("tie.cifar10.tau.maxchange", max(tau), up(max(tau)), src, "max over the runs of |median tau, single precision - double precision|, rounded up")
    put("tie.cifar10.rhotop.maxchange", max(top), up(max(top)), src,
        "max over the runs of |median top-set rho under lower index first - under higher index first, the norm before the squash, double precision|, rounded up")
    exact = max(np.mean([r["ties_other"]["exact"]["top1"] for r in R]) for R in runs.values())
    put("tie.exact.top1.max", exact, pct(exact), "results/ties/*.json", "max over the nine runs of the share of records with ties_other/exact/top1")
    exact = max(np.mean([r["ties_other"]["exact"]["top5"] for r in R]) for R in runs.values())
    put("tie.exact.top5.max", exact, pct(exact), "results/ties/*.json", "max over the nine runs of the share of records with ties_other/exact/top5")
    put("prot.tieorders", P.TIE_RANDOM_ORDERS, str(P.TIE_RANDOM_ORDERS), "explorer/protocol.py", "TIE_RANDOM_ORDERS")


def union_numbers():
    """Reference values of Spearman's rho on the union of the true and a method's top TOP_SET_FRAC."""
    from scipy.stats import hypergeom
    S = load("results/summary.json")
    src = "results/summary.json"
    assert P.TOP_SET_FRAC == P.TOPK_FRACS[1], "the text says: q is the P@5% of the image"
    disjoint = 0.75
    expected = {}
    for ds in P.DATASETS:
        N = NUMBERS[f"arch.{ds}.N"]["value"]
        k = int(np.ceil(P.TOP_SET_FRAC * N))
        m = np.arange(k + 1)
        assert abs(3 * k ** 2 / (4 * k ** 2 - 1) - disjoint) < 5e-4
        expected[ds] = float(np.sum(hypergeom(N, k, k).pmf(m) * -3 * (k - m) ** 2 / ((2 * k - m) ** 2 - 1)))
        q = P.TOP_SET_FRAC
        assert abs(expected[ds] + disjoint * (1 - q) ** 2 / (1 - q / 2) ** 2) < 1e-3
    assert len({dec(v, 3) for v in expected.values()}) == 1
    chance = expected[P.DATASETS[0]]
    put("prot.rhotop.disjoint", disjoint, f"{disjoint:g}", "scripts/make_numbers.py",
        "limit of 3k^2/(4k^2-1), the expected rho on the union of two disjoint top sets with unrelated order within them, sign dropped")
    put("prot.rhotop.chance", chance, dec(chance, 3), "scripts/make_numbers.py",
        "expectation over the hypergeometric overlap m of -3(k-m)^2/((2k-m)^2-1), k = ceil(TOP_SET_FRAC N); the same to three decimals for both N")
    med = lambda ds, v, m, key, stat: S["runs"][f"{ds}/{v}/main"]["rank"][m][key][stat]
    runs = [(ds, v) for ds in P.DATASETS for v in P.SEED_VARIANTS]
    random = [med(ds, v, "random", "rho_top", "median") for ds, v in runs]
    put("rob.random.rho_top.min", min(random), dec(min(random), 3), src, "min over the nine runs of runs/*/main/rank/random/rho_top/median")
    put("rob.random.rho_top.max", max(random), dec(max(random), 3), src, "max over the nine runs of runs/*/main/rank/random/rho_top/median")
    assert all(abs(x - chance) < 0.01 and x > -disjoint for x in random), "the text says: the random ranking lies at the expected value"
    taylor = min(med(ds, v, "taylor", "p5", "mean") for ds, v in runs)
    put("rob.taylor.p5.min", taylor, pct(np.floor(taylor * 1e3) / 1e3), src,
        "min over the nine runs of runs/*/main/rank/taylor/p5/mean, rounded down")
    assert taylor > 0.99, "the text says: the two sets nearly coincide for the Taylor estimate"
    from scipy.stats import spearmanr
    for ds, v in runs:
        methods = list(S["runs"][f"{ds}/{v}/main"]["rank"])
        top = [med(ds, v, m, "rho_top", "median") for m in methods]
        p5 = [med(ds, v, m, "p5", "mean") for m in methods]
        assert max(p for t, p in zip(top, p5) if t < 0) < min(p for t, p in zip(top, p5) if t > 0), \
            "the text says: a negative median is what an incomplete overlap produces"
        assert spearmanr(top, p5)[0] > 0.95, "the text says: the methods are ordered by rho_top almost as by P@5%"
        a = med(ds, v, "activation", "rho_top", "median")
        if ds == "cifar10":
            double = float(np.median([r["rank"]["double_precision"]["rho_top"]
                                      for r in load(f"results/ties/{ds}_{v}_main.json")["records"]]))
            assert max(a, double) < -disjoint - NUMBERS["tie.cifar10.rhotop.maxchange"]["value"], \
                "the text says: the activation baseline on CIFAR-10 lies below the value for disjoint sets, also in double precision"
        else:
            assert a >= -disjoint, "the text says: only on CIFAR-10 does the activation baseline lie below the value for disjoint sets"


def precision_numbers():
    """Numerical precision on the calibration images (run_precision.py), tolerances, seeds and environment."""
    import inspect
    from capsule_core import squash
    runs = [(ds, v) for ds in P.DATASETS for v in P.SEED_VARIANTS]
    rel = lambda ds, v: f"results/precision/{ds}_{v}.json"
    D = {r: load(rel(*r)) for r in runs}
    src = "results/precision/*.json"
    n_cal = P.ADDITIVITY_CALIBRATION_PER_CLASS * 10
    put("prot.addcal.n", n_cal, str(n_cal), "explorer/protocol.py", "ADDITIVITY_CALIBRATION_PER_CLASS times the ten classes")
    put("prec.nimages", n_cal * len(runs), str(n_cal * len(runs)), src, "calibration images over the nine runs")
    for d in D.values():
        assert len(d["records"]) == n_cal and d["provenance"]["limit"] is None
        assert d["matches_stored_calibration"], "the text says: the tolerances are those of the computation as run"
        assert d["second_process_identical"], "the text says: a second process returned the same arrays"
        assert all(r["equals_stored_fidelity"] for r in d["records"]), "the text says: the values equal the stored ones"
        assert all(r["conv1_identical_without_tf32"] for r in d["records"]), "the text says: the first convolution is unchanged"
        assert not any(r["primary_conv_identical_without_tf32"] for r in d["records"])
        flags = d["provenance"]["settings"]
        assert flags["as_run"]["cudnn_allow_tf32"] and not flags["without_tf32"]["cudnn_allow_tf32"]
        assert not flags["as_run"]["matmul_allow_tf32"] and flags["as_run"]["float32_matmul_precision"] == "highest", \
            "the text says: matrix products do not use TF32"
        assert flags["as_run"]["default_dtype"] == "torch.float32" and flags["as_run"]["deterministic_algorithms"]

    def over(setting, key, part="against_reference"):
        return {r: max(q["settings"][setting][part][key] for q in d["records"]) for r, d in D.items()}

    up = lambda x: sci(float(np.ceil(x / 10 ** np.floor(np.log10(x)) * 10) / 10 * 10 ** np.floor(np.log10(x))))
    down = lambda x: sci(float(np.floor(x / 10 ** np.floor(np.log10(x)) * 10) / 10 * 10 ** np.floor(np.log10(x))))
    for setting, short in (("as_run", "run"), ("without_tf32", "notf"), ("cpu", "cpu")):
        e = over(setting, "exact_max")
        put(f"prec.exact.{short}.max", max(e.values()), up(max(e.values())), src,
            f"max over runs and images of records/settings/{setting}/against_reference/exact_max, rounded up")
        if setting != "cpu":
            c = over(setting, "primary_conv_relative")
            put(f"prec.conv.{short}.max", max(c.values()), up(max(c.values())), src,
                f"max over runs and images of records/settings/{setting}/against_reference/primary_conv_relative, rounded up")
    e = over("as_run", "exact_max")
    put("prec.exact.run.min", min(e.values()), down(min(e.values())), src,
        "min over runs of the largest records/settings/as_run/against_reference/exact_max, rounded down")
    c = over("as_run", "primary_conv_relative")
    put("prec.conv.run.min", min(c.values()), down(min(c.values())), src,
        "min over runs of the largest records/settings/as_run/against_reference/primary_conv_relative, rounded down")
    assert NUMBERS["prec.exact.notf.max"]["value"] < NUMBERS["prec.exact.run.min"]["value"]
    assert NUMBERS["prec.exact.cpu.max"]["value"] < NUMBERS["prec.exact.run.min"]["value"]
    assert NUMBERS["prec.conv.notf.max"]["value"] < NUMBERS["prec.conv.run.min"]["value"]

    for key, short in (("tau", "tau"), ("tau_c", "tauc")):
        run = [d["calibration"]["as_run"][key] for d in D.values()]
        put(f"prec.{short}.run.min", min(run), sci(min(run)), src, f"min over runs of calibration/as_run/{key}")
        put(f"prec.{short}.run.max", max(run), sci(max(run)), src, f"max over runs of calibration/as_run/{key}")
        for setting, name in (("without_tf32", "notf"), ("cpu", "cpu")):
            other = [d["calibration"][setting][key] for d in D.values()]
            if name == "notf":
                put(f"prec.{short}.notf.max", max(other), up(max(other)), src,
                    f"max over runs of calibration/{setting}/{key}, rounded up")
            assert max(other) < min(run), "the text says: without the reduced-precision mode the rule gives smaller tolerances on every run"
    exceeded = sum(d["calibration"]["as_run"]["delta_abs_err_max"] > d["calibration"]["as_run"]["tau"] for d in D.values())
    put("prec.tau.exceeded.word", exceeded, WORDS[exceeded], src, "runs with calibration/as_run/delta_abs_err_max above calibration/as_run/tau")
    assert all(d["calibration"]["as_run"]["curve_rel_err_max"] < d["calibration"]["as_run"]["tau_c"] for d in D.values()), \
        "the text says: the largest difference of the curve stays below delta_c on every run"

    off = ("without_tf32", "cpu")
    recs = {setting: [(ds, q["settings"][setting]["against_run"]) for (ds, _), d in D.items() for q in d["records"]]
            for setting in off}
    both = [(ds, q) for setting in off for ds, q in recs[setting]]
    assert all(q["same_prediction"] for _, q in both), "the text says: the predicted class agrees on every calibration image"
    differ = {sum(not q["same_top_set"] for _, q in recs[setting]) for setting in off}
    assert len(differ) == 1, "the text says: the same count on the GPU without TF32 and on the CPU"
    differ = differ.pop()
    put("prec.off.topdiff.word", differ, WORDS[differ], src, "records with against_run/same_top_set false, all runs; the same without TF32 and on the CPU")
    worst = max(q["deletion_max"] for _, q in both)
    put("prec.off.deletion.max", worst, up(worst), src,
        "max of records/settings/{without_tf32,cpu}/against_run/deletion_max, rounded up")
    assert worst > NUMBERS["prec.tauc.run.max"]["value"], "the text says: more than the largest delta_c"
    test = {setting: [d["test_set"]["predictions_differing_from_run"][setting] for d in D.values()] for setting in off}
    assert test["without_tf32"] == test["cpu"], "the text says: the same count on the GPU without TF32 and on the CPU"
    test = test["cpu"]
    put("prec.off.test.max.word", max(test), WORDS[max(test)], src, "max over runs of test_set/predictions_differing_from_run")
    same = sum(t == 0 for t in test)
    put("prec.off.test.same.word", same, WORDS[same], src, "runs with test_set/predictions_differing_from_run equal to zero")
    assert same == len(runs) - 1, "the text says: the remaining run"
    ntest = {d["test_set"]["n"] for d in D.values()}
    assert len(ntest) == 1
    ntest = ntest.pop()
    put("prec.test.n", ntest, intc(ntest), src, "test_set/n")
    differing = [r for r, d in D.items() if d["test_set"]["predictions_differing_from_run"]["cpu"]]
    assert all(ds == "cifar10" for ds, _ in differing) and all(v != P.REFERENCE_VARIANT[ds] for ds, v in differing), \
        "the text says: a CIFAR-10 run other than the most accurate one"

    change = lambda method, metric, keep=lambda ds: True: [q["rank_change"][method][metric] for ds, q in both if keep(ds)]
    moved = sum(max(a, b) > 0 for a, b in zip(*[[q["rank_change"]["taylor"]["p1"] for _, q in recs[setting]] for setting in off]))
    put("prec.off.taylor.p1.images.word", moved, WORDS[moved], src,
        "calibration images whose rank_change/taylor/p1 is above zero without TF32 or on the CPU")
    put("prec.off.taylor.rho.max", max(change("taylor", "rho")), up(max(change("taylor", "rho"))), src,
        "max of against_run/rank_change/taylor/rho over both settings, rounded up")
    tied = max(change("activation", "rho", lambda ds: ds == "cifar10"))
    put("prec.off.activation.rho.cifar10.max", tied, dec(np.ceil(tied * 1e3) / 1e3, 3), src,
        "max of against_run/rank_change/activation/rho over both settings on CIFAR-10, rounded up")
    other = max(change("activation", "rho", lambda ds: ds != "cifar10"))
    put("prec.off.activation.rho.other.max", other, up(other), src,
        "max of against_run/rank_change/activation/rho over both settings on MNIST and Fashion-MNIST, rounded up")
    assert other < tied

    checks = [load(str(f.relative_to(ROOT)))["checks"] for f in sorted((RES / "outcomes").glob("*.json"))]
    assert len(checks) == 15 and all(c["curve_tolerance"] == P.OUTCOMES_CURVE_TOL for c in checks), \
        "the text says: every file records the tolerance of the protocol"
    deviation = max(c["max_curve_deviation"] for c in checks)
    put("out.check.curve.max", deviation, up(deviation), "results/outcomes/*.json", "max of checks/max_curve_deviation, rounded up")
    tol = P.OUTCOMES_CURVE_TOL
    assert tol == 10 ** round(np.log10(tol)) and deviation < tol
    put("prot.outcurvetol", tol, f"10^{{{round(np.log10(tol))}}}", "explorer/protocol.py", "OUTCOMES_CURVE_TOL")

    eps = inspect.signature(squash).parameters["eps"].default
    assert eps == 10 ** round(np.log10(eps))
    put("arch.eps", eps, f"10^{{{round(np.log10(eps))}}}", "capsule_core.py", "default eps of squash")
    put("prot.pilotseed", P.PILOT_SEED, str(P.PILOT_SEED), "explorer/protocol.py", "PILOT_SEED")
    for ds in P.DATASETS:
        a_rel = f"results/aggregation/{ds}_{P.REFERENCE_VARIANT[ds]}.json"
        cal = load(a_rel)["calibration_uniform"]
        put(f"agg.{ds}.uniform.tau", cal["tau"], sci(cal["tau"]), a_rel, "calibration_uniform/tau")
        put(f"agg.{ds}.uniform.tauc", cal["tau_c"], sci(cal["tau_c"]), a_rel, "calibration_uniform/tau_c")

    seen, platforms = set(), set()
    for f in sorted(RES.rglob("*.json")):
        prov = json.loads(f.read_text()).get("provenance")
        if prov:
            seen.add((json.dumps(prov["versions"], sort_keys=True), prov["device"]))
            platforms.add(prov.get("platform"))
    assert len(seen) == 1, "the text says: all result files were produced with one set of versions on one device"
    recorded = sum(1 for f in RES.rglob("*.json") if "platform" in (json.loads(f.read_text()).get("provenance") or {}))
    platforms.discard(None)
    assert len(platforms) == 1 and recorded
    versions = D[runs[0]]["provenance"]["versions"]
    c = versions["cudnn"]
    put("env.cudnn", c, f"{c // 1000}.{c % 1000 // 100}.{c % 100}", src, "provenance/versions/cudnn")
    for k in ("numpy", "scipy"):
        put(f"env.{k}", versions[k], versions[k], src, f"provenance/versions/{k}")
    system, kernel = platforms.pop().split("-")[:2]
    assert system == "Linux"
    put("env.kernel", kernel, kernel, src, "provenance/platform")


def gate_numbers():
    S = load("results/summary.json")
    lr = lambda g: np.log(g["taylor"] / g["exact"])
    nbr = lambda r: abs(lr(r["gates"]["rank_k"]) - lr(r["gates"]["rank_k1"]))
    med = lambda f: lambda rows: float(np.median([f(r) for r in rows]))
    mean = lambda f: lambda rows: float(np.mean([f(r) for r in rows]))
    measures = (
        ("gapratio", med(lambda r: r["cutoff_gap_ratio"]), lambda v: dec(v, 3), "median(rows/*/cutoff_gap_ratio)"),
        ("loggap", med(lambda r: np.log(r["cutoff_gap_ratio"])), lambda v: dec(v, 3), "median(rows/*/log cutoff_gap_ratio)"),
        ("cutsd", med(lambda r: r["cutoff_logratio_sd"]), lambda v: dec(v, 3), "median(rows/*/cutoff_logratio_sd)"),
        ("nbrdiff", med(nbr), lambda v: dec(v, 3), "median(rows/*/|log(taylor/exact) at gates rank_k minus rank_k1|)"),
        ("ratiocut", med(lambda r: r["cutoff_ratio_median"]), lambda v: dec(v, 2), "median(rows/*/cutoff_ratio_median)"),
        ("ratiotop", med(lambda r: r["ratio_top1"]), lambda v: dec(v, 2), "median(rows/*/ratio_top1)"),
        ("chordcut", med(lambda r: r["gates"]["rank_k"]["chord_dev"]), lambda v: dec(v, 3), "median(rows/*/gates/rank_k/chord_dev)"),
        ("chordtop", med(lambda r: r["gates"]["rank1"]["chord_dev"]), lambda v: dec(v, 2), "median(rows/*/gates/rank1/chord_dev)"),
        ("p1mean", mean(lambda r: r["p1_independent"]), pct, "mean(rows/*/p1_independent)"),
        ("noisecut", mean(lambda r: r["noise_p1_matched"]["cutoff"]), pct, "mean(rows/*/noise_p1_matched/cutoff)"),
        ("missimg", mean(lambda r: bool(r["misses"])), pct, "share of rows with a miss"),
        ("r2", med(lambda r: r["loglog_r2_top5"]), lambda v: dec(v, 4), "median(rows/*/loglog_r2_top5)"),
        ("resid", med(lambda r: r["loglog_resid_sd_top5"]), lambda v: dec(v, 3), "median(rows/*/loglog_resid_sd_top5)"),
        ("nbrabove", mean(lambda r: nbr(r) > np.log(r["cutoff_gap_ratio"])), pct,
         "share of rows where the difference of log(taylor/exact) between ranks k and k+1 exceeds log gap"),
    )
    counts = (
        ("nmissimg", lambda rows, k: sum(bool(r["misses"]) for r in rows), "rows with a miss"),
        ("missbelow", lambda rows, k: sum(bool(r["misses"]) and nbr(r) <= np.log(r["cutoff_gap_ratio"]) for r in rows),
         "rows with a miss where the difference between ranks k and k+1 does not exceed log gap"),
        ("nmiss", lambda rows, k: sum(len(r["misses"]) for r in rows), "misses over all rows"),
        ("missnotk", lambda rows, k: sum(m["true_rank"] != k for r in rows for m in r["misses"]), "misses not at true rank k"),
    )
    val = {}
    for ds in P.DATASETS:
        ref = P.REFERENCE_VARIANT[ds]
        runs = {}
        for v in P.SEED_VARIANTS:
            a = load(f"results/gates/{ds}_{v}_main.json")
            rows = a["rows"]
            assert a["provenance"]["per_class"] == P.N_PER_CLASS and len(rows) == a["provenance"]["n_images"]
            assert all(r["violation"] is None for r in rows) and a["pred_agreement"] == 1
            assert not any(m["true_rank"] == 1 for r in rows for m in r["misses"]), "the text says: the largest capsule is never missed"
            assert abs(np.mean([r["p1_independent"] for r in rows]) - S["runs"][f"{ds}/{v}/main"]["rank"]["taylor"]["p1"]["mean"]) < 1e-3
            runs[v] = rows
        src, glob = f"results/gates/{ds}_{ref}_main.json", f"results/gates/{ds}_seed*_main.json"
        for key, f, fmt, path in measures:
            vals = {v: f(runs[v]) for v in P.SEED_VARIANTS}
            val[ds, key] = vals
            put(f"gate.{ds}.{key}", vals[ref], fmt(vals[ref]), src, path)
            put(f"gate.{ds}.{key}.seedmin", min(vals.values()), fmt(min(vals.values())), glob, f"min over the three runs of {path}")
            put(f"gate.{ds}.{key}.seedmax", max(vals.values()), fmt(max(vals.values())), glob, f"max over the three runs of {path}")
        k = int(np.ceil(P.TOPK_FRACS[0] * runs[ref][0]["N"]))
        for key, f, path in counts:
            vals = [f(runs[v], k) for v in P.SEED_VARIANTS]
            put(f"gate.{ds}.{key}.seedmin", min(vals), str(min(vals)), glob, f"min over the three runs of the number of {path}")
            put(f"gate.{ds}.{key}.seedmax", max(vals), str(max(vals)), glob, f"max over the three runs of the number of {path}")
        for key, field in (("ratiocut", "cutoff_ratio_median"), ("ratiotop", "ratio_top1")):
            for q, short in ((0.05, "q05"), (0.95, "q95")):
                x = float(np.quantile([r[field] for r in runs[ref]], q))
                put(f"gate.{ds}.{key}.{short}", x, dec(x, 2), src, f"quantile {q} of rows/*/{field}")
        fd = max(abs(g["slope_at_1_fd"] - g["taylor"]) / abs(g["taylor"]) for v in runs for r in runs[v] for g in r["gates"].values())
        put(f"gate.{ds}.gateid", fd, sci(fd), glob, "max over the three runs, rows and gates of |slope_at_1_fd - taylor| / |taylor|")
        differ = [sum(r["p1_independent"] != r["p1_stored"] for r in runs[v]) for v in P.SEED_VARIANTS]
        put(f"gate.{ds}.p1differ.max", max(differ), str(max(differ)), glob,
            "max over the three runs of the number of rows whose p1_independent differs from p1_stored")
    for ds in P.DATASETS:
        for v in P.SEED_VARIANTS:
            assert val[ds, "p1mean"][v] > val[ds, "noisecut"][v], "the text says: fewer misses than random error of the same spread on every run"
            ratio = val[ds, "cutsd"][v] / val[ds, "loggap"][v]
            assert 0.5 < ratio < 0.75 if ds == "fashionmnist" else 0.75 < ratio < 1.25, \
                "the text says: the spread is about as large as the log gap on MNIST and CIFAR-10 and somewhat smaller on Fashion-MNIST"
            assert val[ds, "nbrdiff"][v] < 0.6 * val[ds, "cutsd"][v], "the text says: adjacent capsules differ less than the spread"
            assert val[ds, "nbrdiff"][v] < val[ds, "loggap"][v], "the text says: adjacent capsules differ by less than the log gap on every run"
    lo, hi = lambda ds, key: min(val[ds, key].values()), lambda ds, key: max(val[ds, key].values())
    assert hi("cifar10", "gapratio") < min(lo("mnist", "gapratio"), lo("fashionmnist", "gapratio")), "the text says: the gap is smallest on CIFAR-10"
    assert lo("mnist", "chordcut") > hi("fashionmnist", "chordcut") and lo("fashionmnist", "chordcut") > hi("cifar10", "chordcut"), \
        "the text says: curved at the cutoff on MNIST, less on Fashion-MNIST, nearly straight on CIFAR-10"
    assert min(lo(ds, "chordtop") for ds in P.DATASETS) > hi("mnist", "chordcut"), "the text says: the largest capsule is curved most"
    assert max(val["cifar10", "p1mean"][v] - val["cifar10", "noisecut"][v] for v in P.SEED_VARIANTS) < min(
        val[ds, "p1mean"][v] - val[ds, "noisecut"][v] for ds in ("mnist", "fashionmnist") for v in P.SEED_VARIANTS), \
        "the text says: least clearly on CIFAR-10"
    assert lo("cifar10", "missimg") > max(hi("mnist", "missimg"), hi("fashionmnist", "missimg")), "the text says: misses most often on CIFAR-10"
    share = lambda ds: [val[ds, "nbrdiff"][v] / val[ds, "cutsd"][v] for v in P.SEED_VARIANTS]
    assert min(share("cifar10")) > max(share("mnist") + share("fashionmnist")), "the text says: smaller than the spread by the smallest margin on CIFAR-10"
    x = max(hi(ds, "nbrdiff") for ds in P.DATASETS)
    put("gate.nbrdiff.max", x, dec(x, 3), "results/gates/*.json", "max over datasets and runs of gate.<dataset>.nbrdiff")
    put("prot.gatesteps", P.GATE_STEPS, str(P.GATE_STEPS), "explorer/protocol.py", "GATE_STEPS")
    put("prot.gatedraws", P.GATE_MATCHED_DRAWS, str(P.GATE_MATCHED_DRAWS), "explorer/protocol.py", "GATE_MATCHED_DRAWS")
    n = P.FIG_GATES_PER_CLASS * 10
    put("prot.figgates", n, str(n), "explorer/protocol.py", "FIG_GATES_PER_CLASS*10")
    before = submitted()
    for key in SUBMITTED_GATE_KEYS if before else ():
        put(f"submitted.{key}", before[key]["value"], before[key]["text"], "paper/submitted/generated/numbers.json", key)


SUBMITTED_GATE_KEYS = ("prot.gaten", "gate.cifar10.gapratio", "gate.mnist.ratiocut", "gate.mnist.p1mean", "gate.mnist.noise0p1",
                       "gate.sigma0p1", "gate.fashionmnist.r2")


def case_numbers():
    for ds in P.DATASETS:
        src = f"results/cache/figdata_{ds}.npz"
        cm = json.loads(str(np.load(ROOT / src)["case_metrics"]))
        for name, m in cm.items():
            b = f"case.{ds}.{name}"
            put(b + ".p1", m["p1"], pct(m["p1"], 0), src, f"case_metrics/{name}/p1")
            put(b + ".phi", m["phi"], dec(m["phi"], 2), src, f"case_metrics/{name}/phi")
            put(b + ".top1ratio", m["top1ratio"], dec(m["top1ratio"], 2), src, f"case_metrics/{name}/top1ratio",
                "Taylor / exact for the capsule with the largest exact effect")
            put(b + ".top1exact", m["top1_exact"], dec(m["top1_exact"], 3), src, f"case_metrics/{name}/top1_exact")
            cls = DATASETS[ds].classes
            put(b + ".label", m["label"], cls[m["label"]], src, f"case_metrics/{name}/label", "class name")
            put(b + ".pred", m["pred"], cls[m["pred"]], src, f"case_metrics/{name}/pred", "class name")


def outcomes_numbers():
    """Classification during group deletion (results/summary_outcomes.json)."""
    src = "results/summary_outcomes.json"
    O = load(src)["runs"]
    readings = (("orig", lambda d: 1 - d["prediction_changed"]["mean"], pct, "1 - prediction_changed/mean"),
                ("true", lambda d: d["correct"]["mean"], pct, "correct/mean"),
                ("margin", lambda d: d["margin"]["median"], signed, "margin/median"),
                ("cos", lambda d: d["cosine"]["median"], signed, "cosine/median"),
                ("len", lambda d: d["length"]["median"], dec, "length/median"))
    for ds in P.DATASETS:
        ref = P.REFERENCE_VARIANT[ds]
        base = f"runs/{ds}/{ref}/additivity/rankings/exact"
        A = O[f"{ds}/{ref}/additivity"]["rankings"]["exact"]
        put(f"out.{ds}.n", O[f"{ds}/{ref}/additivity"]["n_images"], intc(O[f"{ds}/{ref}/additivity"]["n_images"]),
            src, f"runs/{ds}/{ref}/additivity/n_images")
        points = (("intact", "intact"), ("b1", "b1"), ("b2", "b2"), ("b5", "b5"), ("b10", "b10"), ("kplus", "kplus"),
                  ("last", "last"), ("min", "pre_kmin"), ("peak", "peak"))
        for short, name in points:
            for key, value, f, path in readings:
                v = value(A["points"][name])
                put(f"out.{ds}.{short}.{key}", v, f(v), src, f"{base}/points/{name}/{path}")
            if "position" in A["points"][name]:
                v = A["points"][name]["position"]["median"]
                put(f"out.{ds}.{short}.pos", v, pct(v), src, f"{base}/points/{name}/position/median")
        for short, name in (("left", "left_original"), ("returned", "returned_among_left"),
                            ("kplus.left", "left_original_within_kplus"),
                            ("kplus.returned", "returned_within_kplus_among_left"),
                            ("peakafter", "peak_after_kplus"), ("runnerup", "takeover_is_intact_runner_up")):
            v = A["paths"][name]["mean"]
            put(f"out.{ds}.{short}", v, pct(v), src, f"{base}/paths/{name}/mean")

        seeds = [O[f"{ds}/{v}/main"]["rankings"]["exact"] for v in P.SEED_VARIANTS]
        where = f"over seeds of runs/{ds}/seed*/main/rankings/exact"
        for short, name in (("b1", "b1"), ("b5", "b5"), ("b10", "b10"), ("kplus", "kplus"), ("last", "last"),
                            ("min", "minimum"), ("peak", "peak")):
            for key, value, f, path in readings:
                if key in ("orig", "margin", "cos", "len"):
                    vals = [value(r["points"][name]) for r in seeds]
                    for end, v in (("min", min(vals)), ("max", max(vals))):
                        put(f"out.{ds}.runs.{short}.{key}.{end}", v, f(v), src, f"{end} {where}/points/{name}/{path}")
        for short, name in (("left", "left_original"), ("kplus.returned", "returned_within_kplus_among_left")):
            vals = [r["paths"][name]["mean"] for r in seeds]
            for end, v in (("min", min(vals)), ("max", max(vals))):
                put(f"out.{ds}.runs.{short}.{end}", v, pct(v), src, f"{end} {where}/paths/{name}/mean")

        low = A["points"]["pre_kmin"]["length"]
        put(f"out.{ds}.min.len.low", low["min"], dec(low["min"], 4), src, f"{base}/points/pre_kmin/length/min")
        put(f"out.{ds}.min.len.p01", low["p01"], dec(low["p01"], 4), src, f"{base}/points/pre_kmin/length/p01")
        for short, name in (("kplus", "kplus"), ("peak", "peak"), ("last", "last")):
            c = A["points"][name]["cosine_negative"]
            put(f"out.{ds}.{short}.cosneg", c["mean"], pct(c["mean"]), src, f"{base}/points/{name}/cosine_negative/mean")
            runs = [r["points"][name]["cosine_negative"] for r in seeds]
            v = min(x["mean"] for x in runs)
            put(f"out.{ds}.runs.{short}.cosneg.min", v, pct(v), src, f"min {where}/points/{name}/cosine_negative/mean")
            assert short == "kplus" or all(x["count"] == x["n"] for x in [c, *runs]), \
                "the text says: with routing run again every image has a negative cosine at the peak and at the last point"

        base = f"runs/{ds}/{ref}/misclassified/rankings/exact"
        Mis = O[f"{ds}/{ref}/misclassified"]["rankings"]["exact"]
        put(f"out.{ds}.mis.n", O[f"{ds}/{ref}/misclassified"]["n_images"], str(O[f"{ds}/{ref}/misclassified"]["n_images"]),
            src, f"runs/{ds}/{ref}/misclassified/n_images")
        for short, name in (("b1", "b1"), ("b5", "b5"), ("b10", "b10"), ("kplus", "kplus"), ("last", "last"),
                            ("min", "minimum"), ("peak", "peak")):
            for key, value, f, path in readings:
                if key in ("orig", "true"):
                    v = value(Mis["points"][name])
                    put(f"out.{ds}.mis.{short}.{key}", v, f(v), src, f"{base}/points/{name}/{path}")
        v = Mis["paths"]["takeover_is_true_label"]["mean"]
        put(f"out.{ds}.mis.takeover", v, pct(v), src, f"{base}/paths/takeover_is_true_label/mean")

        base = f"runs/{ds}/{ref}/additivity/rankings/taylor"
        T = O[f"{ds}/{ref}/additivity"]["rankings"]["taylor"]
        for short, name in (("b1", "b1"), ("b5", "b5"), ("b10", "b10"), ("last", "last"), ("min", "minimum"), ("peak", "peak")):
            v = 1 - T["points"][name]["prediction_changed"]["mean"]
            put(f"out.{ds}.taylor.{short}.orig", v, pct(v), src, f"{base}/points/{name}/1 - prediction_changed/mean")


def direction_numbers(S):
    """Length and direction of the class capsule where the cosine is read; short capsules
    (results/summary*.json, results/cosine/*.json)."""
    import inspect
    sys.path.insert(0, str(ROOT / "experiments"))
    import run_additivity as RA
    import run_outcomes as RO
    src = "results/summary.json"
    O = load("results/summary_outcomes.json")["runs"]
    G = load("results/summary_aggregation.json")["datasets"]
    up = lambda x: sci(float(np.ceil(x / 10 ** np.floor(np.log10(x)) * 10) / 10 * 10 ** np.floor(np.log10(x))))
    down = lambda x: sci(float(np.floor(x / 10 ** np.floor(np.log10(x)) * 10) / 10 * 10 ** np.floor(np.log10(x))))

    bound = lambda fn: [float(x) for x in re.findall(r"clamp_min\(([0-9.e-]+)\)", inspect.getsource(fn))]
    routed, fixed = bound(RO.lengths_and_cosine) + bound(RA.analyse), bound(AT.frozen_deletion)
    assert len(routed) == 2 and len(set(routed)) == 1 and len(fixed) == 1
    for key, v, fn in (("routed", routed[0], "run_outcomes.lengths_and_cosine, run_additivity.analyse"),
                       ("fixed", fixed[0], "explorer.attribution.frozen_deletion")):
        assert v == 10 ** round(np.log10(v))
        put(f"prot.cosclamp.{key}", v, f"10^{{{round(np.log10(v))}}}", "experiments, explorer", f"lower bound of the denominator in {fn}")

    lengths = [r["rankings"][rk]["points"][name]["length"]["min"] for r in O.values() for rk in r["rankings"]
               for name in r["rankings"][rk]["points"] if name != "intact"]
    put("out.len.low.all", min(lengths), down(min(lengths)), "results/summary_outcomes.json",
        "smallest length of the followed capsule at any summarised point of any run, set and ranking, rounded down")
    assert min(lengths) ** 2 > 1e6 * routed[0], "the text says: the bound never acts on a partial deletion"

    every, every_share = {}, {}
    for ds in P.DATASETS:
        ref = P.REFERENCE_VARIANT[ds]
        runs = {v: S["additivity"][ds] if v == ref else S["additivity_runs"][f"{ds}/{v}"] for v in P.SEED_VARIANTS}
        every.update({(ds, v): a for v, a in runs.items()})
        base = f"additivity/{ds}"
        L = {v: a["length_at_pre_kmin"] for v, a in runs.items()}
        put(f"add.{ds}.kmin.len", L[ref]["median"], dec(L[ref]["median"]), src, f"{base}/length_at_pre_kmin/median")
        for end, f in (("seedmin", min), ("seedmax", max)):
            v = f(x["median"] for x in L.values())
            put(f"add.{ds}.kmin.len.{end}", v, dec(v), src, f"{end[4:]} over seeds of length_at_pre_kmin/median")
        v = min(x["min"] for x in L.values())
        put(f"add.{ds}.kmin.len.low.seedmin", v, dec(v, 4), src, "min over seeds of length_at_pre_kmin/min")
        assert abs(L[ref]["median"] - NUMBERS[f"out.{ds}.min.len"]["value"]) < 1e-6, "additivity and classification summaries agree"
        assert NUMBERS[f"out.{ds}.min.len"]["value"] < min(NUMBERS[f"out.{ds}.{k}.len"]["value"]
                                                             for k in ("intact", "b1", "b2", "b5", "b10", "kplus", "last", "peak")), \
            "the text says: the capsule is shortest at the minimum"

        F = {v: a["frozen_direction"] for v, a in runs.items()}
        for point in ("peak", "last"):
            put(f"add.{ds}.{point}.cosfrozen", F[ref]["cos"][point]["median"], dec(F[ref]["cos"][point]["median"], 2),
                src, f"{base}/frozen_direction/cos/{point}/median")
            for end, f in (("seedmin", min), ("seedmax", max)):
                v = f(x["cos"][point]["median"] for x in F.values())
                put(f"add.{ds}.{point}.cosfrozen.{end}", v, dec(v, 2), src,
                    f"{end[4:]} over seeds of frozen_direction/cos/{point}/median")
            assert all(x["negative"][point]["count"] == x["negative"][point]["n"] == a["n_images"]
                       for x, a in zip(F.values(), runs.values())), \
                "the text says: with fixed couplings every image has a negative cosine at the peak and at the last point"
        share = {v: x["negative"]["kplus"]["mean"] for v, x in F.items()}
        lowest = min(share, key=share.get)
        put(f"add.{ds}.kplus.cosfrozen.neg", share[ref], pct(share[ref]), src, f"{base}/frozen_direction/negative/kplus/mean")
        put(f"add.{ds}.kplus.cosfrozen.neg.seedmin", share[lowest], pct(share[lowest]), src,
            "min over seeds of frozen_direction/negative/kplus/mean")
        assert min(share.values()) > 0.5, "the text says: negative at k+ on most images of every run"
        assert all(x["negative"]["kplus"]["n"] == a["n_images"] for x, a in zip(F.values(), runs.values())), \
            "the text says: the cosine of the vector sum is defined at every point read"
        every_share.update({(ds, v): s for v, s in share.items()})
        if ds != "mnist":
            assert lowest == max(runs, key=lambda v: runs[v]["calibration"]["tau"]) \
                == min(runs, key=lambda v: runs[v]["by_tau"]["1.0"]["kplus_frac"]["median"]), \
                "the text says: the lowest share at k+ is on the run with the largest delta, where k+ comes earliest"
        else:
            assert all(x["negative"]["kplus"]["count"] == x["negative"]["kplus"]["n"] for x in F.values()), \
                "the text says: on MNIST every image has a negative cosine at k+ under fixed couplings"

        N = G[ds]["variants"]["sum"]["norm"]
        for key, name in (("intact", "intact"), ("min", "min"), ("atk", "at_kplus")):
            put(f"agg.{ds}.sum.norm.{key}", N[name]["median"], dec(N[name]["median"], 2), "results/summary_aggregation.json",
                f"datasets/{ds}/variants/sum/norm/{name}/median")
        assert N["smallest"] ** 2 > 1e6 * fixed[0]
    v = max(get(a, "points/kplus/cos_frozen/median") for a in every.values())
    put("add.kplus.cosfrozen.max.all", v, dec(v, 2), src, "max over the nine runs of points/kplus/cos_frozen/median")
    assert v < -0.8, "the text says: almost opposite on every run"
    slope = {ds: (NUMBERS[f"mag.{ds}.taylor.slope.seedmin"]["value"], NUMBERS[f"mag.{ds}.taylor.slope.seedmax"]["value"]) for ds in P.DATASETS}
    assert slope["cifar10"][0] == min(x[0] for x in slope.values()) and slope["mnist"][1] == max(x[1] for x in slope.values()) \
        and slope["cifar10"][0] < 1 < slope["mnist"][1], "the abstract says: median slopes over all runs span the CIFAR-10 minimum to the MNIST maximum, on both sides of one"
    far = {ds: (NUMBERS[f"mag.{ds}.far.seedmin"]["value"], NUMBERS[f"mag.{ds}.far.seedmax"]["value"]) for ds in P.DATASETS}
    assert far["cifar10"][0] == min(x[0] for x in far.values()) and far["mnist"][1] == max(x[1] for x in far.values()) \
        and far["cifar10"][1] < far["fashionmnist"][0] <= far["fashionmnist"][1] < far["mnist"][0], \
        "the text says: the share is smallest on CIFAR-10 and largest on MNIST, on every run"
    assert NUMBERS["mag.fashionmnist.ratio.q05.seedmin"]["value"] > 0.95 and NUMBERS["mag.fashionmnist.taylor.slope.seedmin"]["value"] < 1, \
        "the text says: on Fashion-MNIST the fifth percentile is close to one, and a slope below one occurs"
    v = min(a["length_at_pre_kmin"]["min"] for a in every.values())
    put("add.kmin.len.low.all", v, down(v), src, "smallest length_at_pre_kmin/min over the nine runs, rounded down")
    assert v <= min(lengths), "the text says: the shortest capsule at any point read on any run"
    v = sorted(every_share.values())[2]
    put("add.kplus.cosfrozen.neg.others.min", v, pct(v), src,
        "lowest frozen_direction/negative/kplus/mean over the runs other than the two with the lowest share")
    assert sorted(every_share, key=every_share.get)[:2] == [
        min(((ds, v) for v in P.SEED_VARIANTS), key=every_share.get) for ds in ("fashionmnist", "cifar10")], \
        "the text says: the two lowest shares are one Fashion-MNIST run and one CIFAR-10 run"
    assert NUMBERS["add.cifar10.peak.cosfrozen.seedmax"]["value"] == max(
        NUMBERS[f"add.{ds}.peak.cosfrozen.seedmax"]["value"] for ds in P.DATASETS), \
        "the text says: the median cosine at the peak is at most the CIFAR-10 value on every run"
    v = min(G[ds]["variants"]["sum"]["norm"]["smallest"] for ds in P.DATASETS)
    put("agg.sum.norm.low.all", v, down(v), "results/summary_aggregation.json",
        "smallest norm of the vector sum at its grid minimum or at k+, most accurate runs, rounded down")

    src = "results/cosine/*.json"
    C = {(ds, v): load(f"results/cosine/{ds}_{v}.json") for ds in P.DATASETS for v in P.SEED_VARIANTS}
    put("prot.cos.nshort", P.COSINE_SHORTEST, str(P.COSINE_SHORTEST), "explorer/protocol.py", "COSINE_SHORTEST")
    put("prot.cos.nspread", P.COSINE_SPREAD, str(P.COSINE_SPREAD), "explorer/protocol.py", "COSINE_SPREAD")
    n = sum(len(c["records"]) for c in C.values())
    put("cosprec.nimages", n, intc(n), src, "records over the nine runs")
    for c in C.values():
        groups = [r["group"] for r in c["records"]]
        assert c["provenance"]["limit"] is None and groups.count("shortest") == P.COSINE_SHORTEST \
            and groups.count("spread") == P.COSINE_SPREAD
        assert c["checks"]["reproduced"], "the text says: the stored values were reproduced on every image"
        assert all(r["minimum_again"]["same_position"] for r in c["records"]), \
            "the text says: the minimum is at the same position with the routing in double precision"

    def diff(c, setting, point, group=None, key="cosine", part=None):
        at = lambda r, s: r["settings"][s][point] if part is None else r["settings"][s][part][point]
        return np.array([abs(at(r, setting)[key] - at(r, "reference")[key]) for r in c["records"]
                         if group is None or r["group"] == group])

    worst = {r: diff(c, "as_run", "minimum").max() for r, c in C.items()}
    put("cosprec.min.cos.max", max(worst.values()), up(max(worst.values())), src,
        "max over runs and images of |cosine as run - reference| at the minimum, rounded up")
    put("cosprec.min.cos.max.seedmin", min(worst.values()), down(min(worst.values())), src,
        "min over runs of that maximum, rounded down")
    for group in ("shortest", "spread"):
        med = [float(np.median(diff(c, "as_run", "minimum", group))) for c in C.values()]
        put(f"cosprec.min.cos.{group}.median.min", min(med), down(min(med)), src, f"min over runs of the median over the {group} images, rounded down")
        put(f"cosprec.min.cos.{group}.median.max", max(med), up(max(med)), src, f"max over runs of the median over the {group} images, rounded up")
    assert all(np.median(diff(c, "as_run", "minimum", "shortest")) > np.median(diff(c, "as_run", "minimum", "spread")) for c in C.values()), \
        "the text says: the difference is larger for the shorter capsules on every run"
    at_k = {r: diff(c, "as_run", "kplus").max() for r, c in C.items()}
    put("cosprec.kplus.cos.max", max(at_k.values()), up(max(at_k.values())), src,
        "max over runs and images of |cosine as run - reference| at k+, rounded up")
    assert all(at_k[r] < worst[r] for r in C), "the text says: smaller at k+ than at the minimum on every run"
    at_end = {r: [x["k_min"] == x["k_plus"] for x in c["records"]] for r, c in C.items()}
    n_end = sum(map(sum, at_end.values()))
    put("cosprec.kplus.same.count", n_end, str(n_end), src, "records with k_min equal to k_plus, nine runs")
    n_runs = sum(any(f) for f in at_end.values())
    put("cosprec.kplus.same.runs.word", n_runs, WORDS[n_runs], src, "runs with such a record")
    rest = max(diff(c, "as_run", "kplus")[~np.array(at_end[r])].max() for r, c in C.items())
    put("cosprec.kplus.cos.others.max", rest, up(rest), src,
        "max |cosine as run - reference| at k+ over the records with k_min different from k_plus, rounded up")
    top = max(C, key=at_k.get)
    assert at_end[top][int(np.argmax(diff(C[top], "as_run", "kplus")))], \
        "the text says: the largest difference at k+ is on an image whose minimum is at k+"
    assert all(any(at_end[r]) for r in sorted(every_share, key=every_share.get)[:2]), \
        "the text says: on the runs with the lowest share the minimum is reached at k+ on part of the images"
    v = max(diff(c, "without_tf32", "minimum").max() for c in C.values())
    put("cosprec.min.cos.notf.max", v, up(v), src, "the same without TF32, rounded up")
    assert v < 0.05 * min(worst.values()), "the text says: TF32 is the source of nearly all of the difference"
    v = max(max(abs(r["settings"]["routing_double"]["minimum"]["cosine"] - r["settings"]["as_run"]["minimum"]["cosine"])
                for r in c["records"]) for c in C.values())
    put("cosprec.min.cos.routing.max", v, up(v), src,
        "max |cosine with the routing in double precision - cosine as run| at the minimum, same capsules, rounded up")
    v = max(max(r["settings"]["as_run"]["minimum"]["vector_error"] for r in c["records"]) for c in C.values())
    put("cosprec.min.vec.max", v, up(v), src, "max of settings/as_run/minimum/vector_error, rounded up")
    for point, key in (("grid_minimum", "min"), ("kplus", "kplus")):
        v = max(diff(c, "as_run", point, part="fixed").max() for c in C.values())
        put(f"cosprec.fixed.{key}.cos.max", v, up(v), src,
            f"max |cosine of the vector sum, votes as run - votes of the reference| at {point}, rounded up")
    v = min(min(r["settings"]["as_run"]["minimum"]["length"] for r in c["records"]) for c in C.values())
    put("cosprec.min.len.low", v, down(v), src, "smallest settings/as_run/minimum/length, rounded down")
    assert abs(v - NUMBERS["add.kmin.len.low.all"]["value"]) < 1e-6, "the sample contains the shortest capsule of the nine runs"


def aggregation_numbers():
    """Group deletion from vector aggregation to routing (results/summary_aggregation.json)."""
    src = "results/summary_aggregation.json"
    G = load(src)["datasets"]
    sens = {"0.1": "tau01", "1.0": "tau1", "10.0": "tau10"}
    short = {"projection": "proj", "sum": "sum", "fixed": "fixed", "routed": "routed", "uniform": "uniform",
             "one_update": "one"}
    for ds in P.DATASETS:
        D, b, base = G[ds], f"agg.{ds}", f"datasets/{ds}"

        def emit(key, path, f, stat="median"):
            v = get(D, f"{path}/{stat}")
            put(f"{b}.{key}", v, f(v), src, f"{base}/{path}/{stat}")

        put(f"{b}.n", D["n_images"], intc(D["n_images"]), src, f"{base}/n_images")
        emit("kplusfrac", "kplus_frac", pct)
        for name, k in short.items():
            V = f"variants/{name}"
            emit(f"{k}.min", f"{V}/min", lambda v: signed(v) if name == "projection" else dec(v))
            emit(f"{k}.rebound", f"{V}/rebound", lambda v: dec(v, 2))
            emit(f"{k}.atk", f"{V}/at_kplus", lambda v: signed(v, 2) if name == "projection" else dec(v, 2))
            emit(f"{k}.risek", f"{V}/rise_to_kplus", lambda v: dec(v, 2))
            emit(f"{k}.risek.above", f"{V}/rise_to_kplus_above_tol", pct, "mean")
            emit(f"{k}.rebound.above", f"{V}/rebound_above_tol", pct, "mean")
            if name != "projection":
                emit(f"{k}.cos", f"{V}/cos_at_kplus", signed)
            if "length" in D["variants"][name]:
                emit(f"{k}.intact", f"{V}/intact_length", lambda v: dec(v, 2))
                emit(f"{k}.len.min", f"{V}/length/min", dec)
                emit(f"{k}.len.rebound", f"{V}/length/rebound", lambda v: dec(v, 2))
                emit(f"{k}.len.atk", f"{V}/length/at_kplus", lambda v: dec(v, 2))
            if name in ("fixed", "uniform", "one_update"):
                emit(f"{k}.share", f"{V}/length/rebound_over_routed", pct)
                emit(f"{k}.share.q25", f"{V}/length/rebound_over_routed", pct, "q25")
                emit(f"{k}.share.q75", f"{V}/length/rebound_over_routed", pct, "q75")
                emit(f"{k}.share.above", f"{V}/length/rebound_over_routed/share_above_one", pct, "mean")
                emit(f"{k}.mindiff", f"{V}/length/min_minus_routed", signed)
            if name in ("uniform", "one_update"):
                emit(f"{k}.same", f"{V}/same_prediction", pct, "mean")
        emit("proj.sign", "variants/projection/changes_sign", pct, "mean")
        emit("proj.negk", "variants/projection/negative_at_kplus", pct, "mean")
        for name in ("fixed", "uniform"):
            O = f"own_order/{name}"
            emit(f"{name}.own.abovebudget", f"{O}/rebound_above_budget", pct, "mean")
            for f, tag in sens.items():
                emit(f"{name}.own.{tag}.kplusfrac", f"{O}/by_tau/{f}/kplus_frac", pct)
                emit(f"{name}.own.{tag}.rise", f"{O}/by_tau/{f}/rise", lambda v: dec(v, 2))
                emit(f"{name}.own.{tag}.above", f"{O}/by_tau/{f}/rise_above_tol", pct, "mean")


def figure_numbers():
    """Pairs the log-log magnitude figure cannot draw (non-positive estimate or effect)."""
    drop = {"taylor": {}, "taylor_frozen": {}}
    for ds in P.DATASETS:
        src = f"results/cache/figdata_{ds}.npz"
        d = np.load(ROOT / src)
        ex = d["mag_exact"]
        for m in drop:
            drop[m][ds] = int(((ex <= 0) | (d[f"mag_{m}"] <= 0)).sum())
    for m, short in (("taylor", "taylor"), ("taylor_frozen", "frozen")):
        n = sum(drop[m].values())
        where = sorted(ds for ds, v in drop[m].items() if v)
        put(f"fig.magdrop.{short}", n, intc(n), "results/cache/figdata_*.npz", f"mag_exact, mag_{m}",
            "pairs omitted from the log-log plot; datasets: " + ", ".join(where))
    assert all(v == 0 for ds, v in drop["taylor_frozen"].items() if ds != "cifar10") and \
        all(v == 0 for ds, v in drop["taylor"].items() if ds != "cifar10"), "caption says: only on CIFAR-10"


TEXT_KEYS = {"cost.gpu", "prot.trainseeds", "cost.browser.chrome"} | {f"prot.seedlabel.{v}" for v in P.SEED_VARIANTS}
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def run_routing_numbers(S):
    """Routing over the iterations on the main set of every run (results/summary.json), and the
    intervals of the misclassified sets without strata (results/fidelity/*.json)."""
    from collections import Counter
    import summarize as SM
    src = "results/summary.json"
    runs = [S["runs"][f"{ds}/{v}/main"]["routing"] for ds in P.DATASETS for v in P.SEED_VARIANTS]
    ent = min(r["entropy_iter"]["mean"][-1] for r in runs)
    put("route.ent.last.min.all", ent, dec(np.floor(ent * 1000) / 1000, 3), src,
        "min over the nine runs of runs/<dataset>/<run>/main/routing/entropy_iter/mean/-1, rounded down")
    cons = max(abs(r["consensus_iter_last_change"]["mean"]) for r in runs)
    put("route.cons.last.max.all", cons, dec(np.ceil(cons * 100) / 100, 2), src,
        "max over the nine runs of |runs/<dataset>/<run>/main/routing/consensus_iter_last_change/mean|, rounded up")
    smallest = []
    for ds in P.DATASETS:
        ref = P.REFERENCE_VARIANT[ds]
        recs = {s: json.loads((RES / "fidelity" / f"{ds}_{ref}_{s}.json").read_text())["records"]
                for s in ("main", "misclassified")}
        smallest.append(min(Counter(r["label"] for r in recs["misclassified"]).values()))
        for read, stat in ((lambda r: r["deletion"]["exact"]["rebound"], np.median),
                           (lambda r: r["entropy_top1_iter"][-1], np.mean)):
            iv = {s: SM.ci([read(r) for r in rs], [0] * len(rs), stat=stat)[1] for s, rs in recs.items()}
            assert iv["misclassified"][0] > iv["main"][1], \
                "the text says: without strata the intervals of the main and misclassified sets do not overlap"
    put("mis.minclass.word", min(smallest), WORDS[min(smallest)], "results/fidelity/*_misclassified.json",
        "fewest images of one class in the misclassified set of a most accurate run")


def text_checks():
    """Statements in the text that the generated values must keep true."""
    for ds in P.DATASETS:
        assert NUMBERS[f"del.{ds}.mis.exact.rebound.lo"]["value"] > NUMBERS[f"del.{ds}.exact.rebound.hi"]["value"], \
            "the text says: the rebound intervals of the main and misclassified sets do not overlap"
        assert NUMBERS[f"mis.route.{ds}.enttop.final.lo"]["value"] > NUMBERS[f"route.{ds}.enttop.final.hi"]["value"], \
            "the text says: the entropy intervals of the main and misclassified sets do not overlap"
    N = NUMBERS
    for ds in P.DATASETS:
        figdata = np.load(ROOT / "results" / "cache" / f"figdata_{ds}.npz")
        n = int(figdata["N"])
        k = figdata["ks"] * n
        part = (k >= 1) & (k < n - 0.5)
        for mk, m in (("gC", "g_C"), ("gA", "g_A")):
            assert abs(N[f"del.{ds}.{mk}.argmin"]["value"] - N[f"arch.{ds}.lastbudget"]["value"]) < 0.5 / n, \
                "the text says: the sensitivity rankings reach their minimum at the largest evaluated count below N"
            assert N[f"del.{ds}.{mk}.rebound"]["value"] == 0, "the text says: the sensitivity rankings show no rebound"
            med = np.median(figdata[f"curve_{m}"][:, part], 0)
            rise = max(med[j] - med[:j + 1].min() for j in range(len(med)))
            assert np.argmin(med) == len(med) - 1, "the text says: the median curves fall to their lowest value at the last count"
            rising = (ds, m) in (("mnist", "g_A"), ("cifar10", "g_C"))
            assert rise > 0.05 if rising else rise < 0.02, \
                "the text says: the median curves of g_A on MNIST and g_C on CIFAR-10 rise at intermediate counts"
    assert N["add.kmin.len.low.all"]["value"] <= N["out.len.low.all"]["value"], \
        "the text says: the shortest followed capsule at any point read on any run is at the minimum before k+"
    low = {ds: N[f"add.{ds}.tau10.rise.above.seedmin"]["value"] for ds in P.DATASETS}
    assert low["fashionmnist"] == min(low.values()) and N["add.fashionmnist.rise.above.seedmin"]["value"] == min(
        N[f"add.{ds}.rise.above.seedmin"]["value"] for ds in P.DATASETS), \
        "the text says: the share with a rise, lowered by a larger tolerance, is lowest on Fashion-MNIST"
    share = {(ds, pt): abs(N[f"add.{ds}.{pt}.R"]["value"]) / abs(N[f"add.{ds}.{pt}.IR"]["value"] - N[f"add.{ds}.{pt}.IF"]["value"])
             for ds in P.DATASETS for pt in ("b1", "b2", "b5", "b10", "kmin", "kplus")}
    assert all(share["cifar10", pt] <= 0.1 for pt in ("b1", "b2", "b5", "b10", "kmin", "kplus")) and all(
        share["fashionmnist", pt] < 0.5 for pt in ("b5", "b10", "kmin", "kplus")) and all(
        share["mnist", pt] >= 0.5 for pt in ("b1", "b2", "b5", "b10")), \
        "the text says: R against the gap between I_R and I_F: at most a tenth on CIFAR-10, below half on Fashion-MNIST, at least half on MNIST"
    for ds in ("mnist", "cifar10"):
        assert N[f"add.{ds}.rise.count"]["value"] == N[f"add.{ds}.n"]["value"], f"the text says: a rise on all {ds} images"
    cos = {ds: (N[f"add.{ds}.kplus.cosfrozen.seedmin"]["value"], N[f"add.{ds}.kplus.cosfrozen.seedmax"]["value"])
           for ds in P.DATASETS}
    assert cos["mnist"][0] == min(c[0] for c in cos.values()) and cos["cifar10"][1] == max(c[1] for c in cos.values()), \
        "the text gives the cosine at k+ over all runs from the MNIST minimum to the CIFAR-10 maximum"
    assert N["add.fashionmnist.kmin.cosroute.seedmax"]["value"] == \
        max(N[f"add.{ds}.kmin.cosroute.seedmax"]["value"] for ds in P.DATASETS), "the text says: at most, on any run"
    for ds in ("mnist", "cifar10"):
        for k in ("rise", "grid.route.rebound"):
            assert N[f"add.{ds}.{k}"]["value"] == N[f"add.{ds}.{k}.seedmax"]["value"], \
                "the text says: the most accurate run has the largest rise and rebound on MNIST and CIFAR-10"
    mag = "mag.cifar10.taylor"
    assert N[f"{mag}.slope"]["value"] == N[f"{mag}.slope.seedmax"]["value"] < 1 and \
        N[f"{mag}.rell1"]["value"] == N[f"{mag}.rell1.seedmin"]["value"], \
        "the text says: on CIFAR-10 the most accurate run has the slope closest to one and the smallest relative error"
    low = "add.fashionmnist.seed456"
    assert N[f"{low}.rise.above"]["value"] == N["add.fashionmnist.rise.above.seedmin"]["value"] and \
        N[f"{low}.tau"]["value"] == max(N[f"add.fashionmnist.{v}.tau"]["value"] for v in P.SEED_VARIANTS), \
        "the text says: the lowest share belongs to the run with the largest tolerance"
    assert N["add.mnist.abovebudget.seedmin"]["value"] > 0.95 and N["add.fashionmnist.abovebudget.seedmin"]["value"] > 0.5 \
        and N["add.cifar10.hasfloor.seedmin"]["value"] > 0.5, "the text says: the two further checks hold on every run"
    for ds in P.DATASETS:
        assert N[f"add.{ds}.kmin.flip.seedmin"]["value"] > 0.5, "the text says: another class on most images"
        assert all(N[f"add.{ds}.{v}.grid.frozen.rebound"]["value"] > 0.5 * N[f"add.{ds}.{v}.grid.route.rebound"]["value"]
                   for v in P.SEED_VARIANTS), "the text says: most of the rebound remains on every run"
    assert N["conf.nreject"]["value"] == N["prot.ntests"]["value"], "the text says: all tests reject"
    val = lambda k: N[k]["value"]
    instant, flow, attention = P.RESPONSE_LIMITS_MS
    for ds in P.DATASETS:
        for dev in ("cuda", "cpu"):
            a = lambda k: val(f"cost.{ds}.{dev}.app.{k}")
            assert val(f"cost.{ds}.{dev}.grad") < instant and a("gradient") < instant, \
                "the text says: gradient attribution under the first limit on both devices, in both measurements"
            assert a("plain") > flow and a("first") > flow, "the text says: the server part of a new image exceeds the second limit"
            assert 0.9 * flow < a("rerun") < 2 * flow and a("rerun") > 5 * instant, \
                "the text says: a rerun takes about one second or more, above the first limit"
            largest = max(("trace", "attributions", "curves", "page", "other"), key=a)
            assert largest == ("other" if dev == "cuda" else "attributions") and (dev == "cuda" or a("exact") > 0.9 * a("attributions")), \
                "the text says: the remainder is the largest part on the GPU, exact ablation on the CPU"
        assert N[f"cost.{ds}.cuda.app.mb"]["text"] == N[f"cost.{ds}.cpu.app.mb"]["text"], "the table gives one page size per dataset"
        assert N[f"cost.{ds}.cuda.app.rerun.s"]["text"] == N[f"cost.{ds}.cpu.app.rerun.s"]["text"], \
            "the text says: the rerun takes the same time on either device"
        assert val(f"cost.{ds}.cpu.app.plain") > attention if ds == "cifar10" else val(f"cost.{ds}.cpu.app.plain") < attention, \
            "the text says: only CIFAR-10 on the CPU exceeds the third limit"
        assert val(f"cost.{ds}.cuda.app.plain") < attention / 2, "the text says: a few seconds on the GPU"
    shares = {f"{ds}.{dev}": val(f"cost.{ds}.{dev}.app.gradshare") for ds in P.DATASETS for dev in ("cuda", "cpu")}
    assert max(shares, key=shares.get) == "fashionmnist.cuda", "the text gives the largest share of the gradient attributions"
    for dev in ("cuda", "cpu"):
        firsts = [val(f"cost.{ds}.{dev}.app.first") for ds in P.DATASETS]
        assert firsts[0] <= firsts[1] + 50 and max(firsts) == firsts[2], "the text gives the first load as MNIST to CIFAR-10"
        assert N[f"cost.mnist.{dev}.app.other.s"]["text"] == N[f"cost.fashionmnist.{dev}.app.other.s"]["text"], \
            "the text gives one remainder for MNIST and Fashion-MNIST"
    assert N["cost.mnist.cuda.app.mb"]["text"] == N["cost.fashionmnist.cuda.app.mb"]["text"], "the text gives one page size for both"
    assert all(val(f"cost.{ds}.{dev}.grad") <= val("cost.cifar10.cpu.grad") for ds in P.DATASETS for dev in ("cuda", "cpu")), \
        "the text says: at most the CIFAR-10 CPU time, on either device"
    assert N["cost.mnist.cuda.ratio"]["text"] == N["cost.fashionmnist.cuda.ratio"]["text"], "the text gives one GPU ratio for both"
    assert all(abs(val(f"cost.{ds}.cuda.app.other") / val(f"cost.{ds}.cuda.app.rerun") - 1) < 0.1 for ds in P.DATASETS), \
        "the text says: the remainder is as long as a rerun"
    assert all(len(json.loads((ROOT / "results" / "cost.json").read_text())["results"][ds][dev]["app"]["images"]) == P.COST_IMAGES
               for ds in P.DATASETS for dev in ("cuda", "cpu")), "the text gives the number of images from the protocol"
    browser = json.loads((ROOT / "results" / "cost_browser.json").read_text())
    assert all(browser["results"][ds][dev]["images"] == json.loads((ROOT / "results" / "cost.json").read_text())
               ["results"][ds][dev]["app"]["images"] for ds in P.DATASETS for dev in ("cuda", "cpu")), \
        "the text says: the served tool is opened at the images of the server runs"
    assert "RTX" in browser["provenance"]["browser"]["webgl_renderer"], "the text says: the graphics hardware draws the scene"
    cells = [browser["results"][ds][dev] for ds in P.DATASETS for dev in ("cuda", "cpu")]
    assert all(n == 1 for c in cells for n in c["connections"]), "the text says: every page keeps its one connection"
    for ds in P.DATASETS:
        for dev in ("cuda", "cpu"):
            scene, complete = (val(f"cost.{ds}.{dev}.browser.{k}") for k in ("scene", "complete"))
            assert val(f"cost.{ds}.{dev}.app.plain") < scene < complete, \
                "the text says: the scene is drawn before the page is complete, and both later than the server's response"
            assert complete > flow, "the text says: above the limit for an uninterrupted flow of thought"
        assert val(f"cost.{ds}.cuda.browser.complete") < attention < val("cost.cifar10.cpu.browser.complete"), \
            "the text says: under the attention limit on the GPU, above it for CIFAR-10 on the CPU"
        assert val(f"cost.{ds}.cuda.browser.complete") <= val("cost.cifar10.cuda.browser.complete") \
            and val("cost.mnist.cuda.browser.complete") <= val(f"cost.{ds}.cuda.browser.complete"), \
            "the text gives the GPU range from MNIST to CIFAR-10"
        assert val("cost.mnist.cpu.browser.complete") <= val(f"cost.{ds}.cpu.browser.complete") \
            <= val("cost.cifar10.cpu.browser.complete"), "the text gives the CPU range from MNIST to CIFAR-10"
    assert val("cost.app.maxdiff") < 0.03, "the caption says: the two totals differ by a few per cent at most"
    assert N["cost.mnist.cuda.app.rerun.s"]["text"] == N["cost.fashionmnist.cuda.app.rerun.s"]["text"] != N["cost.cifar10.cuda.app.rerun.s"]["text"], \
        "the text gives one rerun time for MNIST and Fashion-MNIST and another for CIFAR-10"
    assert all(val(f"cost.{ds}.cpu.grad") <= val("cost.cifar10.cpu.grad") < val("prot.interactivems") for ds in P.DATASETS), \
        "the text says: CIFAR-10 is the slowest case for the gradient attributions on the CPU, under the first response-time limit"
    for ds in P.DATASETS:
        assert val(f"out.{ds}.n") == val(f"add.{ds}.n"), "the classification table uses the additivity set"
        assert val(f"out.{ds}.min.margin") < 0 < val(f"out.{ds}.kplus.margin") < val(f"out.{ds}.intact.margin"), \
            "the text says: the median margin is negative at the minimum and positive at k+, below the intact one"
        assert val(f"out.{ds}.min.orig") < 0.5 and val(f"out.{ds}.left") > 0.5, "the text says: another class on most images"
        assert val(f"out.{ds}.kplus.cos") < -0.9 and val(f"out.{ds}.runs.kplus.cos.max") < -0.9, \
            "the text says: largely reversed at k+"
        assert val(f"out.{ds}.returned") > 0.99 and val(f"out.{ds}.kplus.orig") > 0.9, "the text says: the originally predicted class is the prediction again"
        assert val(f"out.{ds}.runs.left.min") > 0.5, "the text says: the class changes on most images on every run"
        assert val(f"out.{ds}.mis.kplus.orig") >= val("out.fashionmnist.mis.kplus.orig"), "the text says: at least, on Fashion-MNIST"
        for short in ("returned", "kplus.returned", "kplus.orig"):
            assert val(f"out.fashionmnist.{short}") <= val(f"out.{ds}.{short}") <= val(f"out.mnist.{short}"), \
                "the text gives these as Fashion-MNIST to MNIST"
        assert val("out.cifar10.min.pos") <= val(f"out.{ds}.min.pos") <= val("out.mnist.min.pos") and \
            val("out.cifar10.mis.min.true") <= val(f"out.{ds}.mis.min.true") <= val("out.mnist.mis.min.true"), \
            "the text gives these as CIFAR-10 to MNIST"
    for ds in P.DATASETS:
        a = lambda k: val(f"agg.{ds}.{k}")
        assert val(f"agg.{ds}.n") == val(f"add.{ds}.n"), "the aggregation table uses the additivity set"
        for mine, theirs in (("fixed.min", "grid.frozen.min"), ("routed.min", "grid.route.min"),
                             ("fixed.rebound", "grid.frozen.rebound"), ("routed.rebound", "grid.route.rebound"),
                             ("sum.cos", "kplus.cosfrozen"), ("kplusfrac", "kplusfrac")):
            assert abs(a(mine) - val(f"add.{ds}.{theirs}")) < 1e-6, f"aggregation and additivity summaries agree on {mine}"
        assert abs(a("routed.cos") - val(f"out.{ds}.kplus.cos")) < 1e-6, "aggregation and classification summaries agree"
        assert abs(a("fixed.own.tau1.rise") - val(f"add.{ds}.ownrise")) < 1e-6, "the own-order rise is that of the additivity analysis"
        assert 0.85 < a("fixed.share") < 0.95 and a("fixed.share") < a("uniform.share") < a("one.share") < 1, \
            "the text says: about nine tenths with fixed couplings, less than without routing"
        assert a("uniform.share") > 0.95, "the text says: within a few per cent of the routed rebound"
        assert abs(a("fixed.mindiff")) < 0.005 and abs(a("uniform.mindiff")) < 0.005 and abs(a("one.mindiff")) < 0.005, \
            "the text says: the minimum is as low without routing"
        assert val("agg.fashionmnist.fixed.mindiff") <= a("fixed.mindiff") <= val("agg.cifar10.fixed.mindiff"), \
            "the text gives this range as Fashion-MNIST to CIFAR-10"
        assert a("proj.sign") == 1 and a("proj.negk") >= val("agg.fashionmnist.proj.negk") > 0.95, \
            "the text says: the projection becomes negative on every image"
        assert a("proj.risek") < 1e-9 and a("proj.risek.above") <= val("agg.cifar10.proj.risek.above") < 0.05, \
            "the text says: the projection only falls up to k+"
        assert a("sum.rebound") < a("fixed.rebound"), "the text says: the squash enlarges the rebound relative to the intact value"
        assert a("sum.norm.atk") > 3 * a("sum.norm.min"), "the text says: at k+ the sum is much longer than at its minimum"
        assert a("uniform.rebound.above") == 1 and a("one.rebound.above") == 1, "the text says: a rebound on every image without routing"
        assert a("uniform.intact") < a("one.intact") < a("routed.intact"), "the text says: shorter without routing"
        assert a("uniform.rebound") > a("routed.rebound"), "the text says: larger relative to the shorter intact capsule"
        assert all(a(f"uniform.own.{tag}.above") == 1 for tag in ("tau01", "tau1", "tau10")), \
            "the text says: an own-order rise on every image at all three tolerances"
        assert a("uniform.own.tau1.rise") >= val("agg.fashionmnist.uniform.own.tau1.rise"), "the text says: at least, on Fashion-MNIST"
        assert a("fixed.own.tau1.above") > 0.9 and a("one.share.above") < 0.05 and a("uniform.share.above") < 0.05, \
            "the text says: a rise on most images at the main tolerance; routed rebound the largest on most images"
    assert val("agg.mnist.uniform.atk") > 1 and val("agg.cifar10.uniform.atk") > 1 > val("agg.fashionmnist.uniform.atk"), \
        "the text says: longer than intact at k+ on MNIST and CIFAR-10"
    assert all(N[f"out.mnist.{q}.orig"]["text"] == N[f"out.mnist.{q}.true"]["text"]
               for q in ("intact", "b1", "b2", "b5", "b10", "kplus", "last", "min", "peak")), \
        "the caption says: the first two MNIST rows coincide"
    assert all(val(f"out.{ds}.runs.kplus.orig.min") < val(f"out.{ds}.kplus.orig") for ds in ("fashionmnist", "cifar10")), \
        "the text says: lower on another run"
    assert all(val("out.cifar10.runnerup") <= val(f"out.{ds}.runnerup") <= val("out.fashionmnist.runnerup") for ds in P.DATASETS), \
        "the text gives the runner-up share as CIFAR-10 to Fashion-MNIST"
    assert abs(val("out.mnist.kplus.cos")) > abs(val("out.fashionmnist.kplus.cos")) > abs(val("out.cifar10.kplus.cos")), \
        "the text says: most completely on MNIST and least on CIFAR-10"


def write():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by scripts/make_numbers.py -- do not edit.",
             "% \\V{key} prints a number; an unknown key stops the build.",
             "\\makeatletter",
             "\\newcommand{\\V}[1]{\\ifcsname num@#1\\endcsname\\csname num@#1\\endcsname"
             "\\else\\PackageError{numbers}{Unknown number key '#1'}{Run scripts/make_numbers.py}\\fi}",
             ]
    used = set()
    for tex in sorted(OUT.parent.glob("*.tex")):
        if tex.name != "manuscript_diff.tex":
            used |= set(re.findall(r"\\V\{([^}]*)\}", tex.read_text()))
    keys = sorted(k for k in NUMBERS if k in used) if used else sorted(NUMBERS)
    for k in keys:
        t = NUMBERS[k]["text"]
        body = t if NUMBERS[k].get("note") == "class name" or k in TEXT_KEYS or k.endswith(".word") else f"\\ensuremath{{{t}}}"
        lines.append(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{body}}}")
    lines.append("\\makeatother")
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    (OUT / "numbers.json").write_text(json.dumps(dict(sorted(NUMBERS.items())), indent=1))
    print(f"wrote {len(NUMBERS)} numbers to paper/minor_revision/generated/numbers.json, {len(keys)} of them to numbers.tex")


def main():
    S = json.loads((RES / "summary.json").read_text())
    protocol_numbers()
    architecture_numbers()
    fidelity_numbers(S)
    additivity_numbers(S)
    additivity_run_numbers(S)
    tolerance_numbers(S)
    confirmatory_numbers(S)
    robustness_numbers(S)
    run_range_numbers(S)
    margin_numbers()
    outcomes_numbers()
    aggregation_numbers()
    direction_numbers(S)
    sanity_numbers()
    cost_numbers()
    gate_numbers()
    tie_numbers()
    union_numbers()
    precision_numbers()
    case_numbers()
    run_routing_numbers(S)
    figure_numbers()
    text_checks()
    write()


if __name__ == "__main__":
    main()
