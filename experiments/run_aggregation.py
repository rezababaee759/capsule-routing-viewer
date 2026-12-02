#!/usr/bin/env python3
"""
Group deletion from vector aggregation to routing (PROTOCOL.md, "Aggregation against routing").

On the additivity set of the reference run, the capsules are removed in descending order of the
exact effect Δ and the class capsule ĵ of the intact input is followed through

    projection   Σ of the contributions to s_ĵ projected on its intact direction (couplings fixed)
    sum          ‖s_ĵ‖, couplings fixed
    fixed        ‖squash(s_ĵ)‖, couplings fixed
    routed       routing run again (read from results/outcomes)
    uniform      every coupling 1/K, no routing
    one_update   one routing update instead of two, run again after every removal

and, for the closed forms, in the order of the variant's own single effects.

    python experiments/run_aggregation.py --dataset mnist

Writes results/aggregation/<dataset>_<variant>.npz (curves on the deletion grid and readings,
one row per image) and .json (provenance, calibration and the agreement with stored results).
"""

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import RESULTS, md5, provenance, set_determinism                 # noqa: I100

from run_additivity import calibrate, deletion_grid, drawup                  # noqa: E402
from run_outcomes import keep_masks, lengths_and_cosine                      # noqa: E402

from explorer import attribution as AT                                       # noqa: E402
from explorer import protocol as P                                           # noqa: E402
from explorer.registry import DATASETS, ROUTING_ITERS                        # noqa: E402

CURVES = ("projection", "sum", "sum_cos", "fixed", "fixed_own", "uniform_sum", "uniform_cos", "uniform",
          "uniform_own", "one_update", "one_update_cos", "routed", "routed_cos")
UNIFORM_ITERS, ONE_UPDATE_ITERS = 1, 2


@contextlib.contextmanager
def routing_iterations(model, n):
    """Run the forward pass with n routing iterations (n − 1 updates of the logits)."""
    module = model.digits.routing_module
    before = module.routing_iters
    module.routing_iters = n
    try:
        yield
    finally:
        module.routing_iters = before


def closed_forms(w, order):
    """With couplings held fixed and contributions w [N, 16], for k = 0..N in `order`: the
    projection of s_ĵ on its intact direction, ‖s_ĵ‖, the cosine, ‖squash(s_ĵ)‖; then the single
    effects of the squashed length and its curve in the order of these effects."""
    norm, phi, cos = AT.frozen_deletion(w, order)
    effects = AT.frozen_ablation(w)
    own = AT.frozen_deletion(w, np.argsort(-effects, kind="stable"))[1]
    return norm * np.nan_to_num(cos), norm, cos, phi, effects, own


def own_order(effects, y_own, phi0, tau):
    """Per tolerance factor: the number of capsules with a clearly positive effect and the
    largest rise of the own-order curve while only these are removed; and the rise that the
    negative effects together could produce."""
    N = len(effects)
    kplus = [int((effects > f * tau).sum()) for f in P.ADDITIVITY_TOL_SENSITIVITY]
    return kplus, [drawup(y_own, min(k, N - 1)) for k in kplus], float(-effects[effects < 0].sum() / phi0)


@torch.no_grad()
def image_aggregation(model, u, j, order, ks, kplus, tau, tau_uniform):
    """Curves [len(CURVES) − 2, S] on the grid ks (all but the routed ones), their values at
    kplus, and the per-image readings."""
    N = u.shape[1]
    at = np.append(ks, kplus)
    proj, norm, cos, phi, eff, own = closed_forms(AT.frozen_votes(model, u, j), order)
    with routing_iterations(model, UNIFORM_ITERS):
        pred_u = int(model.digits(u)[0][0].norm(dim=-1).argmax())
        proj_u, norm_u, cos_u, phi_u, eff_u, own_u = closed_forms(AT.frozen_votes(model, u, j), order)
    with routing_iterations(model, ONE_UPDATE_ITERS):
        v0 = model.digits(u)[0][0]
        out = AT.phi_of_masks(model, u, torch.as_tensor(keep_masks(-np.argsort(order).astype(float), at),
                                                        device=u.device), j, chunk=96,
                              readout=lengths_and_cosine(v0[j])).double().cpu().numpy()
    lengths, cos_1 = out[:, :-1], np.where(at < N, out[:, -1], np.nan)
    rows = {"projection": proj / norm[0], "sum": norm / norm[0], "sum_cos": cos, "fixed": phi / phi[0],
            "fixed_own": own / own[0], "uniform_sum": norm_u / norm_u[0], "uniform_cos": cos_u,
            "uniform": phi_u / phi_u[0], "uniform_own": own_u / own_u[0]}
    curves = np.stack([rows[c][at] for c in CURVES[:9]] + [lengths[:, j] / lengths[0, j], cos_1])
    k_f, rise_f, budget_f = own_order(eff, rows["fixed_own"], phi[0], tau)
    k_u, rise_u, budget_u = own_order(eff_u, rows["uniform_own"], phi_u[0], tau_uniform)
    readings = {"phi0_fixed": phi[0], "norm0": norm[0], "phi0_uniform": phi_u[0], "norm0_uniform": norm_u[0],
                "phi0_one_update": lengths[0, j], "pred_uniform": pred_u, "pred_one_update": int(v0.norm(dim=-1).argmax()),
                "projection_min": float(rows["projection"][:N].min()),
                "fixed_own_kplus": k_f, "fixed_own_rise": rise_f, "fixed_budget": budget_f,
                "uniform_own_kplus": k_u, "uniform_own_rise": rise_u, "uniform_budget": budget_u,
                "uniform_rise_before_kplus": drawup(rows["uniform"], kplus),
                "one_update_pred": lengths[:-1].argmax(axis=1)}
    return curves[:, :-1], curves[:, -1], readings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--limit", type=int, default=None, help="debug: first n images only")
    ap.add_argument("--out", type=Path, default=RESULTS / "aggregation")
    args = ap.parse_args()
    set_determinism()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec, variant = DATASETS[args.dataset], P.REFERENCE_VARIANT[args.dataset]
    model = spec.build_model(device, variant)
    if model.digits.routing_module.routing_iters != ROUTING_ITERS:
        raise RuntimeError("the checkpoint does not run the protocol's routing iterations")
    ds = spec.dataset(train=False)

    add_stem = RESULTS / "additivity" / f"{args.dataset}_{variant}_additivity"
    out_stem = RESULTS / "outcomes" / f"{args.dataset}_{variant}_additivity"
    additivity = json.loads(Path(f"{add_stem}.json").read_text())
    stored, routed = np.load(f"{add_stem}_curves.npz"), np.load(f"{out_stem}.npz")
    names = list(stored["names"])
    idx, records, tau = additivity["provenance"]["indices"], additivity["records"], additivity["calibration"]["tau"]
    if not (np.array_equal(routed["idx"], idx) and np.array_equal(routed["grid"], stored["grid"])):
        raise ValueError("the stored additivity and outcomes results do not cover the same images and grid")
    if args.limit:
        idx, records = idx[:args.limit], records[:args.limit]

    t0 = time.time()
    with routing_iterations(model, UNIFORM_ITERS):
        cal = calibrate(model, ds, additivity["calibration"]["indices"][:args.limit], device)
    print(f"  calibration with uniform couplings: τ = {cal['tau']:.3g}, τ_c = {cal['tau_c']:.3g}  "
          f"({time.time() - t0:.0f}s)", flush=True)

    curves, at_kplus, readings = [], [], []
    dev = {"fixed": 0.0, "sum": 0.0, "sum_cos": 0.0}
    mismatch = {"prediction": [], "kplus": []}
    ks, t0 = None, time.time()
    for n, (i, ref) in enumerate(zip(idx, records)):
        x = ds[i][0].unsqueeze(0).to(device)
        u = AT.primary_capsules(model, x)
        j = AT.predicted_class(model, u)
        ex = AT.exact_ablation(model, u, j).astype(np.float64)
        N = len(ex)
        ks = deletion_grid(N)
        kplus = max(1, min(int((ex > tau).sum()), N - 1))
        if ref["idx"] != i or ref["pred"] != j:
            mismatch["prediction"].append(int(i))
        if kplus != ref["points"]["kplus"]["k"] or kplus != int(routed["kplus"][n]):
            mismatch["kplus"].append(int(i))
        c, c_k, r = image_aggregation(model, u, j, np.argsort(-ex, kind="stable"), ks, kplus, tau, cal["tau"])
        phi_r = routed["lengths"][n, 0, :, j].astype(np.float64)
        c = np.vstack([c, phi_r / phi_r[0], np.where(ks < N, routed["cosine"][n, 0], np.nan)])
        c_k = np.append(c_k, [routed["lengths_kplus"][n, j] / phi_r[0], routed["cosine_kplus"][n]])
        for name, theirs in (("fixed", "frozen"), ("sum", "frozen_norm_s"), ("sum_cos", "frozen_cos_s")):
            d = np.abs(c[CURVES.index(name)] - stored["curves"][n, names.index(theirs)])[ks < N]
            dev[name] = max(dev[name], float(d.max()) if np.isfinite(d).all() else np.inf)
        curves.append(c)
        at_kplus.append(c_k)
        readings.append({"kplus": kplus, "phi0": float(phi_r[0]), **r})
        if (n + 1) % 100 == 0 or n + 1 == len(idx):
            print(f"  {n + 1}/{len(idx)}  {time.time() - t0:.0f}s", flush=True)

    checks = {"curve_tolerance": P.OUTCOMES_CURVE_TOL, "max_fixed_deviation": dev["fixed"],
              "max_sum_deviation": dev["sum"], "cosine_tolerance": P.OUTCOMES_COSINE_TOL,
              "max_cosine_deviation": dev["sum_cos"], "prediction_mismatches": mismatch["prediction"],
              "kplus_mismatches": mismatch["kplus"]}
    ints = ("kplus", "pred_uniform", "pred_one_update", "fixed_own_kplus", "uniform_own_kplus", "one_update_pred")
    arrays = {"idx": np.array(idx), "label": np.array([r["label"] for r in records], dtype=np.int16),
              "pred": np.array([r["pred"] for r in records], dtype=np.int16), "grid": ks,
              "names": np.array(CURVES), "tolerance_factors": np.array(P.ADDITIVITY_TOL_SENSITIVITY),
              "curves": np.stack(curves).astype(np.float32), "at_kplus": np.stack(at_kplus).astype(np.float32)}
    for key in readings[0]:
        arrays[key] = np.array([r[key] for r in readings], dtype=np.int32 if key in ints else np.float64)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{args.dataset}_{variant}"
    np.savez_compressed(f"{stem}.npz", **arrays)
    Path(f"{stem}.json").write_text(json.dumps({
        "provenance": provenance(dataset=args.dataset, variant=variant, set="additivity",
                                 checkpoint=spec.checkpoint(variant).name,
                                 checkpoint_md5=md5(spec.checkpoint(variant)),
                                 n_images=len(idx), indices=idx, limit=args.limit, tau=tau,
                                 inputs=[md5(f"{add_stem}.json"), md5(f"{add_stem}_curves.npz"), md5(f"{out_stem}.npz")],
                                 arrays_md5=md5(f"{stem}.npz"), seconds=round(time.time() - t0, 1)),
        "calibration_uniform": cal, "checks": checks}))
    print(f"wrote {stem}.npz and .json")

    if not checks_pass(checks):
        print(f"CHECKS FAILED: {json.dumps(checks)}", file=sys.stderr)
        sys.exit(1)


def checks_pass(checks):
    """Whether the comparison with the stored additivity results, as recorded by a run, is
    within the protocol's tolerances."""
    return bool(max(checks["max_fixed_deviation"], checks["max_sum_deviation"]) <= P.OUTCOMES_CURVE_TOL
                and checks["max_cosine_deviation"] <= P.OUTCOMES_COSINE_TOL
                and not checks["prediction_mismatches"] and not checks["kplus_mismatches"])


if __name__ == "__main__":
    main()
