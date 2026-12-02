#!/usr/bin/env python3
"""
Classification during group deletion (PROTOCOL.md, "Classification during group deletion").

Capsules are removed in descending order of the exact effect Δ and of the Taylor estimate,
on the grid of the fidelity runs, with routing re-run. At every point the lengths of all
class capsules are recorded, together with the cosine between the capsule of the class
predicted for the intact input and its intact direction.

    python experiments/run_outcomes.py --dataset mnist --variant seed42 --set main
    python experiments/run_outcomes.py --dataset cifar10 --set additivity      # reference run

Writes results/outcomes/<dataset>_<variant>_<set>.npz (arrays, one row per image) and
.json (provenance and the agreement with the stored fidelity and additivity results).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import RESULTS, main_set, md5, provenance, set_determinism       # noqa: I100

from run_additivity import deletion_grid                                     # noqa: E402
from run_fidelity import curve_summary                                       # noqa: E402

from explorer import attribution as AT                                       # noqa: E402
from explorer import protocol as P                                           # noqa: E402
from explorer.registry import DATASETS                                       # noqa: E402

RANKINGS = ("exact", "taylor")


def lengths_and_cosine(v0):
    """Readout for AT.phi_of_masks: per row the lengths of all class capsules, then the cosine
    between capsule j and v0, its value for the intact input."""
    def readout(v, j):
        lengths = v.norm(dim=-1)
        cos = (v[:, j] * v0).sum(dim=-1) / (lengths[:, j] * v0.norm()).clamp_min(1e-30)
        return torch.cat([lengths, cos.unsqueeze(1)], dim=1)
    return readout


def keep_masks(scores, ks):
    """[len(ks), N] bool: True where a capsule is not among the first k in descending score."""
    rank = np.empty(len(scores), int)
    rank[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
    return rank[None, :] >= np.asarray(ks)[:, None]


@torch.no_grad()
def image_outcomes(model, u, j, rankings, ks, extra_ks):
    """Lengths [R, S, K] and cosines [R, S] on the grid ks for every ranking, and the same at
    the removal counts extra_ks of the first ranking ([E, K], [E])."""
    v0 = model.digits(u)[0][0, j]
    first = next(iter(rankings.values()))
    keep = np.concatenate([keep_masks(s, ks) for s in rankings.values()] + [keep_masks(first, extra_ks)])
    out = AT.phi_of_masks(model, u, torch.as_tensor(keep, device=u.device), j, chunk=96,
                          readout=lengths_and_cosine(v0)).cpu().numpy()
    grid, extra = out[:len(rankings) * len(ks)], out[len(rankings) * len(ks):]
    grid = grid.reshape(len(rankings), len(ks), -1)
    return grid[..., :-1], grid[..., -1], extra[:, :-1], extra[:, -1]


def checks_pass(checks):
    """Whether the comparison with the stored results, as recorded by a run, is within the
    protocol's tolerances."""
    return bool(checks["max_curve_deviation"] <= P.OUTCOMES_CURVE_TOL
                and not checks["prediction_mismatches"]
                and checks.get("max_cosine_deviation", 0.0) <= P.OUTCOMES_COSINE_TOL
                and not checks.get("flip_mismatches"))


def stored_references(dataset, variant, set_):
    """Image indices and, per image, what the fidelity or additivity run stored."""
    reference = P.REFERENCE_VARIANT[dataset]
    if set_ == "additivity":
        stem = RESULTS / "additivity" / f"{dataset}_{reference}_additivity"
        run = json.loads(Path(f"{stem}.json").read_text())
        npz = np.load(f"{stem}_curves.npz")
        route = npz["curves"][:, list(npz["names"]).index("route")]
        return run["provenance"]["indices"], run["records"], route, [md5(f"{stem}.json"), md5(f"{stem}_curves.npz")]
    path = RESULTS / "fidelity" / f"{dataset}_{variant}_{set_}.json"
    run = json.loads(path.read_text())
    return run["provenance"]["indices"], run["records"], None, [md5(path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--variant", default=None, choices=list(P.VARIANTS), help="default: the reference run")
    ap.add_argument("--set", default="main", choices=["main", "misclassified", "additivity"])
    ap.add_argument("--limit", type=int, default=None, help="debug: first n images only")
    ap.add_argument("--out", type=Path, default=RESULTS / "outcomes")
    args = ap.parse_args()
    reference = P.REFERENCE_VARIANT[args.dataset]
    args.variant = args.variant or reference
    if args.set != "main" and args.variant != reference:
        ap.error(f"the {args.set} set is defined for the reference run ({reference}) only")
    set_determinism()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = DATASETS[args.dataset]
    model = spec.build_model(device, args.variant)
    ds = spec.dataset(train=False)
    targets = spec.targets(ds)

    idx, stored, route, input_md5 = stored_references(args.dataset, args.variant, args.set)
    if args.set == "main" and idx != main_set(targets):
        raise ValueError("the stored main set differs from the protocol's main set")
    additivity = json.loads((RESULTS / "additivity" / f"{args.dataset}_{reference}_additivity.json").read_text())
    tau = additivity["calibration"]["tau"]
    if args.limit:
        idx, stored = idx[:args.limit], stored[:args.limit]

    lengths, cosines, kplus, extra_len, extra_cos, pre_kmin = [], [], [], [], [], []
    curve_dev, cos_dev, pred_mismatch, flip_mismatch = 0.0, 0.0, [], []
    ks, t0 = None, time.time()
    for n, (i, ref) in enumerate(zip(idx, stored)):
        x = ds[i][0].unsqueeze(0).to(device)
        r = AT.explain(model, x, seed=int(i))
        u = AT.primary_capsules(model, x)
        N, j, ex = u.shape[1], r["pred"], r["exact"]
        ks = deletion_grid(N)
        kp = max(1, min(int((ex.astype(np.float64) > tau).sum()), N - 1))
        extra_ks = [kp] + ([ref["points"]["pre_kmin"]["k"]] if args.set == "additivity" else [])
        L, C, Le, Ce = image_outcomes(model, u, j, {m: r[m] for m in RANKINGS}, ks, extra_ks)

        if ref["idx"] != i or ref["pred"] != j:
            pred_mismatch.append(int(i))
        phi = L[:, :, j]
        y = phi / np.maximum(phi[:, :1], 1e-12)
        if args.set == "additivity":
            curve_dev = max(curve_dev, float(np.abs(y[0] - route[n]).max()))
            cos_dev = max(cos_dev, abs(float(Ce[1]) - ref["cos_route_at_pre_kmin"]))
            if bool(int(Le[1].argmax()) != j) != ref["flip_at_pre_kmin"]:
                flip_mismatch.append(int(i))
            pre_kmin.append(extra_ks[1])
        else:
            for m, ym in zip(RANKINGS, y):
                mine, theirs = curve_summary(ks, ym, N), ref["deletion"][m]
                curve_dev = max(curve_dev, max(abs(mine[k] - theirs[k]) for k in mine
                                               if k not in ("argmin_frac", "auc_log")))
        lengths.append(L)
        cosines.append(C)
        kplus.append(kp)
        extra_len.append(Le)
        extra_cos.append(Ce)
        if (n + 1) % 100 == 0 or n + 1 == len(idx):
            print(f"  {n + 1}/{len(idx)}  {time.time() - t0:.0f}s  (largest curve deviation so far {curve_dev:.1e})",
                  flush=True)

    checks = {"curve_tolerance": P.OUTCOMES_CURVE_TOL, "max_curve_deviation": curve_dev,
              "prediction_mismatches": pred_mismatch}
    if args.set == "additivity":
        checks.update(cosine_tolerance=P.OUTCOMES_COSINE_TOL, max_cosine_deviation=cos_dev, flip_mismatches=flip_mismatch)
    extra_len, extra_cos = np.stack(extra_len), np.stack(extra_cos)
    arrays = {"idx": np.array(idx), "label": np.array([int(targets[i]) for i in idx], dtype=np.int16),
              "pred": np.array([s["pred"] for s in stored], dtype=np.int16), "grid": ks,
              "rankings": np.array(RANKINGS), "lengths": np.stack(lengths).astype(np.float32),
              "cosine": np.stack(cosines).astype(np.float32), "kplus": np.array(kplus),
              "lengths_kplus": extra_len[:, 0].astype(np.float32), "cosine_kplus": extra_cos[:, 0].astype(np.float32)}
    if args.set == "additivity":
        arrays.update(pre_kmin=np.array(pre_kmin), lengths_pre_kmin=extra_len[:, 1].astype(np.float32),
                      cosine_pre_kmin=extra_cos[:, 1].astype(np.float32))

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{args.dataset}_{args.variant}_{args.set}"
    np.savez_compressed(f"{stem}.npz", **arrays)
    Path(f"{stem}.json").write_text(json.dumps({
        "provenance": provenance(dataset=args.dataset, variant=args.variant, set=args.set,
                                 checkpoint=spec.checkpoint(args.variant).name,
                                 checkpoint_md5=md5(spec.checkpoint(args.variant)),
                                 n_images=len(idx), indices=idx, limit=args.limit, tau=tau,
                                 inputs=input_md5, arrays_md5=md5(f"{stem}.npz"),
                                 seconds=round(time.time() - t0, 1)),
        "checks": checks}))
    print(f"wrote {stem}.npz and .json")

    if not checks_pass(checks):
        print(f"CHECKS FAILED: {json.dumps(checks)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
