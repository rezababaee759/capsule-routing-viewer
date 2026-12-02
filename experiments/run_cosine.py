#!/usr/bin/env python3
"""
Numerical error of the direction of the class capsule where it is short.

The cosine between the capsule of the class predicted for the intact input and its intact
value is read, among other points, where that capsule is shortest (run_additivity.analyse).
This script recomputes it in double precision on a sample of the additivity set: the
COSINE_SHORTEST images whose capsule is shortest at the minimum before k₊, by the stored
additivity record, and COSINE_SPREAD images at evenly spaced ranks among the rest.

Per image, with the removal order and the positions (the minimum before k₊, and k₊) of
the computation as the experiments run it:
  * that computation is repeated and compared with the stored record;
  * length and cosine of the capsule at both positions, and the difference of the capsule
    vector from the reference relative to its length, in four settings: as run; without
    cuDNN's TensorFloat-32 convolutions; the primary capsules as run with the routing in
    double precision; and double precision throughout on the CPU (the reference);
  * with couplings held fixed, norm and cosine of the vector sum at its minimum on the
    deletion grid, at k₊ and at the routed minimum, from the votes of each setting;
  * the minimum found again along the same order with the routing in double precision.

    python experiments/run_cosine.py --dataset cifar10 --variant seed42

Writes results/cosine/<dataset>_<variant>.json.
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import RESULTS, md5, numerics, provenance, set_determinism    # noqa: I100

import run_additivity as RA                                                # noqa: E402
from run_precision import NO_TF32, RUN, Setting                            # noqa: E402

from explorer import attribution as AT                                     # noqa: E402
from explorer import protocol as P                                         # noqa: E402
from explorer.registry import DATASETS                                     # noqa: E402

CPU = torch.device("cpu")
ROUTING64, REFERENCE = "routing_double", "reference"
GIVEN = ("idx", "label", "pred", "correct")


def sample(lengths, n_short=P.COSINE_SHORTEST, n_spread=P.COSINE_SPREAD):
    """Positions of the n_short smallest lengths (ties by position) and of n_spread lengths
    at evenly spaced ranks among the others. Returns positions, ranks and group names."""
    order = np.lexsort((np.arange(len(lengths)), np.asarray(lengths)))
    n_short = min(n_short, len(order))
    rest = np.arange(n_short, len(order))
    if len(rest):
        rest = rest[np.unique(np.round(np.linspace(0, len(rest) - 1, min(n_spread, len(rest)))).astype(int))]
    ranks = np.concatenate([np.arange(n_short), rest])
    return order[ranks], ranks, ["shortest"] * n_short + ["spread"] * len(rest)


@torch.no_grad()
def capsule(model, u, j, order, k):
    """The capsule of class j after removing the first k capsules of `order`. [d_out]"""
    keep = torch.ones(1, u.shape[1], device=u.device, dtype=u.dtype)
    keep[0, torch.as_tensor(order[:k].copy(), device=u.device)] = 0
    return model.digits(u * keep.unsqueeze(-1))[0][0, j]


def reading(v, v0, ref=None):
    out = {"length": float(v.norm()),
           "cosine": float(torch.dot(v, v0) / (v.norm() * v0.norm()).clamp_min(1e-30))}
    if ref is not None:
        out["vector_error"] = float((v.double().cpu() - ref).norm() / ref.norm())
    return out


def fixed(model, u, j, order, ks):
    """Norm and cosine of the vector sum with couplings held fixed at the counts `ks`."""
    norm, _, cos = AT.frozen_deletion(AT.frozen_votes(model, u, j), order)
    return {name: {"k": int(k), "norm": float(norm[k]), "cosine": float(cos[k])} for name, k in ks.items()}


def image_record(models, x, stored, tau, tf32):
    model, routing64, reference = models
    device = next(model.parameters()).device
    with Setting(model, device, tf32):
        u = AT.primary_capsules(model, x.to(device))
        j = AT.predicted_class(model, u)
        ex, order, phi_r = RA.image_core(model, u, j)
        rec, _ = RA.analyse(model, u, j, ex, order, phi_r, tau)
    N = rec["N"]
    same = j == stored["pred"] and json.dumps(rec, sort_keys=True) == json.dumps(
        {k: v for k, v in stored.items() if k not in GIVEN}, sort_keys=True)
    k_min, k_plus = rec["points"]["pre_kmin"]["k"], rec["points"]["kplus"]["k"]
    with Setting(model, device, False):
        u_plain = AT.primary_capsules(model, x.to(device))
    u_ref = AT.primary_capsules(reference, x.double())
    if AT.predicted_class(reference, u_ref) != j:
        raise RuntimeError(f"single and double precision predict different classes on image {stored['idx']}")

    grid = RA.deletion_grid(N)
    grid = grid[grid < N]
    phi_f = AT.frozen_deletion(AT.frozen_votes(model, u, j), order)[1]
    ks = {"grid_minimum": int(grid[np.argmin(phi_f[grid])]), "kplus": k_plus, "minimum": k_min}

    inputs = {REFERENCE: (reference, u_ref), RUN: (model, u), NO_TF32: (model, u_plain),
              ROUTING64: (routing64, u.double())}
    out, ref = {}, {}
    for name, (m, caps) in inputs.items():
        v0 = capsule(m, caps, j, order, 0)
        got = {"intact": v0, "minimum": capsule(m, caps, j, order, k_min), "kplus": capsule(m, caps, j, order, k_plus)}
        if name == REFERENCE:
            ref = {k: v.double().cpu() for k, v in got.items()}
        out[name] = {k: reading(v, v0, ref[k]) for k, v in got.items()}
        out[name]["fixed"] = fixed(m, caps, j, order, ks)

    last = min(rec["by_tau"]["1.0"]["kplus"], N - 1)
    phi64 = RA.routed_deletion(routing64, u.double(), j, order, np.arange(last + 1))
    k64 = int(np.argmin(phi64[1:])) + 1
    v0 = capsule(routing64, u.double(), j, order, 0)
    again = {"k": k64, "same_position": k64 == k_min, **reading(capsule(routing64, u.double(), j, order, k64), v0)}
    return {"idx": stored["idx"], "pred": j, "N": N, "k_min": k_min, "k_plus": k_plus,
            "equals_stored": bool(same), "settings": out, "minimum_again": again}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--variant", default=None, choices=list(P.VARIANTS), help="default: the reference run")
    ap.add_argument("--limit", type=int, default=None, help="debug: first n images of each group only")
    ap.add_argument("--out", type=Path, default=RESULTS / "cosine")
    args = ap.parse_args()
    variant = args.variant or P.REFERENCE_VARIANT[args.dataset]
    if args.limit and RESULTS.resolve() in (args.out.resolve(), *args.out.resolve().parents):
        ap.error("a run on part of the sample is not written under results/; give --out")
    set_determinism()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = DATASETS[args.dataset]
    model = spec.build_model(device, variant)
    models = (model, copy.deepcopy(model).double(), copy.deepcopy(model).to(CPU).double())
    ds = spec.dataset(train=False)
    source = RESULTS / "additivity" / f"{args.dataset}_{variant}_additivity.json"
    stored = json.loads(source.read_text())
    if stored["provenance"]["checkpoint_md5"] != md5(spec.checkpoint(variant)):
        raise ValueError(f"{source} was made with another checkpoint")
    lengths = [r["by_tau"]["1.0"]["pre_min"] * r["phi0"] for r in stored["records"]]
    where, ranks, groups = sample(lengths)
    if args.limit:
        pick = [n for g in ("shortest", "spread") for n in [m for m, name in enumerate(groups) if name == g][:args.limit]]
        where, ranks, groups = where[pick], ranks[pick], [groups[n] for n in pick]

    tf32 = torch.backends.cudnn.allow_tf32
    flags = {}
    for name, on in ((RUN, tf32), (NO_TF32, False)):
        with Setting(model, device, on):
            flags[name] = numerics()
    records, t0 = [], time.time()
    for n, (w, rank, group) in enumerate(zip(where, ranks, groups)):
        before = stored["records"][int(w)]
        rec = image_record(models, ds[before["idx"]][0].unsqueeze(0), before, stored["calibration"]["tau"], tf32)
        records.append({**rec, "group": group, "rank": int(rank), "stored_length": float(lengths[int(w)])})
        if (n + 1) % 20 == 0 or n + 1 == len(where):
            print(f"  {n + 1}/{len(where)}  {time.time() - t0:.0f}s", flush=True)

    reproduced = all(r["equals_stored"] for r in records)
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{args.dataset}_{variant}.json"
    out.write_text(json.dumps({
        "provenance": provenance(dataset=args.dataset, variant=variant, checkpoint=spec.checkpoint(variant).name,
                                 checkpoint_md5=md5(spec.checkpoint(variant)), n_images=len(records),
                                 indices=[r["idx"] for r in records], limit=args.limit,
                                 sample={"shortest": P.COSINE_SHORTEST, "spread": P.COSINE_SPREAD,
                                         "of": len(lengths)},
                                 settings={**flags, ROUTING64: "primary capsules as run, routing in float64",
                                           REFERENCE: "float64 on the CPU"},
                                 inputs={str(source.relative_to(RESULTS.parent)): md5(source)},
                                 seconds=round(time.time() - t0, 1)),
        "checks": {"reproduced": reproduced, "not_reproduced": [r["idx"] for r in records if not r["equals_stored"]]},
        "records": records}, indent=1))
    print(f"wrote {out}")
    if not reproduced:
        sys.exit("the stored additivity records were not reproduced on every image")


if __name__ == "__main__":
    main()
