#!/usr/bin/env python3
"""
Numerical precision of the computation: single precision as the experiments run it against
the same computation without cuDNN's TensorFloat-32 convolutions, on the CPU, and in double
precision on the CPU (the reference: the stored weights and input evaluated in float64).

On the calibration images of the additivity analysis (the first
ADDITIVITY_CALIBRATION_PER_CLASS main-set images of each class) it records, per image:
  * for each single-precision setting, the differences from the reference of the two
    convolution outputs, the primary capsules, φ, the exact effects and the Taylor estimate;
  * for the two other single-precision settings against the setting of the experiments: the
    predicted class, the true top-TOPK_FRACS[0] set, the rank metrics of the Taylor estimate
    and of the activation, and φ on the deletion grid in the order of each setting's own
    exact effects;
and per run: τ and τ_c by the rule of run_additivity.calibrate in each setting, the
predictions over the test set, whether a second process returns the same arrays, and whether
the values equal the stored fidelity records.

    python experiments/run_precision.py --dataset cifar10 --variant seed42

Writes results/precision/<dataset>_<variant>.json.
"""

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import RESULTS, main_set, md5, numerics, predictions, provenance, set_determinism   # noqa: I100

from run_additivity import deletion_grid, routed_deletion                 # noqa: E402
from run_fidelity import rank_metrics, topk                                # noqa: E402

from explorer import attribution as AT                                     # noqa: E402
from explorer import protocol as P                                         # noqa: E402
from explorer.registry import DATASETS                                     # noqa: E402

CPU = torch.device("cpu")
RUN, NO_TF32, CPU32 = "as_run", "without_tf32", "cpu"


class Setting:
    """A model on a device with cuDNN's TF32 convolutions allowed or not."""

    def __init__(self, model, device, tf32):
        self.model, self.device, self.tf32 = model, device, tf32

    def __enter__(self):
        self.before = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = self.tf32
        return self

    def __exit__(self, *exc):
        torch.backends.cudnn.allow_tf32 = self.before


@torch.no_grad()
def convolutions(model, x):
    c1 = torch.relu(model.conv1(x))
    return c1, model.primary.conv(c1)


def compute(model, x, seed, dtype=torch.float32):
    """Every compared quantity of one image on the model's device."""
    x = x.to(next(model.parameters()).device, dtype)
    c1, pre = convolutions(model, x)
    r = AT.explain(model, x, seed=seed)
    return {"conv1": c1.double().cpu().numpy(), "primary_conv": pre.double().cpu().numpy(),
            "u": AT.primary_capsules(model, x)[0].double().cpu().numpy(), "pred": r["pred"], "phi": r["phi"],
            "exact": r["exact"], "taylor": r["taylor"], "activation": r["activation"]}


def deletion(model, x, j, exact, dtype=torch.float32):
    """Removed counts, the order of `exact`, and φ on the deletion grid in that order."""
    u = AT.primary_capsules(model, x.to(next(model.parameters()).device, dtype))
    order = np.argsort(-exact.astype(np.float64), kind="stable")
    ks = deletion_grid(len(exact))
    ks = ks[ks < len(exact)]
    return ks, order, routed_deletion(model, u, j, order, ks)


def against_reference(a, ref):
    d = np.abs(a["exact"].astype(np.float64) - ref["exact"])
    out = {"exact_max": float(d.max()), "exact_median": float(np.median(d)),
           "exact_quantile": float(np.quantile(d, P.ADDITIVITY_TOL_QUANTILE)),
           "taylor_max": float(np.abs(a["taylor"].astype(np.float64) - ref["taylor"]).max()),
           "u_max": float(np.abs(a["u"] - ref["u"]).max()), "phi": float(abs(a["phi"] - ref["phi"]))}
    for name in ("conv1", "primary_conv"):
        out[f"{name}_max"] = float(np.abs(a[name] - ref[name]).max())
        out[f"{name}_relative"] = out[f"{name}_max"] / float(np.abs(ref[name]).max())
    return out


def against_run(a, run, curve, curve_run):
    f = P.TOPK_FRACS[0]
    return {"same_prediction": bool(a["pred"] == run["pred"]),
            "same_top_set": bool(set(topk(a["exact"], f).tolist()) == set(topk(run["exact"], f).tolist())),
            "exact_max": float(np.abs(a["exact"].astype(np.float64) - run["exact"]).max()),
            "deletion_max": float(np.abs(curve - curve_run).max()),
            "rank_change": {m: {q: float(abs(rank_metrics(a[m], a["exact"])[q] - rank_metrics(run[m], run["exact"])[q]))
                                for q in ("p1", "p5", "rho", "tau")} for m in ("taylor", "activation")}}


def tolerances(d_err, c_err):
    q, f = P.ADDITIVITY_TOL_QUANTILE, P.ADDITIVITY_TOL_FACTOR
    d, c = np.concatenate(d_err), np.concatenate(c_err)
    return {"delta_abs_err_quantile": float(np.quantile(d, q)), "delta_abs_err_max": float(d.max()),
            "curve_rel_err_quantile": float(np.quantile(c, q)), "curve_rel_err_max": float(c.max()),
            "tau": f * float(np.quantile(d, q)), "tau_c": f * float(np.quantile(c, q))}


def checksum(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def run_arrays(a):
    return [a["u"], a["exact"], a["taylor"], a["activation"], np.float64(a["phi"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--variant", default=None, choices=list(P.VARIANTS), help="default: the reference run")
    ap.add_argument("--limit", type=int, default=None, help="debug: first n calibration images only")
    ap.add_argument("--out", type=Path, default=RESULTS / "precision")
    ap.add_argument("--checksums", action="store_true", help="print the checksums of the arrays as run and stop")
    args = ap.parse_args()
    variant = args.variant or P.REFERENCE_VARIANT[args.dataset]
    if args.limit and not args.checksums and RESULTS.resolve() in (args.out.resolve(), *args.out.resolve().parents):
        ap.error("a run on part of the calibration images is not written under results/; give --out")
    set_determinism()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = DATASETS[args.dataset]
    model = spec.build_model(device, variant)
    ds = spec.dataset(train=False)
    full = np.array(main_set(spec.targets(ds))).reshape(len(spec.classes), P.N_PER_CLASS)
    idx = [int(i) for i in full[:, :P.ADDITIVITY_CALIBRATION_PER_CLASS].ravel()][:args.limit]

    if args.checksums:
        with Setting(model, device, torch.backends.cudnn.allow_tf32) as s:
            print(json.dumps({str(i): checksum(run_arrays(compute(s.model, ds[i][0].unsqueeze(0), i))) for i in idx}))
        return

    settings = {RUN: Setting(model, device, torch.backends.cudnn.allow_tf32)}
    if device.type == "cuda":
        settings[NO_TF32] = Setting(model, device, False)
        settings[CPU32] = Setting(copy.deepcopy(model).to(CPU), CPU, torch.backends.cudnn.allow_tf32)
    reference = copy.deepcopy(model).to(CPU).double()
    stored = {r["idx"]: r for r in json.loads((RESULTS / "fidelity" / f"{args.dataset}_{variant}_main.json").read_text())["records"]}
    calibration = json.loads((RESULTS / "additivity" / f"{args.dataset}_{variant}_additivity.json").read_text())["calibration"]
    assert args.limit or calibration["indices"] == idx

    records, sums, flags, t0 = [], {}, {}, time.time()
    errors = {name: ([], []) for name in settings}
    for n, i in enumerate(idx):
        x = ds[i][0].unsqueeze(0)
        ref = compute(reference, x, i, torch.float64)
        got, curves, rec = {}, {}, {"idx": i, "settings": {}}
        for name, s in settings.items():
            with s:
                flags[name] = numerics()
                a = got[name] = compute(s.model, x, i)
                ks, order, phi = deletion(s.model, x, a["pred"], a["exact"])
            if a["pred"] != ref["pred"]:
                raise RuntimeError(f"single and double precision predict different classes on image {i} ({name})")
            phi_ref = routed_deletion(reference, torch.as_tensor(ref["u"]).unsqueeze(0), a["pred"], order, ks)
            curves[name] = phi / a["phi"]
            errors[name][0].append(np.abs(a["exact"].astype(np.float64) - ref["exact"]))
            errors[name][1].append(np.abs(phi - phi_ref)[1:] / phi_ref[0])
            rec["settings"][name] = {"against_reference": against_reference(a, ref)}
        for name in settings:
            if name != RUN:
                rec["settings"][name]["against_run"] = against_run(got[name], got[RUN], curves[name], curves[RUN])
        if NO_TF32 in got:
            rec["conv1_identical_without_tf32"] = bool(np.array_equal(got[RUN]["conv1"], got[NO_TF32]["conv1"]))
            rec["primary_conv_identical_without_tf32"] = bool(np.array_equal(got[RUN]["primary_conv"], got[NO_TF32]["primary_conv"]))
        before = stored[i]
        rec["equals_stored_fidelity"] = bool(
            got[RUN]["phi"] == before["phi"] and got[RUN]["pred"] == before["pred"]
            and all(rank_metrics(got[RUN][m], got[RUN]["exact"]) == before["rank"][m] for m in ("taylor", "activation")))
        sums[str(i)] = checksum(run_arrays(got[RUN]))
        records.append(rec)
        print(f"  {n + 1}/{len(idx)}  {time.time() - t0:.0f}s", flush=True)

    again = json.loads(subprocess.run(
        [sys.executable, __file__, "--dataset", args.dataset, "--variant", variant, "--checksums",
         *(["--limit", str(args.limit)] if args.limit else [])],
        check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1])

    preds = {}
    for name, s in settings.items():
        with s:
            preds[name] = predictions(s.model, ds, s.device)
    cal = {name: tolerances(*errors[name]) for name in settings}

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{args.dataset}_{variant}.json"
    out.write_text(json.dumps({
        "provenance": provenance(dataset=args.dataset, variant=variant, checkpoint=spec.checkpoint(variant).name,
                                 checkpoint_md5=md5(spec.checkpoint(variant)), n_images=len(idx), indices=idx,
                                 limit=args.limit, settings=flags, seconds=round(time.time() - t0, 1)),
        "calibration": cal,
        "matches_stored_calibration": bool(all(cal[RUN][k] == v for k, v in calibration.items() if k in cal[RUN])),
        "second_process_identical": bool(again == sums),
        "test_set": {"n": len(preds[RUN]),
                     "predictions_differing_from_run": {name: int((p != preds[RUN]).sum()) for name, p in preds.items() if name != RUN}},
        "records": records}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
