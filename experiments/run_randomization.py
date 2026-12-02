#!/usr/bin/env python3
"""
Randomisation sanity check (descriptive; PROTOCOL.md, "Randomisation check").

Cascading re-initialisation, top layer first: routing weights W_ij, then the primary
conv, then conv1. Each tensor is replaced with Gaussian noise of the original tensor's
standard deviation (seed: protocol.SEED, the same draw for every run). On the main set,
the attribution maps of the trained model for its predicted class are compared with
those of each randomised model, by Spearman's ρ over all capsules and by the overlap of
the top capsules (TOPK_FRACS), for two target classes on the randomised model:

    own_class     the class the randomised model predicts
    fixed_class   the class the trained model predicts

and, as controls,

    class_only    trained model, predicted class against the class the randomised model predicts
    other_class   trained against randomised model, both for the class the randomised model predicts
    own_vs_fixed  the two target classes on the same randomised model
    other_image   trained map of an image against the fixed-class map of the previous image
    other_image_trained   trained maps of an image and of the previous image

    python experiments/run_randomization.py --dataset mnist --variant seed42

Writes results/sanity/<dataset>_<variant>.json (provenance, summary, one record per image).
"""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from common import RESULTS, main_set, md5, provenance, set_determinism    # noqa: I100

from run_fidelity import topk                                              # noqa: E402

from explorer import attribution as AT                                     # noqa: E402
from explorer import protocol as P                                         # noqa: E402
from explorer.registry import DATASETS                                     # noqa: E402

METHODS = P.SANITY_METHODS
STAGES = [("routing W", ["digits.routing_module.W"]),
          ("+ primary conv", ["primary.conv.weight", "primary.conv.bias"]),
          ("+ conv1", ["conv1.weight", "conv1.bias"])]
TARGETS = ("own_class", "fixed_class")
CONTROLS = ("class_only", "other_class", "own_vs_fixed", "other_image", "other_image_trained")
MEASURES = ("similarity", "overlap", "overlap_wide")


def randomize(model, names, gen):
    sd = model.state_dict()
    for n in names:
        t = sd[n]
        sd[n] = torch.randn(t.shape, generator=gen, device="cpu").to(t) * t.float().std()
    model.load_state_dict(sd)


def randomized_models(trained):
    """[(stage, model)] of the cascade, and per stage the md5 of the tensors drawn for it."""
    gen = torch.Generator().manual_seed(P.SEED)
    models, checksums, m = [], {}, copy.deepcopy(trained)
    for name, params in STAGES:
        randomize(m, params, gen)
        models.append((name, copy.deepcopy(m)))
        h = hashlib.md5()
        for n in params:
            h.update(m.state_dict()[n].detach().cpu().numpy().tobytes())
        checksums[name] = h.hexdigest()
    return models, checksums


def maps(model, x, j=None):
    """Attribution maps of every compared method for class j (default: the predicted class)."""
    u = AT.primary_capsules(model, x)
    grads, j, phi = AT.gradient_attributions(model, u, j)
    r = {"exact": AT.exact_ablation(model, u, j), **grads, **AT.baseline_attributions(model, u, j)}
    return {"class": j, "phi": phi, **{m: r[m] for m in METHODS}}


@torch.no_grad()
def class_lengths(model, x):
    return model.digits(AT.primary_capsules(model, x))[0][0].norm(dim=-1).cpu().numpy()


def overlap(a, b, frac):
    ta = set(topk(a, frac))
    return len(ta & set(topk(b, frac))) / len(ta)


def compare(a, b):
    return {"similarity": {k: float(spearmanr(a[k], b[k])[0]) for k in METHODS},
            "overlap": {k: overlap(a[k], b[k], P.TOPK_FRACS[0]) for k in METHODS},
            "overlap_wide": {k: overlap(a[k], b[k], P.TOPK_FRACS[1]) for k in METHODS}}


def top_ties(m):
    """Per method, the number of capsules whose value equals the last one of the top TOPK_FRACS[0]."""
    return {k: int((m[k] == m[k][topk(m[k], P.TOPK_FRACS[0])[-1]]).sum()) for k in METHODS}


def target_block(ref, rnd):
    return {**compare(ref, rnd), "taylor_vs_exact": float(spearmanr(rnd["taylor"], rnd["exact"])[0]),
            "phi": rnd["phi"], "top_ties": top_ties(rnd)}


def image_record(trained, models, x, previous):
    """Record of one image, and its trained map and fixed-class maps per stage (the `previous`
    of the next image)."""
    ref = maps(trained, x)
    j0 = ref["class"]
    rec = {"pred_trained": j0, "phi_trained": ref["phi"], "lengths_trained": [float(v) for v in class_lengths(trained, x)],
           "taylor_vs_exact_trained": float(spearmanr(ref["taylor"], ref["exact"])[0]), "top_ties_trained": top_ties(ref),
           "stages": {}}
    trained_for, fixed_maps = {j0: ref}, {"trained": ref}
    for name, rm in models:
        lengths = class_lengths(rm, x)
        pred = int(lengths.argmax())
        own = maps(rm, x, pred)
        fixed = own if pred == j0 else maps(rm, x, j0)
        if pred not in trained_for:
            trained_for[pred] = maps(trained, x, pred)
        other = trained_for[pred]
        changed = pred != j0
        rec["stages"][name] = {
            "pred": pred, "lengths": [float(v) for v in lengths],
            "fixed_class_rank": int((lengths > lengths[j0]).sum()) + 1,
            "own_class": target_block(ref, own), "fixed_class": target_block(ref, fixed),
            "controls": {"class_only": compare(ref, other) if changed else None,
                         "other_class": compare(other, own) if changed else None,
                         "own_vs_fixed": compare(own, fixed) if changed else None,
                         "other_image": compare(ref, previous[name]) if previous else None,
                         "other_image_trained": compare(ref, previous["trained"]) if previous else None}}
        fixed_maps[name] = fixed
    return rec, fixed_maps


def cell(values):
    """Median over the defined values, their number, and the number of undefined ones."""
    v = np.array(values, dtype=float)
    ok = np.isfinite(v)
    return {"median": float(np.median(v[ok])) if ok.any() else None, "n": int(ok.sum()), "undefined": int((~ok).sum())}


def summarize(rows):
    out = {"taylor_vs_exact_trained": cell([r["taylor_vs_exact_trained"] for r in rows]), "stages": {}}
    for name, _ in STAGES:
        st = [r["stages"][name] for r in rows]
        s = {"class_changed": float(np.mean([a["pred"] != r["pred_trained"] for a, r in zip(st, rows)]))}
        blocks = {t: [a[t] for a in st] for t in TARGETS}
        blocks.update({c: [a["controls"][c] for a in st if a["controls"][c] is not None] for c in CONTROLS})
        for key, bs in blocks.items():
            s[key] = {q: {k: cell([b[q][k] for b in bs]) for k in METHODS} for q in MEASURES}
            if key in TARGETS:
                s[key]["taylor_vs_exact"] = cell([b["taylor_vs_exact"] for b in bs])
        out["stages"][name] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--variant", default=None, choices=list(P.VARIANTS), help="default: the reference run")
    ap.add_argument("--per_class", type=int, default=P.N_PER_CLASS, help="debug: first n main-set images per class")
    ap.add_argument("--out", type=Path, default=RESULTS / "sanity")
    args = ap.parse_args()
    variant = args.variant or P.REFERENCE_VARIANT[args.dataset]
    if not 1 <= args.per_class <= P.N_PER_CLASS:
        ap.error(f"--per_class must be between 1 and {P.N_PER_CLASS}")
    if args.per_class != P.N_PER_CLASS and RESULTS.resolve() in (args.out.resolve(), *args.out.resolve().parents):
        ap.error("a run on part of the main set is not written under results/; give --out")
    args.out.mkdir(parents=True, exist_ok=True)
    set_determinism()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = DATASETS[args.dataset]
    trained = spec.build_model(device, variant)
    ds = spec.dataset(train=False)
    targets = spec.targets(ds)
    full = main_set(targets)
    idx = [i for c in range(len(spec.classes)) for i in full[c * P.N_PER_CLASS: c * P.N_PER_CLASS + args.per_class]]
    models, checksums = randomized_models(trained)

    rows, previous, t0 = [], None, time.time()
    for n, i in enumerate(idx):
        x = ds[i][0].unsqueeze(0).to(device)
        rec, previous = image_record(trained, models, x, previous)
        rows.append({"idx": int(i), "label": int(targets[i]), **rec})
        if (n + 1) % 50 == 0 or n + 1 == len(idx):
            print(f"  {n + 1}/{len(idx)}  {time.time() - t0:.0f}s", flush=True)

    out = args.out / f"{args.dataset}_{variant}.json"
    out.write_text(json.dumps({
        "provenance": provenance(dataset=args.dataset, variant=variant, checkpoint=spec.checkpoint(variant).name,
                                 checkpoint_md5=md5(spec.checkpoint(variant)), n_images=len(idx), indices=idx,
                                 per_class=args.per_class, seed=P.SEED, stages=[n for n, _ in STAGES],
                                 stage_md5=checksums, topk_fracs=list(P.TOPK_FRACS), seconds=round(time.time() - t0, 1)),
        "summary": summarize(rows), "records": rows}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
