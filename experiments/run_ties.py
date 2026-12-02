#!/usr/bin/env python3
"""
Ties in the activation baseline: how far its results depend on the order of equal lengths.

The activation baseline ranks capsules by ‖u_i‖ in single precision, and equal values are
ordered by capsule index, lower index first (run_fidelity.topk). Where the squash saturates,
many lengths are equal. On the main set this script records, per image:
  * the norms before the squash, the lengths at and above one, and the number of distinct
    lengths in single precision and with the lengths recomputed in double precision;
  * at the top-TOPK_FRACS cutoffs: the capsules above and at the cutoff value, whether the
    top set depends on the order of the tied capsules, and how many of its places that
    order fills;
  * P@1% and P@5% against the exact effects under lower index first (the stored value),
    higher index first, a uniformly random order of the tied capsules (expectation), the
    largest and smallest value over all orders, and for the order by the norm before the
    squash and by the double-precision length; the rank correlations for these scores;
  * deletion curves for lower index first, higher index first, the order by the norm before
    the squash, the order by double-precision length and the mean over TIE_RANDOM_ORDERS
    random orders of the tied capsules;
  * for comparison, the ties at the cutoffs of every other method and of the exact effects.

    python experiments/run_ties.py --dataset cifar10 --variant seed42

Writes results/ties/<dataset>_<variant>_main.json (one record per image) and
results/ties/<dataset>_<variant>_main_curves.npz (the deletion curves).
"""

import argparse
import copy
import json
import time

import numpy as np
import torch
from scipy.stats import spearmanr

from common import RESULTS, main_set, md5, provenance, set_determinism     # noqa: I100

from run_fidelity import curve_summary, deletion_curves, rank_metrics, topk  # noqa: E402

from capsule_core import squash                                            # noqa: E402
from explorer import attribution as AT                                     # noqa: E402
from explorer import protocol as P                                         # noqa: E402
from explorer.registry import DATASETS                                     # noqa: E402

ORDERS = ("lower_index", "higher_index", "norm_before_squash", "double_precision", "random")


@torch.no_grad()
def before_squash(model, x):
    """The primary capsules before the squash, in the order of PrimaryCapsules.forward. [N, d]"""
    h = model.primary.conv(torch.relu(model.conv1(x)))
    b, _, gy, gx = h.shape
    h = h.view(b, model.primary.num_capsules, model.primary.capsule_dim, gy, gx)
    return h.permute(0, 3, 4, 1, 2).contiguous().view(gy * gx * model.primary.num_capsules, model.primary.capsule_dim)


def higher_index_order(scores):
    return np.lexsort((-np.arange(len(scores)), -scores))


def as_scores(order):
    """Scores without ties whose descending order is `order`."""
    s = np.empty(len(order))
    s[order] = -np.arange(len(order), dtype=float)
    return s


def cutoff(scores, ex, frac):
    """The tie at the top-`frac` cutoff of `scores` and the precision of the top set against
    the true one under the possible orders of the tied capsules."""
    k = len(topk(scores, frac))
    ref = set(topk(ex, frac).tolist())
    value = np.sort(scores)[::-1][k - 1]
    above, tied = np.flatnonzero(scores > value), np.flatnonzero(scores == value)
    free = k - len(above)
    hit_above, hit_tied = len(ref & set(above.tolist())), len(ref & set(tied.tolist()))
    depends = len(tied) > free
    return {"k": k, "value": float(value), "above": len(above), "tied": len(tied), "depends": bool(depends),
            "single_group": bool(depends and len(above) == 0), "filled_by_order": free if depends else 0,
            "p": {"lower_index": len(ref & set(topk(scores, frac).tolist())) / k,
                  "higher_index": len(ref & set(higher_index_order(scores)[:k].tolist())) / k,
                  "random_expected": (hit_above + free * hit_tied / len(tied)) / k,
                  "largest": (hit_above + min(free, hit_tied)) / k,
                  "smallest": (hit_above + max(0, free - (len(tied) - hit_tied))) / k}}


def tie_at_cutoff(scores, frac):
    k = len(topk(scores, frac))
    s = np.sort(scores)[::-1]
    return bool(s[k - 1] == s[k])


def image_record(model, model64, x, i, stored):
    r = AT.explain(model, x, seed=int(i))
    u = AT.primary_capsules(model, x)
    N, j, ex, a = u.shape[1], r["pred"], r["exact"], r["activation"]
    pre = before_squash(model, x)
    assert torch.equal(squash(pre), u[0])
    norm = pre.norm(dim=-1).cpu().numpy()
    a64 = AT.primary_capsules(model64, x.double())[0].norm(dim=-1).cpu().numpy()
    fa, fb = P.TOPK_FRACS
    scores = {"lower_index": a, "norm_before_squash": norm, "double_precision": a64}
    rank = {name: rank_metrics(s, ex) for name, s in scores.items()}
    high = higher_index_order(a)
    union = np.array(sorted(set(high[:len(topk(a, P.TOP_SET_FRAC))].tolist()) | set(topk(ex, P.TOP_SET_FRAC).tolist())))
    rank["higher_index"] = {"rho_top": float(spearmanr(a[union], ex[union])[0])}

    rng = np.random.default_rng([int(i), P.SEED])
    rankings = {"lower_index": a, "higher_index": as_scores(high), "norm_before_squash": norm, "double_precision": a64}
    for n in range(P.TIE_RANDOM_ORDERS):
        rankings[f"random{n}"] = as_scores(np.lexsort((rng.random(N), -a)))
    ks, curves = deletion_curves(model, u, j, rankings, N)
    curves["random"] = np.mean([curves.pop(f"random{n}") for n in range(P.TIE_RANDOM_ORDERS)], axis=0)
    deletion = {name: curve_summary(ks, y, N) for name, y in curves.items()}

    before = stored["rank"]["activation"]
    rec = {"idx": int(i), "pred": j, "N": N,
           "norm_before_squash": {"median": float(np.median(norm)), "max": float(norm.max())},
           "length_max": float(a.max()), "above_one": int((a > 1).sum()), "at_one": int((a == 1).sum()),
           "distinct": int(np.unique(a).size), "distinct_double": int(np.unique(a64).size),
           "top1": cutoff(a, ex, fa), "top5": cutoff(a, ex, fb),
           "tie_double": {"top1": tie_at_cutoff(a64, fa), "top5": tie_at_cutoff(a64, fb)},
           "tie_norm": {"top1": tie_at_cutoff(norm, fa), "top5": tie_at_cutoff(norm, fb)},
           "rank": rank, "deletion": deletion,
           "ties_other": {m: {"top1": tie_at_cutoff(r[m], fa), "top5": tie_at_cutoff(r[m], fb)}
                          for m in ("exact", *P.METHODS) if m in r and m not in ("activation", "random")},
           "matches_stored_rank": bool(all(rank["lower_index"][q] == before[q] for q in before)),
           "deletion_max_diff_stored": float(max(abs(deletion["lower_index"][q] - v)
                                                 for q, v in stored["deletion"]["activation"].items()))}
    return rec, ks, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--variant", default=None, choices=list(P.VARIANTS), help="default: the reference run")
    ap.add_argument("--limit", type=int, default=None, help="debug: first n images only")
    args = ap.parse_args()
    args.variant = args.variant or P.REFERENCE_VARIANT[args.dataset]
    set_determinism()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = DATASETS[args.dataset]
    model = spec.build_model(device, args.variant)
    model64 = copy.deepcopy(model).double()
    ds = spec.dataset(train=False)
    idx = main_set(spec.targets(ds))
    if args.limit:
        idx = idx[:args.limit]
    stored = RESULTS / "fidelity" / f"{args.dataset}_{args.variant}_main.json"
    before = {r["idx"]: r for r in json.loads(stored.read_text())["records"]}

    records, curves, t0 = [], {name: [] for name in ORDERS}, time.time()
    for n, i in enumerate(idx):
        x = ds[i][0].unsqueeze(0).to(device)
        rec, ks, c = image_record(model, model64, x, i, before[int(i)])
        records.append(rec)
        for name in ORDERS:
            curves[name].append(c[name])
        if (n + 1) % 50 == 0 or n + 1 == len(idx):
            share = np.mean([q["top1"]["depends"] for q in records])
            print(f"  {n + 1}/{len(idx)}  {time.time() - t0:.0f}s  (top 1% depends on the order on {share:.3f} of images)",
                  flush=True)

    out = RESULTS / "ties" / f"{args.dataset}_{args.variant}_main.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "provenance": provenance(dataset=args.dataset, variant=args.variant, set="main",
                                 checkpoint=spec.checkpoint(args.variant).name,
                                 checkpoint_md5=md5(spec.checkpoint(args.variant)), n_images=len(idx),
                                 indices=idx, limit=args.limit, main_set_seed=P.SEED,
                                 random_orders=P.TIE_RANDOM_ORDERS,
                                 inputs={str(stored.relative_to(RESULTS.parent)): md5(stored)},
                                 seconds=round(time.time() - t0, 1)),
        "records": records}))
    np.savez_compressed(out.with_name(out.stem + "_curves.npz"), idx=np.array(idx), ks=ks,
                        **{name: np.array(v) for name, v in curves.items()})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
