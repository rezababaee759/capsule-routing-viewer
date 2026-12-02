#!/usr/bin/env python3
"""
Gate analysis on the main set of one run, in double precision.

The network is rebuilt from the raw state_dict in float64 (convolutions, capsule reshaping,
squash, dynamic routing), independent of the app's code path; exact ablation is a plain loop
and the Taylor term comes from autograd on that graph. Per image it records:
  * the capsule gate f_i(α) = φ(u with u_i scaled by α), routing re-run and ĵ fixed, for the
    capsules at true ranks 1, k, k+1 and ⌈TOP_SET_FRAC·N⌉; Δ_i = f_i(1) − f_i(0) is the mean
    slope over [0, 1] and the Taylor estimate f_i'(1) the slope at α = 1;
  * the gap between the true k-th and (k+1)-th effects at the top-1% cutoff and the Taylor
    error around it, the pairs across the cutoff that Taylor orders correctly, and its misses;
  * P@1% of the Taylor estimate and of the exact effects under multiplicative noise, of fixed
    sizes (GATE_NOISE_SIGMAS) and of the sizes of the Taylor error of the image itself (its
    spread around the cutoff and the residual of the log-log fit), and that fit;
  * the recomputed predictions, P@1% and rank correlations next to the stored records.

    python experiments/run_gates.py --dataset mnist --variant seed42

Writes results/gates/<dataset>_<variant>_main.json (provenance, one row per image) and
results/gates/<dataset>_<variant>_main_curves.npz (the gates, and the exact effects and
Taylor estimates of the true top TOP_SET_FRAC).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import kendalltau, spearmanr

from common import RESULTS, md5, provenance, set_determinism               # noqa: I100

# Shared DEFINITIONS only (protocol constants, training configuration); no app code path.
from explorer import protocol as P                                           # noqa: E402
from explorer.registry import DATASETS, ROUTING_ITERS                       # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
D64 = torch.float64


# ----------------------------------------------------------------- independent network
class Net64:
    def __init__(self, state, n_types, iters=ROUTING_ITERS):
        g = lambda k: state[k].to(DEV, D64)
        self.c1w, self.c1b = g("conv1.weight"), g("conv1.bias")
        self.pw, self.pb = g("primary.conv.weight"), g("primary.conv.bias")
        self.W = g("digits.routing_module.W")[0]            # [K, N, 16, 8]
        self.T, self.iters = n_types, iters

    def primary(self, x):
        h = F.relu(F.conv2d(x.to(DEV, D64), self.c1w, self.c1b))
        p = F.conv2d(h, self.pw, self.pb, stride=2)[0]      # [T*8, G, G]
        G = p.shape[-1]
        p = p.view(self.T, 8, G, G)                          # channel = type*8 + dim
        u = torch.stack([p[t, :, gy, gx] for gy in range(G) for gx in range(G)
                         for t in range(self.T)])            # index = (gy*G + gx)*T + t
        return self.squash(u)

    @staticmethod
    def squash(s):
        n2 = (s * s).sum(-1, keepdim=True)
        return n2 / (1 + n2) * s / torch.sqrt(n2).clamp_min(1e-300)

    def route(self, u):
        """u: [N, 8] -> v: [K, 16]. b starts at 0; no update after the last iteration."""
        uhat = torch.einsum("knij,nj->kni", self.W, u)
        b = torch.zeros(uhat.shape[:2], dtype=D64, device=DEV)
        for t in range(self.iters):
            c = torch.softmax(b, dim=0)
            v = self.squash((c.unsqueeze(-1) * uhat).sum(1))
            if t < self.iters - 1:
                b = b + torch.einsum("kni,ki->kn", uhat, v)
        return v


def exact_loop(net, u, j):
    with torch.no_grad():
        phi0 = net.route(u)[j].norm()
        out = torch.empty(u.shape[0], dtype=D64)
        for i in range(u.shape[0]):
            ua = u.clone(); ua[i] = 0
            out[i] = phi0 - net.route(ua)[j].norm()
    return out.numpy()


def gate(net, u, i, j, alphas):
    """f_i(α) = ‖v_j‖ with u_i scaled by α, routing re-run, for every α."""
    out = np.empty(len(alphas))
    with torch.no_grad():
        for n, a in enumerate(alphas):
            ua = u.clone(); ua[i] = a * u[i]
            out[n] = float(net.route(ua)[j].norm())
    return out


def taylor64(net, u, j):
    u = u.clone().requires_grad_(True)
    phi = net.route(u)[j].norm()
    g, = torch.autograd.grad(phi, u)
    return (g * u).sum(-1).detach().cpu().numpy()


# ----------------------------------------------------------------- independent metrics
def p_at(scores, ref, frac):
    k = int(np.ceil(frac * len(ref)))
    a = np.argpartition(-scores, k - 1)[:k]           # different code path from argsort
    b = np.argpartition(-ref, k - 1)[:k]
    return np.intersect1d(a, b).size / k


def gate_ranks(k, N):
    return (("rank1", 1), ("rank_k", k), ("rank_k1", k + 1), ("rank_topset", int(np.ceil(P.TOP_SET_FRAC * N))))


class Violation(Exception):
    pass


def gate_measures(net, u, j, ex, ty, k):
    """Why the top-k set survives: the margin at the cutoff, Taylor's error around it, the
    misses, and the gates of the capsules at true ranks 1, k, k+1 and ⌈TOP_SET_FRAC·N⌉.
    Returns the measures and the gates as an array [capsule, α]."""
    N = len(ex)
    o = np.argsort(-ex, kind="stable")
    rank = np.empty(N, int); rank[o] = np.arange(1, N + 1)
    win = o[int(np.ceil(k / 2)) - 1: k + int(np.ceil(k / 2))]          # true ranks ⌈k/2⌉ … k + ⌈k/2⌉
    if not ((ex[win] > 0).all() and (ty[win] > 0).all()):
        raise Violation("an effect or estimate around the cutoff is not positive")
    r = ty / np.where(ex != 0, ex, np.nan)
    inside, outside = win[rank[win] <= k], win[rank[win] > k]
    pairs = (ty[inside][:, None] > ty[outside][None, :]).mean()
    topt = set(np.argsort(-ty, kind="stable")[:k])
    misses = [{"true_rank": int(rank[i]), "ratio": float(r[i]),
               "gap_to_next": float(ex[i] / ex[o[rank[i]]]),
               "gap_to_outside": float(ex[i] / ex[o[k]])} for i in o[:k] if i not in topt]
    alphas = np.linspace(0, 1, P.GATE_STEPS)
    h = 1e-6
    gates, curves = {}, []
    for name, rk in gate_ranks(k, N):
        i = int(o[rk - 1])
        if not ex[i] > 0:
            raise Violation(f"the effect at true rank {rk} is not positive")
        f = gate(net, u, i, j, alphas)
        fm, fp = gate(net, u, i, j, [1 - h, 1 + h])
        chord = f[0] + (f[-1] - f[0]) * alphas
        curves.append(f)
        gates[name] = {"true_rank": rk, "exact": float(ex[i]), "taylor": float(ty[i]),
                       "chord_dev": float(np.abs(f - chord).max() / ex[i]),
                       "slope_at_1_fd": float((fp - fm) / (2 * h))}
    return {"cutoff_gap_ratio": float(ex[o[k - 1]] / ex[o[k]]),
            "cutoff_ratio_median": float(np.median(r[win])),
            "cutoff_logratio_sd": float(np.std(np.log(r[win]))),
            "boundary_pairs_ordered": float(pairs),
            "ratio_top1": float(r[o[0]]),
            "misses": misses, "gates": gates}, np.array(curves)


def matched_noise(ex, sigma, rng):
    """Mean P@1% of the exact effects under multiplicative noise of log-scale size sigma."""
    return float(np.mean([p_at(ex * np.exp(rng.normal(0, sigma, len(ex))), ex, P.TOPK_FRACS[0])
                          for _ in range(P.GATE_MATCHED_DRAWS)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--variant", default=None, choices=list(P.VARIANTS), help="default: the reference run")
    ap.add_argument("--per_class", type=int, default=P.N_PER_CLASS, help="debug: first n main-set images per class")
    ap.add_argument("--out", type=Path, default=RESULTS / "gates")
    args = ap.parse_args()
    variant = args.variant or P.REFERENCE_VARIANT[args.dataset]
    if not 1 <= args.per_class <= P.N_PER_CLASS:
        ap.error(f"--per_class must be between 1 and {P.N_PER_CLASS}")
    if args.per_class != P.N_PER_CLASS and RESULTS.resolve() in (args.out.resolve(), *args.out.resolve().parents):
        ap.error("a run on part of the main set is not written under results/; give --out")
    args.out.mkdir(parents=True, exist_ok=True)
    set_determinism()

    key, spec = args.dataset, DATASETS[args.dataset]
    stored = RESULTS / "fidelity" / f"{key}_{variant}_main.json"
    full = json.loads(stored.read_text())["records"]
    assert len(full) == len(spec.classes) * P.N_PER_CLASS
    recs = [r for c in range(len(spec.classes)) for r in full[c * P.N_PER_CLASS: c * P.N_PER_CLASS + args.per_class]]
    net = Net64(torch.load(spec.checkpoint(variant), map_location="cpu"), spec.n_types)
    ds = spec.dataset()

    rows, curves, top, violation, t0 = [], [], {"capsules": [], "exact": [], "taylor": [], "taylor_top": []}, None, time.time()
    for n, rec in enumerate(recs):
        x = ds[rec["idx"]][0].unsqueeze(0)
        u = net.primary(x)
        with torch.no_grad():
            v = net.route(u)
        j = int(v.norm(dim=-1).argmax())
        ex = exact_loop(net, u, j)
        ty = taylor64(net, u, j)
        N = len(ex)
        uniq = np.unique(ex).size
        srt = np.sort(ex)[::-1]
        k1 = int(np.ceil(P.TOPK_FRACS[0] * N))
        rng = np.random.default_rng(int(rec["idx"]))
        noise = {}
        for sig in P.GATE_NOISE_SIGMAS:
            noisy = ex * np.exp(rng.normal(0, sig, N))
            noise[str(sig)] = p_at(noisy, ex, P.TOPK_FRACS[0])
        top5 = np.argsort(-ex)[:int(np.ceil(P.TOP_SET_FRAC * N))]
        pos = top5[(ex[top5] > 0) & (ty[top5] > 0)]
        lx, ly = np.log(ex[pos]), np.log(ty[pos])
        slope, icpt = np.polyfit(lx, ly, 1)
        r2 = 1 - np.sum((ly - (slope * lx + icpt)) ** 2) / np.sum((ly - ly.mean()) ** 2)
        resid_sd = float(np.std(ly - (slope * lx + icpt)))
        row = {
            "loglog_slope_top5": float(slope), "loglog_r2_top5": float(r2),
            "loglog_resid_sd_top5": resid_sd, "loglog_excluded_top5": int(len(top5) - len(pos)),
            "idx": rec["idx"], "label": rec["label"], "pred_stored": rec["pred"], "pred_independent": j,
            "phi_stored": rec["phi"], "phi_independent": float(v[j].norm()),
            "p1_independent": p_at(ty, ex, P.TOPK_FRACS[0]), "p1_stored": rec["rank"]["taylor"]["p1"],
            "tau_independent": float(kendalltau(ty, ex)[0]), "tau_stored": rec["rank"]["taylor"]["tau"],
            "rho_independent": float(spearmanr(ty, ex)[0]), "rho_stored": rec["rank"]["taylor"]["rho"],
            "unique_exact_values": int(uniq), "N": N,
            "frac_exact_abs_below_1e-9": float(np.mean(np.abs(ex) < 1e-9)),
            "rel_err_taylor_top1pct": float(np.median(np.abs(ty[np.argsort(-ex)[:k1]] - srt[:k1]) / srt[:k1])),
            "noise_p1": noise, "violation": None,
        }
        try:
            measures, f = gate_measures(net, u, j, ex, ty, k1)
        except Violation as e:
            row["violation"] = violation = str(e)
            rows.append(row)
            print(f"  image {rec['idx']}: {violation}", flush=True)
            break
        rng = np.random.default_rng([int(rec["idx"]), 1])
        row.update(measures)
        row["noise_p1_matched"] = {"cutoff": matched_noise(ex, measures["cutoff_logratio_sd"], rng),
                                   "fit": matched_noise(ex, resid_sd, rng)}
        rows.append(row)
        curves.append(f)
        top["capsules"].append(top5); top["exact"].append(ex[top5]); top["taylor"].append(ty[top5])
        top["taylor_top"].append(np.argsort(-ty, kind="stable")[:k1])
        if (n + 1) % 50 == 0 or n + 1 == len(recs):
            print(f"  {n + 1}/{len(recs)}  {time.time() - t0:.0f}s", flush=True)

    out = args.out / f"{key}_{variant}_main.json"
    out.write_text(json.dumps({
        "provenance": provenance(dataset=key, variant=variant, checkpoint=spec.checkpoint(variant).name,
                                 checkpoint_md5=md5(spec.checkpoint(variant)), n_images=len(rows),
                                 indices=[r["idx"] for r in rows], per_class=args.per_class,
                                 sigmas=list(P.GATE_NOISE_SIGMAS), matched_draws=P.GATE_MATCHED_DRAWS,
                                 gate_steps=P.GATE_STEPS, gate_ranks=[name for name, _ in gate_ranks(1, 1)],
                                 inputs={str(stored.relative_to(RESULTS)): md5(stored)},
                                 seconds=round(time.time() - t0, 1)),
        "max_abs_diff": {k: float(max(abs(r[f"{k}_independent"] - r[f"{k}_stored"]) for r in rows))
                         for k in ("p1", "tau", "rho", "phi")},
        "pred_agreement": float(np.mean([r["pred_independent"] == r["pred_stored"] for r in rows])),
        "rows": rows}, indent=1))
    np.savez_compressed(args.out / f"{key}_{variant}_main_curves.npz",
                        idx=np.array([r["idx"] for r in rows if r["violation"] is None]),
                        alpha=np.linspace(0, 1, P.GATE_STEPS), f=np.array(curves),
                        top_capsules=np.array(top["capsules"]), top_exact=np.array(top["exact"]),
                        top_taylor=np.array(top["taylor"]), taylor_top=np.array(top["taylor_top"]))
    print(f"wrote {out}")
    if violation:
        sys.exit(f"stopped at a violation: {violation}")


if __name__ == "__main__":
    main()
