"""
Correctness tests for the attribution engine.

Run with pytest, or directly:  python tests/test_engine.py
"""

import copy
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from capsule_core import squash                                   # noqa: E402
from explorer import attribution as AT                            # noqa: E402
from explorer.data import squash_np                               # noqa: E402
from explorer.registry import DATASETS, geometry_of               # noqa: E402
import run_additivity as RA                                       # noqa: E402
import run_margin as RM                                           # noqa: E402
import run_aggregation as RG                                      # noqa: E402
import run_outcomes as RO                                         # noqa: E402
import run_randomization as RR                                    # noqa: E402
import run_fidelity as RF                                         # noqa: E402
import run_ties as RT                                             # noqa: E402
import run_cosine as RC                                           # noqa: E402
from explorer import analysis as AN                               # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_CACHE = {}


def _setup(key):
    if key not in _CACHE:
        spec = DATASETS[key]
        model = spec.build_model(DEV)
        x = spec.dataset()[3][0].unsqueeze(0).to(DEV)
        _CACHE[key] = (spec, model, x, AT.primary_capsules(model, x))
    return _CACHE[key]


def test_index_convention():
    """cap_index(gx, gy, t) must address the capsule built from conv channel group t at (gy, gx)."""
    for key in ("mnist", "cifar10"):
        spec, model, x, u = _setup(key)
        geo = geometry_of(model)
        with torch.no_grad():
            raw = model.primary.conv(torch.relu(model.conv1(x)))           # [1, T*8, G, G]
            raw = raw.view(1, geo.T, 8, geo.G, geo.G)
        rng = np.random.default_rng(0)
        for _ in range(20):
            gx, gy, t = rng.integers(geo.G), rng.integers(geo.G), rng.integers(geo.T)
            expected = squash(raw[0, t, :, gy, gx].unsqueeze(0))[0]
            assert torch.allclose(u[0, geo.index(gx, gy, t)], expected, atol=1e-5)
            assert geo.coords(geo.index(gx, gy, t)) == (gx, gy, t)


def test_batched_ablation_matches_loop():
    for key in ("mnist", "cifar10"):
        spec, model, x, u = _setup(key)
        j = AT.predicted_class(model, u)
        batched = AT.exact_ablation(model, u, j, chunk=97)                # odd chunk on purpose
        with torch.no_grad():
            phi0 = AT.confidence(model.digits(u)[0], j)[0].item()
            for i in np.random.default_rng(1).choice(u.shape[1], 12, replace=False):
                ua = u.clone(); ua[0, i] = 0
                ref = phi0 - AT.confidence(model.digits(ua)[0], j)[0].item()
                assert abs(batched[i] - ref) < 1e-6, (key, i, batched[i], ref)


def test_gradients_match_finite_differences():
    """Directional derivative of φ along random capsule directions, in float64."""
    spec = DATASETS["mnist"]
    model = spec.build_model(torch.device("cpu")).double()
    x = spec.dataset()[3][0].unsqueeze(0).double()
    u = AT.primary_capsules(model, x)
    grads, j, _ = AT.gradient_attributions(model, u)
    u_req = u.clone().requires_grad_(True)
    v, *_ = model.digits(u_req)
    g, = torch.autograd.grad(AT.confidence(v, j)[0], u_req)
    rng = np.random.default_rng(2)
    eps = 1e-6
    for _ in range(5):
        d = torch.as_tensor(rng.normal(size=u.shape))
        with torch.no_grad():
            fp = AT.confidence(model.digits(u + eps * d)[0], j)[0]
            fm = AT.confidence(model.digits(u - eps * d)[0], j)[0]
        fd = (fp - fm) / (2 * eps)
        assert abs(float(fd) - float((g * d).sum())) < 1e-6 * max(1.0, abs(float(fd)))
    # taylor is <g_i, u_i>
    assert np.allclose(grads["taylor"], (g[0] * u[0]).sum(-1).numpy(), atol=1e-8)


def test_squash_and_softmax():
    s = np.random.default_rng(3).normal(size=(10, 16))
    assert np.allclose(squash_np(s), squash(torch.as_tensor(s)).numpy(), atol=1e-6)
    spec, model, x, u = _setup("mnist")
    with torch.no_grad():
        _, c, _, _ = model.digits(u)
    assert torch.allclose(c.sum(dim=1), torch.ones_like(c.sum(dim=1)), atol=1e-5)


def test_curve_endpoints():
    spec, model, x, u = _setup("mnist")
    j = AT.predicted_class(model, u)
    scores = np.random.default_rng(4).random(u.shape[1])
    frac, dele, ins = AT.deletion_insertion(model, u, j, scores, steps=10)
    assert frac[0] == 0 and frac[-1] == 1
    assert abs(dele[0] - 1) < 1e-6 and abs(ins[-1] - 1) < 1e-6
    assert dele[-1] < 1e-6 and ins[0] < 1e-6


def test_frozen_deletion_matches_masked_passes():
    """Closed-form frozen curve and Δ^F against explicit passes with the intact couplings fixed."""
    spec, model, x, u = _setup("mnist")
    j = AT.predicted_class(model, u)
    w = AT.frozen_votes(model, u, j)
    with torch.no_grad():
        v, c, _, _ = model.digits(u)
        W = model.digits.routing_module.W

        def phi_frozen(keep):
            u_hat = torch.matmul(W, (u * keep.unsqueeze(-1)).unsqueeze(1).unsqueeze(-1)).squeeze(-1)
            return float(squash((c.unsqueeze(-1) * u_hat).sum(dim=2))[0, j].norm())

    order = np.random.default_rng(5).permutation(u.shape[1])
    _, phi_f, cos_f = AT.frozen_deletion(w, order)
    assert abs(phi_f[0] - float(AT.confidence(v, j)[0])) < 1e-6
    assert phi_f[-1] == 0 and abs(cos_f[0] - 1) < 1e-12 and np.isnan(cos_f[-1])
    exf = AT.frozen_ablation(w)
    for k in (1, 7, 100, 600, u.shape[1] - 1):
        keep = torch.ones(1, u.shape[1], device=u.device)
        keep[0, torch.as_tensor(order[:k])] = 0
        assert abs(phi_f[k] - phi_frozen(keep)) < 1e-6, k
    for i in order[:5]:
        keep = torch.ones(1, u.shape[1], device=u.device)
        keep[0, i] = 0
        assert abs(exf[i] - (phi_f[0] - phi_frozen(keep))) < 1e-6, i


def test_routed_deletion_curve():
    """φ_R(0) = φ0, φ_R(N) = 0, the first removal equals the top single effect, and the
    curve does not depend on how the masks are batched."""
    spec, model, x, u = _setup("mnist")
    j = AT.predicted_class(model, u)
    ex, order, phi_r = RA.image_core(model, u, j)
    with torch.no_grad():
        phi0 = float(AT.confidence(model.digits(u)[0], j)[0])
    assert abs(phi_r[0] - phi0) < 1e-6 and phi_r[-1] < 1e-6
    assert abs((phi_r[0] - phi_r[1]) - ex[order[0]]) < 1e-6
    ks = np.array([0, 3, 50, 400, u.shape[1]])
    assert np.allclose(RA.routed_deletion(model, u, j, order, ks, chunk=7), phi_r[ks], atol=1e-6)


def test_additive_readout_has_no_pre_negative_rebound():
    """An exactly additive readout (s_ĵ under fixed couplings, projected on its intact
    direction) dips and recovers once negative effects are removed, but never rises
    while only positive effects are being removed."""
    spec, model, x, u = _setup("mnist")
    j = AT.predicted_class(model, u)
    w = AT.frozen_votes(model, u, j).double().cpu().numpy()
    e = w.sum(0) / np.linalg.norm(w.sum(0))
    eff = w @ e
    order = np.argsort(-eff, kind="stable")
    y = (w.sum(0) - np.concatenate([np.zeros((1, w.shape[1])), np.cumsum(w[order], 0)])) @ e
    y = y / y[0]
    kplus = int((eff > 0).sum())
    assert np.allclose(1 - y, np.concatenate([[0], np.cumsum(eff[order])]) / (w.sum(0) @ e))
    assert RA.drawup(y, kplus) < 1e-12
    assert RA.drawup(y, len(eff) - 1) > 0


def test_tolerance_markers():
    ex = np.array([0.5, 0.2, 1e-9, -1e-9, 0.0, -0.1, -0.3])
    order = np.argsort(-ex, kind="stable")
    y = np.linspace(1, 0, len(ex) + 1)
    t = RA.thresholded(ex, ex, order, y, y, y, 1e-6)
    assert (t["kplus"], t["kminus"], t["n_null"]) == (2, 6, 3)
    assert t["pre_rise"] == 0
    assert abs(RA.drawup(np.array([1, .5, .8, .2, .6]), 4) - 0.4) < 1e-12


def test_reference_tolerance():
    """With τ from another run, the τ-dependent quantities follow τ; the fixed budgets, the
    routing share there and the quantities without τ keep the values of the model's own tolerance."""
    spec, model, x, u = _setup("mnist")
    j = AT.predicted_class(model, u)
    ex, order, phi_r = RA.image_core(model, u, j)
    own, other = 1e-5, 1e-2
    a, ca = RA.analyse(model, u, j, ex, order, phi_r, own)
    b, cb = RA.analyse(model, u, j, ex, order, phi_r, other, own_tau=own)
    c, _ = RA.analyse(model, u, j, ex, order, phi_r, other)
    assert "by_tau_own" not in a and b["by_tau_own"] == a["by_tau"] and str(b["by_tau"]) == str(c["by_tau"])
    assert b["by_tau"]["1.0"]["kplus"] < a["by_tau"]["1.0"]["kplus"]
    fixed = [p for p in a["points"] if p.startswith("b")]
    assert all(b["points"][p] == a["points"][p] and np.isnan(c["points"][p]["route_share"]) for p in fixed)
    assert b["points"]["kplus"]["k"] == c["points"]["kplus"]["k"] < a["points"]["kplus"]["k"]
    free = [k for k in a if k not in ("by_tau", "points", "flip_at_pre_kmin", "cos_route_at_pre_kmin")]
    assert all(a[k] == b[k] for k in free)
    assert all(np.array_equal(ca[k], cb[k], equal_nan=True) for k in ca)


def test_margin_readout():
    """The default readout is φ; the margin readout is ‖v_j‖ minus the longest other class capsule,
    its batched single ablations match explicit masked passes, and the Taylor margin estimate is
    the derivative along α u_i of ‖v_j‖ − ‖v_r‖ with the intact runner-up r."""
    spec, model, x, u = _setup("mnist")
    j = AT.predicted_class(model, u)
    keep = (torch.rand(9, u.shape[1], generator=torch.Generator().manual_seed(3)) > 0.3).to(DEV)
    assert torch.equal(AT.phi_of_masks(model, u, keep, j), AT.phi_of_masks(model, u, keep, j, readout=AT.confidence))
    with torch.no_grad():
        v, *_ = model.digits(u.expand(9, -1, -1) * keep.unsqueeze(-1))
        lengths = v.norm(dim=-1)
        runner = torch.cat([lengths[:, :j], lengths[:, j + 1:]], dim=1).max(dim=1).values
        assert torch.allclose(AT.phi_of_masks(model, u, keep, j, readout=AT.margin), lengths[:, j] - runner)
        intact, abl = RM.single_ablations(model, u, j, chunk=61)
        for i in (0, 17, 500):
            ua = u.clone(); ua[0, i] = 0
            ref = RM.readouts(model.digits(ua)[0], j)[0]
            assert torch.allclose(abl[i], ref, atol=1e-6)
    model64 = spec.build_model(torch.device("cpu")).double()
    u64 = AT.primary_capsules(model64, x.cpu().double())
    with torch.no_grad():
        lengths = model64.digits(u64)[0][0].norm(dim=-1)
    others = lengths.clone(); others[j] = -torch.inf
    r = int(others.argmax())
    tm = RM.taylor_margin(model64, u64, j, r)
    eps = 1e-6
    for i in (0, 17, 500):
        def m(a):
            ua = u64.clone(); ua[0, i] = a * u64[0, i]
            with torch.no_grad():
                L = model64.digits(ua)[0][0].norm(dim=-1)
            return float(L[j] - L[r])
        assert abs((m(1 + eps) - m(1 - eps)) / (2 * eps) - tm[i]) < 1e-6 * max(1.0, abs(tm[i]))


def test_outcomes_readout():
    """The outcomes readout returns the lengths of all class capsules and the cosine of capsule j
    with its intact value; its column j is φ, and the grid masks remove the first k capsules of
    the ranking."""
    spec, model, x, u = _setup("mnist")
    j = AT.predicted_class(model, u)
    N = u.shape[1]
    scores = AT.exact_ablation(model, u, j)
    ks = np.array([0, 1, 7, 300, N])
    keep = RO.keep_masks(scores, ks)
    order = np.argsort(-scores, kind="stable")
    for row, k in zip(keep, ks):
        assert not row[order[:k]].any() and row[order[k:]].all()
    L, C, Le, Ce = RO.image_outcomes(model, u, j, {"a": scores, "b": -scores}, ks, [7])
    assert L.shape == (2, len(ks), len(spec.classes)) and C.shape == (2, len(ks))
    kt = torch.as_tensor(keep, device=DEV)
    assert np.array_equal(L[0, :, j], AT.phi_of_masks(model, u, kt, j, chunk=96).cpu().numpy())
    with torch.no_grad():
        v0 = model.digits(u)[0][0, j]
        v = model.digits(u.expand(len(ks), -1, -1) * kt.to(u.dtype).unsqueeze(-1))[0]
    assert np.allclose(L[0], v.norm(dim=-1).cpu().numpy(), atol=1e-6)
    cos = torch.nn.functional.cosine_similarity(v[:-1, j], v0.unsqueeze(0), dim=-1).cpu().numpy()
    assert np.allclose(C[0, :-1], cos, atol=1e-5) and abs(C[0, 0] - 1) < 1e-5
    assert np.all(L[:, -1] == 0) and np.allclose(L[0, 0], L[1, 0], atol=1e-6)
    assert np.allclose(Le[0], L[0, 2], atol=1e-6) and abs(Ce[0] - C[0, 2]) < 1e-5
    kb = torch.as_tensor(RO.keep_masks(-scores, ks), device=DEV)
    with torch.no_grad():
        vb = model.digits(u.expand(len(ks), -1, -1) * kb.to(u.dtype).unsqueeze(-1))[0]
    assert np.allclose(L[1], vb.norm(dim=-1).cpu().numpy(), atol=1e-6)
    assert not np.allclose(L[0, 3], L[1, 3], atol=1e-3)


def test_aggregation_variants():
    """Uniform couplings are 1/K and their closed form equals masked passes without routing;
    the projection is the scalar sum of the projected contributions; the squashed closed form
    is the fixed-coupling curve; the routing iterations are restored."""
    spec, model, x, u = _setup("mnist")
    j = AT.predicted_class(model, u)
    N, K = u.shape[1], len(spec.classes)
    order = np.random.default_rng(6).permutation(N)
    iters = model.digits.routing_module.routing_iters
    with torch.no_grad():
        first = model.digits(u)[3][0]["digit_capsules"][0, j]
    with RG.routing_iterations(model, RG.UNIFORM_ITERS):
        with torch.no_grad():
            v, c, _, _ = model.digits(u)
        assert torch.allclose(c, torch.full_like(c, 1 / K)) and torch.allclose(v[0, j], first, atol=1e-6)
        w = AT.frozen_votes(model, u, j)
        ks = np.array([0, 1, 9, 200, N - 1])
        rank = np.empty(N, int)
        rank[order] = np.arange(N)
        keep = torch.as_tensor(rank[None, :] >= ks[:, None], device=DEV)
        passes = AT.phi_of_masks(model, u, keep, j).cpu().numpy()
    assert model.digits.routing_module.routing_iters == iters
    proj, norm, cos, phi, effects, own = RG.closed_forms(w, order)
    assert np.allclose(phi[ks], passes, atol=1e-6)
    wn = w.double().cpu().numpy()
    e = wn.sum(0) / np.linalg.norm(wn.sum(0))
    assert np.allclose(proj, (wn @ e).sum() - np.concatenate([[0], np.cumsum((wn @ e)[order])]), atol=1e-9)
    assert np.all(np.abs(proj[:-1]) <= norm[:-1] + 1e-12) and abs(proj[0] - norm[0]) < 1e-12
    assert np.array_equal(phi, AT.frozen_deletion(w, order)[1])
    assert np.array_equal(own, AT.frozen_deletion(w, np.argsort(-effects, kind="stable"))[1])
    assert np.array_equal(RO.keep_masks(-np.argsort(order).astype(float), ks), keep.cpu().numpy())


def test_aggregation_image():
    """The curves of one image against separate computations: fixed couplings in closed form,
    one routing update by masked passes, the cosine undefined only where nothing is left, and
    the own-order readings against a direct search."""
    spec, model, x, u = _setup("mnist")
    j = AT.predicted_class(model, u)
    ex = AT.exact_ablation(model, u, j).astype(np.float64)
    N, tau = len(ex), 1e-6
    order, ks = np.argsort(-ex, kind="stable"), RA.deletion_grid(N)
    kplus = max(1, min(int((ex > tau).sum()), N - 1))
    iters = model.digits.routing_module.routing_iters
    c, c_k, r = RG.image_aggregation(model, u, j, order, ks, kplus, tau, tau)
    assert model.digits.routing_module.routing_iters == iters
    row = lambda name: c[RG.CURVES.index(name)]
    assert c.shape == (len(RG.CURVES) - 2, len(ks)) and c_k.shape == (len(RG.CURVES) - 2,)

    w = AT.frozen_votes(model, u, j)
    norm, phi, cos = AT.frozen_deletion(w, order)
    assert np.allclose(row("fixed"), phi[ks] / phi[0], atol=1e-12)
    assert np.allclose(row("sum"), norm[ks] / norm[0], atol=1e-12)
    assert np.allclose(row("sum_cos")[ks < N], cos[ks][ks < N], atol=1e-12)
    assert abs(c_k[RG.CURVES.index("fixed")] - phi[kplus] / phi[0]) < 1e-12
    assert abs(r["phi0_fixed"] - phi[0]) < 1e-12 and abs(row("projection")[0] - 1) < 1e-12

    keep = torch.as_tensor(RO.keep_masks(ex, np.append(ks, kplus)), device=DEV)
    with RG.routing_iterations(model, RG.ONE_UPDATE_ITERS):
        one = AT.phi_of_masks(model, u, keep, j).double().cpu().numpy()
    assert np.allclose(row("one_update"), one[:-1] / one[0], atol=1e-6)
    assert abs(c_k[RG.CURVES.index("one_update")] - one[-1] / one[0]) < 1e-6
    cos_1 = row("one_update_cos")
    assert np.isfinite(cos_1[ks < N]).all() and np.isnan(cos_1[ks == N]).all() and abs(cos_1[0] - 1) < 1e-6
    with RG.routing_iterations(model, RG.UNIFORM_ITERS):
        uniform = AT.phi_of_masks(model, u, keep, j).double().cpu().numpy()
    assert np.allclose(row("uniform"), uniform[:-1] / uniform[0], atol=1e-6)

    eff = AT.frozen_ablation(w)
    own = AT.frozen_deletion(w, np.argsort(-eff, kind="stable"))[1] / phi[0]
    for f, k, rise in zip(RG.P.ADDITIVITY_TOL_SENSITIVITY, r["fixed_own_kplus"], r["fixed_own_rise"]):
        assert k == int((eff > f * tau).sum())
        last = min(k, N - 1)
        direct = max(own[b] - own[a] for a in range(1, last + 1) for b in range(a, last + 1))
        assert abs(rise - direct) < 1e-12
    assert abs(r["fixed_budget"] + eff[eff < 0].sum() / phi[0]) < 1e-12


def test_app_curves():
    """The app, run through Streamlit's test harness, loads the requested image and holds the
    deletion curves that the engine gives for its rankings; the stage timers of the cost
    benchmark see these calls and leave the functions as they were."""
    from streamlit.testing.v1 import AppTest
    import run_cost as RC
    spec, model, x, u = _setup("mnist")
    originals = [getattr(module, attr) for _, module, attr in RC.StageTimers.targets]
    with RC.StageTimers() as timers:
        at = AppTest.from_file(str(RC.APP), default_timeout=120)
        at.query_params["dataset"], at.query_params["index"] = "mnist", "7"
        RC.app_run(at)
        first = timers.take()
        total = RC.load_index(at, 3)
        ms = timers.take()
        at.selectbox(key="gm_mnist_3").select_index(1)
        RC.app_run(at)
        assert not timers.take()
    assert originals == [getattr(module, attr) for _, module, attr in RC.StageTimers.targets]
    assert 0 < ms["trace"] + ms["attributions"] + ms["curves"] + ms["page"] <= total
    assert set(RC.STAGES) <= set(first) and set(RC.STAGES) <= set(ms)
    assert ms["attributions"] >= ms["gradient"] + ms["exact"] + ms["baselines"] > 0
    S = at.session_state["sample"]
    assert S["idx"] == 3 and set(S["curves"]) == {"exact", "taylor", "g_A", "g_C", "activation"}
    j = AT.predicted_class(model, u)
    for name, (frac, deletion, insertion) in S["curves"].items():
        f, d, i = AT.deletion_insertion(model, u, j, S["attr"][name])
        assert np.array_equal(frac, f) and np.allclose(deletion, d, atol=1e-5) and np.allclose(insertion, i, atol=1e-5)


def test_additivity_images():
    """The additivity set is built from the misclassified set recorded for the reference run,
    whatever run is analysed, and equals the set of the stored reference result."""
    import json
    spec = DATASETS["mnist"]
    path, misclassified, _ = RA.recorded_misclassified("mnist")
    stored = RA.RESULTS / "additivity" / f"mnist_{RA.P.REFERENCE_VARIANT['mnist']}_additivity.json"
    if misclassified is None or not stored.exists():
        return
    images = RA.additivity_images(spec.targets(spec.dataset()), misclassified)
    assert images == json.loads(stored.read_text())["provenance"]["indices"]
    assert not set(images) & set(misclassified) and path.name.endswith(f"{RA.P.REFERENCE_VARIANT['mnist']}_misclassified.json")


def test_randomization_maps():
    """Without a class, and with the predicted class, the maps are those of AT.explain."""
    spec, model, x, u = _setup("mnist")
    full = AT.explain(model, x)
    for m in (RR.maps(model, x), RR.maps(model, x, full["pred"])):
        assert m["class"] == full["pred"] and abs(m["phi"] - full["phi"]) < 1e-12
        for k in RR.METHODS:
            assert np.array_equal(m[k], full[k]), k


def test_randomized_models():
    """The cascade draws the expected tensors (checksum); a class the randomised model does not
    predict has the exact ablation of that capsule's length and a gradient that matches it."""
    spec, model, x, u = _setup("mnist")
    models, checksums = RR.randomized_models(model)
    assert checksums["routing W"] == "755659475e0afff302c3a339415340f3"
    rm = models[0][1]
    assert torch.equal(AT.primary_capsules(rm, x), u)
    j = (AT.predicted_class(rm, u) + 1) % len(spec.classes)
    m = RR.maps(rm, x, j)
    with torch.no_grad():
        phi0 = AT.confidence(rm.digits(u)[0], j)[0].item()
        assert abs(m["phi"] - phi0) < 1e-6
        for i in np.random.default_rng(3).choice(u.shape[1], 8, replace=False):
            ua = u.clone(); ua[0, i] = 0
            assert abs(m["exact"][i] - (phi0 - AT.confidence(rm.digits(ua)[0], j)[0].item())) < 1e-6
    rd, ud = copy.deepcopy(rm).double(), u.double()
    taylor = AT.gradient_attributions(rd, ud, j)[0]["taylor"]
    eps = 1e-6
    with torch.no_grad():
        fd = (AT.confidence(rd.digits(ud * (1 + eps))[0], j)[0] - AT.confidence(rd.digits(ud * (1 - eps))[0], j)[0]) / (2 * eps)
    assert abs(float(fd) - taylor.sum()) < 1e-6 * max(1.0, abs(float(fd)))


def test_randomization_record():
    """Each comparison of a record pairs the maps that its name says."""
    spec, model, x, u = _setup("mnist")
    models, _ = RR.randomized_models(model)
    x2 = spec.dataset()[5][0].unsqueeze(0).to(DEV)
    first, previous = RR.image_record(model, models, x2, None)
    rec, _ = RR.image_record(model, models, x, previous)
    j0 = rec["pred_trained"]
    ref, same = RR.maps(model, x), lambda a, b: all(a[q] == b[q] for q in RR.MEASURES)
    assert all(v is None for st in first["stages"].values() for k, v in st["controls"].items() if k.startswith("other_image"))
    assert rec["lengths_trained"][j0] == max(rec["lengths_trained"])
    for name, rm in models:
        st, c = rec["stages"][name], rec["stages"][name]["controls"]
        own, fixed = RR.maps(rm, x, st["pred"]), RR.maps(rm, x, j0)
        assert st["pred"] == int(np.argmax(st["lengths"]))
        assert st["fixed_class_rank"] == 1 + sum(v > st["lengths"][j0] for v in st["lengths"])
        assert same(st["own_class"], RR.compare(ref, own)) and same(st["fixed_class"], RR.compare(ref, fixed))
        assert st["fixed_class"]["phi"] == fixed["phi"] and st["fixed_class"]["top_ties"] == RR.top_ties(fixed)
        assert same(c["other_image"], RR.compare(ref, previous[name]))
        assert same(c["other_image_trained"], RR.compare(ref, RR.maps(model, x2)))
        if st["pred"] == j0:
            assert c["class_only"] is None and c["other_class"] is None and c["own_vs_fixed"] is None
        else:
            other = RR.maps(model, x, st["pred"])
            assert same(c["class_only"], RR.compare(ref, other)) and same(c["other_class"], RR.compare(other, own))
            assert same(c["own_vs_fixed"], RR.compare(own, fixed))
    assert any(st["pred"] != j0 for st in rec["stages"].values())


def test_randomization_summary():
    """Medians over the defined values; controls only over the images that have them."""
    pair = lambda v: {q: {k: v for k in RR.METHODS} for q in RR.MEASURES}
    target = lambda v: {**pair(v), "taylor_vs_exact": v}
    none = {c: None for c in RR.CONTROLS}
    rows = [{"pred_trained": 1, "taylor_vs_exact_trained": 0.9,
             "stages": {n: {"pred": 1, "own_class": target(0.2), "fixed_class": target(0.2), "controls": none}
                        for n, _ in RR.STAGES}},
            {"pred_trained": 1, "taylor_vs_exact_trained": 0.7,
             "stages": {n: {"pred": 2, "own_class": target(float("nan")), "fixed_class": target(0.4),
                            "controls": {c: pair(0.5) for c in RR.CONTROLS}} for n, _ in RR.STAGES}}]
    s = RR.summarize(rows)
    assert abs(s["taylor_vs_exact_trained"]["median"] - 0.8) < 1e-12
    for n, _ in RR.STAGES:
        st = s["stages"][n]
        assert st["class_changed"] == 0.5
        own, fixed = st["own_class"]["similarity"]["exact"], st["fixed_class"]["overlap"]["taylor"]
        assert own == {"median": 0.2, "n": 1, "undefined": 1}
        assert abs(fixed["median"] - 0.3) < 1e-12 and fixed["n"] == 2 and fixed["undefined"] == 0
        assert st["class_only"]["similarity"]["g_A"] == {"median": 0.5, "n": 1, "undefined": 0}


def test_tie_order():
    """Equal scores are ordered by capsule index, lower index first, in the experiments and
    in the tool; the precision over the orders of the tied capsules brackets both rules."""
    scores = np.array([1.0, 1.0, 1.0, 0.5, 1.0, 0.2, 1.0, 0.1] + [0.0] * 92)
    ex = np.arange(100, 0, -1, dtype=float)
    assert RF.topk(scores, 0.02).tolist() == [0, 1]
    assert RT.higher_index_order(scores)[:2].tolist() == [6, 4]
    c = RT.cutoff(scores, ex, 0.02)
    assert c["tied"] == 5 and c["above"] == 0 and c["depends"] and c["single_group"] and c["filled_by_order"] == 2
    assert c["p"]["lower_index"] == 1.0 and c["p"]["higher_index"] == 0.0
    assert c["p"]["largest"] == 1.0 and c["p"]["smallest"] == 0.0 and abs(c["p"]["random_expected"] - 0.4) < 1e-12
    assert AN.topk_overlap(scores, ex, 0.02) == 1.0
    order = RT.higher_index_order(scores)
    assert np.argsort(-RT.as_scores(order), kind="stable").tolist() == order.tolist()


def test_before_squash():
    """Squashing the values before the squash gives the primary capsules."""
    for key in DATASETS:
        spec, model, x, u = _setup(key)
        assert torch.equal(squash(RT.before_squash(model, x)), u[0]), key


def test_cosine_sample_and_readings():
    """The images of the cosine check are a fixed function of the lengths: the shortest first,
    then evenly spaced ranks up to the longest. A reading at a removal count has the length of
    the routed deletion curve and agrees with double precision."""
    L = np.random.default_rng(5).random(500)
    L[7] = L[9]
    where, ranks, groups = RC.sample(L, 20, 10)
    assert np.array_equal(where, RC.sample(L, 20, 10)[0]) and len(set(where.tolist())) == len(where) == 30
    assert set(where[:20].tolist()) == set(np.argsort(L, kind="stable")[:20].tolist()) and where[-1] == np.argmax(L)
    assert groups == ["shortest"] * 20 + ["spread"] * 10 and ranks[:20].tolist() == list(range(20))
    assert len(RC.sample(L[:5], 20, 10)[0]) == 5
    spec, model, x, u = _setup("mnist")
    j = AT.predicted_class(model, u)
    order = np.argsort(-AT.exact_ablation(model, u, j).astype(np.float64), kind="stable")
    r = RC.reading(RC.capsule(model, u, j, order, 40), RC.capsule(model, u, j, order, 0))
    assert abs(r["length"] - RA.routed_deletion(model, u, j, order, [40])[0]) < 1e-6
    m64, u64 = copy.deepcopy(model).double(), u.double()
    r64 = RC.reading(RC.capsule(m64, u64, j, order, 40), RC.capsule(m64, u64, j, order, 0))
    assert abs(r["cosine"] - r64["cosine"]) < 1e-3 and abs(r["length"] - r64["length"]) < 1e-5


if __name__ == "__main__":
    failed = 0
    for name, fn in [(n, f) for n, f in globals().items() if n.startswith("test_")]:
        try:
            fn(); print(f"PASS  {name}")
        except Exception as e:                                          # noqa: BLE001
            failed += 1; print(f"FAIL  {name}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
