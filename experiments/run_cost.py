#!/usr/bin/env python3
"""
Cost per image (descriptive; PROTOCOL.md). Batch size 1, warm-up, then timed
repetitions; median and IQR in milliseconds, on GPU and on CPU, for each dataset's
reference run. Also the server-side time of the app itself: the unmodified
capsnet_routing_explorer.py is run through Streamlit's test harness, for the first load of
a process, for a new image (split into the stages the app runs) and for a rerun after a
chapter control. With --browser, the app is served and opened at an image in a headless
Chrome on the same machine, and the time until the scene is drawn and until the page is
complete is written to its own file.

    python experiments/run_cost.py
    python experiments/run_cost.py --browser
"""

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from common import RESULTS, ROOT, main_set, md5, provenance, set_determinism      # noqa: I100

from explorer import attribution as AT                                       # noqa: E402
from explorer import data as D                                               # noqa: E402
from explorer import hero as H                                               # noqa: E402
from explorer import protocol as P                                           # noqa: E402
from explorer.registry import DATASETS                                       # noqa: E402


def timeit(fn, device, warmup, reps):
    sync = (lambda: torch.cuda.synchronize()) if device.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); sync(); ts.append((time.perf_counter() - t0) * 1e3)
    q = np.percentile(ts, [25, 50, 75])
    return {"median_ms": float(q[1]), "iqr_ms": [float(q[0]), float(q[2])], "reps": reps}


def bench(spec, device, warmup, reps, reps_exact):
    model = spec.build_model(device)
    ds = spec.dataset()
    x = ds[main_set(spec.targets(ds))[0]][0].unsqueeze(0).to(device)
    u = AT.primary_capsules(model, x)
    j = AT.predicted_class(model, u)
    grads, _, _ = AT.gradient_attributions(model, u, j)

    def forward():
        with torch.no_grad():
            model(x)

    out = {
        "N": int(u.shape[1]),
        "forward": timeit(forward, device, warmup, reps),
        "gradient_attributions": timeit(lambda: AT.gradient_attributions(model, AT.primary_capsules(model, x)),
                                        device, warmup, reps),
        "exact_ablation": timeit(lambda: AT.exact_ablation(model, AT.primary_capsules(model, x), j),
                                 device, min(warmup, P.COST_WARMUP_CPU), reps_exact),
    }
    return out, model, x


APP = ROOT / "capsnet_routing_explorer.py"
STAGES = ("trace", "attributions", "gradient", "exact", "baselines", "curves", "page")
FIRST_LOAD = """
import sys, time
from streamlit.testing.v1 import AppTest
t0 = time.perf_counter()
at = AppTest.from_file(sys.argv[1], default_timeout=float(sys.argv[4]))
at.query_params["dataset"], at.query_params["index"] = sys.argv[2], sys.argv[3]
at.run()
t1 = time.perf_counter()
assert not at.exception and at.session_state["sample"]["idx"] == int(sys.argv[3])
print((t1 - t0) * 1e3)
"""


def spread(values):
    v = np.asarray(values, float)
    q = np.percentile(v, [25, 50, 75])
    return {"median": float(q[1]), "iqr": [float(q[0]), float(q[2])], "range": [float(v.min()), float(v.max())],
            "values": [float(x) for x in v]}


def app_images(spec):
    """The images of the app runs, spread evenly over the main set (which is ordered by
    class), and the warm-up images, which are not among them."""
    idx = main_set(spec.targets(spec.dataset()))
    step = len(idx) // P.COST_IMAGES
    return idx[::step][:P.COST_IMAGES], idx[1:1 + P.COST_APP_WARMUP]


class StageTimers:
    """Times the functions the app calls for a new image, inside the app run. A call made
    within another timed call counts for both; primary capsules computed outside the
    attributions belong to the curves."""

    targets = (("trace", D, "trace_routing"), ("attributions", D, "attributions"),
               ("gradient", AT, "gradient_attributions"), ("exact", AT, "exact_ablation"),
               ("baselines", AT, "baseline_attributions"), ("curves", AT, "deletion_insertion"),
               ("page", H, "build_html"), ("primary", AT, "primary_capsules"))

    def __init__(self):
        self.ms, self.depth, self.page, self.originals = {}, 0, "", []

    def wrap(self, name, fn):
        def timed(*args, **kwargs):
            sync()
            self.depth += 1
            t0 = time.perf_counter()
            try:
                out = fn(*args, **kwargs)
                sync()
            finally:
                self.depth -= 1
                dt = (time.perf_counter() - t0) * 1e3
                if name != "primary":
                    self.ms[name] = self.ms.get(name, 0.0) + dt
                elif self.depth == 0:
                    self.ms["curves"] = self.ms.get("curves", 0.0) + dt
            if name == "page":
                self.page = out
            return out
        return timed

    def __enter__(self):
        for name, module, attr in self.targets:
            self.originals.append((module, attr, getattr(module, attr)))
            setattr(module, attr, self.wrap(name, getattr(module, attr)))
        return self

    def __exit__(self, *exc):
        for module, attr, fn in self.originals:
            setattr(module, attr, fn)

    def take(self):
        out, self.ms = self.ms, {}
        return out


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def app_run(at):
    t0 = time.perf_counter()
    at.run()
    dt = (time.perf_counter() - t0) * 1e3
    if at.exception:
        raise RuntimeError(f"the app raised: {at.exception[0].value}")
    return dt


def load_index(at, i):
    """The app's own way to a given image: the index field and the "Load index" button."""
    at.number_input(key="idx_in").set_value(i)
    next(b for b in at.sidebar.button if b.label == "Load index").click()
    dt = app_run(at)
    if at.session_state["sample"]["idx"] != i or "curves" not in at.session_state["sample"]:
        raise RuntimeError(f"the app did not load image {i}")
    return dt


def app_worker(key, limit):
    """New-image loads and reruns of the app for one dataset on the device the app chooses;
    prints the result as JSON."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    spec = DATASETS[key]
    images, warm = app_images(spec)
    images = images[:limit] if limit else images
    at = AppTest.from_file(str(APP), default_timeout=P.COST_APP_TIMEOUT_S)
    at.query_params["dataset"], at.query_params["index"] = key, str(warm[0])
    app_run(at)
    for i in warm[1:]:
        load_index(at, i)

    total, rerun, stages, page_mb = [], [], {s: [] for s in STAGES}, []
    with StageTimers() as timers:
        load_index(at, warm[0])
        timers.take()
        for i in images:
            total.append(load_index(at, i))
            for s, v in timers.take().items():
                stages[s].append(v)
            page_mb.append(len(timers.page.encode()) / 1e6)
            at.selectbox(key=f"gm_{key}_{i}").select_index(1)
            rerun.append(app_run(at))
            if timers.take():
                raise RuntimeError("a rerun on the loaded image ran a timed stage")
    st.cache_data.clear()
    plain = [load_index(at, i) for i in images]

    parts = [sum(stages[s][n] for s in ("trace", "attributions", "curves", "page")) for n in range(len(images))]
    print(json.dumps({
        "device": at.session_state["sample"]["x"].device.type,
        "images": images, "warmup": warm,
        "new_image": {"total_ms": spread(total), "stages_ms": {s: spread(v) for s, v in stages.items()},
                      "other_ms": spread(np.subtract(total, parts)), "page_mb": spread(page_mb),
                      "total_without_timers_ms": spread(plain)},
        "rerun_ms": spread(rerun)}))


def app_bench(key, device, limit):
    """The app for one dataset on one device, in processes of their own: the first load of a
    process, repeated, and then the new-image loads and reruns."""
    env = {k: v for k, v in os.environ.items() if k != "CUBLAS_WORKSPACE_CONFIG"}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    if device.type == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    run = lambda cmd: subprocess.run([sys.executable, *cmd], env=env, cwd=ROOT, check=True,
                                     stdout=subprocess.PIPE, text=True).stdout.strip().splitlines()[-1]
    spec = DATASETS[key]
    first_image = app_images(spec)[1][0]
    first = [float(run(["-c", FIRST_LOAD, str(APP), key, str(first_image), str(P.COST_APP_TIMEOUT_S)]))
             for _ in range(P.COST_FIRST_LOADS)]
    out = json.loads(run([__file__, "--app-worker", key] + (["--limit", str(limit)] if limit else [])))
    if out["device"] != device.type:
        raise RuntimeError(f"the app ran on {out['device']}, not on {device.type}")
    return {"first_load_ms": spread(first), "first_load_image": first_image, **out}


# Runs in the top document of every page before its own scripts. Times are in ms from the start
# of the navigation: the scene is drawn two frames after its script has set it up, and the page
# is complete once the app shows the requested image, has stopped running and holds no element
# of an earlier run, for COST_BROWSER_IDLE_MS without interruption. The connections the page
# opens to the server are counted: a page that opens a second one has lost the first, and the
# app then runs again.
WATCH = """
(() => { if (window.top !== window) return;
  const W = window.__watch = {connections: 0}, want = new URLSearchParams(location.search).get('index');
  window.WebSocket = new Proxy(window.WebSocket, {construct(t, a) { W.connections++; return new t(...a); }});
  const iv = setInterval(() => {
    const now = performance.now(), frame = document.querySelector('iframe');
    let scene = null;
    try { scene = frame && frame.contentWindow && frame.contentWindow.__hero ? frame.contentWindow : null; } catch (e) {}
    if (scene && W.scene_ms === undefined) {
      W.scene_ms = null;
      scene.requestAnimationFrame(() => scene.requestAnimationFrame(() => { W.scene_ms = performance.now(); }));
    }
    const shown = [...document.querySelectorAll('.chip')].some(e => e.textContent.trim() === 'test index ' + want);
    const idle = !!W.scene_ms && shown && !document.querySelector('[data-testid="stStatusWidget"]')
                 && !document.querySelector('[data-stale="true"]');
    if (!idle) W.idle_since = undefined;
    else if (W.idle_since === undefined) W.idle_since = now;
    else if (now - W.idle_since >= %d && W.scene_ms) { W.complete_ms = W.idle_since; clearInterval(iv); }
  }, 5);
})();
"""


@contextlib.contextmanager
def served_app(device):
    """The unmodified app served by Streamlit on a local port, on the given device; yields its address."""
    from explorer.browser import free_port
    env = {k: v for k, v in os.environ.items() if k != "CUBLAS_WORKSPACE_CONFIG"}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    if device.type == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(APP), "--server.headless", "true",
                             "--server.port", str(port), "--browser.gatherUsageStats", "false"],
                            env=env, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        else:
            raise RuntimeError("the served app did not start")
        yield f"http://localhost:{port}"
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def open_image(tab, address, key, i):
    """Opens the served app at image i of a dataset; ms from the navigation until the scene is
    drawn and until the page is complete, and the number of connections the page opened."""
    tab.cdp("Page.navigate", url=f"{address}/?dataset={key}&index={i}")
    end = time.monotonic() + P.COST_APP_TIMEOUT_S
    while time.monotonic() < end:
        time.sleep(0.25)
        w = json.loads(tab.js("JSON.stringify(window.__watch || {})") or "{}")
        if "complete_ms" in w:
            return w["scene_ms"], w["complete_ms"], w["connections"]
    raise RuntimeError(f"the page of {key} image {i} did not complete")


def browser_bench(limit):
    """The served app opened at an image in a headless Chrome on this machine, per dataset and
    device: the warm-up images, then each image of the app runs once."""
    import tornado
    from explorer.browser import Tab, chrome
    devices = [torch.device("cuda")] if torch.cuda.is_available() else []
    devices.append(torch.device("cpu"))
    res, info = {}, {}
    with chrome(window=P.COST_BROWSER_WINDOW) as port:
        tab = Tab(port, timeout=P.COST_APP_TIMEOUT_S)
        tab.cdp("Page.enable")
        tab.cdp("Page.addScriptToEvaluateOnNewDocument", source=WATCH % P.COST_BROWSER_IDLE_MS)
        info["chrome"] = tab.cdp("Browser.getVersion")["product"]
        info["tornado"] = tornado.version
        for key, spec in DATASETS.items():
            images, warm = app_images(spec)
            images = images[:limit] if limit else images
            res[key] = {}
            for dev in devices:
                with served_app(dev) as address:
                    for i in warm:
                        open_image(tab, address, key, i)
                    times = [open_image(tab, address, key, i) for i in images]
                    info["viewport"] = json.loads(tab.js("JSON.stringify([innerWidth, innerHeight])"))
                    info["webgl_renderer"] = tab.js(
                        "(() => { const g = document.createElement('canvas').getContext('webgl'),"
                        " e = g && g.getExtension('WEBGL_debug_renderer_info');"
                        " return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : null; })()")
                res[key][dev.type] = {"images": images, "warmup": warm,
                                      "scene_ms": spread([t[0] for t in times]),
                                      "complete_ms": spread([t[1] for t in times]),
                                      "connections": [t[2] for t in times]}
                print(key, dev.type, "browser", {"scene": res[key][dev.type]["scene_ms"]["median"],
                                                 "complete": res[key][dev.type]["complete_ms"]["median"]}, flush=True)
    return res, info


def cpu_model():
    for line in Path("/proc/cpuinfo").read_text().splitlines() if Path("/proc/cpuinfo").exists() else []:
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return __import__("platform").processor() or "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="debug: first n images of the app runs only")
    ap.add_argument("--out", type=Path, default=RESULTS / "cost.json")
    ap.add_argument("--app-worker", choices=list(DATASETS), help=argparse.SUPPRESS)
    ap.add_argument("--browser", action="store_true",
                    help="time the served app in a headless Chrome and write cost_browser.json")
    args = ap.parse_args()
    if args.app_worker:
        app_worker(args.app_worker, args.limit)
        return
    if args.browser:
        res, info = browser_bench(args.limit)
        out = args.out.with_name("cost_browser.json") if args.out == RESULTS / "cost.json" else args.out
        out.write_text(json.dumps({"provenance": provenance(
            cpu_threads=torch.get_num_threads(), cpu=cpu_model(), limit=args.limit, browser=info,
            app={"images": P.COST_IMAGES, "warmup": P.COST_APP_WARMUP, "idle_ms": P.COST_BROWSER_IDLE_MS,
                 "timeout_s": P.COST_APP_TIMEOUT_S},
            checkpoints={k: md5(DATASETS[k].checkpoint()) for k in P.DATASETS},
            note="the app served by Streamlit and opened at one image per page load in a headless Chrome on the "
                 "same machine, over the loopback interface; ms from the navigation"),
                                   "results": res}, indent=1))
        print(f"wrote {out}")
        return
    set_determinism()
    res = {}
    devices = [torch.device("cuda")] if torch.cuda.is_available() else []
    devices.append(torch.device("cpu"))
    for key, spec in DATASETS.items():
        res[key] = {}
        for dev in devices:
            gpu = dev.type == "cuda"
            r, model, x = bench(spec, dev,
                                     warmup=P.COST_WARMUP_GPU if gpu else P.COST_WARMUP_CPU,
                                     reps=P.COST_REPS_GPU if gpu else P.COST_REPS_CPU,
                                     reps_exact=P.COST_REPS_EXACT_GPU if gpu else P.COST_REPS_EXACT_CPU)
            del model, x
            res[key][dev.type] = r
            print(key, dev.type, {k: v["median_ms"] for k, v in r.items() if isinstance(v, dict) and "median_ms" in v},
                  flush=True)
    for key in DATASETS:
        for dev in devices:
            a = res[key][dev.type]["app"] = app_bench(key, dev, args.limit)
            print(key, dev.type, "app", {"first_load": a["first_load_ms"]["median"],
                                         "new_image": a["new_image"]["total_ms"]["median"],
                                         "rerun": a["rerun_ms"]["median"]}, flush=True)
    out = args.out
    out.write_text(json.dumps({"provenance": provenance(
        cpu_threads=torch.get_num_threads(), cpu=cpu_model(), limit=args.limit,
        app={"images": P.COST_IMAGES, "warmup": P.COST_APP_WARMUP, "first_loads": P.COST_FIRST_LOADS,
             "timeout_s": P.COST_APP_TIMEOUT_S},
        reps={"gpu": [P.COST_WARMUP_GPU, P.COST_REPS_GPU, P.COST_REPS_EXACT_GPU],
              "cpu": [P.COST_WARMUP_CPU, P.COST_REPS_CPU, P.COST_REPS_EXACT_CPU]},
        seed=P.SEED, checkpoints={k: md5(DATASETS[k].checkpoint()) for k in P.DATASETS},
        note="repeated timings on one image per dataset (main_set[0]) with deterministic algorithms; app runs on "
             "several images per dataset in processes of their own, as the app sets them up, server side only"),
                               "results": res}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
