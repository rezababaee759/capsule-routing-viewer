"""Headless Chrome driven over the DevTools protocol: one tab, commands and JavaScript."""

import base64
import contextlib
import json
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Tab:
    def __init__(self, port=9333, timeout=180):
        import websocket
        tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
        t = [t for t in tabs if t["type"] == "page"][0]
        self.ws = websocket.create_connection(t["webSocketDebuggerUrl"], timeout=timeout, suppress_origin=True)
        self.n = 0

    def cdp(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            m = json.loads(self.ws.recv())
            if m.get("id") == self.n:
                return m.get("result", {})

    def js(self, expr):
        return self.cdp("Runtime.evaluate", expression=expr, returnByValue=True,
                        awaitPromise=True).get("result", {}).get("value")

    def shot(self, path):
        Path(path).write_bytes(base64.b64decode(self.cdp("Page.captureScreenshot")["data"]))


@contextlib.contextmanager
def chrome(window=(1440, 900), software_gl=False, binary="google-chrome"):
    """A headless Chrome with a DevTools port; yields the port. WebGL is drawn by the graphics
    hardware unless software_gl is set."""
    port = free_port()
    gl = (["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] if software_gl
          else ["--use-angle=gl", "--enable-gpu", "--ignore-gpu-blocklist"])
    with tempfile.TemporaryDirectory() as profile:
        proc = subprocess.Popen([binary, "--headless=new", f"--remote-debugging-port={port}",
                                 "--remote-allow-origins=*", f"--user-data-dir={profile}", "--no-first-run",
                                 f"--window-size={window[0]},{window[1]}", *gl, "about:blank"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1)
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("Chrome did not open its DevTools port")
            yield port
        finally:
            proc.terminate()
            proc.wait(timeout=20)
