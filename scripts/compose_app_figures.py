#!/usr/bin/env python3
"""
Composes the raw app captures (scripts/capture_app.py) into the paper figure
fig_hero for MNIST: (a) the full app view (cube with its overlays), (b) and (c) the
attribution plane over the input with the capsules switched off.
"""

from matplotlib import pyplot as plt
from PIL import Image

from figstyle import FIG, FULL, INK, save

RAW = FIG / "raw"
PLANES = [("taylor", "(b) Taylor estimate"), ("exact", "(c) exact ablation")]
PLANE_BOX = (0.135, 0.185, 0.912, 0.960)     # the input image within the plane capture: left, top, right, bottom
PLANE_SIDE = 0.22                            # side of a plane panel, as a fraction of the figure width


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_hero():
    image = Image.open(RAW / "hero_mnist.png")
    main_h = FULL * image.height / image.width
    side = FULL * PLANE_SIDE
    label, gap = 0.22, 0.12
    height = label + main_h + gap + label + side
    fig = plt.figure(figsize=(FULL, height))
    ax = fig.add_axes([0, (height - label - main_h) / height, 1, main_h / height])
    ax.imshow(image); bare(ax)
    ax.set_title("(a) routing scene", loc="left", pad=3, color=INK)
    for n, (method, title) in enumerate(PLANES):
        plane = Image.open(RAW / f"plane_mnist_{method}.png")
        w, h = plane.size
        l, t, r, b = PLANE_BOX
        plane = plane.crop((int(l * w), int(t * h), int(r * w), int(b * h)))
        left = 0.5 + (n - 1) * PLANE_SIDE + (n - 0.5) * 0.04
        ax = fig.add_axes([left, 0, PLANE_SIDE, side / height])
        ax.imshow(plane); bare(ax)
        ax.set_title(title, loc="left", pad=3, color=INK)
    save(fig, "fig_hero")


if __name__ == "__main__":
    fig_hero()
