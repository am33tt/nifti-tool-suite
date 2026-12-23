"""Plots of the chain, drawn the same way into a PNG file and into the tab."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ...deps import HAS_MPL, np

BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#777777"


@dataclass
class Plot:
    """draw(figure, **data) fills an empty matplotlib figure."""
    key: str
    path: Path
    draw: object
    data: dict = field(repr=False)

    def render(self, figure):
        self.draw(figure, **self.data)
        return figure

    def save(self):
        if not HAS_MPL:
            return
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        fig = Figure(figsize=(10, 6), layout="constrained")
        FigureCanvasAgg(fig)
        self.render(fig)
        fig.savefig(self.path, dpi=150)


def _grid(ax):
    ax.grid(True, ls="dashed", color="gray", alpha=0.35)


def draw_axial(fig, z, valid, air, solid, air_s, solid_s, gain, air_ref, solid_ref,
               segments):
    ax = fig.subplots(2, 1, sharex=True)
    v = valid
    ax[0].plot(z[v], solid[v] - solid_ref, color=BLUE, lw=0.8, alpha=0.6,)
    ax[0].plot(z[v], solid_s[v] - solid_ref, color=BLUE, lw=1.6, ls="--",
               label="solid")
    ax[0].plot(z[v], air[v] - air_ref, color=ORANGE, lw=0.8, alpha=0.6,)
    ax[0].plot(z[v], air_s[v] - air_ref, color=ORANGE, lw=1.6, ls="--",
               label="air")
    ax[0].set_ylabel("Offset")
    ax[0].set_title("Offset from the reference level (dotted: acquisition boundaries)")
    ax[0].legend(fontsize=8, ncol=2)
    ax[1].plot(z[v], gain[v], color=GREEN, lw=1.5)
    ax[1].set_ylabel("Gain")
    ax[1].set_xlabel("z (mm)")
    for a in ax:
        for s in segments:
            a.axvline(s, color=GREY, ls=":", lw=1.0)
        _grid(a)


def draw_depth(fig, params):
    ax = fig.subplots(2, 1, sharex=True)
    d = np.asarray(params["depth_mm"])
    air, ref = params["air"], params["m_ref"]
    mode = np.asarray(params["mode"])
    ax[0].plot(d, np.asarray(params["mode_raw"]) - ref, color=GREY, lw=1.0, marker=".",
               ms=4, label="measured")
    ax[0].plot(d, mode - ref, color=BLUE, lw=1.6, label="used")
    ax[0].axhline(0, color="#333333", lw=0.8)
    ax[0].set_ylabel("Above interior")
    ax[0].set_title("Solid grey level against depth below the surface")
    ax[0].legend(fontsize=8)
    ax[1].plot(d, (ref - air) / np.maximum(mode - air, 0.25 * (ref - air)), color=GREEN, lw=1.6)
    ax[1].set_ylabel("Factor")
    ax[1].set_xlabel("Depth below the specimen surface (mm)")
    for a in ax:
        a.set_xscale("symlog", linthresh=1.0)
        a.set_xlim(left=0)
        a.xaxis.set_major_formatter("{x:g}")
        _grid(a)


def draw_rings(fig, ring, mean_img, crop, vox):
    ax = fig.subplots(1, 2)
    P = np.asarray(ring["profiles"], float)
    W = ring["windows"]
    x0, y0 = crop
    cx, cy = ring["centre_voxels"]
    lo, hi = np.nanpercentile(mean_img, [2, 98])
    ext = [x0, x0 + mean_img.shape[0], y0, y0 + mean_img.shape[1]]
    ax[0].imshow(mean_img.T, cmap="gray", vmin=lo, vmax=hi, origin="lower", extent=ext)
    ax[0].plot(cx, cy, "r+", ms=16, mew=2)
    t = np.linspace(0, 2 * np.pi, 300)
    for r in (5, 10, 15, 20):
        ax[0].plot(cx + r / vox * np.cos(t), cy + r / vox * np.sin(t),
                   color="#FFB000", lw=0.6)
    ax[0].set_xlim(ext[0], ext[1])
    ax[0].set_ylim(ext[2], ext[3])
    ax[0].set_title(f"Mean of all slices; ring centre ({cx:.0f}, {cy:.0f})")
    ax[0].set_xlabel("x (voxels), circles every 5 mm")
    ax[0].set_ylabel("y (voxels)")
    last = max((max(m) for m in ring["measured_bins"] if m), default=1) + 1
    dev = (P[:, :last] - ring["m_ref"]).T
    lim = max(1e-9, float(np.percentile(np.abs(dev), 98)))
    im = ax[1].imshow(dev, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-lim,
                      vmax=lim, interpolation="nearest",
                      extent=[W[0][1], W[-1][2], 0, last * ring["r_bin_mm"]])
    for s in ring["segments_mm"]:
        ax[1].axvline(s, color="k", ls=":", lw=1.0)
    ax[1].set_title("Ring level against the median")
    ax[1].set_xlabel("z (mm)")
    ax[1].set_ylabel("Radius about the centre (mm)")
    fig.colorbar(im, ax=ax[1])


def draw_slices(fig, before, after, z):
    ax = fig.subplots(1, 2)
    solid = before[after > 0] if (after > 0).any() else before
    # Limits from the specimen, so the change is visible; air saturates.
    lo, hi = np.percentile(solid, [1, 99.8])
    if hi <= lo:
        hi = lo + 1.0
    for a, img, title in ((ax[0], before, f"Before (z = {z})"),
                          (ax[1], after, "After")):
        a.imshow(img.T, cmap="gray", vmin=lo, vmax=hi, origin="lower")
        a.set_title(title)
        a.set_xticks([])
        a.set_yticks([])


def draw_surface(fig, depth, frac, plateau, thr):
    ax = fig.subplots()
    ax.plot(depth, 100 * frac, color=BLUE, lw=1.8, marker="o", ms=3.5)
    ax.axhline(100 * plateau, color=GREY, ls="--", lw=1.2,
               label=f"interior {100 * plateau:.1f} %")
    ax.set_xlabel("Depth below the specimen surface (mm)")
    ax.set_ylabel("Below the threshold (%)")
    ax.set_title(f"Near-surface check at threshold {thr:.6g}")
    ax.legend(fontsize=8)
    _grid(ax)


def draw_binary(fig, z, por, total, thr, grey, binary, zmid):
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.3])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(z, 100 * por, color=BLUE, lw=1.4)
    ax.axhline(100 * total, color=ORANGE, ls="--", lw=1.3,
               label=f"whole specimen {100 * total:.2f} %")
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("Not load-bearing (%)")
    ax.set_title(f"Along the specimen at threshold {thr:.6g}")
    ax.legend(fontsize=8)
    _grid(ax)
    inside = grey[grey > 0]
    lo, hi = np.percentile(inside, [1, 99.8]) if inside.size else (0, 1)
    for k, (img, title, lim) in enumerate((
            (grey, f"Corrected slice (z = {zmid})", (lo, hi)),
            (binary, "Binary (white: load-bearing)", (0, 1)))):
        a = fig.add_subplot(gs[1, k])
        a.imshow(img.T, cmap="gray", vmin=lim[0], vmax=lim[1], origin="lower",
                 interpolation="nearest")
        a.set_title(title)
        a.set_xticks([])
        a.set_yticks([])
