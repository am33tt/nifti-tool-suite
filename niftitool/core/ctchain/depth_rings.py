"""Step 3: depth (beam hardening) and ring correction, background to zero.

The solid mode is measured against depth below the surface and, on
depth-corrected data, against the radius about the scanner axis. Both
corrections scale the contrast about the air level,

    g' = a + (g - a) f_d(d) f_r(r, z),

so material keeps its contrast to the pores. core.beam_hardening is the other
correction of the suite: a polynomial on the mean grey value, for any shape
and any voxel spacing, without rings.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ...deps import ndimage as ndi, np
from ...utils import available_ram_mb
from . import plots
from .common import ChainError, Volume, report_saved, slice_writer
from .grey import (detect_segments, fit_solid_peak, frozen_otsu_threshold,
                   otsu_threshold, silhouette)

EDT_FIT_SLICES = 40
# One-voxel bins to FINE_MM (the profile is steep at the surface), then coarser.
FINE_MM, MID_MM, MID_BIN_MM, COARSE_BIN_MM = 3.0, 7.5, 0.25, 1.0
SMOOTH_BINS = 3
SMOOTH_FROM_MM = 0.5        # nearer the surface a median would clip the peak
RING_WIN_MM = 5.0           # z-window of a ring profile, inside one acquisition
RING_R_BIN_MM = 0.25
RING_SMOOTH_BINS = 3
POLY_DEG, N_FIT_SLICES, BIN_MM = 4, 20, 0.25        # poly_frame (legacy)


# --------------------------------------------------------------------------
#  depth profile
# --------------------------------------------------------------------------

def depth_edges_vox(vox):
    fine = np.arange(0.5, FINE_MM / vox + 1.5, 1.0)
    mid = np.arange(fine[-1] + MID_BIN_MM / vox, MID_MM / vox + 1e-9, MID_BIN_MM / vox)
    last = mid[-1] if mid.size else fine[-1]
    coarse = np.arange(last + COARSE_BIN_MM / vox, max(2000.0, 100.0 / vox),
                       COARSE_BIN_MM / vox)
    return np.concatenate([fine, mid, coarse])


def fit_mode_edt(vol, t_solid, s, rep, pre=None, what="Depth profile"):
    """Solid mode against depth, M(d), and the air level.

    pre(raw, z) transforms a slice before pooling (refit on ring-corrected
    data); mask and depth always come from the raw slice.
    """
    vox, nz = vol.vox, vol.shape[2]
    edges = depth_edges_vox(vox)
    nb = len(edges) - 1
    pools, air_samples = {}, []
    dsum, dcnt = np.zeros(nb), np.zeros(nb)
    used, touches, deepest = 0, False, 0.0
    zs = np.linspace(int(nz * 0.1), int(nz * 0.9), EDT_FIT_SLICES).astype(int)
    for i, z in enumerate(zs):
        rep.progress(what, i + 1, len(zs))
        sl = vol.read(z)
        if (sl.max() - sl.min()) < 1e-6:
            continue
        m = silhouette(sl, t_solid)
        if m.mean() < 0.05:                     # end face or fixture
            continue
        used += 1
        touches |= bool(m[1].any() or m[-2].any() or m[:, 1].any() or m[:, -2].any())
        d = ndi.distance_transform_edt(m)
        deepest = max(deepest, float(d.max()) * vox)
        b = np.clip(np.digitize(d[m], edges) - 1, 0, nb - 1)
        dsum += np.bincount(b, weights=d[m], minlength=nb)
        dcnt += np.bincount(b, minlength=nb)
        v = (pre(sl, int(z)) if pre is not None else sl)[m]
        order = np.argsort(b, kind="stable")
        b, v = b[order], v[order]
        cut = np.flatnonzero(np.diff(b)) + 1
        for bb, vv in zip(np.split(b, cut), np.split(v, cut)):
            pools.setdefault(int(bb[0]), []).append(vv[::2])
        # Air: beyond the scatter halo; exact zeros are reconstruction padding.
        a = sl[~ndi.binary_dilation(m, iterations=20)]
        air_samples.append(a[a != 0][::11])
    if used < 5:
        raise ChainError(
            "Fewer than 5 slices could be used for the depth fit. The specimen "
            f"was not found at the air/specimen threshold {t_solid:.0f}.")
    if touches and pre is None:
        rep.log("The specimen reaches the edge of the image. Depth is measured "
                "from the image border there, so the correction is unreliable "
                "near it.", "warn")

    # A bin sits at the mean depth of its voxels, not at its centre: next to a
    # flat face the 2-D distance is integer-valued and the profile is steep.
    centres = np.where(dcnt > 0, dsum / np.maximum(dcnt, 1),
                       0.5 * (edges[:-1] + edges[1:]))
    mode_raw = np.full(nb, np.nan)
    counts = np.zeros(nb, np.int64)
    for k, vv in pools.items():
        v = np.concatenate(vv)
        counts[k] = v.size
        if v.size >= s.min_bin_voxels:
            mode_raw[k] = fit_solid_peak(v)[0]
    ok = np.isfinite(mode_raw)
    mode = mode_raw.copy()
    smooth = ok & (centres * vox >= SMOOTH_FROM_MM) & (centres * vox < FINE_MM)
    if smooth.sum() > SMOOTH_BINS:
        mode[smooth] = ndi.median_filter(mode_raw[smooth], size=SMOOTH_BINS,
                                         mode="nearest")
    deep = ok & (centres * vox >= s.ref_depth_mm)
    if not deep.any():
        raise ChainError(
            f"No depth bin deeper than {s.ref_depth_mm:g} mm holds "
            f"{s.min_bin_voxels:,} voxels. The deepest point of this specimen is "
            f"{deepest:.1f} mm below its surface. Lower the reference depth or "
            "the samples per bin, or use 'Suggest from scan'.")
    m_ref = float(np.median(mode[deep]))
    pooled = np.concatenate(air_samples) if air_samples else np.zeros(0)
    if s.air is not None:
        air = float(s.air) + vol.offset
        if pre is None and pooled.size:
            rep.log(f"Air in the volume {np.median(pooled) - vol.offset:.0f}; "
                    f"imposed {s.air:.0f}")
    elif pooled.size:
        air = float(np.median(pooled))
    else:
        raise ChainError("There is no air around the specimen to measure. "
                         "Enter the air level.")
    if m_ref <= air:
        raise ChainError(f"The solid level {m_ref:.0f} is not above the air "
                         f"level {air:.0f}.")
    return {
        "method": "mode_edt", "voxel_mm": vox, "t_solid": t_solid, "air": air,
        "m_ref": m_ref,
        "depth_mm": [round(float(c * vox), 5) for c in centres[ok]],
        "mode": [round(float(x), 2) for x in mode[ok]],
        "mode_raw": [round(float(x), 2) for x in mode_raw[ok]],
        "bin_voxels": [int(c) for c in counts[ok]],
        "n_fit_slices": int(used),
        "settings": {"fine_mm": FINE_MM, "mid_mm": MID_MM, "mid_bin_mm": MID_BIN_MM,
                     "coarse_bin_mm": COARSE_BIN_MM, "ref_depth_mm": s.ref_depth_mm,
                     "smooth_bins": SMOOTH_BINS, "smooth_from_mm": SMOOTH_FROM_MM,
                     "min_bin_voxels": s.min_bin_voxels},
    }


def contrast_factor(m, air, m_ref):
    """(M_ref - a) / (m - a), bounded at 4 where a profile value is unreliable."""
    return (m_ref - air) / np.maximum(m - air, 0.25 * (m_ref - air))


def depth_factor(d_mm, params):
    m_d = np.interp(d_mm, np.asarray(params["depth_mm"]), np.asarray(params["mode"]))
    return contrast_factor(m_d, float(params["air"]), float(params["m_ref"]))


# --------------------------------------------------------------------------
#  rings
# --------------------------------------------------------------------------

def resolve_segments(vol, s):
    """Boundaries given, else those recorded by step 2 next to its output."""
    if s.segments_mm is not None:
        return [float(v) for v in s.segments_mm], "given"
    path = vol.path.with_name(f"{vol.stem}_anchors.json")
    if not path.exists():
        return [], f"none, {path.name} not found"
    rec = json.loads(path.read_text(encoding="utf-8"))
    if "segments_mm" in rec:
        return [float(v) for v in rec["segments_mm"]], "recorded by step 2"
    return (detect_segments(rec["air_raw"], rec["valid"], rec["voxel_mm"]),
            "detected from the anchors of step 2")


def find_ring_centre(img_mean, weight, ox, oy, vox, rep, near=None):
    """Centre about which the radial profile of img_mean is sharpest (largest
    count-weighted variance); coarse-to-fine grid search."""
    ok = np.isfinite(img_mean) & (weight >= 0.8 * weight.max())
    X, Y = np.meshgrid(np.arange(img_mean.shape[0]), np.arange(img_mean.shape[1]),
                       indexing="ij")
    v, Xo, Yo = img_mean[ok], X[ok], Y[ok]

    def score(cx, cy):
        rb = (np.hypot(Xo - cx, Yo - cy) / (RING_R_BIN_MM / vox)).astype(int)
        n = np.bincount(rb)
        t = np.bincount(rb, weights=v)
        good = n > 300              # sparse rings (axis, corners) only add noise
        if not good.any():
            return -1.0
        prof = t[good] / n[good]
        return float(np.average((prof - prof.mean()) ** 2, weights=n[good]))

    if near is None:
        best = (-1.0, img_mean.shape[0] / 2, img_mean.shape[1] / 2)
        stages = ((8, 80), (2, 12), (1, 3))
    else:
        best = (-1.0, float(near[0]) - ox, float(near[1]) - oy)
        stages = ((2, float(near[2])), (1, 3))
    start = best

    def search(fixed, label):
        best = start
        for k, (step, span) in enumerate(stages):
            y0 = best[2]
            xs = np.arange(best[1] - span, best[1] + span + 1, step)
            for i, cx in enumerate(xs):
                rep.progress(f"Ring centre, {label}, pass {k + 1} of {len(stages)}",
                             i + 1, len(xs))
                mid = y0 if fixed else best[2]
                for cy in np.arange(mid - span, mid + span + 1, step):
                    sc = score(cx, cy)
                    if sc > best[0]:
                        best = (sc, cx, cy)
        return best

    # The first version of this search moved its y-range to the best point found
    # so far in the middle of a pass, and could walk away from the centre. It is
    # still run, and wins a tie, so that a recorded centre changes only where the
    # full grid finds rings that are sharper.
    best = search(False, "search 1")
    full = search(True, "search 2")
    if full[0] > best[0] * (1 + 1e-9):
        rep.log(f"The full grid gives a sharper ring pattern than the original "
                f"search, which ended at ({best[1] + ox:.1f}, {best[2] + oy:.1f}).")
        best = full
    return float(best[1] + ox), float(best[2] + oy)


def _specimen_box(vol, t_solid, s, pad=40):
    """Crop box around the specimen, half its typical deep area, typical area."""
    nx, ny, nz = vol.shape
    x0, x1, y0, y1, deepn, areas = nx, 0, ny, 0, [], []
    for z in np.linspace(nz * 0.1, nz * 0.9, 9).astype(int):
        m = silhouette(vol.read(z), t_solid)
        if not m.any():
            continue
        xs, ys = np.nonzero(m)
        x0, x1 = min(x0, xs.min()), max(x1, xs.max())
        y0, y1 = min(y0, ys.min()), max(y1, ys.max())
        deepn.append(int((ndi.distance_transform_edt(m) * vol.vox
                          > s.ring_deep_mm).sum()))
        areas.append(int(m.sum()))
    if not areas:
        raise ChainError("The specimen was not found for the ring fit.")
    box = (max(0, x0 - pad), min(nx, x1 + pad + 1),
           max(0, y0 - pad), min(ny, y1 + pad + 1))
    return tuple(int(v) for v in box), 0.5 * float(np.median(deepn)), \
        float(np.median(areas))


def fit_rings(vol, t_solid, dparams, segments_mm, s, rep):
    """Ring profiles M_w(r) per z-window on the depth-corrected deep interior."""
    nx, ny, nz = vol.shape
    vox, air = vol.vox, float(dparams["air"])
    (x0, x1, y0, y1), need, area_ref = _specimen_box(vol, t_solid, s)
    if need <= 0:
        raise ChainError(
            f"No part of the specimen lies deeper than {s.ring_deep_mm:g} mm, "
            "where the rings are measured. Lower that depth or switch the ring "
            "correction off.")
    step = int(s.ring_step)
    cand = np.arange(0, nz, step)
    # Held in memory per slice: the deep values (float32) and the deep mask.
    per_slice = 8.0 * need + (x1 - x0) * (y1 - y0)
    free = available_ram_mb()
    if free is not None and len(cand) * per_slice > 0.7 * free * 1024 ** 2:
        fits = int(np.ceil(nz * per_slice / (0.6 * free * 1024 ** 2)))
        raise ChainError(
            f"The ring fit needs about {len(cand) * per_slice / 1e9:.1f} GB and "
            f"{free / 1024:.1f} GB is free. Set the ring slice step to {fits} "
            "or more.")

    zs, vals, deeps = [], [], []
    total = np.zeros((x1 - x0, y1 - y0), np.float32)
    weight = np.zeros((x1 - x0, y1 - y0), np.int64)
    for i, z in enumerate(cand):
        rep.progress("Ring fit: reading slices", i + 1, len(cand))
        raw = vol.read(z)
        if (raw.max() - raw.min()) < 1e-6:
            continue
        m = silhouette(raw, t_solid)
        if abs(m.sum() - area_ref) > 0.25 * area_ref:
            continue                                    # beyond the specimen ends
        mc = m[x0:x1, y0:y1]
        if (mc[0].any() or mc[-1].any() or mc[:, 0].any() or mc[:, -1].any()
                or mc.sum() != m.sum()):
            continue                                    # mask leaves the crop box
        d_mm = ndi.distance_transform_edt(mc) * vox
        deep = d_mm > s.ring_deep_mm
        if deep.sum() < need:
            continue
        x = (air + (raw[x0:x1, y0:y1] - air) * depth_factor(d_mm, dparams)
             ).astype(np.float32)
        zs.append(int(z))
        vals.append(x[deep])
        deeps.append(deep)
        total += np.where(deep, x, np.float32(0.0))
        weight += deep
    if len(zs) < 5:
        raise ChainError(
            "Fewer than 5 slices could be used for the ring fit. If the "
            "specimen fills the image or changes section along z, switch the "
            "ring correction off.")
    zs = np.asarray(zs)
    zmm = zs * vox

    # Averaged along z, inclined print layers cancel and only what is fixed in
    # the image remains: the rings.
    mean_img = np.where(weight > 0, total / np.maximum(weight, 1), np.nan)
    if s.ring_centre is not None:
        cx, cy = (float(v) for v in s.ring_centre)
        found, how = None, "imposed"
    else:
        near = s.ring_centre_near
        found = find_ring_centre(mean_img, weight, x0, y0, vox, rep, near=near)
        cx, cy = found
        how = ("searched" if near is None else
               f"searched within +-{near[2]:g} of ({near[0]:g}, {near[1]:g})")
    rep.log(f"Ring centre ({cx:.1f}, {cy:.1f}) voxels, {how}; image centre "
            f"({(nx - 1) / 2:.1f}, {(ny - 1) / 2:.1f})", "teal")
    if how == "searched":
        rep.log("Check it in the Rings plot: the cross must sit at the centre of "
                "the rings. If not, enter a point to search near.", "warn")

    used = [float(v) for v in segments_mm if zmm[0] < v < zmm[-1]]
    edges = [float(zmm[0])] + used + [float(zmm[-1]) + vox]
    windows = []
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        e = np.linspace(a, b, max(1, int(round((b - a) / RING_WIN_MM))) + 1)
        windows += [(k, float(lo), float(hi)) for lo, hi in zip(e[:-1], e[1:])]

    Xg, Yg = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1), indexing="ij")
    rb = (np.hypot(Xg - cx, Yg - cy) * vox / RING_R_BIN_MM).astype(np.int32)
    corners = np.array([[0, 0], [0, ny - 1], [nx - 1, 0], [nx - 1, ny - 1]])
    nrb = int(np.hypot(corners[:, 0] - cx, corners[:, 1] - cy).max()
              * vox / RING_R_BIN_MM) + 2
    profiles, measured = [], []
    for k, a, b in windows:
        rep.progress("Ring fit: profiles", len(profiles) + 1, len(windows))
        sel = np.flatnonzero((zmm >= a) & (zmm < b))
        prof = np.full(nrb, np.nan)
        if sel.size:
            gv = np.concatenate([vals[i] for i in sel])
            rv = np.concatenate([rb[deeps[i]] for i in sel])
            order = np.argsort(rv, kind="stable")
            rv, gv = rv[order], gv[order]
            cut = np.flatnonzero(np.diff(rv)) + 1
            for cr, cg in zip(np.split(rv, cut), np.split(gv, cut)):
                if cg.size >= s.min_bin_voxels:
                    prof[int(cr[0])] = fit_solid_peak(cg)[0]
        ok = np.isfinite(prof)
        if ok.sum() > RING_SMOOTH_BINS:
            prof[ok] = ndi.median_filter(prof[ok], size=RING_SMOOTH_BINS,
                                         mode="nearest")
        measured.append(ok)
        profiles.append(prof)
    if not any(m_.any() for m_ in measured):
        raise ChainError(
            f"No ring holds {s.min_bin_voxels:,} voxels. Lower the ring slice "
            "step or the samples per bin, or switch the ring correction off.")
    m_ref = float(np.median(np.concatenate(
        [p[m_] for p, m_ in zip(profiles, measured)])))
    idx = np.arange(nrb)
    filled = [np.interp(idx, idx[m_], p[m_]) if m_.any() else np.full(nrb, m_ref)
              for p, m_ in zip(profiles, measured)]
    ring = {
        "centre_voxels": [cx, cy], "centre_source": how,
        "centre_searched_voxels": list(found) if found else None,
        "r_bin_mm": RING_R_BIN_MM, "segments_mm": used,
        "z_range_mm": [float(zmm[0]), float(zmm[-1])],
        "windows": [list(w) for w in windows],
        "profiles": [[round(float(v), 1) for v in p] for p in filled],
        "measured_bins": [[int(k) for k in np.flatnonzero(m_)] for m_ in measured],
        "m_ref": m_ref, "air": air, "n_slices": int(len(zs)),
        "settings": {"win_mm": RING_WIN_MM, "deep_mm": s.ring_deep_mm, "step": step,
                     "min_voxels": s.min_bin_voxels, "smooth_bins": RING_SMOOTH_BINS},
    }
    return ring, mean_img, (x0, y0)


def ring_rows(ring, nz, vox):
    """Ring profile of every slice: linear in z between the window centres of
    one acquisition, constant beyond the first and last."""
    segs = np.asarray(ring["segments_mm"], float)
    W = ring["windows"]
    P = np.asarray(ring["profiles"], float)
    wseg = np.array([w[0] for w in W])
    wc = np.array([(w[1] + w[2]) / 2 for w in W])
    rows = np.empty((nz, P.shape[1]), np.float32)
    for z in range(nz):
        zm = z * vox
        idx = np.flatnonzero(wseg == int(np.searchsorted(segs, zm, side="right")))
        if idx.size == 0:
            idx = np.array([int(np.argmin(np.abs(wc - zm)))])
        c = wc[idx]
        if zm <= c[0]:
            rows[z] = P[idx[0]]
        elif zm >= c[-1]:
            rows[z] = P[idx[-1]]
        else:
            j = int(np.searchsorted(c, zm)) - 1
            t = (zm - c[j]) / (c[j + 1] - c[j])
            rows[z] = (1 - t) * P[idx[j]] + t * P[idx[j + 1]]
    return rows


def radius_bins(nx, ny, ring, vox):
    cx, cy = ring["centre_voxels"]
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    rb = (np.hypot(X - cx, Y - cy) * vox / ring["r_bin_mm"]).astype(np.int32)
    return np.minimum(rb, len(ring["profiles"][0]) - 1)


# --------------------------------------------------------------------------
#  legacy polynomial on the distance to the image frame
# --------------------------------------------------------------------------

def frame_depth(nx, ny, vox):
    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    return np.minimum.reduce([xx, nx - 1 - xx, yy, ny - 1 - yy]
                             ).astype(np.float32) * vox


def fit_poly_frame(vol, rep):
    nx, ny, nz = vol.shape
    depth = frame_depth(nx, ny, vol.vox)
    edges = np.arange(0.0, depth.max() + BIN_MM, BIN_MM)
    dig = np.digitize(depth.ravel(), edges)
    sums, counts = np.zeros(edges.size + 1), np.zeros(edges.size + 1)
    zs = np.linspace(int(nz * 0.1), int(nz * 0.9), N_FIT_SLICES).astype(int)
    for i, z in enumerate(zs):
        rep.progress("Depth profile", i + 1, len(zs))
        sl = vol.read(z)
        solid = sl >= otsu_threshold(sl)
        if (sl.max() - sl.min()) < 1e-6 or solid.mean() < 0.05:
            continue
        keep = solid.ravel()
        sums += np.bincount(dig[keep], weights=sl.ravel()[keep],
                            minlength=edges.size + 1)
        counts += np.bincount(dig[keep], minlength=edges.size + 1)
    ok = counts > 500
    centers = np.concatenate([[0.0], edges + BIN_MM / 2.0])
    d_mm = centers[ok][1:]
    prof = (sums[ok] / counts[ok])[1:]
    if d_mm.size < POLY_DEG + 1:
        raise ChainError("Too few depth bins for the polynomial fit.")
    coeffs = np.polyfit(d_mm, prof, POLY_DEG)
    return {"method": "poly_frame", "poly_coeffs": [float(c) for c in coeffs],
            "i_ref": float(prof[d_mm >= 0.7 * d_mm.max()].mean()),
            "fit_depth_mm": [float(d_mm.min()), float(d_mm.max())],
            "poly_degree": int(POLY_DEG), "voxel_mm": vol.vox}


def poly_frame_factor(depth, params):
    lo, hi = params.get("fit_depth_mm", [0.0, float(depth.max())])
    fit = np.maximum(np.polyval(np.asarray(params["poly_coeffs"]),
                                np.clip(depth, lo, hi)), 1.0)
    return (float(params["i_ref"]) / fit).astype(np.float32)


# --------------------------------------------------------------------------
#  the step
# --------------------------------------------------------------------------

def _fit(vol, t_solid, s, rep, folder):
    """Fit the correction; returns (params, plots)."""
    if s.method == "poly_frame":
        return fit_poly_frame(vol, rep), []
    params = fit_mode_edt(vol, t_solid, s, rep)
    figures = []
    if s.rings:
        seg, how = resolve_segments(vol, s)
        rep.log(f"Acquisition boundaries ({how}): {seg or 'none'} mm")
        ring, mean_img, crop = fit_rings(vol, t_solid, params, seg, s, rep)
        figures.append(plots.Plot(
            "rings", folder / "ring_profiles.png", plots.draw_rings,
            dict(ring=ring, mean_img=mean_img, crop=crop, vox=vol.vox)))
        nx, ny, nz = vol.shape
        rows = ring_rows(ring, nz, vol.vox)
        rb_full = radius_bins(nx, ny, ring, vol.vox)
        air = params["air"]

        def ring_corrected(raw, z):
            return air + (raw - air) * contrast_factor(rows[z][rb_full], air,
                                                       ring["m_ref"])

        # The first depth profile absorbed part of the ring pattern; refit it on
        # ring-corrected data so the rings are not corrected twice.
        first = params
        params = fit_mode_edt(vol, t_solid, s, rep, pre=ring_corrected,
                              what="Depth profile, refit")
        params["depth_initial"] = {k: first[k] for k in ("depth_mm", "mode", "m_ref")}
        params["ring"] = ring
    d, m = np.asarray(params["depth_mm"]), np.asarray(params["mode"])
    rep.log(f"Air {params['air']:.5g}, interior solid {params['m_ref']:.5g}; solid "
            "above the interior by "
            + ", ".join(f"{np.interp(x, d, m) - params['m_ref']:+.3g} at {x:g} mm"
                        for x in (0.1, 0.5, 1.0, 2.0)), "teal")
    return params, figures


def run(path, s, rep, out_dir=None, voxel_override=None):
    if s.method not in ("mode_edt", "poly_frame"):
        raise ChainError(f"Unknown correction method {s.method!r}.")
    vol = Volume(path, voxel_override)
    nx, ny, nz = vol.shape
    if vol.offset:
        rep.log(f"Negative grey values: {vol.offset:.0f} is added to the "
                "whole scale from here on.", "warn")
    stem = f"{vol.stem}_{s.tag}" if s.tag else vol.stem
    folder = Path(out_dir or vol.path.parent / f"{stem}_results")
    folder.mkdir(parents=True, exist_ok=True)

    params, reused = None, bool(s.params_json)
    method = s.method
    if reused:
        try:
            params = json.loads(Path(s.params_json).read_text(encoding="utf-8"))
        except (OSError, ValueError) as ex:
            raise ChainError(f"The fit file could not be read: {ex}") from ex
        method = params.get("method", "poly_frame")
        if method == "mode_edt" and "depth_mm" not in params or \
                method == "poly_frame" and "poly_coeffs" not in params:
            raise ChainError("This file is not a correction_params.json of the "
                             "correction step.")
        if abs(params.get("voxel_mm", vol.vox) - vol.vox) > 1e-3 * vol.vox:
            rep.log(f"The fit was made at {params['voxel_mm']:.4f} mm and this "
                    f"scan has {vol.vox:.4f} mm voxels. The ring centre is in "
                    "voxels, so it will not match.", "warn")
        rep.log(f"Reusing the fit from {Path(s.params_json).name}")
    need_mask = s.remove_background or method == "mode_edt"
    t_solid = frozen_otsu_threshold(vol) if need_mask else None
    if t_solid is not None:
        rep.log(f"Air/specimen threshold {t_solid:.6g}")

    figures = []
    if not reused:
        params, figures = _fit(vol, t_solid, s, rep, folder)
        params["grey_offset"] = vol.offset
    ring = params.get("ring")
    params_path = folder / "correction_params.json"
    params_path.write_text(json.dumps(params, indent=1), encoding="utf-8")
    if method == "mode_edt":
        figures.insert(0, plots.Plot("depth", folder / "cupping_profile.png",
                                     plots.draw_depth, dict(params=params)))
    result = {"output": None, "params": params, "params_path": params_path,
              "figures": figures, "grey_offset": vol.offset}
    if s.fit_only:
        rep.log("Fit only: no corrected volume was written.")
        return result

    if method == "mode_edt":
        rows = ring_rows(ring, nz, vol.vox) if ring is not None else None
        rb_full = radius_bins(nx, ny, ring, vol.vox) if ring is not None else None
    else:
        corr = poly_frame_factor(frame_depth(nx, ny, vol.vox), params)
    dtype = s.corrected_dtype
    if dtype == "auto":
        dtype = ("int16" if vol.work_dtype == "uint16"
                 and vol.sample_max + vol.offset <= 32767 else "float32")
    if dtype not in ("int16", "float32"):
        raise ChainError(f"Unknown data type {dtype!r} for the corrected volume.")

    out = folder / f"{stem}_corrected.nii"
    demo_z, demo = nz // 2, None
    t0 = time.time()
    with slice_writer(out, (nx, ny, nz), dtype, vol.affine) as w:
        for z in range(nz):
            raw = vol.read(z)
            m = silhouette(raw, t_solid) if need_mask else None
            if method == "mode_edt":
                f = depth_factor(ndi.distance_transform_edt(m) * vol.vox, params)
                if ring is not None:
                    f = f * contrast_factor(rows[z][rb_full], params["air"],
                                            ring["m_ref"])
                sl = params["air"] + (raw - params["air"]) * f
            else:
                sl = raw * corr
            if s.remove_background:
                sl = np.where(m, sl, 0.0)
            if z == demo_z:
                demo = (raw, sl.copy())
            w.write(z, sl)
            rep.progress("Correcting", z + 1, nz)
    report_saved(rep, w, t0)
    figures.append(plots.Plot(
        "slices", folder / "beam_hardening_before_after.png", plots.draw_slices,
        dict(before=demo[0], after=demo[1], z=demo_z)))
    result["output"] = out
    return result
