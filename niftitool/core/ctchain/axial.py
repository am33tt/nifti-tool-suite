"""Step 2: remove the grey-value steps between stacked acquisitions.

Each slice gets a two-point map that puts air and the solid mode at common
reference levels. A plain scaling would also scale the air offset, which is
most of the signal on a scanner scale.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ...deps import ndimage as ndi, np
from . import plots
from .common import ChainError, Volume, report_saved, shifted_affine, slice_writer
from .grey import detect_segments, fit_solid_peak

MIN_CONTRAST = 0.80         # valid slice: contrast above this share of the typical one
MAX_GAIN_DEV = 0.15         # a larger |gain - 1| means the anchor failed
CONTRAST_SMOOTH_MM = 3.0    # averages out the layer oscillation of printed material


def slice_anchors(sl, nx, ny, s):
    """(air, solid) of one slice; solid = air if there is no matrix peak."""
    c, h = int(s.corner), int(s.centre_half)
    corner = np.concatenate([sl[:c, :c].ravel(), sl[-c:, :c].ravel(),
                             sl[:c, -c:].ravel(), sl[-c:, -c:].ravel()])
    air = float(np.median(corner))
    v = sl[nx // 2 - h:nx // 2 + h, ny // 2 - h:ny // 2 + h].ravel()[::int(s.stride)]
    v = v[v > 0]
    if v.size < min(5000, 2.0 * h * h / s.stride):      # too few for a mode
        return air, air
    return air, float(fit_solid_peak(v)[0])


def contrast_valid(air, solid):
    contrast = np.asarray(solid, float) - np.asarray(air, float)
    if not (contrast > 0).any():
        raise ChainError(
            "No slice shows material brighter than air. The corner blocks must "
            "lie in air and the centre box inside the specimen.")
    return contrast > MIN_CONTRAST * float(np.median(contrast[contrast > 0]))


def segment_quadratic(y, valid, seg_idx, half):
    """Local quadratic fit of y over +-half slices at each valid slice, using
    only slices of the same acquisition, so the steps between them stay sharp."""
    n = y.size
    out = y.astype(float).copy()
    edges = [0] + [int(b) for b in seg_idx if 0 < b < n] + [n]
    nmin = max(10, half // 2)
    for s0, s1 in zip(edges[:-1], edges[1:]):
        vz = np.flatnonzero(valid[s0:s1]) + s0
        if vz.size < 3:
            continue
        for z in vz:
            w = vz[(vz >= z - half) & (vz <= z + half)]
            if w.size < nmin:       # one-sided window near an acquisition end
                w = vz[np.argsort(np.abs(vz - z))[:nmin]]
            t = (w - z).astype(float)
            A = np.stack([np.ones_like(t), t, t * t], axis=1)
            out[z] = np.linalg.lstsq(A, y[w], rcond=None)[0][0]
    return out


def build_map(air, solid, seg_idx, vox, s):
    """Per-slice gain and offset, g' = gain * g + offset."""
    air, solid = np.asarray(air, float), np.asarray(solid, float)
    valid = contrast_valid(air, solid)
    if valid.sum() < 50:
        raise ChainError(
            f"Only {int(valid.sum())} slices show a clear material peak; the "
            "step needs 50. Check the corner block and the centre box.")
    a, m = air.copy(), solid.copy()
    idx, bad = np.flatnonzero(valid), np.flatnonzero(~valid)
    a[bad] = np.interp(bad, idx, air[idx])
    m[bad] = np.interp(bad, idx, solid[idx])
    if s.smooth_z > 1:
        a = ndi.median_filter(a, size=int(s.smooth_z), mode="nearest")
        m = ndi.median_filter(m, size=int(s.smooth_z), mode="nearest")
    air_ref, solid_ref = float(np.median(a[valid])), float(np.median(m[valid]))
    if not s.legacy_smoothing:
        half = max(1, int(round(0.5 * CONTRAST_SMOOTH_MM / vox)))
        m = a + segment_quadratic(m - a, valid, seg_idx, half)
    gain = (solid_ref - air_ref) / (m - a)
    offset = air_ref - gain * a
    valid = valid & ~(np.abs(gain - 1.0) > MAX_GAIN_DEV)
    if valid.sum() < 50:
        raise ChainError("The gain was rejected in almost every slice. Check "
                         "the corner block and the centre box.")
    idx, bad = np.flatnonzero(valid), np.flatnonzero(~valid)
    if bad.size:
        gain[bad] = np.interp(bad, idx, gain[idx])
        offset[bad] = np.interp(bad, idx, offset[idx])
    return gain, offset, valid, air_ref, solid_ref, a, m


def run(path, s, rep, out_dir=None, voxel_override=None):
    vol = Volume(path, voxel_override)
    nx, ny, nz = vol.shape
    vox = vol.vox
    if s.corner < 1 or 2 * s.corner > min(nx, ny):
        raise ChainError(f"Corner block {s.corner} does not fit a slice of "
                         f"{nx} x {ny} voxels.")
    if s.centre_half < 1 or s.centre_half > min(nx, ny) // 2:
        raise ChainError(f"Centre box half-width {s.centre_half} does not fit a "
                         f"slice of {nx} x {ny} voxels.")
    crop = [int(v) for v in s.crop] if s.crop else None
    if crop and not (len(crop) == 4 and 0 <= crop[0] < crop[1] <= nx
                     and 0 <= crop[2] < crop[3] <= ny):
        raise ChainError(f"The crop box {crop} does not lie inside {nx} x {ny}.")
    if vol.offset:
        rep.log(f"Negative grey values: {vol.offset:.0f} is added to the "
                "whole scale from here on.", "warn")

    air, solid = np.zeros(nz), np.zeros(nz)
    for z in range(nz):
        air[z], solid[z] = slice_anchors(vol.read(z), nx, ny, s)
        rep.progress("Measuring air and solid", z + 1, nz)
    detected = detect_segments(air, contrast_valid(air, solid), vox)
    if s.segments_mm is not None:
        segments, source = sorted(float(v) for v in s.segments_mm), "given"
    else:
        segments, source = detected, "detected from the air anchor"
    rep.log(f"Acquisition boundaries ({source}): {segments or 'none'} mm"
            + (f"; detected: {detected} mm" if source == "given" else ""), "teal")
    seg_idx = [int(round(v / vox)) for v in segments]
    gain, offset, valid, air_ref, solid_ref, a_s, m_s = build_map(
        air, solid, seg_idx, vox, s)
    vz = np.flatnonzero(valid)
    rep.log(f"Valid slices {vz.size} of {nz}; air {air_ref:.5g}, solid "
            f"{solid_ref:.5g}; gain {gain[valid].min():.4f} to "
            f"{gain[valid].max():.4f}", "teal")

    folder = Path(out_dir or vol.path.parent)
    name = f"{vol.stem}_{s.axial_suffix}"
    out = folder / f"{name}.nii"
    # The anchors used full slices, since the corners must be air; only the
    # output is cropped.
    box = crop or [0, nx, 0, ny]
    t0 = time.time()
    with slice_writer(out, (box[1] - box[0], box[3] - box[2], nz), vol.work_dtype,
                      shifted_affine(vol.affine, (box[0], box[2], 0))) as w:
        for z in range(nz):
            w.write(z, vol.read(z, box) * gain[z] + offset[z])
            rep.progress("Normalising", z + 1, nz)
    report_saved(rep, w, t0)

    rec = {
        "segments_mm": segments, "segments_source": source,
        "segments_detected_mm": detected, "crop_xy": crop,
        "corner": int(s.corner), "centre_half": int(s.centre_half),
        "sample_stride": int(s.stride), "legacy_smoothing": bool(s.legacy_smoothing),
        "contrast_smooth_mm": None if s.legacy_smoothing else CONTRAST_SMOOTH_MM,
        "input": vol.path.name, "output": out.name, "voxel_mm": vox,
        "air_ref": air_ref, "solid_ref": solid_ref,
        "reference_contrast": solid_ref - air_ref,
        "n_valid_slices": int(valid.sum()), "smooth_z": int(s.smooth_z),
        "min_contrast": MIN_CONTRAST, "max_gain_dev": MAX_GAIN_DEV,
        "valid": [bool(v) for v in valid],
        "air_raw": [round(float(v), 2) for v in air],
        "solid_raw": [round(float(v), 2) for v in solid],
        "gain": [round(float(v), 6) for v in gain],
        "offset": [round(float(v), 3) for v in offset],
        "grey_offset": vol.offset,
    }
    (folder / f"{name}_anchors.json").write_text(json.dumps(rec, indent=2),
                                                 encoding="utf-8")
    data = dict(z=np.arange(nz) * vox, valid=valid, air=air, solid=solid, air_s=a_s,
                solid_s=m_s, gain=gain, air_ref=air_ref, solid_ref=solid_ref,
                segments=segments)
    return {"output": out, "grey_offset": vol.offset, "segments_mm": segments,
            "figures": [plots.Plot("axial", folder / f"{name}_anchors.png",
                                   plots.draw_axial, data)]}
