"""Step 4: threshold by percentile transfer, and the near-surface check.

A grey value does not carry over between scans on different scales, but a rank
does. The threshold is the grey value below which a known fraction of the
interior lies; that fraction has to come from a reference specimen.
"""

from __future__ import annotations

import json
from pathlib import Path

from ...deps import np
from . import plots
from .common import ChainError, Volume
from .grey import interior_pool, sample_slices, slice_depth


def require_masked(vol, step):
    """Steps 4 and 5 read the specimen as 'grey value above 0'."""
    z = vol.shape[2] // 2
    if vol.negative_fraction > 1e-3 or not (vol.read(z) == 0).mean() > 1e-3:
        raise ChainError(
            f"{step} needs a volume whose background is exactly 0, such as the "
            "corrected volume of step 3.")


def run(path, s, rep, out_dir=None, voxel_override=None):
    if not 0.0 < s.porosity < 1.0:
        raise ChainError("The fraction below the threshold must lie between 0 "
                         "and 1 (0.409 for 40.9 %).")
    vol = Volume(path, voxel_override, allow_offset=False)
    require_masked(vol, "Step 4")
    vox = vol.vox
    deep = 20 if s.deep_mm is None else int(round(s.deep_mm / vox))
    if deep < 1:
        raise ChainError(f"An interior depth of {s.deep_mm:g} mm is less than "
                         f"one voxel ({vox:.4f} mm).")
    folder = Path(out_dir or vol.path.parent / f"{vol.stem}_results")
    folder.mkdir(parents=True, exist_ok=True)

    pool = interior_pool(vol, deep, rep)
    if pool.size == 0:
        raise ChainError(f"No voxel lies {deep * vox:.2f} mm below the surface. "
                         "Lower the interior depth.")
    thr = float(np.percentile(pool, 100.0 * s.porosity))
    rep.log(f"Threshold {thr:.7g}: {100 * s.porosity:.1f} % of the interior lies "
            f"below it ({pool.size:,} voxels deeper than {deep * vox:.2f} mm)", "ok")

    edges = np.arange(0, 2 * deep + 1)
    below, total = np.zeros(edges.size + 1), np.zeros(edges.size + 1)
    zs = sample_slices(vol.shape[2])
    for i, z in enumerate(zs):
        sl = vol.read(z)
        m, d = slice_depth(sl)
        dig = np.digitize(d[m], edges)
        total += np.bincount(dig, minlength=edges.size + 1)
        below += np.bincount(dig, weights=(sl[m] < thr).astype(np.float64),
                             minlength=edges.size + 1)
        rep.progress("Near-surface profile", i + 1, len(zs))
    ok = total > 1000
    depth_vox = np.arange(edges.size + 1)[ok]
    frac = below[ok] / total[ok]
    inner = frac[depth_vox >= deep]
    plateau = float(inner.mean()) if inner.size else float((pool < thr).mean())
    near = depth_vox[(frac - plateau) < 0.01]
    skin = int(near[0]) if near.size else -1
    if skin >= 0:
        rep.log(f"Interior plateau {100 * plateau:.2f} %, reached {skin} voxels "
                f"({skin * vox:.3f} mm) below the surface", "teal")
    result = {"nifti": vol.path.name, "voxel_mm": vox,
              "target_porosity": s.porosity, "threshold": thr,
              "interior_plateau_porosity": plateau, "deep_voxels": deep,
              "skin_depth_voxels": skin, "depth_voxels": [int(v) for v in depth_vox],
              "porosity": [float(p) for p in frac]}
    (folder / "surface_porosity_profile.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    data = dict(depth=depth_vox * vox, frac=frac, plateau=plateau, thr=thr)
    return {"output": vol.path, "threshold": thr, "record": result,
            "figures": [plots.Plot("surface", folder / "surface_porosity_profile.png",
                                   plots.draw_surface, data)]}
