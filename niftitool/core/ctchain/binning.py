"""Step 1: bin the raw scan by block averaging."""

from __future__ import annotations

import time
from pathlib import Path

from ...deps import np
from .common import ChainError, Volume, binned_affine, report_saved, slice_writer


def bin_slab(slab, f):
    """Mean over f x f x f blocks of an (f, nx, ny) slab; edge blocks that
    are not complete are dropped."""
    _, nx, ny = slab.shape
    trimmed = slab[:, : (nx // f) * f, : (ny // f) * f]
    return trimmed.reshape(f, nx // f, f, ny // f, f).mean(axis=(0, 2, 4))


def run(path, s, rep, out_dir=None, voxel_override=None):
    vol = Volume(path, voxel_override)
    f = int(s.factor)
    if f < 2:
        raise ChainError("The binning factor must be at least 2. "
                         "Untick step 1 to work at the native resolution.")
    nx, ny, nz = vol.shape
    ox, oy, oz = nx // f, ny // f, nz // f
    if min(ox, oy, oz) < 1:
        raise ChainError(f"A binning factor of {f} leaves no voxels.")
    rep.log(f"{nx} x {ny} x {nz} at {vol.vox:.4f} mm  ->  "
            f"{ox} x {oy} x {oz} at {vol.vox * f:.4f} mm")
    if vol.offset:
        rep.log(f"Negative grey values: {vol.offset:.0f} is added to the "
                "whole scale from here on.", "warn")
    out = Path(out_dir or vol.path.parent) / f"{vol.stem}_bin{f}.nii"
    # Must precede background removal: a block straddling a zeroed background
    # would read as a one-voxel dark rim.
    t0 = time.time()
    with slice_writer(out, (ox, oy, oz), vol.work_dtype,
                      binned_affine(vol.affine, f)) as w:
        for z in range(oz):
            slab = np.stack([vol.read(z * f + k) for k in range(f)])
            w.write(z, bin_slab(slab, f))
            rep.progress("Binning", z + 1, oz)
    report_saved(rep, w, t0)
    return {"output": out, "grey_offset": vol.offset}
