"""Step 5: binary volume, floating solid removed at any size.

Material that shares no voxel face with a piece of at least min_keep_mm3
carries no load. Connectivity is global, so the volume is labelled in chunks
along z whose labels are joined across the chunk faces; the result does not
depend on the chunk length.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ...deps import ndimage as ndi, nib, np
from ...utils import available_ram_mb
from . import plots
from .common import (HDR_BYTES, ChainError, SliceWriter, Volume, report_saved,
                     shifted_affine)
from .threshold import require_masked


def remove_floating(path, shape, box, min_keep, chunk, rep):
    """Drop face-connected pieces below min_keep voxels, in place."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    nx, ny, nz = shape
    x0, x1, y0, y1, z0, z1 = box
    s6 = ndi.generate_binary_structure(3, 1)
    mm = np.memmap(path, dtype=np.uint8, mode="r+", offset=HDR_BYTES,
                   shape=(nx, ny, nz), order="F")
    try:
        spans = [(a, min(a + chunk, z1)) for a in range(z0, z1, chunk)]

        def label_chunk(a, b):
            blk = np.ascontiguousarray(mm[x0:x1, y0:y1, a:b]) > 0
            lab, n = ndi.label(blk, structure=s6)
            return blk, lab, n

        offsets, sizes, faces, total = [], [], [], 0
        for i, (a, b) in enumerate(spans):
            _, lab, n = label_chunk(a, b)
            sizes.append(np.bincount(lab.ravel(), minlength=n + 1)[1:].astype(np.int64))
            faces.append((lab[:, :, 0].copy(), lab[:, :, -1].copy()))
            offsets.append(total)
            total += n
            rep.progress("Finding floating pieces", i + 1, len(spans))
        sizes = np.concatenate(sizes)

        rows, cols = [], []
        for k in range(len(spans) - 1):
            last, first = faces[k][1], faces[k + 1][0]
            sel = (last > 0) & (first > 0)
            if sel.any():
                ab = np.unique(np.stack(
                    [last[sel].astype(np.int64) + offsets[k] - 1,
                     first[sel].astype(np.int64) + offsets[k + 1] - 1], axis=1), axis=0)
                rows.append(ab[:, 0])
                cols.append(ab[:, 1])
        rows = np.concatenate(rows) if rows else np.zeros(0, np.int64)
        cols = np.concatenate(cols) if cols else np.zeros(0, np.int64)
        graph = coo_matrix((np.ones(rows.size, np.int8), (rows, cols)),
                           shape=(total, total))
        ncomp, comp = connected_components(graph, directed=False)
        comp_size = np.bincount(comp, weights=sizes, minlength=ncomp).astype(np.int64)
        keep_label = comp_size[comp] >= min_keep

        # Labelling is deterministic, so a second pass reproduces the first.
        removed_z = np.zeros(nz, np.int64)
        for i, (a, b) in enumerate(spans):
            blk, lab, n = label_chunk(a, b)
            lut = np.zeros(n + 1, bool)
            lut[1:] = keep_label[offsets[i]:offsets[i] + n]
            clean = lut[lab]
            removed_z[a:b] = (blk & ~clean).sum(axis=(0, 1))
            mm[x0:x1, y0:y1, a:b] = clean.astype(np.uint8)
            rep.progress("Removing floating pieces", i + 1, len(spans))
        mm.flush()
    finally:
        del mm      # Windows cannot rename or delete a mapped file

    kept = comp_size >= min_keep
    rs = comp_size[~kept]
    return {
        "components_total": int(ncomp),
        "components_kept": int(kept.sum()),
        "components_removed": int((~kept).sum()),
        "voxels_removed": int(rs.sum()),
        "load_bearing_voxels_before": int(comp_size.sum()),
        "largest_kept_voxels": [int(v) for v in np.sort(comp_size[kept])[::-1][:10]],
    }, removed_z


def _threshold_pass(vol, writer, threshold, rep):
    nx, ny, nz = vol.shape
    interior, material = np.zeros(nz, np.int64), np.zeros(nz, np.int64)
    bx = [nx, -1, ny, -1, nz, -1]
    for z in range(nz):
        sl = vol.read(z)
        solid = sl >= threshold
        interior[z], material[z] = int((sl > 0).sum()), int(solid.sum())
        if material[z]:
            xs = np.flatnonzero(solid.any(axis=1))
            ys = np.flatnonzero(solid.any(axis=0))
            bx = [min(bx[0], xs[0]), max(bx[1], xs[-1]), min(bx[2], ys[0]),
                  max(bx[3], ys[-1]), min(bx[4], z), max(bx[5], z)]
        writer.write(z, solid.astype(np.uint8))
        rep.progress("Thresholding", z + 1, nz)
    return interior, material, bx


def _read_box(path, shape, lo, n):
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=HDR_BYTES,
                   shape=shape, order="F")
    out = np.array(mm[lo[0]:lo[0] + n[0], lo[1]:lo[1] + n[1], lo[2]:lo[2] + n[2]])
    del mm
    return out


def run(path, s, rep, out_dir=None, voxel_override=None, threshold=None):
    if threshold is None:
        raise ChainError("Step 5 needs a threshold: enter one, or run step 4 "
                         "in the same run.")
    if threshold <= 0:
        raise ChainError("The threshold must be above 0, the background value.")
    vol = Volume(path, voxel_override, allow_offset=False)
    require_masked(vol, "Step 5")
    nx, ny, nz = vol.shape
    vox = vol.vox
    folder = Path(out_dir or vol.path.parent)
    out = folder / f"{vol.stem}_{s.binary_suffix}.nii"
    t0 = time.time()
    writer = SliceWriter(out, vol.shape, np.uint8, vol.affine)
    cube_rec = None
    try:
        writer.open()
        interior, material, bx = _threshold_pass(vol, writer, threshold, rep)
        writer.close()
        if not material.any():
            raise ChainError(f"No voxel reaches the threshold {threshold:g}. The "
                             f"grey values go up to about {vol.sample_max:.0f}.")
        # Specimen slices are found from the load-bearing count: past the ends
        # the mask can latch onto the mounting fixture.
        ok = material > 0.20 * np.median(material[material > 0])
        por_before = 1.0 - material[ok].sum() / interior[ok].sum()

        fl = None
        if s.remove_floating:
            min_keep = int(np.ceil(s.min_keep_mm3 / vox ** 3))
            box = (int(bx[0]), int(bx[1]) + 1, int(bx[2]), int(bx[3]) + 1,
                   int(bx[4]), int(bx[5]) + 1)
            chunk = max(1, int(s.chunk_z))
            free = available_ram_mb()
            if free is not None:    # label array, block, masks: ~8 bytes per voxel
                plane = (box[1] - box[0]) * (box[3] - box[2]) * 8.0
                chunk = max(8, min(chunk, int(0.5 * free * 1024 ** 2 / plane)))
            fl, removed_z = remove_floating(writer.part, vol.shape, box, min_keep,
                                            chunk, rep)
            material -= removed_z
            fl.update({"min_keep_mm3": float(s.min_keep_mm3),
                       "min_keep_voxels": min_keep, "connectivity": 6,
                       "bounding_box_voxels": list(box)})
            if not material.any():
                raise ChainError(
                    f"Every piece is smaller than {s.min_keep_mm3:g} mm^3, so "
                    "nothing would be left. Lower that volume.")
            rep.log(f"{fl['components_total']:,} pieces: kept "
                    f"{fl['components_kept']}, removed {fl['voxels_removed']:,} "
                    f"voxels ({100 * fl['voxels_removed'] / fl['load_bearing_voxels_before']:.3f} "
                    "% of the material)", "teal")
            if fl["components_kept"] > 1:
                rep.log(f"{fl['components_kept'] - 1} separate piece(s) of at least "
                        f"{s.min_keep_mm3:g} mm^3 were kept. Inspect them: they are "
                        "not connected to the main body.", "warn")

        por = np.zeros(nz)
        por[ok] = 1.0 - material[ok] / interior[ok]
        total_por = float(1.0 - material[ok].sum() / interior[ok].sum())
        zok = np.flatnonzero(ok)
        rep.log(f"Not load-bearing: {100 * total_por:.2f} % of the specimen"
                + (f" ({100 * por_before:.2f} % before removing floating pieces)"
                   if fl else ""), "ok")

        if s.cube:
            n = int(s.cube)
            mid = int(zok[len(zok) // 2])
            xx, yy = np.nonzero(vol.read(mid) > 0)
            lo = (int(xx.mean()) - n // 2, int(yy.mean()) - n // 2, mid - n // 2)
            if min(lo) < 0 or any(a + n > m for a, m in zip(lo, vol.shape)):
                rep.log(f"A centre cube of {n} voxels does not fit; skipped.", "warn")
            else:
                cb = _read_box(writer.part, vol.shape, lo, (n, n, n))
                cube_path = folder / f"{vol.stem}_cube{n}_{s.binary_suffix}.nii"
                nib.save(nib.Nifti1Image(cb, shifted_affine(vol.affine, lo)),
                         str(cube_path))
                cube_rec = {"file": cube_path.name, "size": n,
                            "origin_voxels": list(lo),
                            "origin_mm": [round(float(v * vox), 3) for v in lo],
                            "porosity": 1.0 - float(cb.mean())}
        mid = int(zok[len(zok) // 2])
        binary_slice = _read_box(writer.part, vol.shape, (0, 0, mid), (nx, ny, 1))[:, :, 0]
        writer.commit()
    except BaseException:
        writer.discard()
        raise
    report_saved(rep, writer, t0)

    rec = {
        "input": vol.path.name, "output": out.name, "threshold": float(threshold),
        "convention": "1 = load-bearing (value >= threshold); "
                      "0 = non-load-bearing or background",
        "voxel_mm": vox, "porosity": total_por,
        "porosity_before_floating_removal": float(por_before),
        "porosity_per_slice_sd": float(por[ok].std()),
        "specimen_z_mm": [float(zok[0] * vox), float(zok[-1] * vox)],
        "floating_removal": fl,
        "porosity_profile": {"z_mm": [round(float(z * vox), 3) for z in zok],
                             "porosity": [round(float(p), 5) for p in por[ok]]},
    }
    if cube_rec:
        rec["cube"] = cube_rec
    (folder / f"{vol.stem}_{s.binary_suffix}.json").write_text(
        json.dumps(rec, indent=2), encoding="utf-8")
    data = dict(z=zok * vox, por=por[ok], total=total_por, thr=threshold,
                grey=vol.read(mid), binary=binary_slice, zmid=mid)
    return {"output": out, "record": rec,
            "figures": [plots.Plot("binary",
                                   folder / f"{vol.stem}_{s.binary_suffix}_porosity.png",
                                   plots.draw_binary, data)]}
