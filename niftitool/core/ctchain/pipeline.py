"""Run any selection of the steps, each on the output of the previous one."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from ...deps import ndimage as ndi, np
from . import axial, binarize, binning, depth_rings, threshold
from .common import STEPS, ChainError, ChainSettings, Reporter, Volume
from .grey import frozen_otsu_threshold, silhouette

_RUN = {1: binning.run, 2: axial.run, 3: depth_rings.run, 4: threshold.run}


@dataclass
class ChainResult:
    steps: list = field(default_factory=list)       # one record per step
    figures: list = field(default_factory=list)     # plots.Plot
    volume: Path | None = None                      # last volume written
    threshold: float | None = None
    params_path: Path | None = None
    record_path: Path | None = None
    grey_offset: float = 0.0
    minutes: float = 0.0


def planned_outputs(path, steps, s, out_dir=None) -> list[Path]:
    """Volumes a run will write, in order."""
    cur, folder, out = Path(path), Path(out_dir) if out_dir else None, []
    for i, n in enumerate(steps):
        stem = cur.name.split(".")[0]
        base = folder if i == 0 and folder else None
        if n == 1:
            cur = (base or cur.parent) / f"{stem}_bin{s.factor}.nii"
        elif n == 2:
            cur = (base or cur.parent) / f"{stem}_{s.axial_suffix}.nii"
        elif n == 3:
            name = f"{stem}_{s.tag}" if s.tag else stem
            if s.fit_only:
                break
            cur = (base or cur.parent / f"{name}_results") / f"{name}_corrected.nii"
        elif n == 5:
            cur = (base or cur.parent) / f"{stem}_{s.binary_suffix}.nii"
        else:
            continue
        out.append(cur)
    return out


def _check(steps, s):
    if not steps:
        raise ChainError("Select at least one step.")
    if 5 in steps and 4 not in steps and s.threshold is None:
        raise ChainError("Step 5 needs a threshold: enter one, or select step 4.")
    if s.fit_only and any(n > 3 for n in steps):
        raise ChainError("'Fit only' writes no corrected volume, so steps 4 and 5 "
                         "cannot follow. Deselect them or switch 'Fit only' off.")
    if s.fit_only and 3 not in steps:
        raise ChainError("'Fit only' belongs to step 3, which is not selected.")
    if 3 in steps and not s.remove_background and any(n > 3 for n in steps):
        raise ChainError("Steps 4 and 5 need the background set to 0 in step 3.")
    for name in ("factor", "stride", "smooth_z", "ring_step", "min_bin_voxels",
                 "chunk_z"):
        if getattr(s, name) < 1:
            raise ChainError(f"{name} must be at least 1.")


def _check_disk(path, steps, s, out_dir, rep):
    vol = Volume(path, s.voxel_mm)
    if steps[0] <= 3 and vol.sample_max - vol.sample_min <= 1 and \
            np.dtype(vol.img.get_data_dtype()).kind in "iu":
        raise ChainError("This volume holds only 0 and 1. Steps 1 to 3 need the "
                         "grey values of the scan.")
    voxels = float(np.prod(vol.shape))
    bpv = 2.0 if vol.work_dtype == "uint16" else 4.0
    need = 0.0
    for n in steps:
        if n == 1:
            voxels /= s.factor ** 3
            need += voxels * bpv
        elif n == 2:
            if s.crop:
                voxels *= ((s.crop[1] - s.crop[0]) * (s.crop[3] - s.crop[2])
                           / (vol.shape[0] * vol.shape[1])
                           * (s.factor ** 2 if 1 in steps else 1))
            need += voxels * bpv
        elif n == 3 and not s.fit_only:
            need += voxels * (4.0 if s.corrected_dtype == "float32" else bpv)
        elif n == 5:
            need += voxels
    folder = Path(out_dir or Path(path).parent)
    probe = folder
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    rep.log(f"Writes about {need / 1e9:.1f} GB; {free / 1e9:.0f} GB free")
    if need > 0.98 * free:
        raise ChainError(f"The run writes about {need / 1e9:.1f} GB but only "
                         f"{free / 1e9:.1f} GB is free in {folder}.")


def run_chain(path, steps=(1, 2, 3, 4, 5), settings=None, out_dir=None,
              log=None, progress=None, cancelled=None, save_plots=True,
              on_plot=None) -> ChainResult:
    """Run the selected steps on `path`.

    out_dir holds the output of the first step; later steps write next to
    their input. The settings are used as given: `voxel_mm` applies to the
    input file only, since every file written here has the right header.
    on_plot(plot) is called as soon as a step has something to show.
    """
    s = settings or ChainSettings()
    steps = sorted(set(int(n) for n in steps))
    rep = Reporter(log, progress, cancelled)
    _check(steps, s)
    path = Path(path)
    if not path.is_file():
        raise ChainError(f"The input file does not exist: {path}")
    _check_disk(path, steps, s, out_dir, rep)
    gaps = [n for n in range(steps[0], steps[-1]) if n not in steps]
    if gaps:
        rep.log("Skipped: " + ", ".join(f"step {n} ({STEPS[n][1].lower()})"
                                        for n in gaps), "warn")

    res = ChainResult()
    current, records, t_all = path, [], time.time()
    for i, n in enumerate(steps):
        rep.check()
        rep.log(f"Step {n}: {STEPS[n][1]}   [{current.name}]", "head")
        t0 = time.time()
        first = i == 0
        kw = dict(out_dir=out_dir if first else None,
                  voxel_override=s.voxel_mm if first else None)
        if n == 5:
            thr = s.threshold if s.threshold is not None else res.threshold
            r = binarize.run(current, s, rep, threshold=thr, **kw)
            res.threshold = thr
        else:
            r = _RUN[n](current, s, rep, **kw)
        for p in r.get("figures", ()):
            if save_plots:
                p.save()
            res.figures.append(p)
            if on_plot is not None:
                on_plot(p)
        if r.get("threshold") is not None:
            res.threshold = r["threshold"]
        if r.get("grey_offset"):
            res.grey_offset += r["grey_offset"]
        if r.get("params_path"):
            res.params_path = r["params_path"]
        out = r["output"]
        records.append({"step": n, "name": STEPS[n][0], "input": str(current),
                        "output": str(out) if out else None,
                        "minutes": round((time.time() - t0) / 60, 2)})
        if out is not None:
            current = Path(out)
            if n != 4:
                res.volume = current
    res.steps = records
    res.minutes = (time.time() - t_all) / 60
    folder = (res.volume or res.params_path or current).parent
    res.record_path = folder / "pipeline_run.json"
    res.record_path.write_text(json.dumps({
        "software": "NIfTI Tool Suite, scan correction chain", "steps": records,
        "total_minutes": round(res.minutes, 2), "threshold": res.threshold,
        "grey_offset": res.grey_offset, "options": s.to_dict()}, indent=2),
        encoding="utf-8")
    rep.log(f"Finished in {res.minutes:.1f} min"
            + (f"; threshold {res.threshold:.7g}" if res.threshold is not None else ""),
            "ok")
    return res


def suggest_settings(path, steps, settings=None, log=None, cancelled=None):
    """Settings scaled to the voxel size and geometry of a scan.

    A 40 mm prism at 50 um (or 25 um binned by 2) gets the defaults. Other
    scans get the same physical sizes, reduced where the specimen is smaller
    or the air around it narrower.
    """
    s = replace(settings or ChainSettings())
    rep = Reporter(log, None, cancelled)
    vol = Volume(path, s.voxel_mm)
    f = int(s.factor) if 1 in steps else 1
    vox = vol.vox * f
    nx, ny, nz = (n // f for n in vol.shape)
    t = frozen_otsu_threshold(vol)
    margin, half, depth, perim = [], [], [], []
    for z in np.linspace(vol.shape[2] * 0.2, vol.shape[2] * 0.8, 7).astype(int):
        rep.check()
        m = silhouette(vol.read(z), t)
        if m.mean() < 0.02:
            continue
        d = ndi.distance_transform_edt(m)
        depth.append(float(d.max()) * vol.vox)
        perim.append(int(((d > 0) & (d < 1.5)).sum()) / f)
        grow, k = 0, min(vol.shape[:2]) // 2
        # largest corner block that stays in air, largest centre box in material
        for size in range(f, k + 1, max(1, k // 60)):
            if m[:size, :size].any() or m[-size:, :size].any() or \
                    m[:size, -size:].any() or m[-size:, -size:].any():
                break
            grow = size
        margin.append(grow / f)
        cx, cy, inner = vol.shape[0] // 2, vol.shape[1] // 2, 0
        for size in range(f, k + 1, max(1, k // 60)):
            if not m[cx - size:cx + size, cy - size:cy + size].all():
                break
            inner = size
        half.append(inner / f)
    if not depth:
        raise ChainError("The specimen was not found in this scan.")

    def mm(v):
        return int(round(v / vox))

    s.corner = max(5, min(mm(7.5), int(0.9 * min(margin))))
    s.centre_half = max(5, min(mm(15.0), int(0.95 * min(half))))
    s.smooth_z = max(3, int(round(0.425 / vox)) | 1)
    s.stride = max(1, mm(0.15))
    s.stride = min(s.stride, max(1, (2 * s.centre_half) ** 2 // 6000))
    s.ring_step = 12 if vox < 0.04 else 4
    deepest = float(np.median(depth))
    if deepest < 5.0 and s.rings:
        s.rings = False
        rep.log(f"Ring correction switched off: a part only {deepest:.1f} mm deep "
                "is too small to measure rings.", "warn")
    s.ref_depth_mm = 7.5 if deepest >= 9.0 else round(0.6 * deepest, 2)
    s.ring_deep_mm = 3.0 if deepest >= 9.0 else round(0.3 * deepest, 2)
    s.deep_mm = round(min(1.0, 0.3 * deepest), 3)
    # A one-voxel shell at the reference depth, 40 slices, every second voxel.
    shell = 20.0 * float(np.median(perim)) * max(0.1, 1.0 - s.ref_depth_mm / deepest)
    s.min_bin_voxels = (20000 if shell >= 30000 else
                        int(max(1000, 0.5 * shell)))
    if s.min_bin_voxels < 20000:
        # A 5 mm window must fill a ring at half the depth of the part.
        window = min(5.0, nz * vox) / vox
        ring = 2 * np.pi * 0.5 * deepest / vox * 0.25 / vox * 0.5
        s.ring_step = int(max(1, min(s.ring_step, window * ring / s.min_bin_voxels)))
    s.min_keep_mm3 = min(10.0, round(0.001 * float(np.median(
        [np.pi * v * v for v in depth])) * nz * vox, 3))
    if log is not None:
        log(f"Voxel {vox:.4f} mm for steps 2 to 5; deepest point {deepest:.1f} mm "
            f"below the surface; corner {s.corner}, centre box {s.centre_half}, "
            f"reference depth {s.ref_depth_mm:g} mm, ring step {s.ring_step}, "
            f"{s.min_bin_voxels:,} samples per bin", "teal")
    return s
