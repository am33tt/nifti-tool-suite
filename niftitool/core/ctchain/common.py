"""Settings, messages and streaming NIfTI access shared by the chain steps."""

from __future__ import annotations

import io as _io
import os
import struct
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from ...deps import nib, np
from ...utils import OperationCancelled

HDR_BYTES = 352     # 348-byte NIfTI-1 header + 4-byte extension flag

#: number: (command, short title)
STEPS = {
    1: ("bin", "Binning"),
    2: ("axial", "Axial normalisation"),
    3: ("correct", "Depth and ring correction"),
    4: ("threshold", "Threshold by percentile"),
    5: ("binarize", "Binarisation"),
}


class ChainError(ValueError):
    """A problem the user can act on; the message says how."""


@dataclass
class ChainSettings:
    """Every setting of the chain. The defaults are those of a 50 um scan
    (or a 25 um scan binned by 2) of a 40 mm prism."""

    voxel_mm: float | None = None           # override the header voxel size
    segments_mm: list | None = None         # acquisition boundaries; None: detect
    # 1 binning
    factor: int = 2
    # 2 axial normalisation
    axial_suffix: str = "znorm2"
    corner: int = 150                       # air: four corner blocks [voxels]
    centre_half: int = 300                  # solid: half-width of the centre box [voxels]
    stride: int = 3                         # voxel subsampling of the centre box
    smooth_z: int = 9                       # median window of the anchors [slices]
    legacy_smoothing: bool = False          # median only, no contrast fit
    crop: list | None = None                # x0, x1, y0, y1 output box [voxels]
    # 3 depth and rings
    tag: str = "v4"
    method: str = "mode_edt"                # "mode_edt" | "poly_frame"
    rings: bool = True
    ring_centre: list | None = None         # impose (cx, cy) [voxels]
    ring_centre_near: list | None = None    # search near (cx, cy, span) [voxels]
    ring_step: int = 4                      # every n-th slice enters the ring fit
    ring_deep_mm: float = 3.0               # rings are measured deeper than this
    ref_depth_mm: float = 7.5               # interior reference: deeper than this
    min_bin_voxels: int = 20000             # samples needed for one depth or ring value
    air: float | None = None                # impose the air level
    corrected_dtype: str = "auto"           # "auto" | "int16" | "float32"
    remove_background: bool = True
    params_json: str | None = None          # reuse an earlier fit
    fit_only: bool = False
    # 4 threshold
    porosity: float = 0.409                 # fraction below the threshold
    deep_mm: float | None = None            # interior depth; None: 20 voxels
    # 5 binarisation
    threshold: float | None = None          # None: the value of step 4
    binary_suffix: str = "binary"
    remove_floating: bool = True
    min_keep_mm3: float = 10.0
    chunk_z: int = 400
    cube: int = 128                         # centre cube; 0: none

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ChainSettings":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


def parse_steps(text) -> list[int]:
    """'1-5', '2,3', 'correct-binarize', 'axial,correct' -> sorted numbers."""
    by_name = {name: n for n, (name, _) in STEPS.items()}

    def one(tok):
        tok = tok.strip().lower()
        if tok.isdigit() and int(tok) in STEPS:
            return int(tok)
        if tok in by_name:
            return by_name[tok]
        raise ChainError(f"Unknown step {tok!r}. Use 1-5 or {', '.join(by_name)}.")

    out = set()
    for part in str(text).split(","):
        if "-" in part:
            lo, hi = (one(t) for t in part.split("-", 1))
            if lo > hi:
                raise ChainError(f"The step range {part!r} runs backwards.")
            out.update(range(lo, hi + 1))
        else:
            out.add(one(part))
    return sorted(out)


class Reporter:
    """Where a step sends its messages, and how it learns it should stop.

    log(text, level) takes the level names of the log pane: 'dim', 'teal',
    'ok', 'warn'. Every progress call is also a cancellation checkpoint.
    """

    def __init__(self, log=None, progress=None, cancelled=None):
        self._log, self._progress, self._cancelled = log, progress, cancelled

    def log(self, text, level="dim"):
        if self._log is not None:
            self._log(text, level)

    def check(self):
        if self._cancelled is not None and self._cancelled():
            raise OperationCancelled()

    def progress(self, what, done, total):
        self.check()
        if self._progress is not None and (done % max(1, total // 50) == 0
                                           or done == total):
            self._progress(what, done, total)


class Volume:
    """A NIfTI volume read one axial slice at a time.

    `offset` is added to every grey value read. It is 0 unless the scan uses a
    scale with negative values (such as HU): the chain writes unsigned
    volumes and marks the background with 0, so it needs a positive scale.
    """

    def __init__(self, path, voxel_override=None, allow_offset=True):
        self.path = Path(path)
        if self.path.name.lower().endswith(".gz"):
            raise ChainError(
                "The chain reads the volume slice by slice, which a compressed "
                ".nii.gz does not allow. Use 'Gunzip .gz...' first and run it "
                "on the .nii file.")
        self.img = nib.load(str(path))
        shape = tuple(int(s) for s in self.img.shape)
        if len(shape) < 3 or any(s != 1 for s in shape[3:]):
            raise ChainError(f"The chain needs a 3-D volume; this file is {shape}.")
        self._extra = (0,) * (len(shape) - 3)
        self.shape = shape[:3]
        self.affine = np.asarray(self.img.affine, dtype=np.float64)
        zooms = [float(z) for z in self.img.header.get_zooms()[:3]]
        if voxel_override is not None:
            self.vox = float(voxel_override)
            if self.vox <= 0:
                raise ChainError("The voxel size must be larger than 0.")
            self.affine = self.affine.copy()
            for i, z in enumerate(zooms):
                self.affine[:3, i] *= self.vox / (z or 1.0)
        else:
            if max(zooms) > 1.01 * min(zooms):
                raise ChainError(
                    "The chain needs equal voxel spacing in all directions; "
                    f"this scan has {' x '.join(f'{z:.4g}' for z in zooms)} mm. "
                    "If the header is wrong, enter the voxel size.")
            self.vox = zooms[0]
        self.offset = 0.0
        self._sample(allow_offset)

    def _raw(self, z):
        return np.asarray(self.img.dataobj[(slice(None), slice(None), int(z))
                                           + self._extra])

    def _sample(self, allow_offset):
        nx, ny, nz = self.shape
        s = np.stack([self._raw(z)[::4, ::4]
                      for z in np.linspace(0, nz - 1, min(nz, 15)).astype(int)])
        self.sample_min, self.sample_max = float(s.min()), float(s.max())
        self.negative_fraction = float((s < 0).mean())
        if allow_offset and self.negative_fraction > 1e-3:
            self.offset = 1000.0 * (np.ceil(-self.sample_min / 1000.0) + 1.0)
        slope = getattr(self.img.dataobj, "slope", 1.0)
        kind = np.dtype(self.img.get_data_dtype()).kind
        span = self.sample_max - self.sample_min
        # uint16 rounds to whole grey levels: right for a scanner scale, and
        # destructive for a scan scaled to a small range such as 0 to 1.
        fits = self.sample_max + self.offset <= 65535
        whole = kind in "iu" and slope in (None, 1, 1.0)
        self.work_dtype = "uint16" if fits and (whole or span >= 1000) else "float32"

    def read(self, z, box=None):
        """One axial slice as float32; box = (x0, x1, y0, y1)."""
        if box is None:
            sl = self._raw(z)
        else:
            x0, x1, y0, y1 = box
            sl = np.asarray(self.img.dataobj[(slice(x0, x1), slice(y0, y1), int(z))
                                             + self._extra])
        sl = sl.astype(np.float32)
        return sl + np.float32(self.offset) if self.offset else sl

    @property
    def stem(self):
        return self.path.name.split(".")[0]


def shifted_affine(affine, origin_voxels):
    """Affine of a box starting at `origin_voxels` of the source grid."""
    out = np.array(affine, dtype=np.float64)
    out[:3, 3] += out[:3, :3] @ np.asarray(origin_voxels, dtype=np.float64)
    return out


def binned_affine(affine, factor):
    """Affine after block averaging: a new voxel centre is the block centre."""
    out = shifted_affine(affine, [(factor - 1) / 2.0] * 3)
    out[:3, :3] *= float(factor)
    return out


def make_header(shape, dtype, affine):
    """NIfTI-1 header with unit scaling that carries the affine of the scan."""
    hdr = nib.Nifti1Header()
    hdr.set_data_shape(tuple(int(s) for s in shape))
    hdr.set_data_dtype(np.dtype(dtype))
    hdr.set_sform(affine, code=1)
    hdr.set_qform(affine, code=1)
    hdr.set_xyzt_units("mm")
    buf = _io.BytesIO()
    hdr.write_to(buf)
    data = bytearray(buf.getvalue()[:HDR_BYTES].ljust(HDR_BYTES, b"\x00"))
    struct.pack_into("<f", data, 108, float(HDR_BYTES))     # vox_offset
    struct.pack_into("<f", data, 112, 1.0)                  # scl_slope
    struct.pack_into("<f", data, 116, 0.0)                  # scl_inter
    data[344:348] = b"n+1\x00"
    return bytes(data)


class SliceWriter:
    """NIfTI file written one axial slice at a time.

    Written under a '.part' name and renamed on success, so a stopped or
    failed run never leaves a file that looks complete.
    """

    def __init__(self, path, shape, dtype, affine):
        self.path = Path(path)
        self.part = self.path.with_name(self.path.name + ".part")
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        self.slice_bytes = self.shape[0] * self.shape[1] * self.dtype.itemsize
        self.nbytes = HDR_BYTES + self.shape[2] * self.slice_bytes
        self.clipped = 0
        self._header = make_header(self.shape, self.dtype, affine)
        self._fh = None

    def open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.part, "w+b")
        self._fh.write(self._header)
        self._fh.truncate(self.nbytes)

    def write(self, z, arr):
        little = self.dtype.newbyteorder("<")
        if self.dtype.kind in "ui":
            info = np.iinfo(self.dtype)
            r = np.round(arr)
            c = np.clip(r, info.min, info.max)
            self.clipped += int(np.count_nonzero(c != r))
            arr = c
        self._fh.seek(HDR_BYTES + int(z) * self.slice_bytes)
        self._fh.write(arr.astype(little).tobytes(order="F"))

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def commit(self):
        self.close()
        try:
            os.replace(self.part, self.path)
        except PermissionError as ex:
            raise ChainError(
                f"{self.path.name} could not be replaced because it is open in "
                "this or another program. Close it, or choose another output "
                "folder.") from ex

    def discard(self):
        self.close()
        try:
            self.part.unlink(missing_ok=True)
        except OSError:
            pass


@contextmanager
def slice_writer(path, shape, dtype, affine):
    """SliceWriter that is committed on success and removed on any error."""
    w = SliceWriter(path, shape, dtype, affine)
    try:
        w.open()
        yield w
        w.commit()
    except BaseException:
        w.discard()
        raise


def report_saved(rep, writer, t0):
    rep.log(f"Saved {writer.path.name} ({writer.nbytes / 1e6:.0f} MB) in "
            f"{(time.time() - t0) / 60:.1f} min", "ok")
    if writer.clipped:
        rep.log(f"{writer.clipped:,} values lay outside the range of "
                f"{writer.dtype} and were clipped. Use float32 for the "
                "corrected volume if this is more than a few voxels.", "warn")
