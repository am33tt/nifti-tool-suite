"""Solid-phase mode, specimen mask, interior sampling, acquisition boundaries."""

from __future__ import annotations

from ...deps import HAS_SKIMAGE, ndimage as ndi, np
from .common import ChainError


def fit_solid_peak(sample):
    """Mode and width of the bright (solid) peak of a grey-value sample.

    Histogram of 400 bins over median +- 6 IQR, smoothed over 5 bins; the mode
    is the highest bin at or above the median, so a dark spike (pores, leaked
    background) cannot be taken for the matrix. sigma = HWHM / 1.1774 from the
    bright flank (dark flank, then IQR / 1.349 as fallbacks).

    Kept apart from pore_threshold.fit_solid_peak, which bins differently: the
    chain has to reproduce results recorded with this estimator.
    """
    med = float(np.median(sample))
    p25, p75 = np.percentile(sample, [25, 75])
    iqr = float(p75 - p25)
    if iqr <= 0:
        return med, max(float(np.std(sample)), 1e-6)
    nb = 400
    hist, edges = np.histogram(sample, bins=nb,
                               range=(med - 6.0 * iqr, med + 6.0 * iqr))
    centers = 0.5 * (edges[:-1] + edges[1:])
    hs = np.convolve(hist.astype(float), np.ones(5) / 5.0, mode="same")
    peak_i = int(np.argmax(np.where(centers >= med, hs, -1.0)))
    mode = float(centers[peak_i])
    half = 0.5 * float(hs[peak_i])
    sigma = None
    for i in range(peak_i, nb):
        if hs[i] <= half:
            if centers[i] > mode:
                sigma = (centers[i] - mode) / 1.1774
            break
    if sigma is None:
        for i in range(peak_i, -1, -1):
            if hs[i] <= half:
                if mode > centers[i]:
                    sigma = (mode - centers[i]) / 1.1774
                break
    sigma = sigma if sigma else iqr / 1.349
    return mode, max(float(sigma), 1e-6)


def otsu_threshold(slice_f):
    """Otsu grey level between specimen and air (4x subsampled slice)."""
    if not HAS_SKIMAGE:
        raise ChainError("The correction step needs scikit-image: "
                         "pip install scikit-image")
    from skimage.filters import threshold_otsu
    sub = slice_f[::4, ::4]
    if sub.max() <= sub.min():      # blank slice beyond the scan ends
        return float(sub.min())
    return float(threshold_otsu(sub))


def frozen_otsu_threshold(vol):
    """One air/specimen threshold for the whole volume (median over 9 slices
    in 20-80 % of the height), so the mask cannot flicker between slices."""
    nz = vol.shape[2]
    zs = np.linspace(nz * 0.2, nz * 0.8, 9).astype(int)
    return float(np.median([otsu_threshold(vol.read(z)) for z in zs]))


def silhouette(slice_f, t_solid, erode=1):
    """Specimen mask: threshold, fill internal pores, keep the largest blob,
    erode to drop the partial-volume skin."""
    filled = ndi.binary_fill_holes(slice_f >= t_solid)
    labels, n = ndi.label(filled)
    if n > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        filled = labels == int(np.argmax(sizes))
    if erode:       # scipy reads iterations=0 as 'erode until nothing changes'
        filled = ndi.binary_erosion(filled, iterations=int(erode))
    return filled


def sample_slices(nz, n_slices=40, z_range=(0.15, 0.85)):
    lo, hi = int(nz * z_range[0]), int(nz * z_range[1])
    return np.linspace(lo, hi, n_slices).astype(int)


def slice_depth(sl):
    """Mask (grey > 0 on a background-masked volume) and the 2-D distance to
    the nearest background voxel, in voxels."""
    m = sl > 0
    return m, ndi.distance_transform_edt(m)


def interior_pool(vol, deep_voxels, rep, stride=7):
    """Grey values at least `deep_voxels` below the surface, thinned."""
    pool = []
    zs = sample_slices(vol.shape[2])
    for i, z in enumerate(zs):
        sl = vol.read(z)
        _, d = slice_depth(sl)
        pool.append(sl[d >= deep_voxels][::stride])
        rep.progress("Sampling the interior", i + 1, len(zs))
    return np.concatenate(pool)


def detect_segments(air, valid, vox, k=20, min_jump=8.0, rel=6.0,
                    persist=0.6, min_sep_mm=10.0, guard_mm=5.0):
    """Boundaries [mm] between stacked acquisitions from the air level.

    A slice starts a new acquisition if the one-slice jump of the air level
    exceeds max(min_jump, rel * median |jump|) and persists: the medians of
    the k slices after and before differ in the same direction by at least
    persist * jump. Candidates near the specimen ends or near a stronger
    boundary are ignored.
    """
    air = np.asarray(air, float)
    valid = np.asarray(valid, bool)
    nz = air.size
    jump = np.diff(air)
    ok = valid[1:] & valid[:-1]
    noise = float(np.median(np.abs(jump[ok]))) if ok.any() else 0.0
    thr = max(min_jump, rel * max(noise, 1.0))
    vz = np.flatnonzero(valid)
    zlo = (vz[0] if vz.size else 0) + guard_mm / vox
    zhi = (vz[-1] if vz.size else nz) - guard_mm / vox
    bounds = []
    for i in np.argsort(-np.abs(jump)):
        if abs(jump[i]) < thr:
            break
        z = i + 1
        if not ok[i] or z < k or z > nz - k or z < zlo or z > zhi:
            continue
        step = np.median(air[z:z + k]) - np.median(air[z - k:z])
        if np.sign(step) != np.sign(jump[i]) or abs(step) < persist * abs(jump[i]):
            continue
        if all(abs(z - b) * vox > min_sep_mm for b in bounds):
            bounds.append(z)
    return sorted(float(round(b * vox, 3)) for b in bounds)
