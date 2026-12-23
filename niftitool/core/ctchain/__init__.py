"""Scan correction chain: raw reconstruction to binary volume in five steps.

    1  bin         block averaging, for example 25 um to 50 um
    2  axial       grey-value steps between stacked acquisitions
    3  correct     depth (beam hardening) and ring correction, background = 0
    4  threshold   threshold by percentile transfer, near-surface check
    5  binarize    binary volume, floating solid removed

Written for micro-CT of 3D-printed concrete, where the grey value has to mean
the same material everywhere before one threshold can separate two phases that
lie only a few hundred grey levels apart. The other correction and threshold
tools of the suite are unaffected and remain the simpler choice for a scan
made in a single acquisition with clearly separated phases.

The kernels run on SciPy only, never on the GPU, so a result does not depend
on the machine. No module here imports Qt.
"""

from .common import ChainError, ChainSettings, Reporter, STEPS, parse_steps
from .pipeline import ChainResult, run_chain, suggest_settings

__all__ = ["ChainError", "ChainResult", "ChainSettings", "Reporter", "STEPS",
           "parse_steps", "run_chain", "suggest_settings"]
