"""Command line of the scan correction chain, for batch runs without the GUI.

    python -m niftitool.cli run --nifti scan.nii --segments 36.25,72.5
    python -m niftitool.cli correct --nifti scan_bin2_znorm2.nii
    python -m niftitool.cli suggest --nifti scan.nii
    python -m niftitool.cli list
"""

from __future__ import annotations

import argparse
import sys

from .core.ctchain import (STEPS, ChainError, ChainSettings, parse_steps, run_chain,
                           suggest_settings)

D = ChainSettings()


def _numbers(text):
    try:
        return [float(v) for v in text.split(",") if v.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a list of numbers") from None


def _add_bin(p):
    p.add_argument("--factor", type=int, help=f"binning factor ({D.factor})")


def _add_axial(p):
    p.add_argument("--znorm-suffix", dest="axial_suffix", help="output suffix (znorm2)")
    p.add_argument("--legacy-smoothing", action="store_true", default=None,
                   help="median smoothing of the anchors only")
    p.add_argument("--crop", type=_numbers, help="x0,x1,y0,y1 output box [voxels]")
    p.add_argument("--corner", type=int, help=f"air corner block ({D.corner})")
    p.add_argument("--centre-half", type=int, help=f"centre box ({D.centre_half})")
    p.add_argument("--smooth-z", type=int, help=f"median window ({D.smooth_z})")
    p.add_argument("--stride", type=int, help=f"voxel subsampling ({D.stride})")


def _add_correct(p):
    p.add_argument("--tag", help="output tag (v4)")
    p.add_argument("--method", choices=["mode_edt", "poly_frame"])
    p.add_argument("--no-rings", dest="rings", action="store_false", default=None)
    p.add_argument("--dtype", dest="corrected_dtype", choices=["auto", "int16", "float32"])
    p.add_argument("--no-background", dest="remove_background", action="store_false",
                   default=None, help="keep the background")
    p.add_argument("--ring-centre", type=_numbers, help="impose cx,cy [voxels]")
    p.add_argument("--ring-centre-near", type=_numbers, help="search near cx,cy,span")
    p.add_argument("--ring-step", type=int, help=f"slice step of the ring fit ({D.ring_step})")
    p.add_argument("--ring-deep-mm", type=float, help=f"rings measured deeper ({D.ring_deep_mm})")
    p.add_argument("--ref-depth-mm", type=float, help=f"interior reference ({D.ref_depth_mm})")
    p.add_argument("--min-bin-voxels", type=int, help=f"samples per bin ({D.min_bin_voxels})")
    p.add_argument("--air", type=float, help="impose the air level")
    p.add_argument("--params", dest="params_json", help="reuse a correction_params.json")
    p.add_argument("--fit-only", action="store_true", default=None)


def _add_threshold(p):
    p.add_argument("--porosity", type=float, help=f"fraction below the threshold ({D.porosity})")
    p.add_argument("--deep-mm", type=float, help="interior depth (20 voxels)")


def _add_binarize(p):
    p.add_argument("--threshold", type=float, help="grey-value threshold")
    p.add_argument("--binary-suffix", help="output suffix (binary)")
    p.add_argument("--cube", type=int, help=f"centre cube edge, 0 to skip ({D.cube})")
    p.add_argument("--keep-floating", dest="remove_floating", action="store_false",
                   default=None)
    p.add_argument("--min-keep-mm3", type=float, help=f"keep pieces above ({D.min_keep_mm3})")
    p.add_argument("--chunk-z", type=int, help=f"slices per labelling chunk ({D.chunk_z})")


_ADD = {1: _add_bin, 2: _add_axial, 3: _add_correct, 4: _add_threshold, 5: _add_binarize}


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m niftitool.cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True, metavar="command")

    def command(name, text, steps):
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("--nifti", required=True, help="input volume (.nii)")
        p.add_argument("--outdir", help="folder of the first output")
        p.add_argument("--voxel-mm", type=float, help="override the header voxel size")
        p.add_argument("--segments", dest="segments_mm", type=_numbers,
                       help="acquisition boundaries [mm] (default: detected)")
        for n in steps:
            _ADD[n](p)
        return p

    for n, (name, title) in STEPS.items():
        command(name, f"step {n}: {title.lower()}", [n])
    for name, text in (("run", "run several steps in sequence"),
                       ("suggest", "print settings fitted to a scan")):
        p = command(name, text, list(STEPS))
        p.add_argument("--steps", default="1-5", help="'1-5', '2,3', 'correct-binarize'")
    sub.choices["run"].add_argument("--suggest", action="store_true",
                                    help="fit the settings to the scan first; options "
                                         "given here still apply")
    sub.add_parser("list", help="list the steps")
    return ap


def _progress(what, done, total):
    print(f"  {what} {done}/{total}      ", end="\r", flush=True)


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.command == "list":
        for n, (name, title) in STEPS.items():
            print(f"  {n}  {name:10s} {title}")
        return 0
    given = {k: v for k, v in vars(a).items() if v is not None}

    def log(text, level=""):
        print(f"\n{text}" if level == "head"
              else f"  {'WARNING: ' if level == 'warn' else ''}{text}")

    try:
        by_name = {name: [n] for n, (name, _) in STEPS.items()}
        steps = by_name.get(a.command) or parse_steps(a.steps)
        settings = ChainSettings.from_dict(given)
        if a.command == "suggest" or getattr(a, "suggest", False):
            s = suggest_settings(a.nifti, steps, settings, log=log)
            settings = ChainSettings.from_dict({**s.to_dict(), **{
                k: v for k, v in given.items() if hasattr(s, k)}})
            if a.command == "suggest":
                for k, v in settings.to_dict().items():
                    if v != getattr(D, k):
                        print(f"  {k} = {v}   (default {getattr(D, k)})")
                return 0
        result = run_chain(a.nifti, steps, settings, out_dir=getattr(a, "outdir", None),
                           log=log, progress=_progress)
    except (ChainError, OSError) as ex:
        print(f"\nError: {ex}", file=sys.stderr)
        return 1
    print(f"\nRecord: {result.record_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
