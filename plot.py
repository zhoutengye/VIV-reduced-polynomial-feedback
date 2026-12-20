#!/usr/bin/env python
"""Plot the figures from the cylinder wake study."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
R = "wake_fields/"
FIGURES = [
    ("rom_phase_portrait/render.py", "Fig-1-rom_phase_portraits", []),
    ("schematic/render.py", "Fig-2-flow_feedback_hybrid", []),
    ("activation_response/render.py", "Fig-3-activation_response", []),
    ("dense_profiles/render.py", "Fig-4-dense_profiles_300_600", []),
    (R+"wall/plot_wall_shear_science.py", "Fig-5-wall_shear_separation", []),
    (R+"wake_comparison/renderer/render.py", "Fig-6-wake_comparison", []),
    ("wake_source_split/render.py", "Fig-7-wake_source_split", []),
    ("phase_nominal/render.py", "Fig-8-pressure_vorticity", []),
    ("normalised_wake/render_travel_and_drag.py", "Fig-9-nominal_motion", []),
    ("normalised_wake_perturbation/render.py", "Fig-10-perturbed_motion", ["--output", "output"]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", nargs="*", type=int, help="Figure numbers, e.g. 6 10")
    args = parser.parse_args()
    if any(i < 1 or i > len(FIGURES) for i in args.numbers):
        parser.error("Choose figure numbers from 1 to 10.")
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "plots"
        shutil.copytree(ROOT / "plots", work)
        for number in args.numbers or range(1, len(FIGURES) + 1):
            name, stem, options = FIGURES[number-1]
            script = work / name
            print(f"Figure {number}: {stem}.pdf", flush=True)
            subprocess.run([sys.executable, "-B", str(script), *options], cwd=script.parent,
                           env=dict(os.environ, MPLBACKEND="Agg"), check=True)
            pdf, = Path(tmp).rglob(stem + ".pdf")
            shutil.copyfile(pdf, out / pdf.name)


if __name__ == "__main__":
    main()
