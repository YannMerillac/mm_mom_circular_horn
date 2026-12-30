"""Point d'entrée de la validation allégée open source."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from validation.compare_results import compare
from validation.io_utils import ensure_output_dir
from validation.modal_reference import main as modal_main


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modal-only",
        action="store_true",
        help="ne calcule que la référence modale, sans openEMS",
    )
    parser.add_argument("--uniform-resolution", type=float, default=1.0)
    parser.add_argument("--horn-resolution", type=float, default=2.0)
    parser.add_argument("--frequency", type=float, default=30e9)
    parser.add_argument("--smooth", action="store_true", help="profil lisse au lieu de Ns=8")
    parser.add_argument("--post-proc-only", action="store_true")
    args = parser.parse_args()

    ensure_output_dir()
    modal_main()
    if args.modal_only:
        compare()
        return

    # Imports paresseux : le mode modal-only ne requiert pas openEMS.
    from validation.horn_ns8 import run as run_horn
    from validation.uniform_guide import run as run_uniform

    run_uniform(resolution=args.uniform_resolution, frequency=args.frequency, post_proc_only=args.post_proc_only)
    run_horn(
        resolution=args.horn_resolution,
        frequency=args.frequency,
        smooth=args.smooth,
        post_proc_only=args.post_proc_only,
    )
    compare()


if __name__ == "__main__":
    main()
