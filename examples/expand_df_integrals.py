"""Expand a space-group integral archive into the original GREEN chunk layout.

The matching input file supplies the legacy k-point pair order. The script
reconstructs those pairs and writes the chunks to a fresh directory.
"""

import argparse
from green_mbtools.mint.integral_symmetry_io import expand_archive

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--archive", required=True, help="Directory containing the space-group integral archive"
)
parser.add_argument(
    "--input", required=True, help="Identified copy of the original input.h5"
)
parser.add_argument("--out", required=True, help="Fresh directory for the expanded integral chunks")
parser.add_argument(
    "--chunk-size",
    type=int,
    default=32,
    help="Maximum pairs per output file (default: %(default)s)",
)
args = parser.parse_args()
expand_archive(args.archive, args.input, args.out, chunk_size=args.chunk_size)
