"""Render a V2 layout SVG to PNG with PyMuPDF.

Example:
    py tools/svg_to_png.py output/v2/deck_v2_15ac_layout.svg \
        output/v2/deck_v2_15ac_layout.png --scale 1

PyMuPDF is an optional dependency (``pip install -e .[assets]``).  It renders
the SVG without a browser, which keeps the document figures reproducible.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()

    import pymupdf

    document = pymupdf.open(Path(args.source))
    if not document:
        raise SystemExit(f"cannot open {args.source}")
    page = document[0]
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(args.scale, args.scale), alpha=False)
    target = Path(args.target)
    target.parent.mkdir(parents=True, exist_ok=True)
    pixmap.save(target)
    print(f"{target} {pixmap.width}x{pixmap.height}")


if __name__ == "__main__":
    main()
