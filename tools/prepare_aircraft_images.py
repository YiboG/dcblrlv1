"""Normalise the legacy aircraft pictures for the V2 layout figure.

The source pictures live in the old documentation assets, not in the runtime
environment.  This script removes their flat backgrounds, crops to the
aircraft and writes RGBA PNGs plus an aspect-ratio manifest.  It is a one-off
data builder; the generated assets are committed with the project.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

from deck_rl_v2.scenario import load_scenario_v2

SOURCE = Path(r"D:\project\dcbl\项目文档与代码\文档\2404之前\图片素材")
TARGET = Path(__file__).resolve().parents[1] / "assets" / "aircraft"
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "deck_v2_15ac.yaml"


def _j15_background(pixel: tuple[int, int, int, int]) -> bool:
    """Remove the dark deck around the J-15 photo, keeping enclosed nozzles."""

    r, g, b, _ = pixel
    average = (r + g + b) / 3.0
    saturation = max(r, g, b) - min(r, g, b)
    return average < 170.0 and saturation < 75.0


def _remove_connected(
    image: Image.Image,
    *,
    is_background,
    start_alpha: int = 0,
) -> Image.Image:
    rgba = image.convert("RGBA")
    width, height = rgba.size
    pixels = rgba.load()
    seen = bytearray(width * height)
    queue: deque[tuple[int, int]] = deque()

    def push(x: int, y: int) -> None:
        if 0 <= x < width and 0 <= y < height:
            queue.append((x, y))

    for x in range(width):
        push(x, 0)
        push(x, height - 1)
    for y in range(height):
        push(0, y)
        push(width - 1, y)

    while queue:
        x, y = queue.popleft()
        index = y * width + x
        if seen[index]:
            continue
        seen[index] = 1
        pixel = pixels[x, y]
        if pixel[3] == 0 or not is_background(pixel):
            continue
        pixels[x, y] = (pixel[0], pixel[1], pixel[2], start_alpha)
        push(x + 1, y)
        push(x - 1, y)
        push(x, y + 1)
        push(x, y - 1)
    return rgba


def _crop_to_alpha(image: Image.Image, padding: int = 2) -> Image.Image:
    alpha = image.getchannel("A")
    bbox = alpha.getbbox()
    if bbox is None:
        return image
    left, top, right, bottom = bbox
    return image.crop(
        (
            max(0, left - padding),
            max(0, top - padding),
            min(image.width, right + padding),
            min(image.height, bottom + padding),
        )
    )


def _clear_rectangle(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    rgba = image.convert("RGBA")
    pixels = rgba.load()
    for y in range(box[1], min(box[3], rgba.height)):
        for x in range(box[0], min(box[2], rgba.width)):
            pixel = pixels[x, y]
            pixels[x, y] = (pixel[0], pixel[1], pixel[2], 0)
    return rgba


def _white_background(pixel: tuple[int, int, int, int]) -> bool:
    r, g, b, _ = pixel
    return r > 232 and g > 232 and b > 232


def _write_folded_variant(
    name: str,
    image: Image.Image,
    aircraft_type,
) -> None:
    """Clip the unfolded picture to the folded silhouette.

    The deck figure and playback scale the picture so its fuselage length
    equals the folded outline length.  Masking the same box shape means the
    visible picture never paints outside the collision silhouette; the wings
    are cut at the fold line instead of overlapping a neighbouring slot.
    """

    rgba = image.convert("RGBA")
    aspect = rgba.width / max(1, rgba.height)
    length_m = aircraft_type.outline_length_m
    unfolded_width_m = length_m * aspect
    points = [
        (
            (0.5 - float(by) / unfolded_width_m) * rgba.width,
            (0.5 - float(bx) / length_m) * rgba.height,
        )
        for bx, by in aircraft_type.outline_points_m
    ]
    mask = Image.new("L", rgba.size, 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    rgba.putalpha(ImageChops.multiply(rgba.getchannel("A"), mask))
    rgba.save(TARGET / f"{name}_folded.png", optimize=True)


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, object]] = {}

    j15 = Image.open(SOURCE / "j-15.jpg")
    j15 = _remove_connected(j15, is_background=_j15_background)
    j15 = _crop_to_alpha(j15, padding=2)
    j15.save(TARGET / "J15.png", optimize=True)

    e2c = Image.open(SOURCE / "E-2C.png")
    e2c = _remove_connected(e2c, is_background=_white_background)
    e2c = _crop_to_alpha(e2c, padding=2)
    e2c.save(TARGET / "E2C.png", optimize=True)

    f35 = Image.open(SOURCE / "F-35C.png")
    f35 = _clear_rectangle(f35, (0, 0, 62, 98))     # side-view inset
    f35 = _clear_rectangle(f35, (114, 0, 176, 85))   # type label
    f35 = _remove_connected(f35, is_background=_white_background)
    f35 = _crop_to_alpha(f35, padding=2)
    f35.save(TARGET / "F35C.png", optimize=True)

    sources = {
        "J15": SOURCE / "j-15.jpg",
        "E2C": SOURCE / "E-2C.png",
        "F35C": SOURCE / "F-35C.png",
    }
    scenario = load_scenario_v2(CONFIG)
    for name, source in sources.items():
        image = Image.open(TARGET / f"{name}.png")
        _write_folded_variant(name, image, scenario.aircraft_types[name])
        manifest[name] = {
            "image": f"{name}.png",
            "image_folded": f"{name}_folded.png",
            "width_px": image.width,
            "height_px": image.height,
            "aspect_width_over_height": round(image.width / image.height, 6),
            "source": str(source),
            "note": (
                "Unfolded / illustrative top-down view. View heading 0 points "
                "to the right; the image is rotated at the parked heading. "
                "The _folded variant clips the picture to the folded silhouette "
                "and is the runtime asset for deck figures and playback."
            ),
        }
    (TARGET / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {TARGET} ({len(manifest)} images)")


if __name__ == "__main__":
    main()
