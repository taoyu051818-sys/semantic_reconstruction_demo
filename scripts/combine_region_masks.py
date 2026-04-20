from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


COLOR_MAP = {
    "background": (110, 70, 42),
    "face": (32, 204, 214),
    "hair": (200, 52, 176),
    "sweater": (255, 212, 54),
}

ALPHA_MAP = {
    "background": 0.18,
    "face": 0.34,
    "hair": 0.28,
    "sweater": 0.28,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine region masks into one demo overlay.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--face-mask", type=Path, required=True)
    parser.add_argument("--hair-mask", type=Path, required=True)
    parser.add_argument("--sweater-mask", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def bbox_from_mask(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def add_label(draw: ImageDraw.ImageDraw, box, label: str, color):
    x0, y0, _, _ = box
    draw.rectangle([x0, y0 - 24, x0 + 96, y0], fill=(255, 250, 243))
    draw.text((x0 + 6, y0 - 20), label, fill=color)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "boxes").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "overlay").mkdir(parents=True, exist_ok=True)

    image = Image.open(args.image).convert("RGB")
    image_np = np.asarray(image).astype(np.float32)

    face_mask = load_mask(args.face_mask)
    hair_mask = load_mask(args.hair_mask)
    sweater_mask = load_mask(args.sweater_mask)
    background_mask = ~(face_mask | hair_mask | sweater_mask)

    masks = {
        "background": background_mask,
        "face": face_mask,
        "hair": hair_mask,
        "sweater": sweater_mask,
    }

    overlay = image_np.copy()
    box_canvas = image.copy()
    draw = ImageDraw.Draw(box_canvas)
    metadata = {}

    for name, mask in masks.items():
        color = np.asarray(COLOR_MAP[name], dtype=np.float32)
        alpha = ALPHA_MAP[name]
        overlay[mask] = overlay[mask] * (1 - alpha) + color * alpha
        box = bbox_from_mask(mask)
        metadata[name] = {"pixels": int(mask.sum()), "bbox": box}
        if box is not None and name != "background":
            draw.rectangle(box, outline=COLOR_MAP[name], width=3)
            add_label(draw, box, name, COLOR_MAP[name])

    overlay_path = args.output_dir / "overlay" / args.image.name
    boxes_path = args.output_dir / "boxes" / args.image.name
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(overlay_path)
    box_canvas.save(boxes_path)
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved overlay to {overlay_path}")
    print(f"Saved boxes to {boxes_path}")


if __name__ == "__main__":
    main()
