from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file


class _NoOpAutocast(contextlib.AbstractContextManager):
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False

    def __call__(self, func):
        def wrapped(*args, **kwargs):
            return func(*args, **kwargs)

        return wrapped


def _null_autocast(*args, **kwargs):
    return _NoOpAutocast()


torch.autocast = _null_autocast
torch.amp.autocast = _null_autocast


def _edt_fallback(mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() != 3:
        raise ValueError(f"Expected (B,H,W) mask, got {tuple(mask.shape)}")
    outputs = []
    for sample in mask.detach().to("cpu").numpy():
        dist = cv2.distanceTransform(sample.astype(np.uint8), cv2.DIST_L2, 0)
        outputs.append(torch.from_numpy(dist))
    return torch.stack(outputs, dim=0).to(mask.device)


edt_module = types.ModuleType("sam3.model.edt")
edt_module.edt_triton = _edt_fallback
sys.modules.setdefault("sam3.model.edt", edt_module)

decord_module = types.ModuleType("decord")
decord_module.cpu = lambda index=0: index


class _DummyVideoReader:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("VideoReader is unavailable in this image-only setup.")


decord_module.VideoReader = _DummyVideoReader
sys.modules.setdefault("decord", decord_module)

pycocotools_module = types.ModuleType("pycocotools")
pycocotools_mask_module = types.ModuleType("pycocotools.mask")


def _pycoco_unavailable(*args, **kwargs):
    raise RuntimeError("pycocotools mask ops are unavailable in this image-only setup.")


pycocotools_mask_module.decode = _pycoco_unavailable
pycocotools_mask_module.encode = _pycoco_unavailable
pycocotools_mask_module.area = _pycoco_unavailable
pycocotools_mask_module.toBbox = _pycoco_unavailable
pycocotools_module.mask = pycocotools_mask_module
sys.modules.setdefault("pycocotools", pycocotools_module)
sys.modules.setdefault("pycocotools.mask", pycocotools_mask_module)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CODE_ROOT = Path(os.environ.get("SAM3_CODE_ROOT", REPO_ROOT / "external" / "ComfyUI-RMBG" / "models"))
DEFAULT_CHECKPOINT = Path(os.environ.get("SAM3_CHECKPOINT", r"F:\26.3.13\models\sam3\sam3.pt"))


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def configure_sam3_imports(code_root: Path):
    package_root = code_root / "sam3"
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from sam3.model_builder import build_sam3_image_model  # noqa: E402
    from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402

    return build_sam3_image_model, Sam3Processor


def load_sam3_model(checkpoint_path: Path, bpe_path: Path, device: str, code_root: Path):
    build_sam3_image_model, Sam3Processor = configure_sam3_imports(code_root)
    t0 = time.time()
    log("Building SAM3 image model")
    model = build_sam3_image_model(
        bpe_path=str(bpe_path),
        device=device,
        eval_mode=True,
        checkpoint_path=str(checkpoint_path) if checkpoint_path.suffix.lower() == ".pt" else None,
        load_from_HF=False,
        enable_segmentation=True,
        enable_inst_interactivity=False,
    )
    log(f"Model built in {time.time() - t0:.2f}s")

    if checkpoint_path.suffix.lower() != ".pt":
        t1 = time.time()
        log(f"Loading safetensors checkpoint: {checkpoint_path}")
        checkpoint = load_file(str(checkpoint_path))
        detector_state = {
            key.replace("detector.", ""): value
            for key, value in checkpoint.items()
            if key.startswith("detector.")
        }
        missing, unexpected = model.load_state_dict(detector_state, strict=False)
        log(
            f"Checkpoint loaded in {time.time() - t1:.2f}s "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )
    else:
        log(f"Using native .pt checkpoint loading: {checkpoint_path}")

    model = model.eval().to(device)
    processor = Sam3Processor(model, device=device)
    return processor


def draw_boxes(image: Image.Image, boxes: np.ndarray, scores: np.ndarray, output_path: Path) -> None:
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for box, score in zip(boxes, scores):
        x0, y0, x1, y1 = box.tolist()
        draw.rectangle([x0, y0, x1, y1], outline="lime", width=3)
        draw.text((x0 + 4, y0 + 4), f"{score:.3f}", fill="lime")
    canvas.save(output_path)


def overlay_mask(image: Image.Image, mask: np.ndarray, output_path: Path) -> None:
    image_np = np.asarray(image).astype(np.float32)
    color = np.zeros_like(image_np)
    color[..., 1] = 255
    alpha = (mask.astype(np.float32) / 255.0)[..., None] * 0.35
    blended = image_np * (1 - alpha) + color * alpha
    Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8)).save(output_path)


def image_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    return sorted(
        [item for item in path.iterdir() if item.is_file() and item.suffix.lower() in exts],
        key=lambda item: item.name,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run text-prompted SAM3 segmentation.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--code_root", type=Path, default=DEFAULT_CODE_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--bpe", type=Path, default=None)
    parser.add_argument("--confidence_threshold", type=float, default=0.5)
    parser.add_argument("--mask_strategy", choices=["union", "best"], default="union")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    bpe_path = args.bpe or (args.code_root / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = args.output_dir / "masks"
    overlay_dir = args.output_dir / "overlay"
    boxes_dir = args.output_dir / "boxes"
    meta_dir = args.output_dir / "meta"
    for directory in [mask_dir, overlay_dir, boxes_dir, meta_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    processor = load_sam3_model(args.checkpoint, bpe_path, device, args.code_root)

    for image_path in image_files(args.input):
        image = Image.open(image_path).convert("RGB")
        log(f"Setting image: {image_path}")
        state = processor.set_image(image)
        processor.reset_all_prompts(state)
        processor.set_confidence_threshold(args.confidence_threshold, state)
        log(f"Running text prompt: '{args.prompt}'")
        state = processor.set_text_prompt(args.prompt, state)

        masks = state.get("masks")
        boxes = state.get("boxes")
        scores = state.get("scores")
        logits = state.get("masks_logits")

        if masks is None or masks.numel() == 0:
            print(f"{image_path.name}: segments=0", flush=True)
            continue

        masks = masks.float()
        if masks.ndim == 4:
            masks = masks.squeeze(1)

        if scores is None and logits is not None:
            logits = logits.float()
            if logits.ndim == 4:
                logits = logits.squeeze(1)
            scores = logits.mean(dim=(-2, -1))
        elif scores is None:
            scores = torch.ones((masks.shape[0],), device=masks.device)

        if args.mask_strategy == "best":
            best_index = int(scores.argmax().item())
            merged = masks[best_index]
            selected_boxes = boxes[best_index : best_index + 1] if boxes is not None else None
            selected_scores = scores[best_index : best_index + 1]
        else:
            merged = masks.amax(dim=0)
            selected_boxes = boxes
            selected_scores = scores

        merged_np = (merged.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(merged_np, mode="L").save(mask_dir / image_path.name)
        overlay_mask(image, merged_np, overlay_dir / image_path.name)

        scores_np = selected_scores.detach().cpu().numpy()
        meta = {
            "prompt": args.prompt,
            "confidence_threshold": args.confidence_threshold,
            "mask_strategy": args.mask_strategy,
            "scores": scores_np.tolist(),
            "mask_pixels": int((merged_np > 0).sum()),
        }

        if selected_boxes is not None:
            boxes_np = selected_boxes.detach().cpu().numpy()
            draw_boxes(image, boxes_np, scores_np, boxes_dir / image_path.name)
            meta["boxes"] = boxes_np.tolist()
            box_count = boxes_np.shape[0]
        else:
            box_count = 0

        (meta_dir / f"{image_path.stem}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(
            f"{image_path.name}: segments={masks.shape[0]} "
            f"score_max={float(scores_np.max()):.4f} "
            f"mask_pixels={(merged_np > 0).sum()} boxes={box_count}",
            flush=True,
        )


if __name__ == "__main__":
    main()
