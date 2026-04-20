# Semantic Reconstruction Demo

This folder is a cleaned export of the code path used for the dissertation demo and defense material. It keeps only the parts that are directly related to the final narrative:

1. Start from an input Kodak image.
2. Generate region masks with SAM3.
3. Show an author-model prior from the ImageTextCoding pipeline.
4. Compare global restoration and mask-guided restoration in a small Web demo.

The goal of this folder is not to package the full research workspace. It is a lightweight, reviewable subset that can be uploaded to GitHub and explained on its own.

## Folder structure

```text
semantic_reconstruction_demo/
├─ config/
│  ├─ demo_paths.json
│  └─ demo_paths.example.json
├─ scripts/
│  ├─ combine_region_masks.py
│  └─ run_sam3_text_mask.py
├─ web/
│  └─ index.html
├─ requirements.txt
├─ serve_demo.py
└─ README.md
```

## What each file does

- `serve_demo.py`
  - Small local HTTP server for the demo pages.
  - Reads demo assets from `config/demo_paths.json`.
  - Serves `/api/demo` and `/media`.

- `web/index.html`
  - Multi-page presentation UI for the dissertation demo.
  - Focuses on the four-page explanation flow used in the defense.

- `scripts/run_sam3_text_mask.py`
  - Runs text-prompted SAM3 segmentation for a single prompt such as `face`, `hair`, or `sweater`.
  - Produces `masks/`, `overlay/`, `boxes/`, and `meta/`.

- `scripts/combine_region_masks.py`
  - Combines separate face / hair / sweater masks into one presentation-friendly overlay and box image.

- `config/demo_paths.json`
  - Local asset mapping used by the demo right now.
  - Replace paths as needed before uploading or rerunning elsewhere.

## External dependencies

This folder intentionally does **not** vendor the large external model repositories or checkpoints. It expects them to exist locally.

### SAM3

The currently working segmentation path is the ComfyUI-RMBG-flavoured SAM3 setup that reproduced the earlier results:

- code root:
  - `external/ComfyUI-RMBG/models`
- checkpoint:
  - `F:\26.3.13\models\sam3\sam3.pt`

You can override these paths with CLI flags or environment variables:

- `SAM3_CODE_ROOT`
- `SAM3_CHECKPOINT`

### Demo assets

The demo currently points to local generated assets, including:

- Kodak input image
- combined SAM3 masks
- author prior image
- global restoration result
- region-composited restoration result

These paths are all defined in `config/demo_paths.json`.

## Install

Use the same Python environment as the rest of the project, or install the minimal requirements:

```powershell
pip install -r requirements.txt
```

## Run the demo

```powershell
Set-Location 'F:\26.3.13\StableCodec\semantic_reconstruction_demo'
& 'F:\26.3.13\StableCodec\.mamba\envs\stablecodec\python.exe' `
  '.\serve_demo.py' `
  --host 127.0.0.1 `
  --port 8788
```

Then open:

- [http://127.0.0.1:8788](http://127.0.0.1:8788)

## Run SAM3 for one prompt

Example:

```powershell
Set-Location 'F:\26.3.13\StableCodec\semantic_reconstruction_demo'
& 'F:\26.3.13\StableCodec\.mamba\envs\stablecodec\python.exe' `
  '.\scripts\run_sam3_text_mask.py' `
  --input 'F:\26.3.13\ImageTextCoding_repo_temp\kodak\kodim15.png' `
  --prompt 'face' `
  --confidence_threshold 0.5 `
  --mask_strategy union `
  --device cuda `
  --output_dir 'F:\26.3.13\StableCodec\outputs\sam3_kodim15_face_comfy_pt'
```

## Combine region masks for Page 2

```powershell
Set-Location 'F:\26.3.13\StableCodec\semantic_reconstruction_demo'
& 'F:\26.3.13\StableCodec\.mamba\envs\stablecodec\python.exe' `
  '.\scripts\combine_region_masks.py' `
  --image 'F:\26.3.13\ImageTextCoding_repo_temp\kodak\kodim15.png' `
  --face-mask 'F:\26.3.13\StableCodec\outputs\sam3_kodim15_4part_comfy_pt\face\masks\kodim15.png' `
  --hair-mask 'F:\26.3.13\StableCodec\outputs\sam3_kodim15_4part_comfy_pt\hair\masks\kodim15.png' `
  --sweater-mask 'F:\26.3.13\StableCodec\outputs\sam3_kodim15_4part_comfy_pt\sweater\masks\kodim15.png' `
  --output-dir 'F:\26.3.13\StableCodec\outputs\sam3_kodim15_4part_comfy_pt_combined'
```

## Suggested GitHub scope

If you want to upload only the clean subset, this folder is a good unit to publish:

- `semantic_reconstruction_demo/`

You can then mention in the repository README that large checkpoints and third-party model repos are expected to be installed separately.
