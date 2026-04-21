# Semantic Reconstruction Demo

This repository is a cleaned subset of the final dissertation demo pipeline. It is designed for presentation and reproduction of the **prior-constrained semantic reconstruction** workflow rather than for full training or benchmark research.

The demo follows a simple four-stage story:

1. Start from an input Kodak image.
2. Generate semantic region masks with SAM3.
3. Show a low-bitrate prior produced by a fine-tuned ImageTextCoding `cheng2020-attn` model.
4. Compare global restoration and mask-guided restoration results.

## Repository layout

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
├─ .gitignore
├─ requirements.txt
├─ serve_demo.py
└─ README.md
```

## What is included

- `serve_demo.py`
  - Small HTTP server for the defense/demo UI.
  - Serves `web/index.html`, `/api/demo`, and `/media`.

- `web/index.html`
  - The four-page web demo used during the dissertation presentation.

- `scripts/run_sam3_text_mask.py`
  - Runs text-prompted SAM3 segmentation for a single prompt such as `face`, `hair`, or `sweater`.

- `scripts/combine_region_masks.py`
  - Combines separate masks into one clean overlay for Page 2 of the demo.

- `config/demo_paths.json`
  - Local path mapping for the current machine.

- `config/demo_paths.example.json`
  - Example config for adapting the demo to another machine.

## External model dependencies

This repository does **not** vendor the large external models. It expects them to be available locally.

### 1. Cheng-2020 / ImageTextCoding prior generator

Used for:
- generating the low-bitrate prior shown on Page 3
- producing the decoded prior image that acts as the reconstruction anchor

Relevant local weights:

- base CompressAI Cheng checkpoint:
  - `F:\26.3.13\StableCodec\weights\compressai\cheng2020-attn-q1-mse-pretrained.pth.tar`
- fine-tuned ImageTextCoding Cheng checkpoint:
  - `F:\26.3.13\ImageTextCoding_repo_temp\lic-weights\cheng\cheng_4_mse0.5_vgg0.2_i2t0.2_iqa0.1.pth.tar`

Relevant local output currently used by the demo:

- decoded prior image:
  - `F:\26.3.13\StableCodec\outputs\itc_author_regen_kodim15\kodim15.png`

### 2. DiffBIR 2.1 restoration

Used for:
- global restoration result
- region-guided restoration result shown on Page 4

Relevant local weights:

- DiffBIR core checkpoint:
  - `F:\26.3.13\models\misc_sggic\DiffBIR_v2.1.pt`
- stage-1 cleaner / SwinIR:
  - `F:\26.3.13\models\misc_sggic\general_swinir_v1.ckpt`
- Stable Diffusion 2.1 backbone:
  - `F:\26.3.13\models\misc_sggic\v2-1_512-ema-pruned.ckpt`

Other related local files present in the same folder:

- `F:\26.3.13\models\misc_sggic\BSRNet.pth`
- `F:\26.3.13\models\misc_sggic\realesrgan_s4_swinir_100k.pth`
- `F:\26.3.13\models\misc_sggic\v1_general.pth`
- `F:\26.3.13\models\misc_sggic\v2.pth`

Relevant local outputs currently used by the demo:

- global-only restoration:
  - `F:\26.3.13\StableCodec\outputs\itc_author_restore_kodak_global_only\kodim15.png`
- face + sweater + remaining composited restoration:
  - `F:\26.3.13\StableCodec\outputs\kodim15_face_sweater_remaining_restore\kodim15_face_sweater_remaining_composited.png`

### 3. SAM3 segmentation

Used for:
- generating region masks for Page 2
- building face / hair / sweater overlays

Currently working local setup:

- code root:
  - `F:\26.3.13\StableCodec\external\ComfyUI-RMBG\models`
- checkpoint:
  - `F:\26.3.13\models\sam3\sam3.pt`

Also present locally:

- `F:\26.3.13\models\sam3\sam3.safetensors`

The currently validated reproduction path is the **ComfyUI-RMBG-flavoured SAM3 + `sam3.pt`** route, because it reproduced the earlier segmentation behaviour more reliably than the later `safetensors + official repo` combination.

Relevant local outputs currently used by the demo:

- combined Page 2 box image:
  - `F:\26.3.13\StableCodec\outputs\sam3_kodim15_4part_comfy_pt_combined\boxes\kodim15.png`
- combined Page 2 overlay image:
  - `F:\26.3.13\StableCodec\outputs\sam3_kodim15_4part_comfy_pt_combined\overlay\kodim15.png`

## Minimal startup

If you only want to run the web demo, you do **not** need to rerun all models. You only need:

1. Python dependencies
2. `config/demo_paths.json`
3. Existing generated image assets

### Install

```powershell
Set-Location 'F:\26.3.13\StableCodec\semantic_reconstruction_demo'
& 'F:\26.3.13\StableCodec\.mamba\envs\stablecodec\python.exe' -m pip install -r .\requirements.txt
```

### Configure local asset paths

Edit:

- `config/demo_paths.json`

If starting from scratch on another machine, copy:

```powershell
Copy-Item .\config\demo_paths.example.json .\config\demo_paths.json
```

Then replace the example paths with your own local paths for:

- original image
- Page 2 box image
- Page 2 overlay image
- prior image
- global restoration image
- region restoration image

### Launch the demo

```powershell
Set-Location 'F:\26.3.13\StableCodec\semantic_reconstruction_demo'
& 'F:\26.3.13\StableCodec\.mamba\envs\stablecodec\python.exe' `
  '.\serve_demo.py' `
  --host 127.0.0.1 `
  --port 8788
```

Open:

- [http://127.0.0.1:8788](http://127.0.0.1:8788)

## Reproducing Page 2 masks

### Run SAM3 for one prompt

Example:

```powershell
Set-Location 'F:\26.3.13\StableCodec\semantic_reconstruction_demo'
$env:SAM3_CODE_ROOT='F:\26.3.13\StableCodec\external\ComfyUI-RMBG\models'
$env:SAM3_CHECKPOINT='F:\26.3.13\models\sam3\sam3.pt'

& 'F:\26.3.13\StableCodec\.mamba\envs\stablecodec\python.exe' `
  '.\scripts\run_sam3_text_mask.py' `
  --input 'F:\26.3.13\ImageTextCoding_repo_temp\kodak\kodim15.png' `
  --prompt 'face' `
  --confidence_threshold 0.5 `
  --mask_strategy union `
  --device cuda `
  --output_dir 'F:\26.3.13\StableCodec\outputs\sam3_kodim15_face_comfy_pt'
```

Repeat for:

- `hair`
- `sweater`

### Combine face / hair / sweater into one overlay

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

## Notes for GitHub publication

Before publishing publicly, you may want to:

- keep `config/demo_paths.example.json`
- remove or replace local-only absolute paths in `config/demo_paths.json`
- add a repo root `LICENSE` if needed
- mention that large checkpoints are expected to be installed separately

This repository is intended to show the **demo path and orchestration logic**, not to redistribute large third-party checkpoints.
