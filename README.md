# ImiKeep Studio

**100% Local, Offline-First AI Photo & Design Studio for Windows** — powered by `PySide6`, `OpenCV`, `U2-NetP`, and `stable-diffusion.cpp`.

Edit portraits, swap outfits, remove or replace backgrounds, apply 39 film LUTs, and generate images from text prompts completely on your own PC with zero cloud uploads.

---

## Key Features

- **Privacy-First Local Architecture**: All image processing, background removal, and diffusion inference execute locally on your CPU/GPU. No user photos are ever uploaded to external servers.
- **Multi-Model Local Diffusion Engine (`stable-diffusion.cpp`)**:
  - **Built-in Instant Studio Engine (0 MB)**: Instant relighting, portrait lens blur, smart cutout, 2x detail-preserving super-resolution, and color grading on any PC.
  - **Lite AI (`8 GB+ RAM`)**: Stable Diffusion 1.5 Q4_0 (`~1.6 GB`) & DreamShaper 8 LCM Q5_1 (`~1.7 GB`).
  - **Fast Portrait & Balanced Pro (`16 GB+ RAM`)**: SDXL Lightning 4-Step (`~4.4 GB`), FLUX.2-klein-4B Q4_0 (`~5.2 GB`), and Z-Image Turbo GGUF (`~6.7 GB`).
  - **Workstation Precision (`24 GB–40 GB+ RAM`)**: FLUX.2-klein-4B Q8_0 (`~7.1 GB`) & Qwen-Image-Edit 2509 (`~19.1 GB`).
- **Identity Protection Lock**: Choose between **Face + Hair**, **Face Only** (for hairstyle edits), or **Off**, automatically adapting when hair-related keywords are detected.
- **Smart Cutout & Object Brush**: U2-NetP ONNX foreground segmentation with edge-guided alpha refinement, color decontamination, Smart Keep/Remove flood-fill brushes, Simple Keep/Remove brushes, and 10 studio backdrop presets + interactive custom backdrop positioning.
- **Tone Studio & 39 Film Filters**: Real-time 1280px proxy preview across Exposure, Contrast, Highlights, Shadows, Whites, Blacks, Warmth, Tint, Vibrance, Saturation, Clarity, Sharpness, Vignette, and 39 film presets.
- **Interactive Crop & AI Outpaint Canvas**: Aspect-locked or freeform cropping with outward canvas expansion and local edge-continuation or diffusion fill.
- **Hardware-Aware Model Manager**: Auto-detects system RAM and GPU, recommends the optimal model tier, isolates each model in its own directory, deduplicates shared Qwen text encoders under `models/_shared`, and supports resumable downloads from Hugging Face.

---

## Folder Layout

```text
ImiKeepStudio/
├── ImiKeepStudio.exe                 # Compiled desktop application
├── bin/
│   ├── sd-cli.exe                    # stable-diffusion.cpp CLI master engine
│   └── *.dll                         # ggml / stable-diffusion / OpenMP runtime DLLs
├── models/
│   ├── u2netp.onnx                   # Bundled offline background removal model (~4.7 MB)
│   ├── face_detection_yunet_2023mar.onnx  # Optional bundled face detector (~230 KB)
│   └── <model-id>/                   # Downloaded on-demand via in-app Settings
└── imikeep_config.json               # Auto-created user preferences & model path config