# ImiKeep Studio

![ImiKeep Studio — original vector banner](assets/imikeep-banner.svg)

**A local-first AI photo editor and image studio for Windows.** ImiKeep combines practical photo tools with optional local diffusion models, so your editing workflow can stay on your own computer.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D4.svg)](#requirements)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#installation)

> The banner is original vector artwork for the project, not a screenshot of the application.

## Overview

ImiKeep is a desktop image-editing workspace built with Python, PySide6, OpenCV and Pillow. Standard adjustments and image operations run locally. Optional AI generation and image editing use model weights downloaded to the computer and executed through [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp).

**Privacy model:** ImiKeep does not provide a cloud photo-editing service or upload your selected photographs to an inference API. Internet access is needed to install Python packages, download model weights, and optionally obtain the YuNet face detector. After the required assets are present, supported editing and inference run locally.

## Features

| Area | Capabilities |
|---|---|
| AI Studio | Prompt-based image generation and image-to-image editing with selectable local models |
| Identity protection | Face + Hair, Face Only, and Off modes; detection uses available local backends |
| Quick tools | Portrait lens blur, 2× upscale, skin smoothing, warm relighting, rotate and flip |
| Background tools | U2-NetP segmentation when the ONNX model is present; GrabCut fallback; smart/simple Keep and Remove brushes |
| Background replacement | Built-in colour presets and a custom image backdrop with positioning and scaling |
| Tone adjustments | Exposure, contrast, highlights, shadows, whites, blacks, warmth, tint, vibrance, saturation, clarity, sharpness and vignette |
| Filters | 39 built-in colour looks with adjustable intensity |
| Crop and canvas | Preset aspect ratios, free crop, canvas expansion and optional local diffusion fill |
| Workspace | Undo/redo, split comparison, zoom, pan, recent prompts, history rail and PNG/JPEG/WebP export |
| Model manager | Hardware-aware model suggestions, per-model folders, shared encoder storage and resumable Hugging Face downloads |

## Requirements

- Windows 10 or Windows 11, 64-bit.
- Python 3.11 or newer (use a Python version for which the listed packages publish Windows wheels).
- A working graphics driver. CPU execution is possible, but diffusion models can be slow and memory-intensive.
- Additional disk space for the diffusion engine and model weights. These are not included in this repository.

The model manager's RAM tiers are recommendations, not guarantees. Available system memory, GPU memory, backend build, image dimensions and other running applications all affect whether a model can load.

## Installation

Open PowerShell in the directory where you want the project:

<pre><code>git clone https://github.com/alakhsatsangi/ImiKeep.git
cd ImiKeep

py -3.11 -m venv .venv
.venv/Scripts/Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py</code></pre>

If PowerShell blocks virtual-environment activation, use the Python executable directly:

<pre><code>.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe app.py</code></pre>

## Enable local AI generation and editing

The Python application can open without the diffusion engine, but text-to-image and diffusion-based photo edits require a compatible Windows build of [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp).

1. Download a Windows x64 build from the [stable-diffusion.cpp releases](https://github.com/leejet/stable-diffusion.cpp/releases).
2. Create a <strong>bin</strong> directory beside <strong>app.py</strong>.
3. Place <strong>sd-cli.exe</strong> or <strong>sd.exe</strong> and the runtime DLL files supplied with that build inside <strong>bin</strong>.
4. Start ImiKeep, open **Settings**, select a model, and use **Download Selected Model**.
5. Wait for the model manager to verify every required component.

The application checks for <strong>bin/sd-cli.exe</strong> and <strong>bin/sd.exe</strong>. It does not download or build the inference executable for you. Use a binary built for your computer and check the engine's own release notes and license.

### Model catalogue

The names and approximate download sizes below match the current in-app catalogue. Model repositories and file sizes can change; check their model cards and license terms before using or redistributing model weights.

| Model | In-app RAM tier | Main upstream repository | Model terms shown by upstream |
|---|---:|---|---|
| Stable Diffusion 1.5 Q4_0 | 8 GB+ | [second-state/stable-diffusion-v1-5-GGUF](https://huggingface.co/second-state/stable-diffusion-v1-5-GGUF) | CreativeML Open RAIL-M |
| DreamShaper 8 LCM Q5_1 | 8 GB+ | [acojaco/dreamshaper-lcm-gguf](https://huggingface.co/acojaco/dreamshaper-lcm-gguf) | CreativeML Open RAIL-M |
| SDXL Lightning 4-Step Q4_0 | 16 GB+ | [mzwing/SDXL-Lightning-GGUF](https://huggingface.co/mzwing/SDXL-Lightning-GGUF) | Based on SDXL Lightning (OpenRAIL++); the quantization repository does not currently publish its own model card |
| Z-Image Turbo Q4 | 16 GB+ | [leejet/Z-Image-Turbo-GGUF](https://huggingface.co/leejet/Z-Image-Turbo-GGUF) | Apache-2.0 |
| FLUX.2-klein-4B Q4_0 | 16 GB+ | [leejet/FLUX.2-klein-4B-GGUF](https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF) | Apache-2.0; uses the matching Klein VAE repository |
| FLUX.2-klein-4B Q8_0 | 24 GB+ | [leejet/FLUX.2-klein-4B-GGUF](https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF) | Apache-2.0; uses the matching Klein VAE repository |
| Qwen-Image-Edit 2509 Q4_K_M | 40 GB+ | [unsloth/Qwen-Image-Edit-2509-GGUF](https://huggingface.co/unsloth/Qwen-Image-Edit-2509-GGUF) | Apache-2.0 |

Some model choices also download encoders and VAEs from separate repositories. Those components have their own notices in [THIRD_PARTY-NOTICES.md](THIRD_PARTY-NOTICES.md). Model licenses are not interchangeable: the terms for the main diffusion file do not automatically replace the terms for auxiliary files.

### Background-removal model

The repository does **not** include the U2-NetP ONNX weights. If you have a compatible <strong>u2netp.onnx</strong> file, place it at:

<pre><code>models/u2netp.onnx</code></pre>

Without this file, ImiKeep uses its GrabCut fallback. The U2-Net project and model are attributed in [THIRD_PARTY-NOTICES.md](THIRD_PARTY-NOTICES.md).

### Face detection

ImiKeep uses whichever supported local face-detection backend is available. MediaPipe is optional and is not installed by <strong>requirements.txt</strong>. If the OpenCV YuNet API is available and a local face detector is needed, the app can download <strong>face_detection_yunet_2023mar.onnx</strong> from Hugging Face. If no detector is available, identity-mask protection is skipped and the app reports that state.

## Local data and folders

The following runtime folders are intentionally excluded from Git:

<pre><code>ImiKeep/
├── app.py
├── requirements.txt
├── LICENSE
├── THIRD_PARTY-NOTICES.md
├── README.md
├── assets/
│   └── imikeep-banner.svg
├── bin/                       # User-provided stable-diffusion.cpp executable and DLLs
├── models/                    # Downloaded model weights and optional ONNX assets
├── .imikeep_session/          # Temporary images created during the session
└── imikeep_config.json        # Local preferences and model storage path</code></pre>

You can change the model storage folder in **Settings**. Model weights are large and are not committed to this repository.

## Troubleshooting

**The app opens, but Generate does not start.**  
Check that a supported <strong>sd-cli.exe</strong> or <strong>sd.exe</strong> is in <strong>bin</strong>, that its required DLLs are beside it, and that the selected model is fully installed.

**A model download fails.**  
Check the repository and filename in the model card, internet access, firewall/proxy settings and available disk space. Some upstream repositories may require accepting terms. ImiKeep currently downloads catalogue components without reusing a saved Hugging Face login, so gated assets may need a separately obtained local file or an updated catalogue.

**Background removal looks different on another PC.**  
The U2-NetP ONNX model is optional and is not included. Confirm that <strong>models/u2netp.onnx</strong> exists if you expect the neural segmentation backend; otherwise the app falls back to GrabCut.

**OpenCV reports a DLL loading error on Windows.**  
Use a supported 64-bit Python installation, reinstall the packages in the active virtual environment, and install the Microsoft Visual C++ Redistributable if your OpenCV wheel requires it.

**Diffusion is slow or runs out of memory.**  
Try a smaller model tier, reduce the output dimensions, close other memory-heavy applications, or use a backend build appropriate for your hardware. The RAM label is only a rough recommendation.

## Development notes

- The main application is currently maintained in <strong>app.py</strong>.
- Python dependencies are listed in <strong>requirements.txt</strong>.
- Runtime models, the diffusion executable, downloaded weights and user configuration are excluded from version control.
- Model definitions and expected files are configured in <strong>MODELS_CATALOG</strong> near the top of <strong>app.py</strong>.

Before distributing a packaged build, test it on a clean Windows machine and include all required Qt, OpenCV, inference-engine and model notices for the exact binaries and weights you ship.

## License

The ImiKeep source code in this repository is released under the [MIT License](LICENSE). Third-party libraries, model weights and external executables remain subject to their own licenses and use restrictions; see [THIRD_PARTY-NOTICES.md](THIRD_PARTY-NOTICES.md).

---

Maintained by **Alakh Media**.