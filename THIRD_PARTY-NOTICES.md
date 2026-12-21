# Third-Party Notices and Model Attributions

This file records the principal third-party libraries, tools and model repositories used by ImiKeep. It is an attribution guide, not a replacement for the license files distributed by upstream projects.

**Important:** The MIT license in this repository applies to ImiKeep's own source code only. It does not grant rights to third-party libraries, model weights, auxiliary encoders, VAEs, or external executables. Review the exact upstream terms before commercial use, redistribution, or deployment.

## 1. Python packages

The following dependencies are installed from <strong>requirements.txt</strong>. Package versions are intentionally not pinned to a single release; consult the license files inside the exact wheels or distributions you install.

| Package | Use in ImiKeep | License / notice | Upstream |
|---|---|---|---|
| PySide6 | Qt desktop UI bindings | LGPLv3 / GPLv2 / GPLv3 or Qt commercial terms; check the edition and obligations applicable to your distribution | [Qt for Python](https://doc.qt.io/qtforpython-6/) · [PyPI](https://pypi.org/project/PySide6/) |
| Shiboken6 | Qt/Python binding runtime | Qt for Python licensing terms (LGPL/GPL or commercial) | [Qt for Python](https://doc.qt.io/qtforpython-6/) |
| opencv-python-headless | Image processing, DNN, face detection | Python wheel wrapper: MIT; OpenCV: Apache-2.0. Wheels may contain additional third-party components, including FFmpeg under LGPL-2.1 | [PyPI licensing notes](https://pypi.org/project/opencv-python-headless/) |
| NumPy | Array and image calculations | BSD-3-Clause for NumPy; wheels may bundle separately licensed components such as OpenBLAS and libgfortran | [NumPy license](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| Pillow | Image decoding, encoding and operations | MIT-CMU | [Pillow](https://github.com/python-pillow/Pillow) |
| psutil | System and memory information | BSD-3-Clause | [psutil](https://github.com/giampaolo/psutil) |
| huggingface-hub | Model repository metadata and downloads | Apache-2.0 | [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) |
| tqdm | Download progress reporting | MIT, with portions of the project under MPL-2.0 | [tqdm license](https://tqdm.github.io/licence/) |

### Optional components

| Component | Use | License / notice | Upstream |
|---|---|---|---|
| MediaPipe | Optional local face landmarks/detection backend; not installed by the default requirements file | Apache-2.0 | [MediaPipe](https://github.com/google-ai-edge/mediapipe) |
| OpenCV YuNet face detector weights | Optional face detector downloaded by the app when required and supported | Check the model repository and included notice for the exact weight file | [opencv/face_detection_yunet](https://huggingface.co/opencv/face_detection_yunet) |
| U-2-Net / U2-NetP | Optional ONNX foreground segmentation model expected at models/u2netp.onnx; the model file is not included in this repository | Apache-2.0 upstream project license | [U-2-Net](https://github.com/xuebinqin/U-2-Net) |
| stable-diffusion.cpp | External inference executable expected in bin; not included in this repository | MIT | [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) |

## 2. AI model repositories

The model manager downloads model components from the repositories below. These files are not committed to this repository. A single model configuration may combine a diffusion model, a text encoder, a vision encoder and a VAE from different upstream repositories; each component retains its own license.

| Component | Repository | Upstream license / terms |
|---|---|---|
| Stable Diffusion 1.5 Q4_0 diffusion weights | [second-state/stable-diffusion-v1-5-GGUF](https://huggingface.co/second-state/stable-diffusion-v1-5-GGUF) | CreativeML Open RAIL-M; observe its use restrictions |
| DreamShaper 8 LCM Q5_1 diffusion weights | [acojaco/dreamshaper-lcm-gguf](https://huggingface.co/acojaco/dreamshaper-lcm-gguf) | CreativeML Open RAIL-M; observe its use restrictions |
| SDXL Lightning 4-Step Q4_0 diffusion weights | [mzwing/SDXL-Lightning-GGUF](https://huggingface.co/mzwing/SDXL-Lightning-GGUF) | The quantization repository currently has no model card. The upstream [ByteDance SDXL-Lightning](https://huggingface.co/ByteDance/SDXL-Lightning) model is marked OpenRAIL++; verify the exact quantized file's provenance and terms before redistribution |
| SDXL CLIP-L, CLIP-G and VAE components | [HyperX-Sentience/SDXL-GGUF](https://huggingface.co/HyperX-Sentience/SDXL-GGUF) | OpenRAIL++; review the full upstream model terms |
| Z-Image Turbo Q4 diffusion weights | [leejet/Z-Image-Turbo-GGUF](https://huggingface.co/leejet/Z-Image-Turbo-GGUF) | Apache-2.0 |
| Z-Image Turbo VAE | [Comfy-Org/Z-Image-Turbo](https://huggingface.co/Comfy-Org/Z-Image-Turbo) | Apache-2.0 (confirm the exact component's upstream notice) |
| Qwen3-4B-Instruct-2507 text encoder used by Z-Image | [unsloth/Qwen3-4B-Instruct-2507-GGUF](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) | Apache-2.0 |
| FLUX.2-klein-4B Q4_0 / Q8_0 diffusion weights | [leejet/FLUX.2-klein-4B-GGUF](https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF) | Apache-2.0, following the original FLUX.2-klein-4B model |
| FLUX.2-klein-4B VAE | [Comfy-Org/Flux-2-Klein-4B](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B) | Apache-2.0. ImiKeep uses the Klein VAE repository, not the separate FLUX.2 Dev VAE repository |
| Qwen3-4B text encoder used by FLUX.2-klein-4B | [unsloth/Qwen3-4B-GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF) | Apache-2.0 |
| Qwen-Image-Edit 2509 Q4_K_M diffusion weights | [unsloth/Qwen-Image-Edit-2509-GGUF](https://huggingface.co/unsloth/Qwen-Image-Edit-2509-GGUF) | Apache-2.0 |
| Qwen-Image-Edit VAE | [Comfy-Org/Qwen-Image](https://huggingface.co/Comfy-Org/Qwen-Image) | Apache-2.0 |
| Qwen2.5-VL text encoder and vision projector used by Qwen-Image-Edit | [unsloth/Qwen2.5-VL-7B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen2.5-VL-7B-Instruct-GGUF) | Apache-2.0 |

Model names, quantizations, download paths and licenses can change upstream. Always check the current model card, repository license, original model license and any additional terms for the exact file you download. OpenRAIL licenses include use restrictions and are not equivalent to a permissive OSI license.

## 3. Copyright and distribution notes

- Do not treat model weights as covered by the ImiKeep MIT license.
- Do not redistribute downloaded model files unless the relevant upstream license permits it and all required notices and restrictions are preserved.
- If you distribute a packaged ImiKeep build containing PySide6/Qt, OpenCV, FFmpeg, stable-diffusion.cpp, ONNX models or AI weights, include the applicable notices and comply with the corresponding source, relinking, attribution and redistribution obligations.
- Keep the license and provenance information that accompanies each downloaded model component.
- This file lists the principal direct dependencies and configured model sources. It is not a complete binary bill of materials for every third-party library that may be present in a platform wheel or external build.

For the project's own source-code license, see [LICENSE](LICENSE).