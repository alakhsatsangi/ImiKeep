# Third-Party Open-Source Software & Model Attributions

Imikeep runs 100% locally on the user's device and integrates with the following open-source libraries, inference engines, and open-weight AI models:

## 1. Local AI Models (Fetched Directly by the User from Hugging Face)
* **FLUX.2-klein-4B (`leejet/FLUX.2-klein-4B-GGUF` & `Comfy-Org/flux2-dev` VAE)**
  * Original Model by Black Forest Labs; GGUF quantization by leejet.
  * Licensed under the **Apache License 2.0**.
* **Qwen3-4B (`unsloth/Qwen3-4B-GGUF`)**
  * Text encoder weights by Qwen / Alibaba Cloud; GGUF quantization by Unsloth.
  * Licensed under the **Apache License 2.0**.

## 2. Local Inference & Desktop Libraries
* **stable-diffusion.cpp** (`leejet/stable-diffusion.cpp`) — Licensed under the **MIT License**.
* **PySide6 (Qt for Python)** — Licensed under **LGPLv3 / GPLv3**.
* **OpenCV (`opencv-python-headless`)** — Licensed under the **Apache License 2.0**.
* **Pillow (PIL Fork)** — Licensed under the **HPND License**.
* **Hugging Face Hub (`huggingface-hub`)** — Licensed under the **Apache License 2.0**.
* **NumPy, psutil & tqdm** — Licensed under **BSD-3-Clause / MIT / MPL-2.0**.

## Privacy Guarantee
Imikeep includes zero telemetry, zero analytics trackers, and zero cloud servers. All images, facial masks, and generated outputs remain strictly on the user's local machine.