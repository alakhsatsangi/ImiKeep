# Imikeep — Local Face-Safe AI Photo Studio

**Edit and generate photos with AI 100% locally on your Windows PC. Zero cloud uploads, zero accounts, zero API keys.**

Imikeep is a privacy-first desktop photo editing and image generation studio built with **Python + PySide6**, powered by local OpenCV/Pillow pipelines and quantized **FLUX.2-klein-4B** GGUF models via `stable-diffusion.cpp`.

---

## Key Features
* **100% Local & Offline Processing:** Your photos never leave your computer. Once model weights are downloaded, you can disconnect Wi-Fi completely and edit/generate offline.
* **Optional Strict Face-Lock:** Protects facial identity (eyes, nose, lips) while transforming lighting, clothing, or backgrounds—toggleable whenever you are editing portraits.
* **Three Hardware-Adaptive Tiers:**
  * **Tier 1 (Built-in, 0 MB):** Instant relighting, color grading, Portrait Bokeh Blur, Auto-Enhance, and 2x Crisp Upscale (<1 sec on any laptop).
  * **Tier 2 (`FLUX.2-klein-4B Q4_0`, ~5.2 GB):** Balanced local diffusion for 16–24 GB RAM laptops (including Intel Iris Xe / Vulkan).
  * **Tier 3 (`FLUX.2-klein-4B Q8_0`, ~7.1 GB):** High-precision local weights for 24 GB+ RAM systems.
* **Text-to-Image & Image-to-Image:** Open or drag-and-drop an existing photo to edit it, or leave the canvas empty to generate new images from a prompt (`1:1`, `4:5`, `9:16`, `16:9`).
* **Interactive Split Compare & Undo/Redo:** Drag a live Before/After divider across your image and step through full session history (`Ctrl+Z` / `Ctrl+Y`).
* **Custom Model Storage Drive:** Store multi-gigabyte model files on any drive (`D:\`, `E:\`, etc.) without filling up `C:\`.

---

## Quick Start (Windows `.exe` Release)
1. Download the latest **`Imikeep_Setup_v1.1.0.exe`** (or `Imikeep-Windows-x64.zip`) from the [**Releases**](../../releases) page.
2. *(Optional for Tier 2 & Tier 3 Diffusion)* Download the prebuilt Windows x64 Vulkan binary from [`leejet/stable-diffusion.cpp` Releases](https://github.com/leejet/stable-diffusion.cpp/releases) (`sd-master-...-bin-win-vulkan-x64.zip`) and extract `sd-cli.exe` / `sd.exe` and its `.dll` files into the `bin/` folder next to `Imikeep.exe`.
3. Launch **Imikeep**, verify or download your preferred model once, and edit 100% offline.

---

## Run from Source (Developers)
```powershell
git clone [https://github.com/](https://github.com/)<your-username>/Imikeep.git
cd Imikeep

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python app.py