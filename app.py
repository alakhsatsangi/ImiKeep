import os
import sys
import gc
import re
import json
import time
import struct
import urllib.error
import urllib.request
import shutil
import logging
import subprocess
import random
import threading
from pathlib import Path

import shiboken6

os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

import psutil
import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageOps, ImageDraw
from huggingface_hub import hf_hub_download, HfApi
from tqdm.auto import tqdm as base_tqdm

from PySide6.QtCore import (
    Qt, QThread, Signal, QTimer, QRectF, QPoint, QPointF, QSize,
    QPropertyAnimation, QEasingCurve, qInstallMessageHandler
)
from PySide6.QtGui import (
    QPixmap, QFont, QIcon, QPainter, QColor, QPen, QBrush,
    QPainterPath, QKeySequence, QShortcut, QLinearGradient, QImage
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QDialog, QDialogButtonBox,
    QLabel, QPushButton, QComboBox, QSlider,
    QFileDialog, QProgressBar, QFrame, QMessageBox, QSizePolicy, QLineEdit,
    QGraphicsOpacityEffect, QStackedWidget, QButtonGroup,
    QScrollArea, QPlainTextEdit, QGridLayout, QToolButton, QListWidget, QListWidgetItem, QMenu
)

BASE_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
BIN_DIR = BASE_DIR / "bin"
SESSION_DIR = BASE_DIR / ".imikeep_session"
CONFIG_FILE = BASE_DIR / "imikeep_config.json"

ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
LLM_ONLY_ARCHITECTURES = {
    "qwen3", "qwen2", "qwen", "qwen2vl", "qwen2_vl", "qwen2.5-vl", "qwen2_5_vl",
    "llama", "gemma", "gemma2", "mistral", "phi3", "phi2"
}


def load_config() -> dict:
    try:
        if CONFIG_FILE.exists():
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def save_config(updates: dict):
    cfg = load_config()
    cfg.update(updates)
    try:
        CONFIG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    except Exception:
        pass


_CFG = load_config()
MODELS_DIR = Path(_CFG["models_dir"]) if _CFG.get("models_dir") else (BASE_DIR / "models")

MODELS_CATALOG = [
    {
        "id": "instant-tools",
        "min_ram": 0,
        "simple_name": "Built-in Instant Studio Tools (Any PC - 0 MB)",
        "name": "Built-in: Instant Studio Engine (0 MB)",
        "repo": "builtin/local-opencv",
        "size": "0 MB (Built-in)",
        "license": "MIT - Zero Download",
        "desc": "Instant local relighting, portrait lens blur, smart cutout, color grading & 2x super-res.",
        "files": []
    },
    {
        "id": "sd15-q4",
        "min_ram": 8,
        "simple_name": "Lite AI (8 GB+ RAM - ~1.6 GB)",
        "name": "Stable Diffusion 1.5 Q4_0 (8 GB+ RAM - ~1.6 GB)",
        "repo": "second-state/stable-diffusion-v1-5-GGUF",
        "size": "~1.6 GB",
        "license": "CreativeML Open RAIL-M",
        "desc": "Lightweight single-file diffusion model for 8 GB RAM laptops and fast local runs.",
        "files": [
            {
                "role": "diffusion",
                "repo": "second-state/stable-diffusion-v1-5-GGUF",
                "filename": "stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf",
                "match_tokens": ["stable-diffusion-v1-5", "q4_0", ".gguf"],
            },
        ]
    },
    {
        "id": "dreamshaper-8-q4",
        "min_ram": 8,
        "simple_name": "Artistic Lite AI (8 GB+ RAM - ~1.7 GB)",
        "name": "DreamShaper 8 LCM Q5_1 (8 GB+ RAM - ~1.7 GB)",
        "repo": "acojaco/dreamshaper-lcm-gguf",
        "size": "~1.7 GB",
        "license": "CreativeML Open RAIL-M",
        "desc": "DreamShaper 8 LCM single-file model for stable-diffusion.cpp; use the LCM sampler at low CFG.",
        "files": [
            {
                "role": "diffusion",
                "repo": "acojaco/dreamshaper-lcm-gguf",
                "filename": "LCM_DreamShaper_v8-q5_1.gguf",
                "match_tokens": ["lcm_dreamshaper_v8", "q5_1", ".gguf"],
            },
        ]
    },
    {
        "id": "sdxl-lightning-q4",
        "min_ram": 16,
        "simple_name": "Fast Portrait AI (16 GB+ RAM - ~4.4 GB)",
        "name": "SDXL Lightning 4-Step Q4_0 + Encoders (16 GB+ RAM - ~4.4 GB)",
        "repo": "mzwing/SDXL-Lightning-GGUF",
        "size": "~4.4 GB (diffusion + CLIP-L + CLIP-G + VAE)",
        "license": "OpenRAIL++",
        "desc": "Stable-diffusion.cpp SDXL Lightning diffusion GGUF with its required SDXL text encoders and VAE.",
        "files": [
            {
                "role": "diffusion",
                "repo": "mzwing/SDXL-Lightning-GGUF",
                "filename": "sdxl_lightning_4step.q4_0.gguf",
                "match_tokens": ["sdxl_lightning_4step", "q4_0", ".gguf"],
            },
            {
                "role": "clip_l",
                "repo": "HyperX-Sentience/SDXL-GGUF",
                "filename": "clip/sdxl_clip_l.safetensors",
                "match_tokens": ["sdxl_clip_l", ".safetensors"],
            },
            {
                "role": "clip_g",
                "repo": "HyperX-Sentience/SDXL-GGUF",
                "filename": "clip/sdxl_clip_g.safetensors",
                "match_tokens": ["sdxl_clip_g", ".safetensors"],
            },
            {
                "role": "vae",
                "repo": "HyperX-Sentience/SDXL-GGUF",
                "filename": "vae/sdxl_vae.safetensors",
                "match_tokens": ["sdxl_vae", ".safetensors"],
            },
        ]
    },
    {
        "id": "z-image-turbo-q4",
        "min_ram": 16,
        "simple_name": "Photoreal Fast AI (16 GB+ RAM - ~6.7 GB)",
        "name": "Z-Image Turbo GGUF (16 GB+ RAM - ~6.7 GB)",
        "repo": "leejet/Z-Image-Turbo-GGUF",
        "size": "~6.7 GB (diffusion + VAE + text encoder)",
        "license": "Apache 2.0",
        "desc": "High-speed photorealistic diffusion model with natural lighting and skin textures.",
        "files": [
            {
                "role": "diffusion",
                "repo": "leejet/Z-Image-Turbo-GGUF",
                "filename": "z_image_turbo-Q4_K.gguf",
                "match_tokens": ["z_image_turbo", "q4_k", ".gguf"],
            },
            {
                "role": "vae",
                "repo": "Comfy-Org/Z-Image-Turbo",
                "filename": "split_files/vae/ae.safetensors",
                "local_filename": "split_files/vae/z_image_turbo_ae.safetensors",
                "match_tokens": ["ae", ".safetensors"],
            },
            {
                "role": "llm",
                "repo": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
                "filename": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
                "shared_key": "qwen3-4b-instruct-2507-q4km",
                "match_tokens": ["qwen3-4b-instruct-2507", "q4_k_m", ".gguf"],
            },
        ]
    },
    {
        "id": "flux2-klein-4b-q4",
        "min_ram": 16,
        "simple_name": "Balanced Pro AI (16 GB+ RAM - ~5.2 GB)",
        "name": "FLUX.2-klein-4B Q4_0 (16 GB+ RAM - ~5.2 GB)",
        "repo": "leejet/FLUX.2-klein-4B-GGUF",
        "size": "~5.2 GB",
        "license": "Apache 2.0",
        "desc": "Next-gen 4B local diffusion: crisp prompt adherence for photo edits & text-to-image.",
        "files": [
            {
                "role": "diffusion",
                "repo": "leejet/FLUX.2-klein-4B-GGUF",
                "filename": "flux-2-klein-4b-Q4_0.gguf",
                "match_tokens": ["flux-2-klein", "q4", ".gguf"],
            },
            {
                "role": "vae",
                "repo": "Comfy-Org/Flux-2-Dev",
                "filename": "split_files/vae/flux2-vae.safetensors",
                "match_tokens": ["vae", ".safetensors"],
            },
            {
                "role": "llm",
                "repo": "unsloth/Qwen3-4B-GGUF",
                "filename": "Qwen3-4B-Q4_K_M.gguf",
                "shared_key": "qwen3-4b-q4km",
                "match_tokens": ["qwen3", ".gguf"],
            },
        ]
    },
    {
        "id": "qwen-image-edit-q4",
        "min_ram": 40,
        "simple_name": "Instruction Edit Pro (40 GB+ RAM - ~19 GB)",
        "name": "Qwen-Image-Edit 2509 Q4_K_M + Vision Stack (40 GB+ RAM - ~19 GB)",
        "repo": "unsloth/Qwen-Image-Edit-2509-GGUF",
        "size": "~19.1 GB (diffusion + VAE + Qwen2.5-VL + vision projector)",
        "license": "Apache 2.0",
        "desc": "Dedicated instruction-following photo editor for object, outfit, and scene edits.",
        "files": [
            {
                "role": "diffusion",
                "repo": "unsloth/Qwen-Image-Edit-2509-GGUF",
                "filename": "Qwen-Image-Edit-2509-Q4_K_M.gguf",
                "match_tokens": ["qwen-image-edit", ".gguf"],
            },
            {
                "role": "vae",
                "repo": "Comfy-Org/Qwen-Image",
                "filename": "split_files/vae/qwen_image_vae.safetensors",
                "match_tokens": ["qwen_image_vae", ".safetensors"],
            },
            {
                "role": "llm",
                "repo": "unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
                "filename": "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
                "match_tokens": ["Qwen2.5-VL-7B-Instruct-Q4_K_M", ".gguf"],
            },
            {
                "role": "llm_vision",
                "repo": "unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
                "filename": "mmproj-F16.gguf",
                "match_tokens": ["mmproj-F16", ".gguf"],
            },
        ]
    },
    {
        "id": "flux2-klein-4b-q8",
        "min_ram": 24,
        "simple_name": "Maximum Detail AI (24 GB+ RAM - ~7.1 GB)",
        "name": "FLUX.2-klein-4B Q8_0 High Precision (24 GB+ RAM - ~7.1 GB)",
        "repo": "leejet/FLUX.2-klein-4B-GGUF",
        "size": "~7.1 GB",
        "license": "Apache 2.0",
        "desc": "8-bit high-precision weights for maximum fine texture and detail on 24 GB+ workstations.",
        "files": [
            {
                "role": "diffusion",
                "repo": "leejet/FLUX.2-klein-4B-GGUF",
                "filename": "flux-2-klein-4b-Q8_0.gguf",
                "match_tokens": ["flux-2-klein", "q8", ".gguf"],
            },
            {
                "role": "vae",
                "repo": "Comfy-Org/Flux-2-Dev",
                "filename": "split_files/vae/flux2-vae.safetensors",
                "match_tokens": ["vae", ".safetensors"],
            },
            {
                "role": "llm",
                "repo": "unsloth/Qwen3-4B-GGUF",
                "filename": "Qwen3-4B-Q4_K_M.gguf",
                "shared_key": "qwen3-4b-q4km",
                "match_tokens": ["qwen3", ".gguf"],
            },
        ]
    }
]

PROMPT_IDEAS_POOL = [
    ("Golden Sunset", "warm golden sunset lighting, soft rim light, natural skin tones"),
    ("Studio Softbox", "professional studio softbox portrait lighting, clean neutral backdrop"),
    ("Editorial Blazer", "wearing a tailored dark charcoal blazer, crisp editorial lighting"),
    ("Cinematic Cool", "cinematic cool twilight color grade, subtle depth of field"),
    ("Cyber Neon Rain", "moody rainy city street at night, soft cyan and magenta neon reflections"),
    ("Vintage 35mm", "shot on Kodak Portra 400 35mm film, warm grain, nostalgic afternoon light"),
    ("Nordic Minimal", "bright airy Scandinavian daylight, soft diffused shadows, clean aesthetic"),
    ("Dramatic Chiaroscuro", "high-contrast Rembrandt studio key light, deep moody shadows"),
    ("Spring Botanical", "sunlit outdoor garden background, lush green bokeh, fresh morning glow"),
    ("Corporate Headshot", "modern office glass background softly blurred, confident executive portrait"),
    ("Warm Autumn", "crisp autumn golden hour, warm amber foliage bokeh, cozy sweater"),
    ("Monochrome Classic", "timeless Leica black and white portrait, rich silver gelatin contrast"),
    ("Pastel Dream", "soft pastel lavender and peach sky backdrop, airy editorial fashion light"),
    ("Architectural Concrete", "minimalist modern concrete gallery wall, directional gallery spotlight"),
    ("Coastal Breeze", "golden beach horizon at dusk, soft ocean mist, natural warm highlights"),
    ("Warm Cafe Light", "cozy artisan coffee shop window light, warm tungsten background bokeh"),
]

ASPECT_RATIOS = {
    "Original": None,
    "1:1 (512x512)": (512, 512),
    "4:5 (512x640)": (512, 640),
    "9:16 (448x768)": (448, 768),
    "16:9 (768x448)": (768, 448),
}

BACKDROP_PRESETS = [
    ("Studio White", "#ffffff", "#ffffff", "#e2e8f0"),
    ("Studio Yellow", "#facc15", "#fde047", "#eab308"),
    ("Pitch Black", "#09090b", "#09090b", "#27272a"),
    ("Studio Brown", "#5c3a21", "#784b2a", "#3e2716"),
    ("Charcoal Slate", "#1e293b", "#1e293b", "#334155"),
    ("Warm Ivory", "#faf5eb", "#faf5eb", "#e7dcc8"),
    ("ID Royal Blue", "#1d4ed8", "#1d4ed8", "#3b82f6"),
    ("Studio Crimson", "#991b1b", "#991b1b", "#dc2626"),
    ("Deep Indigo", "grad_indigo", "#1e1b4b", "#4338ca"),
    ("Warm Studio", "grad_warm", "#451a03", "#b45309"),
]

FILTER_PRESETS = [
    "Original",
    "35mm Grain",
    "Kodak Portra",
    "Fuji Velvia",
    "Cinestill 800T",
    "Teal & Orange",
    "Golden Hour",
    "Moody Matte",
    "Nordic Matte",
    "Cyber Tokyo",
    "Pastel Dream",
    "Emerald Forest",
    "Warm Fade",
    "Vintage Sepia",
    "Noir B&W",
    "Silver Halide",
    "Arctic Clean",
    "Soft Cream",
    "Olive Film",
    "Muted Editorial",
    "Cinematic Teal",
    "Deep Blue",
    "Rose Gold",
    "Lavender Haze",
    "Peach Glow",
    "Summer Film",
    "Rainy Day",
    "Classic Chrome",
    "Faded Polaroid",
    "High-Key",
    "Low-Key",
    "Bleach Bypass",
    "Cross Process",
    "Infrared",
    "Dreamy Soft",
    "Urban Grit",
    "Copper Cinema",
    "Desert Sand",
    "Midnight Mono",
]


def _read_gguf_architecture_info(file_path: Path) -> tuple[str | None, bool]:
    """Return (architecture, metadata_valid) for a GGUF file.

    Diffusion GGUFs produced for stable-diffusion.cpp may legitimately omit
    general.architecture. We therefore distinguish a valid metadata section
    with no architecture from a malformed/truncated GGUF header.
    """
    try:
        if file_path.suffix.lower() != ".gguf" or not file_path.is_file():
            return None, False

        file_size = file_path.stat().st_size
        with open(file_path, "rb") as f:
            def read_exact(size: int) -> bytes:
                if size < 0 or f.tell() + size > file_size:
                    raise ValueError("Unexpected end of GGUF file")
                data = f.read(size)
                if len(data) != size:
                    raise ValueError("Truncated GGUF file")
                return data

            if read_exact(4) != b"GGUF":
                return None, False

            version, tensor_count, n_kv = struct.unpack("<IQQ", read_exact(20))
            if version not in (2, 3) or tensor_count > 10_000_000 or n_kv > 1_000_000:
                return None, False

            scalar_sizes = {
                0: 1,   # UINT8
                1: 1,   # INT8
                2: 2,   # UINT16
                3: 2,   # INT16
                4: 4,   # UINT32
                5: 4,   # INT32
                6: 4,   # FLOAT32
                7: 1,   # BOOL
                10: 8,  # UINT64
                11: 8,  # INT64
                12: 8,  # FLOAT64
            }

            def read_string() -> str:
                length = struct.unpack("<Q", read_exact(8))[0]
                if length > 1_000_000_000:
                    raise ValueError("Unreasonable GGUF string length")
                return read_exact(length).decode("utf-8", errors="replace")

            def skip_string() -> None:
                length = struct.unpack("<Q", read_exact(8))[0]
                if length > 1_000_000_000 or f.tell() + length > file_size:
                    raise ValueError("Invalid GGUF string length")
                f.seek(length, 1)

            def skip_value(value_type: int) -> None:
                if value_type in scalar_sizes:
                    read_exact(scalar_sizes[value_type])
                elif value_type == 8:  # STRING
                    skip_string()
                elif value_type == 9:  # ARRAY
                    element_type, count = struct.unpack("<IQ", read_exact(12))
                    if count > 100_000_000:
                        raise ValueError("Unreasonable GGUF array length")
                    if element_type in scalar_sizes:
                        byte_count = scalar_sizes[element_type] * count
                        if f.tell() + byte_count > file_size:
                            raise ValueError("Truncated GGUF array")
                        f.seek(byte_count, 1)
                    elif element_type == 8:
                        # String arrays (e.g. tokenizer vocabularies) are variable-length.
                        # Skip every element; truncating this at an arbitrary count can
                        # misalign parsing of metadata entries that follow the array.
                        for _ in range(count):
                            skip_string()
                    else:
                        raise ValueError("Unsupported nested/unknown GGUF array type")
                else:
                    raise ValueError(f"Unknown GGUF metadata value type: {value_type}")

            architecture = None
            for _ in range(n_kv):
                key = read_string()
                value_type = struct.unpack("<I", read_exact(4))[0]
                if key == "general.architecture":
                    if value_type != 8:
                        raise ValueError("GGUF general.architecture is not a string")
                    architecture = read_string().strip().lower()
                else:
                    skip_value(value_type)

            return architecture, True
    except Exception:
        return None, False


def read_gguf_architecture(file_path: Path) -> str | None:
    """Read general.architecture; None is valid for some diffusion GGUFs."""
    architecture, metadata_valid = _read_gguf_architecture_info(file_path)
    return architecture if metadata_valid else None

def load_universal_net(model_path: str, config_path: str = "") -> tuple[cv2.dnn.Net, str]:
    """
    Auto-detects the best supported backend/target on the user's machine.
    Uses ENGINE_CLASSIC on OpenCV 5+ only when a GPU target is verified,
    and uses the default graph engine on CPU with zero warnings.
    """
    # Normalize (backend, target) pairs to plain Python ints
    available = {(int(b), int(t)) for b, t in cv2.dnn.getAvailableBackends()}

    has_cuda = (
        hasattr(cv2, "cuda")
        and cv2.cuda.getCudaEnabledDeviceCount() > 0
        and (cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA) in available
    )
    has_opencl = (
        hasattr(cv2, "ocl")
        and cv2.ocl.haveOpenCL()
        and (cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_OPENCL) in available
    )

    if has_cuda:
        backend, target, device = cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA, "CUDA GPU"
    elif has_opencl:
        cv2.ocl.setUseOpenCL(True)
        backend, target, device = cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_OPENCL, "OpenCL GPU"
    else:
        backend, target, device = None, None, "CPU"

    # Only force ENGINE_CLASSIC on OpenCV 5+ when accelerating on a GPU
    kwargs = {}
    if target is not None and hasattr(cv2.dnn, "ENGINE_CLASSIC"):
        kwargs["engine"] = cv2.dnn.ENGINE_CLASSIC

    net = (
        cv2.dnn.readNet(model_path, config_path, **kwargs)
        if config_path
        else cv2.dnn.readNet(model_path, **kwargs)
    )

    if backend is not None and target is not None:
        net.setPreferableBackend(backend)
        net.setPreferableTarget(target)

    return net, device


def sanitize_prompt(text: str) -> str:
    cleaned = "".join(ch for ch in text if ch.isprintable() or ch in ("\n", "\t"))
    return cleaned.strip()[:1200]


def is_safe_image_path(path_str: str | None) -> bool:
    if not path_str:
        return False
    try:
        p = Path(path_str)
        return p.exists() and p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
    except OSError:
        return False


def has_internet_connection(timeout: float = 4.0) -> bool:
    """Probe Hugging Face over HTTP(S), honoring configured system proxy settings."""
    request = urllib.request.Request(
        "https://huggingface.co/",
        headers={"User-Agent": "ImiKeep/Model-Connectivity-Check"},
        method="HEAD",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout):
            return True
    except urllib.error.HTTPError:
        # Any HTTP response proves DNS, TLS and routing work; the download may still be denied.
        return True
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def get_free_gb(target_path: Path) -> float:
    try:
        check_path = target_path if target_path.exists() else target_path.parent
        while not check_path.exists() and check_path != check_path.parent:
            check_path = check_path.parent
        usage = shutil.disk_usage(str(check_path))
        return round(usage.free / (1024 ** 3), 1)
    except Exception:
        return 0.0


def find_valid_sd_binary() -> Path | None:
    bin_resolved = BIN_DIR.resolve()
    for candidate in (BIN_DIR / "sd-cli.exe", BIN_DIR / "sd.exe"):
        try:
            resolved = candidate.resolve()
            if bin_resolved not in resolved.parents:
                continue
            if resolved.exists() and resolved.is_file() and resolved.stat().st_size > 100_000:
                with open(resolved, "rb") as f:
                    if f.read(2) == b"MZ":
                        return resolved
        except OSError:
            continue
    return None


def recommend_model_index(ram_gb: float) -> int:
    best_idx = 0
    for i, m in enumerate(MODELS_CATALOG):
        if ram_gb >= m.get("min_ram", 0):
            best_idx = i
    return best_idx


def pil_rgb_to_qpixmap(rgb_img: Image.Image) -> QPixmap:
    rgb = rgb_img.convert("RGB")
    w, h = rgb.size
    buf = rgb.tobytes("raw", "RGB")
    qimg = QImage(buf, w, h, w * 3, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def pil_rgba_to_qpixmap(rgba_img: Image.Image) -> QPixmap:
    rgba = rgba_img.convert("RGBA")
    w, h = rgba.size
    buf = rgba.tobytes("raw", "RGBA")
    qimg = QImage(buf, w, h, w * 4, QImage.Format_RGBA8888).copy()
    return QPixmap.fromImage(qimg)


def create_imikeep_icon(size: int = 64, accent_hex: str = "#F59E0B") -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)

    w, h = float(size), float(size)
    col = QColor(accent_hex)
    pen_w = max(1.8, w * 0.075)
    pen = QPen(col, pen_w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    margin = w * (2.5 / 24.0)
    p.drawRoundedRect(QRectF(margin, margin, w - 2 * margin, h - 2 * margin), w * (5.5 / 24.0), h * (5.5 / 24.0))
    cx, cy = w * 0.5, h * 0.5
    r = w * (3.2 / 24.0)
    p.drawEllipse(QPointF(cx, cy), r, r)

    p.drawLine(QPointF(cx, w * (5.2 / 24.0)), QPointF(cx, w * (7.2 / 24.0)))
    p.drawLine(QPointF(cx, w * (16.8 / 24.0)), QPointF(cx, w * (18.8 / 24.0)))
    p.drawLine(QPointF(w * (5.2 / 24.0), cy), QPointF(w * (7.2 / 24.0), cy))
    p.drawLine(QPointF(w * (16.8 / 24.0), cy), QPointF(w * (18.8 / 24.0), cy))

    p.end()
    return QIcon(pix)


def create_ui_icon(kind: str, color_hex: str = "#e2e8f0", size: int = 18) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(color_hex), 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    w, h = float(size), float(size)

    if kind == "studio":
        p.drawRoundedRect(QRectF(2.5, 2.5, w - 5, h - 5), 3.5, 3.5)
        p.drawLine(QPointF(w * 0.5, h * 0.28), QPointF(w * 0.5, h * 0.72))
        p.drawLine(QPointF(w * 0.28, h * 0.5), QPointF(w * 0.72, h * 0.5))
    elif kind == "tone":
        for idx, rx in enumerate((0.28, 0.50, 0.72)):
            x = w * rx
            p.drawLine(QPointF(x, 2.5), QPointF(x, h - 2.5))
            cy = h * (0.35 if idx == 0 else (0.68 if idx == 1 else 0.45))
            p.setBrush(QBrush(QColor(color_hex)))
            p.drawEllipse(QPointF(x, cy), 2.1, 2.1)
            p.setBrush(Qt.NoBrush)
    elif kind == "filters":
        p.drawEllipse(QPointF(w * 0.40, h * 0.42), w * 0.22, h * 0.22)
        p.drawEllipse(QPointF(w * 0.60, h * 0.42), w * 0.22, h * 0.22)
        p.drawEllipse(QPointF(w * 0.50, h * 0.60), w * 0.22, h * 0.22)
    elif kind == "cutout":
        p.drawRect(QRectF(3.5, 3.5, w - 7, h - 7))
        p.drawLine(QPointF(2.0, 6.0), QPointF(6.0, 6.0))
        p.drawLine(QPointF(w - 6.0, h - 6.0), QPointF(w - 2.0, h - 6.0))
    elif kind == "settings":
        p.drawEllipse(QPointF(w * 0.5, h * 0.5), w * 0.22, h * 0.22)
        for deg in range(0, 360, 45):
            rad = np.deg2rad(deg)
            p.drawLine(
                QPointF(w * 0.5 + np.cos(rad) * w * 0.29, h * 0.5 + np.sin(rad) * h * 0.29),
                QPointF(w * 0.5 + np.cos(rad) * w * 0.40, h * 0.5 + np.sin(rad) * h * 0.40),
            )
    elif kind == "open":
        p.drawRoundedRect(QRectF(2.5, 4.0, w - 5, h - 6.5), 2.5, 2.5)
        p.drawLine(QPointF(2.5, 7.0), QPointF(w - 2.5, 7.0))
    elif kind == "undo":
        p.drawArc(QRectF(4.0, 5.0, w - 7.5, h - 8.5), 0 * 16, 195 * 16)
        p.drawLine(QPointF(4.0, 9.0), QPointF(2.2, 6.5))
        p.drawLine(QPointF(4.0, 9.0), QPointF(6.8, 7.2))
    elif kind == "redo":
        p.drawArc(QRectF(3.5, 5.0, w - 7.5, h - 8.5), -15 * 16, 195 * 16)
        p.drawLine(QPointF(w - 4.0, 9.0), QPointF(w - 2.2, 6.5))
        p.drawLine(QPointF(w - 4.0, 9.0), QPointF(w - 6.8, 7.2))
    elif kind == "split":
        p.drawRoundedRect(QRectF(2.5, 3.0, w - 5, h - 6), 2.5, 2.5)
        p.drawLine(QPointF(w * 0.5, 2.0), QPointF(w * 0.5, h - 2.0))
    elif kind == "eye":
        path = QPainterPath()
        path.moveTo(2.0, h * 0.5)
        path.quadTo(w * 0.5, 2.5, w - 2.0, h * 0.5)
        path.quadTo(w * 0.5, h - 2.5, 2.0, h * 0.5)
        p.drawPath(path)
        p.drawEllipse(QPointF(w * 0.5, h * 0.5), 2.1, 2.1)
    elif kind == "brush":
        p.drawLine(QPointF(4.0, h - 4.0), QPointF(w - 4.0, 4.0))
        p.drawEllipse(QPointF(w - 4.5, 4.5), 2.3, 2.3)
    elif kind == "crop":
        p.drawLine(QPointF(5.0, 2.0), QPointF(5.0, h - 5.0))
        p.drawLine(QPointF(5.0, h - 5.0), QPointF(w - 2.0, h - 5.0))
        p.drawLine(QPointF(2.0, 5.0), QPointF(w - 5.0, 5.0))
        p.drawLine(QPointF(w - 5.0, 5.0), QPointF(w - 5.0, h - 2.0))
    elif kind == "paste":
        p.drawRoundedRect(QRectF(4.0, 4.5, w - 8.0, h - 6.5), 2.0, 2.0)
        p.drawRoundedRect(QRectF(w * 0.34, 2.2, w * 0.32, 3.2), 1.2, 1.2)
    elif kind == "copy":
        p.drawRoundedRect(QRectF(5.5, 5.5, w - 8.0, h - 8.0), 2.0, 2.0)
        p.drawLine(QPointF(3.0, h - 5.5), QPointF(3.0, 3.0))
        p.drawLine(QPointF(3.0, 3.0), QPointF(w - 5.5, 3.0))
    elif kind == "shuffle":
        p.drawLine(QPointF(2.5, h * 0.32), QPointF(w * 0.45, h * 0.32))
        p.drawLine(QPointF(w * 0.45, h * 0.32), QPointF(w * 0.65, h * 0.68))
        p.drawLine(QPointF(w * 0.65, h * 0.68), QPointF(w - 2.5, h * 0.68))
        p.drawLine(QPointF(2.5, h * 0.68), QPointF(w * 0.45, h * 0.68))
        p.drawLine(QPointF(w * 0.45, h * 0.68), QPointF(w * 0.65, h * 0.32))
        p.drawLine(QPointF(w * 0.65, h * 0.32), QPointF(w - 2.5, h * 0.32))

    p.end()
    return QIcon(pix)


def create_swatch_icon(c1: str, c2: str, size: int = 16) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    grad = QLinearGradient(0, 0, size, size)
    grad.setColorAt(0.0, QColor(c1))
    grad.setColorAt(1.0, QColor(c2))
    p.setBrush(QBrush(grad))
    p.setPen(QPen(QColor("#64748b"), 1.2))
    p.drawRoundedRect(1, 1, size - 2, size - 2, 4, 4)
    p.end()
    return QIcon(pix)


def detect_hardware():
    ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    gpu_name = "Integrated / CPU"
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        out = subprocess.check_output(
            ["wmic", "path", "win32_VideoController", "get", "Name"],
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        gpus = [line.strip() for line in out.splitlines() if line.strip() and "Name" not in line]
        if gpus:
            gpu_name = " + ".join(gpus)
    except Exception:
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
                text=True,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
            )
            gpus = [line.strip() for line in out.splitlines() if line.strip()]
            if gpus:
                gpu_name = " + ".join(gpus)
        except Exception:
            pass
    return ram_gb, gpu_name


def _is_valid_role_candidate(path: Path, role: str) -> bool:
    if not path.is_file() or path.stat().st_size <= 10240:
        return False
    ext = path.suffix.lower()
    if ext == ".safetensors":
        try:
            fsize = path.stat().st_size
            with open(path, "rb") as f:
                raw_len = f.read(8)
                if len(raw_len) < 8:
                    return False
                header_len = struct.unpack("<Q", raw_len)[0]
                if header_len == 0 or header_len > 100_000_000 or (8 + header_len) > fsize:
                    return False
                header_json = json.loads(f.read(header_len).decode("utf-8"))
                return isinstance(header_json, dict) and len(header_json) > 0
        except Exception:
            return False
    if ext == ".gguf":
        arch, metadata_valid = _read_gguf_architecture_info(path)
        if not metadata_valid:
            return False
        # Some stable-diffusion.cpp diffusion GGUFs have a valid GGUF metadata
        # section but intentionally omit general.architecture. Accept those for
        # diffusion roles, while still rejecting known text-LLM architectures.
        if role == "diffusion" and arch in LLM_ONLY_ARCHITECTURES:
            return False
        # Text encoder GGUFs must positively identify as a supported LLM.
        if role == "llm" and arch not in LLM_ONLY_ARCHITECTURES:
            return False
    return True


def model_storage_dir(model_info: dict) -> Path:
    """Return an isolated directory for one model and its Hugging Face local cache."""
    model_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(model_info.get("id", "unknown-model")))
    return MODELS_DIR / model_id


def _find_matching_local_file(
    role: str,
    expected_filename: str,
    match_tokens: list[str],
    model_dir: Path,
) -> Path | None:
    # Prefer the exact repository-relative path. This preserves split_files/... layouts.
    exact = model_dir / expected_filename
    if _is_valid_role_candidate(exact, role):
        return exact

    # Search only inside this model's directory. Never borrow a same-named component
    # (especially Qwen text encoders) from another model's install/cache.
    if not model_dir.exists():
        return None
    expected_name = Path(expected_filename).name.lower()
    candidates = []
    for path in model_dir.rglob("*"):
        if not _is_valid_role_candidate(path, role):
            continue
        if path.name.lower() == expected_name:
            candidates.append(path)
    if candidates:
        return max(candidates, key=lambda p: p.stat().st_size)

    tokens = [token.lower() for token in match_tokens if token]
    if tokens:
        token_matches = []
        for path in model_dir.rglob("*"):
            if _is_valid_role_candidate(path, role):
                low = path.name.lower()
                if all(token in low for token in tokens):
                    token_matches.append(path)
        # Never choose the first local quantization variant by filesystem order.
        if len(token_matches) == 1:
            return token_matches[0]
    return None


def shared_component_path(item: dict) -> Path:
    """Stable location for model components explicitly shared by multiple models."""
    key = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(item.get("shared_key", "shared")))
    return MODELS_DIR / "_shared" / key / Path(item["filename"]).name


def _find_legacy_shared_component(item: dict, role: str) -> Path | None:
    """Reuse a valid component from older per-model installs before downloading again."""
    for model in MODELS_CATALOG:
        model_dir = model_storage_dir(model)
        candidate = model_dir / item["filename"]
        if _is_valid_role_candidate(candidate, role):
            return candidate
        if model_dir.is_dir():
            try:
                for found in model_dir.rglob(Path(item["filename"]).name):
                    if _is_valid_role_candidate(found, role):
                        return found
            except OSError:
                continue
    return None


def get_model_paths(model_info: dict) -> dict:
    model_dir = model_storage_dir(model_info)
    paths = {}
    for item in model_info.get("files", []):
        role = item["role"]
        if item.get("shared_key"):
            shared_path = shared_component_path(item)
            matched = shared_path if _is_valid_role_candidate(shared_path, role) else _find_legacy_shared_component(item, role)
            paths[role] = matched if matched is not None else shared_path
            continue
        local_relative = item.get("local_filename", item["filename"])
        local_tokens = [] if item.get("local_filename") else item.get("match_tokens", [])
        matched = _find_matching_local_file(
            role, local_relative, local_tokens, model_dir
        )
        paths[role] = matched if matched is not None else (model_dir / local_relative)
    return paths


def get_model_install_status(model_info: dict) -> tuple[bool, list[str]]:
    files = model_info.get("files", [])
    if not files:
        return True, []
    paths = get_model_paths(model_info)
    missing = []
    for f in files:
        role = f["role"]
        p = paths[role]
        if not _is_valid_role_candidate(p, role):
            missing.append(Path(f.get("local_filename", f["filename"])).name)
    return (len(missing) == 0), missing


def is_model_installed(model_info: dict) -> bool:
    ok, _ = get_model_install_status(model_info)
    return ok


def _resolve_model_path(relative_subpath: str) -> str:
    """Resolve model paths reliably across MODELS_DIR, packaged BASE_DIR, and CWD."""
    filename = Path(relative_subpath).name
    for base in (MODELS_DIR, BASE_DIR / "models", BASE_DIR):
        candidate = base / filename
        if candidate.is_file():
            return str(candidate)
    cwd_candidate = Path.cwd() / relative_subpath
    if cwd_candidate.is_file():
        return str(cwd_candidate)
    return str(MODELS_DIR / filename)


def _guided_alpha_refine(rgb_np: np.ndarray, alpha_f32: np.ndarray, radius: int = 4, eps: float = 1e-3) -> np.ndarray:
    """Edge-preserving guided filter using grayscale luminance to sharpen 320x320 upsampled mattes."""
    guide = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    p = np.clip(alpha_f32.astype(np.float32), 0.0, 1.0)
    ksize = (2 * radius + 1, 2 * radius + 1)

    mean_I = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
    mean_Ip = cv2.boxFilter(guide * p, cv2.CV_32F, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    refined = mean_a * guide + mean_b
    return np.clip(refined, 0.0, 1.0)


def _decontaminate_foreground_colors(rgb_np: np.ndarray, alpha_f32: np.ndarray) -> np.ndarray:
    """
    Eliminate background color halo bleed on semi-transparent boundary pixels
    by propagating nearby high-confidence foreground colors outward into the transition band.
    """
    fg_sure = (alpha_f32 >= 0.88).astype(np.uint8)
    edge_band = (alpha_f32 > 0.02) & (alpha_f32 < 0.88)
    if not np.any(fg_sure) or not np.any(edge_band):
        return rgb_np

    fg_only = rgb_np.copy()
    fg_only[fg_sure == 0] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dilated_rgb = cv2.dilate(fg_only, kernel, iterations=2)
    dilated_mask = cv2.dilate(fg_sure, kernel, iterations=2)

    valid_fill = edge_band & (dilated_mask > 0)
    out_rgb = rgb_np.copy()
    blend_weight = np.clip((0.88 - alpha_f32[valid_fill]) / 0.88, 0.0, 0.85)[:, None]
    out_rgb[valid_fill] = np.clip(
        rgb_np[valid_fill].astype(np.float32) * (1.0 - blend_weight)
        + dilated_rgb[valid_fill].astype(np.float32) * blend_weight,
        0,
        255,
    ).astype(np.uint8)
    return out_rgb


class U2NetPOnnxSegmenter:
    """Thread-safe singleton wrapper around OpenCV DNN for models/u2netp.onnx."""

    INPUT_SIZE = (320, 320)
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_rel_path: str = os.path.join("models", "u2netp.onnx")):
        self.model_rel_path = model_rel_path
        self.model_path = _resolve_model_path(model_rel_path)
        self._net = None
        self._lock = threading.Lock()
        self._load_error: str | None = None

    def _refresh_model_path(self) -> str:
        resolved = _resolve_model_path(self.model_rel_path)
        if resolved != self.model_path:
            self.model_path = resolved
            self._net = None
            self._load_error = None
        return self.model_path

    def is_available(self) -> bool:
        path = self._refresh_model_path()
        return os.path.isfile(path) and self._load_error is None

    def _ensure_loaded(self):
        self._refresh_model_path()
        if self._net is not None:
            return self._net
        with self._lock:
            if self._net is not None:
                return self._net
            if not os.path.isfile(self.model_path):
                self._load_error = f"Model not found: {self.model_path}"
                raise FileNotFoundError(self._load_error)
            # Load the resolved ONNX model and let OpenCV select its default
            # inference engine. OpenCV 5's new graph engine is CPU-native; calling
            # setPreferableTarget(DNN_TARGET_CPU) can emit a misleading warning on
            # CPU-only builds even though inference remains valid.
            net = cv2.dnn.readNetFromONNX(self.model_path)
            self._net = net
            return self._net

    def predict_alpha(self, rgb_np: np.ndarray) -> np.ndarray:
        """
        Run U2-NetP ONNX forward pass and return a refined float32 alpha matte in [0.0, 1.0]
        matching the input image's (H, W).
        """
        orig_h, orig_w = rgb_np.shape[:2]
        net = self._ensure_loaded()

        resized = cv2.resize(rgb_np, self.INPUT_SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        normalized = (resized - self.MEAN) / self.STD
        blob = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None, :, :, :], dtype=np.float32)

        with self._lock:
            net.setInput(blob)
            out_names = net.getUnconnectedOutLayersNames()
            if out_names:
                pred = net.forward(out_names[0])
            else:
                pred = net.forward()

        saliency = np.squeeze(pred).astype(np.float32)
        if saliency.ndim == 3:
            saliency = saliency[0]

        s_min, s_max = float(saliency.min()), float(saliency.max())
        if s_max - s_min > 1e-8:
            saliency = (saliency - s_min) / (s_max - s_min)
        else:
            saliency = np.zeros(self.INPUT_SIZE, dtype=np.float32)

        alpha_up = cv2.resize(saliency, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        alpha_up = np.clip(alpha_up, 0.0, 1.0)

        radius = max(3, min(8, int(round(min(orig_h, orig_w) / 220.0))))
        alpha_refined = _guided_alpha_refine(rgb_np, alpha_up, radius=radius, eps=8e-4)

        alpha_refined = np.clip((alpha_refined - 0.06) / 0.88, 0.0, 1.0)
        return alpha_refined.astype(np.float32)


class SegmentationEngine:
    """
    Modular background segmentation facade.
    Primary backend: U2-NetP ONNX (models/u2netp.onnx).
    Fallback backend: GrabCut (only if ONNX model file is missing).
    """

    def __init__(self):
        self.u2netp = U2NetPOnnxSegmenter()
        self.last_backend_used = "uninitialized"

    def segment_rgba(
        self,
        image_input: str | os.PathLike | Image.Image | np.ndarray,
        scribble_mask: np.ndarray | None = None,
        decontaminate_edges: bool = True,
    ) -> tuple[Image.Image, Image.Image]:
        if isinstance(image_input, (str, os.PathLike)):
            with Image.open(image_input) as opened:
                rgb_img = opened.convert("RGB")
        elif isinstance(image_input, np.ndarray):
            rgb_img = Image.fromarray(image_input).convert("RGB")
        else:
            rgb_img = image_input.convert("RGB")

        rgb_np = np.asarray(rgb_img, dtype=np.uint8)
        h, w = rgb_np.shape[:2]

        alpha_f32: np.ndarray | None = None

        if self.u2netp.is_available():
            try:
                alpha_f32 = self.u2netp.predict_alpha(rgb_np)
                self.last_backend_used = "u2netp_onnx"
            except Exception as exc:
                self.u2netp._load_error = str(exc)
                alpha_f32 = None

        if alpha_f32 is None:
            self.last_backend_used = "grabcut_fallback"
            gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
            margin_y, margin_x = max(8, h // 10), max(8, w // 10)
            gc_mask[margin_y : h - margin_y, margin_x : w - margin_x] = cv2.GC_PR_FGD
            cy, cx = h // 2, w // 2
            gc_mask[max(0, cy - h // 6) : min(h, cy + h // 6), max(0, cx - w // 6) : min(w, cx + w // 6)] = cv2.GC_FGD

            if scribble_mask is not None:
                sm = cv2.resize(scribble_mask, (w, h), interpolation=cv2.INTER_NEAREST) if scribble_mask.shape[:2] != (h, w) else scribble_mask
                gc_mask[(sm > 200) | (sm == 1)] = cv2.GC_FGD
                gc_mask[(sm < 55) | (sm == 2)] = cv2.GC_BGD

            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            bgr_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
            cv2.grabCut(bgr_np, gc_mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
            raw_fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
            alpha_f32 = _guided_alpha_refine(rgb_np, raw_fg, radius=4, eps=1e-3)

        # Apply Smart Keep (>235), Simple Keep (200..235), Smart Remove (<20), Simple Remove (20..55)
        if scribble_mask is not None:
            sm_full = cv2.resize(scribble_mask, (w, h), interpolation=cv2.INTER_NEAREST) if scribble_mask.shape[:2] != (h, w) else scribble_mask

            smart_only = np.full_like(sm_full, 128)
            smart_only[sm_full > 235] = 255
            smart_only[sm_full < 20] = 0
            if np.any(smart_only != 128):
                work_max = 384
                scale = min(work_max / float(max(h, w)), 1.0)
                sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
                small_bgr = cv2.cvtColor(cv2.resize(rgb_np, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
                small_sm = cv2.resize(smart_only, (sw, sh), interpolation=cv2.INTER_NEAREST)
                keep_small, erase_small = _grow_connected_brush_regions(small_bgr, small_sm)
                keep_mask = cv2.GaussianBlur(cv2.resize(keep_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32), (0, 0), 1.5)
                erase_mask = cv2.GaussianBlur(cv2.resize(erase_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32), (0, 0), 1.5)
                alpha_f32 = np.maximum(alpha_f32, keep_mask) * (1.0 - erase_mask)

            simple_keep = ((sm_full >= 200) & (sm_full <= 235)).astype(np.float32)
            simple_erase = ((sm_full >= 20) & (sm_full <= 55)).astype(np.float32)
            if np.any(simple_keep > 0):
                alpha_f32 = np.maximum(alpha_f32, cv2.GaussianBlur(simple_keep, (0, 0), 1.0))
            if np.any(simple_erase > 0):
                alpha_f32 = alpha_f32 * (1.0 - cv2.GaussianBlur(simple_erase, (0, 0), 1.0))

        alpha_f32 = np.clip(alpha_f32, 0.0, 1.0)
        clean_rgb = _decontaminate_foreground_colors(rgb_np, alpha_f32) if decontaminate_edges else rgb_np
        alpha_u8 = np.rint(alpha_f32 * 255.0).astype(np.uint8)

        rgba_np = np.dstack([clean_rgb, alpha_u8])
        return Image.fromarray(rgba_np, mode="RGBA"), Image.fromarray(alpha_u8, mode="L")


SEGMENTATION_ENGINE = SegmentationEngine()


def _grow_connected_brush_regions(small_bgr: np.ndarray, small_scribble: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sh, sw = small_bgr.shape[:2]
    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
    keep_region = (small_scribble > 200).astype(np.uint8)
    erase_region = (small_scribble < 55).astype(np.uint8)

    def expand_seed_mask(seed_bin: np.ndarray) -> np.ndarray:
        if not np.any(seed_bin):
            return seed_bin
        expanded = seed_bin.copy()
        num_labels, labels, _stats, _centroids = cv2.connectedComponentsWithStats(seed_bin)
        ff_mask = np.zeros((sh + 2, sw + 2), dtype=np.uint8)
        for lbl_idx in range(1, num_labels):
            ys, xs = np.where(labels == lbl_idx)
            if len(xs) == 0:
                continue
            step = max(1, len(xs) // 6)
            for k in range(0, len(xs), step):
                sx, sy = int(xs[k]), int(ys[k])
                ff_mask.fill(0)
                cv2.floodFill(
                    lab,
                    ff_mask,
                    (sx, sy),
                    newVal=(0, 0, 0),
                    loDiff=(14, 12, 12),
                    upDiff=(14, 12, 12),
                    flags=4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE,
                )
                grown = (ff_mask[1:-1, 1:-1] > 0).astype(np.uint8)
                if np.sum(grown) < (sh * sw * 0.65):
                    expanded = np.maximum(expanded, grown)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        expanded = cv2.morphologyEx(expanded, cv2.MORPH_CLOSE, kernel)
        return expanded

    keep_expanded = expand_seed_mask(keep_region)
    erase_expanded = expand_seed_mask(erase_region)
    keep_expanded[erase_region > 0] = 0
    erase_expanded[keep_region > 0] = 0
    return keep_expanded, erase_expanded


def extract_accurate_subject_alpha(
    image_input: str | os.PathLike | Image.Image | np.ndarray,
    scribble_mask: np.ndarray | None = None,
) -> Image.Image:
    """Unified entry point used by EditWorker; returns PIL 'L' subject alpha mask."""
    _rgba_img, alpha_pil = SEGMENTATION_ENGINE.segment_rgba(
        image_input, scribble_mask=scribble_mask, decontaminate_edges=True
    )
    return alpha_pil

def apply_portrait_lens_blur(orig_rgba: Image.Image, subject_alpha: Image.Image) -> Image.Image:
    """
    Smooth optical lens blur with feathered transition boundary and subtle bokeh highlight bloom,
    avoiding harsh cutoff rings around the subject.
    """
    rgb_np = np.asarray(orig_rgba.convert("RGB"), dtype=np.float32)
    h, w = rgb_np.shape[:2]

    alpha_f = np.asarray(subject_alpha, dtype=np.float32) / 255.0
    feather_k = max(11, (min(w, h) // 36) | 1)
    soft_matte = cv2.GaussianBlur(alpha_f, (feather_k, feather_k), 0)
    core = np.clip((alpha_f - 0.85) / 0.15, 0.0, 1.0)
    matte = np.clip(np.maximum(soft_matte, core * 0.96), 0.0, 1.0)[..., None]

    blur_k = max(15, (min(w, h) // 22) | 1)
    defocused = cv2.GaussianBlur(rgb_np, (blur_k, blur_k), 0)
    lum = (0.299 * defocused[..., 0] + 0.587 * defocused[..., 1] + 0.114 * defocused[..., 2]) / 255.0
    bokeh_glow = np.clip((lum - 0.72) * 3.2, 0.0, 1.0)[..., None]
    defocused = np.clip(defocused + defocused * bokeh_glow * 0.22, 0, 255)

    blended = rgb_np * matte + defocused * (1.0 - matte)
    out = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    if orig_rgba.mode == "RGBA":
        out.putalpha(orig_rgba.split()[3])
    return out


def upscale_2x_super_detail(orig_rgba: Image.Image) -> Image.Image:
    """
    Real-time 2x detail-preserving super-resolution:
    1) Edge-preserving bilateral denoise so source compression artifacts aren't enlarged.
    2) High-precision 2x Lanczos upsampling.
    3) Sobel edge-guided high-pass detail reconstruction (sharpens edges without haloing smooth skin).
    4) Subtle LAB luminance micro-contrast boost.
    """
    has_alpha = orig_rgba.mode == "RGBA"
    alpha_band = orig_rgba.split()[3] if has_alpha else None
    w, h = orig_rgba.size
    new_w, new_h = w * 2, h * 2

    bgr = cv2.cvtColor(np.asarray(orig_rgba.convert("RGB")), cv2.COLOR_RGB2BGR)
    clean_bgr = cv2.bilateralFilter(bgr, d=5, sigmaColor=24, sigmaSpace=5)
    up_bgr = cv2.resize(clean_bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    gray = cv2.cvtColor(up_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.clip(np.sqrt(gx * gx + gy * gy) * 2.4, 0.0, 1.0)[..., None]

    smooth_up = cv2.GaussianBlur(up_bgr.astype(np.float32), (0, 0), sigmaX=1.35)
    high_pass = up_bgr.astype(np.float32) - smooth_up
    gain = 0.35 + 1.15 * edge_mag
    crisp_bgr = np.clip(up_bgr.astype(np.float32) + high_pass * gain, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(crisp_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.35, tileGridSize=(8, 8))
    l_enh = cv2.addWeighted(l_ch, 0.72, clahe.apply(l_ch), 0.28, 0)
    final_bgr = cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    out_rgb = Image.fromarray(cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB), mode="RGB")
    if has_alpha and alpha_band is not None:
        up_alpha = alpha_band.resize((new_w, new_h), Image.Resampling.LANCZOS)
        out = out_rgb.convert("RGBA")
        out.putalpha(up_alpha)
        return out
    return out_rgb.convert("RGBA")


def expand_transparent_canvas(img: Image.Image, crop_box: tuple[int, int, int, int], fill_transparent: bool) -> Image.Image:
    """Expand/crop while preserving source pixels; use edge continuation for transparent margins.

    This is a deterministic local content-aware fallback, not diffusion outpainting. It avoids
    the previous large blurred patch. For genuinely semantic scene continuation a dedicated
    inpainting diffusion model is required.
    """
    left, top, right, bottom = crop_box
    new_w, new_h = max(16, right - left), max(16, bottom - top)
    src = img.convert("RGBA")
    canvas = Image.new("RGBA", (new_w, new_h), (0, 0, 0, 0))
    canvas.alpha_composite(src, (-left, -top))
    if not fill_transparent:
        return canvas

    rgba = np.asarray(canvas, dtype=np.uint8).copy()
    alpha = rgba[..., 3]
    hole = (alpha < 250).astype(np.uint8)
    if not np.any(hole):
        return canvas
    rgb = rgba[..., :3]
    # Mirror-pad the original image into the new canvas. Reflection preserves local
    # edge texture and gradients much better than a blurred solid patch.
    source_rgb = np.asarray(src.convert("RGB"), dtype=np.uint8)
    h0, w0 = source_rgb.shape[:2]
    y_coords = np.arange(new_h, dtype=np.int32) + int(top)
    x_coords = np.arange(new_w, dtype=np.int32) + int(left)
    y_reflect = np.where(y_coords < 0, -y_coords - 1,
                         np.where(y_coords >= h0, 2 * h0 - y_coords - 1, y_coords))
    x_reflect = np.where(x_coords < 0, -x_coords - 1,
                         np.where(x_coords >= w0, 2 * w0 - x_coords - 1, x_coords))
    y_reflect = np.clip(y_reflect, 0, h0 - 1)
    x_reflect = np.clip(x_reflect, 0, w0 - 1)
    reflected = source_rgb[y_reflect[:, None], x_reflect[None, :]]
    rgb[hole > 0] = reflected[hole > 0]

    # Smooth the join with a narrow distance-based transition; keep original pixels exact.
    valid = (alpha >= 250).astype(np.uint8)
    dist = cv2.distanceTransform(hole, cv2.DIST_L2, 5)
    blend = np.clip(dist / 28.0, 0.0, 1.0)[..., None]
    extended = cv2.GaussianBlur(rgb, (0, 0), 1.2)
    rgb = np.where(valid[..., None] > 0, np.asarray(canvas.convert("RGB")),
                   (rgb.astype(np.float32) * (1.0 - blend) + extended.astype(np.float32) * blend).clip(0,255).astype(np.uint8))
    out = np.dstack([rgb, np.full((new_h, new_w), 255, dtype=np.uint8)])
    return Image.fromarray(out, "RGBA")


def apply_color_filter(rgb: Image.Image, filter_name: str, intensity: float = 1.0) -> Image.Image:
    base_rgb = rgb.convert("RGB")
    alpha_blend = float(np.clip(intensity, 0.0, 1.0))
    if not filter_name or filter_name in ("Original", "None (Original)") or alpha_blend <= 0.005:
        return base_rgb

    arr = np.asarray(base_rgb, dtype=np.float32)

    if filter_name == "35mm Grain":
        arr = arr * 0.94 + 10.0
        arr[..., 0] *= 1.08
        arr[..., 1] *= 1.02
        arr[..., 2] *= 0.91
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 7.0, size=(arr.shape[0], arr.shape[1], 1)).astype(np.float32)
        arr = arr + noise
    elif filter_name == "Kodak Portra":
        arr = arr * 0.94 + 10.0
        arr[..., 0] *= 1.08
        arr[..., 1] *= 1.02
        arr[..., 2] *= 0.91
    elif filter_name == "Fuji Velvia":
        rgb_enh = ImageEnhance.Color(base_rgb).enhance(1.42)
        rgb_enh = ImageEnhance.Contrast(rgb_enh).enhance(1.18)
        arr = np.asarray(rgb_enh, dtype=np.float32)
        arr[..., 2] *= 1.06
    elif filter_name == "Cinestill 800T":
        lum = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0
        sh = np.clip((0.55 - lum) * 1.8, 0.0, 1.0)
        hi = np.clip((lum - 0.65) * 2.5, 0.0, 1.0)
        arr[..., 0] = arr[..., 0] * 0.94 + hi * 26.0
        arr[..., 1] = arr[..., 1] * 1.02 + sh * 10.0
        arr[..., 2] = arr[..., 2] * 1.14 + sh * 24.0
    elif filter_name == "Teal & Orange":
        lum = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0
        hi = np.clip((lum - 0.45) * 1.8, 0.0, 1.0)
        sh = np.clip((0.55 - lum) * 1.8, 0.0, 1.0)
        arr[..., 0] += hi * 28.0 - sh * 20.0
        arr[..., 1] += sh * 10.0
        arr[..., 2] += sh * 30.0 - hi * 24.0
    elif filter_name == "Golden Hour":
        arr[..., 0] = arr[..., 0] * 1.16 + 10.0
        arr[..., 1] = arr[..., 1] * 1.05 + 4.0
        arr[..., 2] = arr[..., 2] * 0.80
    elif filter_name == "Moody Matte":
        rgb_enh = ImageEnhance.Color(base_rgb).enhance(0.76)
        arr = np.asarray(rgb_enh, dtype=np.float32) * 0.86 + 18.0
        arr[..., 0] *= 0.97
        arr[..., 2] *= 1.05
    elif filter_name == "Nordic Matte":
        rgb_enh = ImageEnhance.Color(base_rgb).enhance(0.72)
        arr = np.asarray(rgb_enh, dtype=np.float32) * 0.88 + 22.0
        arr[..., 2] *= 1.09
    elif filter_name == "Cyber Tokyo":
        arr[..., 0] *= 1.10
        arr[..., 1] *= 0.88
        arr[..., 2] = arr[..., 2] * 1.24 + 14.0
    elif filter_name == "Pastel Dream":
        rgb_enh = ImageEnhance.Color(base_rgb).enhance(0.84)
        arr = np.asarray(rgb_enh, dtype=np.float32) * 0.90 + 24.0
        arr[..., 0] *= 1.06
        arr[..., 2] *= 1.05
    elif filter_name == "Emerald Forest":
        arr[..., 0] *= 0.90
        arr[..., 1] = arr[..., 1] * 1.12 + 5.0
        arr[..., 2] *= 0.88
    elif filter_name == "Warm Fade":
        arr = arr * 0.89 + 20.0
        arr[..., 0] *= 1.09
        arr[..., 1] *= 1.03
        arr[..., 2] *= 0.86
    elif filter_name == "Vintage Sepia":
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        sr = 0.393 * r + 0.769 * g + 0.189 * b
        sg = 0.349 * r + 0.686 * g + 0.168 * b
        sb = 0.272 * r + 0.534 * g + 0.131 * b
        arr = np.stack([sr, sg, sb], axis=-1) * 0.94 + 8.0
    elif filter_name == "Noir B&W":
        lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        lum = ((lum - 128.0) * 1.30) + 122.0
        arr = np.stack([lum, lum, lum], axis=-1)
    elif filter_name == "Silver Halide":
        lum = 0.22 * arr[..., 0] + 0.64 * arr[..., 1] + 0.14 * arr[..., 2]
        lum = ((lum - 128.0) * 1.52) + 128.0
        arr = np.stack([lum, lum, lum], axis=-1)

    elif filter_name == "Arctic Clean":
        arr[..., 0] *= 0.94
        arr[..., 1] *= 1.01
        arr[..., 2] = arr[..., 2] * 1.10 + 5
    elif filter_name == "Soft Cream":
        arr = arr * 0.91 + 18
        arr[..., 0] *= 1.05
        arr[..., 2] *= 0.94
    elif filter_name == "Olive Film":
        arr[..., 0] *= 1.02
        arr[..., 1] = arr[..., 1] * 1.08 + 4
        arr[..., 2] *= 0.88
    elif filter_name == "Muted Editorial":
        arr = np.asarray(ImageEnhance.Color(base_rgb).enhance(0.62), dtype=np.float32)
        arr = arr * 0.93 + 12
    elif filter_name == "Cinematic Teal":
        arr[..., 0] *= 0.90
        arr[..., 1] = arr[..., 1] * 1.04 + 3
        arr[..., 2] = arr[..., 2] * 1.16 + 8
    elif filter_name == "Deep Blue":
        arr[..., 0] *= 0.86
        arr[..., 1] *= 0.96
        arr[..., 2] = arr[..., 2] * 1.20 + 8
    elif filter_name == "Rose Gold":
        arr[..., 0] = arr[..., 0] * 1.12 + 8
        arr[..., 1] *= 1.01
        arr[..., 2] *= 0.96
    elif filter_name == "Lavender Haze":
        arr[..., 0] = arr[..., 0] * 1.04 + 8
        arr[..., 1] *= 0.97
        arr[..., 2] = arr[..., 2] * 1.12 + 9
    elif filter_name == "Peach Glow":
        arr[..., 0] = arr[..., 0] * 1.10 + 8
        arr[..., 1] = arr[..., 1] * 1.03 + 3
        arr[..., 2] *= 0.91
    elif filter_name == "Summer Film":
        arr = arr * 0.96 + 5
        arr[..., 0] *= 1.06
        arr[..., 1] *= 1.04
        arr[..., 2] *= 0.95
    elif filter_name == "Rainy Day":
        arr = np.asarray(ImageEnhance.Color(base_rgb).enhance(0.72), dtype=np.float32)
        arr[..., 0] *= 0.93
        arr[..., 2] = arr[..., 2] * 1.08 + 6
    elif filter_name == "Classic Chrome":
        arr = np.asarray(ImageEnhance.Color(base_rgb).enhance(0.78), dtype=np.float32)
        arr = arr * 0.96 + 5
        arr[..., 1] *= 1.02
    elif filter_name == "Faded Polaroid":
        arr = arr * 0.84 + 28
        arr[..., 0] *= 1.05
        arr[..., 2] *= 0.96
    elif filter_name == "High-Key":
        arr = arr * 1.12 + 18
        arr = np.asarray(ImageEnhance.Contrast(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))).enhance(0.92), dtype=np.float32)
    elif filter_name == "Low-Key":
        arr = arr * 0.78
        arr = np.asarray(ImageEnhance.Contrast(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))).enhance(1.18), dtype=np.float32)
    elif filter_name == "Bleach Bypass":
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        arr = arr * 0.55 + gray[..., None] * 0.45
        arr = (arr - 128) * 1.28 + 128
    elif filter_name == "Cross Process":
        arr[..., 0] = np.sqrt(np.clip(arr[..., 0], 0, 255) / 255.0) * 255
        arr[..., 1] = (arr[..., 1] / 255.0) ** 1.12 * 255
        arr[..., 2] = (arr[..., 2] / 255.0) ** 0.88 * 255
    elif filter_name == "Infrared":
        lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        arr = np.stack([lum * 1.05, lum * 0.98, lum * 0.90], axis=-1)
    elif filter_name == "Dreamy Soft":
        soft = cv2.GaussianBlur(arr, (0, 0), 2.0)
        arr = arr * 0.72 + soft * 0.28
        arr = arr * 1.04 + 7
    elif filter_name == "Urban Grit":
        arr = np.asarray(ImageEnhance.Color(base_rgb).enhance(0.78), dtype=np.float32)
        arr = (arr - 118) * 1.24 + 118
    elif filter_name == "Copper Cinema":
        arr[..., 0] = arr[..., 0] * 1.12 + 7
        arr[..., 1] = arr[..., 1] * 1.02 + 2
        arr[..., 2] *= 0.88
    elif filter_name == "Desert Sand":
        arr[..., 0] = arr[..., 0] * 1.10 + 9
        arr[..., 1] = arr[..., 1] * 1.05 + 4
        arr[..., 2] *= 0.84
    elif filter_name == "Midnight Mono":
        lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        lum = np.clip((lum - 92) * 1.35 + 92, 0, 255)
        arr = np.stack([lum * 0.92, lum * 0.98, lum * 1.10], axis=-1)

    filtered_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    if alpha_blend >= 0.995:
        return filtered_img
    return Image.blend(base_rgb, filtered_img, alpha_blend)


def apply_tone_adjustments(
    img: Image.Image,
    exposure: float = 0.0,
    contrast: float = 0.0,
    highlights: float = 0.0,
    shadows: float = 0.0,
    whites: float = 0.0,
    blacks: float = 0.0,
    warmth: float = 0.0,
    tint: float = 0.0,
    vibrance: float = 0.0,
    saturation: float = 0.0,
    clarity: float = 0.0,
    sharpness: float = 0.0,
    vignette: float = 0.0,
    filter_name: str = "Original",
    filter_intensity: float = 1.0,
) -> Image.Image:
    has_alpha = img.mode == "RGBA"
    alpha_band = img.split()[3] if has_alpha else None
    rgb = apply_color_filter(img.convert("RGB"), filter_name, intensity=filter_intensity)

    if abs(exposure) > 0.01:
        rgb = ImageEnhance.Brightness(rgb).enhance(1.0 + exposure * 0.45)
    if abs(contrast) > 0.01:
        rgb = ImageEnhance.Contrast(rgb).enhance(1.0 + contrast * 0.45)
    if abs(saturation) > 0.01:
        rgb = ImageEnhance.Color(rgb).enhance(1.0 + saturation * 0.70)
    if abs(sharpness) > 0.01:
        factor = 1.0 + sharpness * 1.35 if sharpness > 0 else max(0.1, 1.0 + sharpness * 0.85)
        rgb = ImageEnhance.Sharpness(rgb).enhance(factor)
    if abs(clarity) > 0.01 and clarity > 0:
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=2.2, percent=int(clarity * 95), threshold=4))

    arr = np.asarray(rgb, dtype=np.float32)

    if abs(vibrance) > 0.01:
        mx = np.max(arr, axis=-1, keepdims=True)
        mn = np.min(arr, axis=-1, keepdims=True)
        sat_est = (mx - mn) / 255.0
        lum_px = np.mean(arr, axis=-1, keepdims=True)
        boost = (1.0 - sat_est) * (vibrance * 0.75)
        arr = lum_px + (arr - lum_px) * (1.0 + boost)

    if any(abs(v) > 0.01 for v in (highlights, shadows, whites, blacks)):
        lum = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0
        if abs(highlights) > 0.01:
            arr += np.clip((lum - 0.50) * 2.0, 0.0, 1.0)[..., None] * (highlights * 55.0)
        if abs(shadows) > 0.01:
            arr += np.clip((0.50 - lum) * 2.0, 0.0, 1.0)[..., None] * (shadows * 55.0)
        if abs(whites) > 0.01:
            arr += np.clip((lum - 0.75) * 4.0, 0.0, 1.0)[..., None] * (whites * 50.0)
        if abs(blacks) > 0.01:
            arr += np.clip((0.25 - lum) * 4.0, 0.0, 1.0)[..., None] * (blacks * 50.0)

    if abs(warmth) > 0.01:
        arr[..., 0] *= (1.0 + 0.18 * warmth)
        arr[..., 1] *= (1.0 + 0.05 * warmth)
        arr[..., 2] *= (1.0 - 0.18 * warmth)
    if abs(tint) > 0.01:
        arr[..., 0] *= (1.0 + 0.10 * tint)
        arr[..., 1] *= (1.0 - 0.14 * tint)
        arr[..., 2] *= (1.0 + 0.10 * tint)

    if vignette > 0.01:
        h, w = arr.shape[:2]
        y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        dist = np.sqrt(x * x + y * y)
        mask = np.clip(1.0 - vignette * 0.55 * np.maximum(0.0, dist - 0.35) ** 1.6, 0.25, 1.0)[..., None]
        arr *= mask

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    rgb = Image.fromarray(arr, mode="RGB")

    if has_alpha and alpha_band is not None:
        out = rgb.convert("RGBA")
        out.putalpha(alpha_band)
        return out
    return rgb.convert("RGBA")


class NoWheelSlider(QSlider):
    def wheelEvent(self, event):
        event.ignore()


class SimpleResetSlider(NoWheelSlider):
    """Native-looking slider with an optional double-click reset value."""
    doubleClicked = Signal()

    def __init__(self, orientation=Qt.Horizontal, default_val: int = 0, parent=None):
        super().__init__(orientation, parent)
        self.default_val = int(default_val)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setToolTip("Drag to adjust | Double-click to reset")

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setValue(self.default_val)
            self.doubleClicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class GradientSlider(QSlider):
    doubleClicked = Signal()

    def __init__(self, stops: list[tuple[float, str]], default_val: int = 0, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self.stops = stops
        self.default_val = default_val
        self.setFixedHeight(20)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setToolTip("Drag to adjust | Double-click bar to reset")

    def wheelEvent(self, event):
        event.ignore()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setValue(self.default_val)
            self.doubleClicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        margin = 8
        track_h = 7
        track_y = (self.height() - track_h) / 2.0
        track_w = max(10.0, self.width() - margin * 2)
        track_rect = QRectF(margin, track_y, track_w, track_h)

        grad = QLinearGradient(track_rect.left(), 0, track_rect.right(), 0)
        for pos, hex_col in self.stops:
            grad.setColorAt(pos, QColor(hex_col))

        p.setBrush(QBrush(grad))
        p.setPen(QPen(QColor(128, 128, 128, 80), 1.0))
        p.drawRoundedRect(track_rect, 3.5, 3.5)

        span = max(1, self.maximum() - self.minimum())
        if self.minimum() < 0 < self.maximum():
            zero_ratio = (0 - self.minimum()) / float(span)
            zx = margin + zero_ratio * track_w
            p.setPen(QPen(QColor(255, 255, 255, 180), 1.5))
            p.drawLine(int(zx), int(track_y - 2), int(zx), int(track_y + track_h + 2))

        val_ratio = (self.value() - self.minimum()) / float(span)
        hx = margin + val_ratio * track_w
        hy = self.height() / 2.0

        p.setBrush(QBrush(QColor("#ffffff")))
        p.setPen(QPen(QColor("#F59E0B"), 2.2))
        p.drawEllipse(QRectF(hx - 6.5, hy - 6.5, 13.0, 13.0))
        p.end()


class FilterCardButton(QToolButton):
    def __init__(self, label_text: str, parent=None):
        super().__init__(parent)
        self.setText(label_text)
        self.setCheckable(True)
        self.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.setIconSize(QSize(124, 76))
        self.setFixedSize(134, 108)
        self.setCursor(Qt.PointingHandCursor)
        self.apply_theme("dark")

    def apply_theme(self, theme: str, accent: str = "#F59E0B"):
        accent_q = QColor(accent)
        r, g, b, _ = accent_q.getRgb()
        if theme == "white":
            self.setStyleSheet(f"""
                QToolButton {{
                    background: #FFFFFF; color: #111827;
                    border: 1.5px solid #D1D5DB; border-radius: 9px;
                    padding: 6px; font-size: 10px; font-weight: 700;
                }}
                QToolButton:hover {{ border: 1.5px solid #4B5563; background: #EAECEF; }}
                QToolButton:checked {{ border: 1.5px solid {accent}; background: rgba({r}, {g}, {b}, 34); color: #111827; }}
            """)
        else:
            self.setStyleSheet(f"""
                QToolButton {{
                    background: #20232B; color: #E5E7EB;
                    border: 1.5px solid #323744; border-radius: 9px;
                    padding: 6px; font-size: 10px; font-weight: 700;
                }}
                QToolButton:hover {{ border: 1.5px solid #9CA3AF; background: #2A2E39; }}
                QToolButton:checked {{ border: 1.5px solid {accent}; background: rgba({r}, {g}, {b}, 34); color: #E5E7EB; }}
            """)


class WrappingPromptEdit(QPlainTextEdit):
    submitRequested = Signal()
    heightAdjusted = Signal(int)
    MIN_PROMPT_HEIGHT = 42
    MAX_PROMPT_HEIGHT = 320

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWordWrapMode(self.wordWrapMode().WrapAtWordBoundaryOrAnywhere)
        self.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.setPlaceholderText("Describe a new scene to generate from scratch…")
        self.setMinimumHeight(self.MIN_PROMPT_HEIGHT)
        self.setMaximumHeight(self.MAX_PROMPT_HEIGHT)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        # The field grows to show multi-line prompts. Scrolling is only needed
        # after it reaches the sensible maximum height.
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(4.0)
        self._height_update_pending = False
        self.textChanged.connect(self._schedule_height_adjustment)
        self._schedule_height_adjustment()

    def _schedule_height_adjustment(self):
        if self._height_update_pending:
            return
        self._height_update_pending = True
        QTimer.singleShot(0, self._adjust_height_to_content)

    def _adjust_height_to_content(self):
        self._height_update_pending = False
        try:
            # Query after Qt has performed its text layout pass so wrapped lines
            # are included, not only explicit newline characters.
            layout = self.document().documentLayout()
            doc_height = float(layout.documentSize().height())
            wanted = int(doc_height + 18.5)
            wanted = max(self.MIN_PROMPT_HEIGHT, min(self.MAX_PROMPT_HEIGHT, wanted))
            if self.height() != wanted:
                self.setFixedHeight(wanted)
                self.heightAdjusted.emit(wanted)
        except (RuntimeError, AttributeError, TypeError, ValueError):
            pass

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Width changes alter wrapping; recalculate after the resize is committed.
        self._schedule_height_adjustment()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not (event.modifiers() & Qt.ShiftModifier):
            self.submitRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class ToastNotification(QFrame):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("ToastPill")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 8, 14, 8)
        self.dot = QLabel()
        self.dot.setFixedSize(8, 8)
        self.dot.setStyleSheet("background-color: #6366f1; border-radius: 4px;")
        self.lbl = QLabel("")
        lay.addWidget(self.dot)
        lay.addWidget(self.lbl)

        self.opacity_eff = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.opacity_eff)
        self.anim_op = QPropertyAnimation(self.opacity_eff, b"opacity", self)
        self.anim_op.setDuration(200)
        self.anim_op.setEasingCurve(QEasingCurve.OutCubic)

        self.hide_timer = QTimer(self)
        self.hide_timer.setSingleShot(True)
        self.hide_timer.timeout.connect(self._fade_out)
        self.apply_theme("dark")
        self.hide()

    def apply_theme(self, theme: str, accent: str = "#F59E0B"):
        self.dot.setStyleSheet(f"background-color: {accent}; border-radius: 4px;")
        if theme == "white":
            self.setStyleSheet(f"""
                QFrame#ToastPill {{
                    background-color: #FFFFFF;
                    border: 1px solid {accent};
                    border-radius: 8px;
                }}
                QLabel {{
                    color: #111827;
                    font-size: 11px;
                    font-weight: 700;
                    background: transparent;
                    border: none;
                }}
            """)
        else:
            self.setStyleSheet(f"""
                QFrame#ToastPill {{
                    background-color: #20232B;
                    border: 1px solid {accent};
                    border-radius: 8px;
                }}
                QLabel {{
                    color: #E5E7EB;
                    font-size: 11px;
                    font-weight: 700;
                    background: transparent;
                    border: none;
                }}
            """)

    def show_message(self, text: str, duration_ms: int = 2500):
        self.lbl.setText(text)
        self.adjustSize()
        p = self.parentWidget()
        if p:
            x = max(16, p.width() - self.width() - 28)
            y = 68
            self.move(x, y)
        self.raise_()
        self.show()
        self.anim_op.stop()
        self.anim_op.setStartValue(0.0)
        self.anim_op.setEndValue(1.0)
        self.anim_op.start()
        self.hide_timer.start(duration_ms)

    def _fade_out(self):
        self.anim_op.stop()
        self.anim_op.setStartValue(1.0)
        self.anim_op.setEndValue(0.0)
        self.anim_op.finished.connect(self._on_faded)
        self.anim_op.start()

    def _on_faded(self):
        try:
            self.anim_op.finished.disconnect(self._on_faded)
        except Exception:
            pass
        if self.opacity_eff.opacity() <= 0.05:
            self.hide()


class DownloadWorker(QThread):
    progress = Signal(int, str, str)
    finished = Signal(bool, str)

    def __init__(self, model_info: dict):
        super().__init__()
        self.model_info = model_info
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def _resolve_repo_filename(self, api: HfApi, repo_id: str, expected_filename: str, match_tokens: list[str], cache: dict) -> str:
        if repo_id not in cache:
            cache[repo_id] = api.list_repo_files(repo_id=repo_id, token=False)
        repo_files = cache[repo_id]
        if expected_filename in repo_files:
            return expected_filename

        lower_map = {name.lower(): name for name in repo_files}
        if expected_filename.lower() in lower_map:
            return lower_map[expected_filename.lower()]

        # Resolve only an unambiguous token match. Falling back to the first .gguf
        # or .safetensors in a repository can install the wrong quantization/model.
        tokens = [token.lower() for token in match_tokens if token]
        matches = [
            name for name in repo_files
            if tokens and all(token in name.lower() for token in tokens)
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            basename_matches = [
                name for name in matches
                if Path(name).name.lower() == Path(expected_filename).name.lower()
            ]
            if len(basename_matches) == 1:
                return basename_matches[0]
            raise RuntimeError(
                f"Ambiguous repository match for {expected_filename!r} in {repo_id}: "
                + ", ".join(matches[:8])
            )

        raise FileNotFoundError(
            f"Configured file {expected_filename!r} was not found in Hugging Face repo "
            f"{repo_id!r}. Available candidates did not match tokens: {tokens or 'none'}."
        )

    @staticmethod
    def _friendly_download_error(exc: Exception, repo_id: str, filename: str) -> str:
        raw = str(exc).strip() or repr(exc)
        low = raw.lower()
        if "401" in low or "unauthorized" in low or "invalid username or password" in low:
            return (
                f"Hugging Face returned HTTP 401 for {repo_id}/{filename}. "
                "The app requested this public model anonymously (it does not reuse a saved HF login). "
                "Verify the repository and exact file still exist and are public; a private or gated "
                "repository needs its access terms accepted. Details: " + raw[:700]
            )
        if "403" in low or "gated" in low or "forbidden" in low:
            return (
                f"Hugging Face denied access to {repo_id}/{filename}. This model may be gated or "
                "restricted; open its model page, accept its terms if required, then retry. Details: "
                + raw[:700]
            )
        if "404" in low or "repositorynotfound" in low or "not found" in low:
            return (
                f"Hugging Face could not find the public repository/file {repo_id}/{filename}. "
                "The model catalog's repository ID or filename may have changed. Details: " + raw[:700]
            )
        if "timeout" in low or "timed out" in low or "connection" in low or "network" in low:
            return (
                f"Network transfer failed for {repo_id}/{filename}. Check internet access, DNS, "
                "firewall/proxy settings, and retry; Hugging Face downloads resume from cached partial data. "
                "Details: " + raw[:700]
            )
        return f"Download failed for {repo_id}/{filename}: {raw[:900]}"

    def _run_impl(self):
        files = list(self.model_info.get("files", []))
        if not files:
            self.progress.emit(100, "Ready", "Built-in tools are available offline; this selection has no diffusion model.")
            self.finished.emit(True, "builtin")
            return

        if is_model_installed(self.model_info):
            self.progress.emit(100, "Verified", f"Verified locally: {self.model_info['id']} is ready offline.")
            self.finished.emit(True, str(model_storage_dir(self.model_info)))
            return

        if not has_internet_connection():
            msg = (
                "No connection to huggingface.co was detected. Connect to the internet, check DNS/firewall "
                "settings, and retry. Completed partial downloads will be reused."
            )
            self.progress.emit(0, "Offline", msg)
            self.finished.emit(False, "offline")
            return

        model_dir = model_storage_dir(self.model_info)
        total_files = len(files)
        worker_ref = self
        # All catalogued repos are public. token=False prevents a stale/expired token
        # saved by the user's HF CLI from causing 401s against public repositories.
        repo_files_cache: dict[str, list[str]] = {}
        current_repo = "Hugging Face"
        current_filename = "model component"

        try:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            model_dir.mkdir(parents=True, exist_ok=True)
            api = HfApi(token=False)
            existing_paths = get_model_paths(self.model_info)
            for idx, item in enumerate(files):
                if self._cancelled:
                    self.progress.emit(0, "Cancelled", "Download cancelled by user.")
                    self.finished.emit(False, "cancelled")
                    return

                role = item["role"]
                current_repo = item["repo"]
                current_filename = item["filename"]
                existing_p = existing_paths.get(role)
                if existing_p and _is_valid_role_candidate(existing_p, role):
                    self.progress.emit(
                        int(((idx + 1) / total_files) * 100),
                        "Cached",
                        f"[{idx + 1}/{total_files}] {existing_p.name}: verified local component",
                    )
                    continue

                resolved_filename = self._resolve_repo_filename(
                    api,
                    current_repo,
                    current_filename,
                    item.get("match_tokens", []),
                    repo_files_cache,
                )
                current_filename = resolved_filename
                short_name = Path(resolved_filename).name
                destination_dir = shared_component_path(item).parent if item.get("shared_key") else model_dir
                destination_dir.mkdir(parents=True, exist_ok=True)
                step_prefix = f"[{idx + 1}/{total_files}] {short_name}"
                self.progress.emit(int((idx / total_files) * 100), "Downloading", f"Connecting: {step_prefix}...")

                class QtTqdm(base_tqdm):
                    def __init__(self, *args, **kwargs):
                        kwargs["disable"] = False
                        super().__init__(*args, **kwargs)
                        self._last_emit = 0.0

                    def update(self, n=1):
                        if worker_ref._cancelled:
                            raise InterruptedError("Download cancelled by user")
                        super().update(n)
                        now = time.monotonic()
                        if self.total and self.total > 0 and (now - self._last_emit >= 0.12 or self.n >= self.total):
                            self._last_emit = now
                            file_pct = min(1.0, self.n / self.total)
                            overall_pct = int(((idx + file_pct) / total_files) * 100)
                            done_mb = self.n / (1024 * 1024)
                            total_mb = self.total / (1024 * 1024)
                            elapsed = max(0.001, now - self.start_t)
                            speed_mb = done_mb / elapsed
                            worker_ref.progress.emit(
                                overall_pct,
                                f"Downloading ({idx + 1}/{total_files})",
                                f"{step_prefix}: {int(file_pct * 100)}% ({done_mb:.0f}/{total_mb:.0f} MB | {speed_mb:.1f} MB/s)",
                            )

                downloaded_path = Path(hf_hub_download(
                    repo_id=current_repo,
                    filename=resolved_filename,
                    local_dir=str(destination_dir),
                    token=False,
                    tqdm_class=QtTqdm,
                ))

                local_filename = item.get("local_filename")
                if local_filename:
                    local_destination = model_dir / local_filename
                    local_destination.parent.mkdir(parents=True, exist_ok=True)
                    if downloaded_path.resolve() != local_destination.resolve():
                        shutil.copy2(downloaded_path, local_destination)

                if self._cancelled:
                    self.progress.emit(0, "Cancelled", "Download cancelled. Partial progress is saved for resume.")
                    self.finished.emit(False, "cancelled")
                    return

            installed, missing = get_model_install_status(self.model_info)
            if not installed:
                self.progress.emit(
                    0,
                    "Verification Failed",
                    f"Download completed but these components failed validation: {', '.join(missing)}. "
                    f"Check {model_dir}; corrupt or mismatched files will not be treated as installed.",
                )
                self.finished.emit(False, f"verification_failed: {', '.join(missing)}")
                return

            self.progress.emit(100, "Complete", f"Installed and validated {self.model_info['id']} in {model_dir}. Ready for offline use.")
            self.finished.emit(True, str(model_dir))
        except InterruptedError:
            self.progress.emit(0, "Cancelled", "Download cancelled. Partial progress is saved for resume.")
            self.finished.emit(False, "cancelled")
        except Exception as exc:
            friendly = self._friendly_download_error(exc, current_repo, current_filename)
            self.progress.emit(0, "Download Error", friendly)
            self.finished.emit(False, friendly)


    def run(self):
        """QThread entry point: no exception is allowed to escape the worker thread."""
        try:
            self._run_impl()
        except Exception as exc:
            files = self.model_info.get("files", [])
            first = files[0] if files else {}
            repo_id = first.get("repo", self.model_info.get("repo", "Hugging Face"))
            filename = first.get("filename", "model component")
            message = self._friendly_download_error(exc, repo_id, filename)
            try:
                self.progress.emit(0, "Download Error", message)
                self.finished.emit(False, message)
            except RuntimeError:
                # The Qt object may already be shutting down; never re-raise in QThread::run.
                pass


def _get_cascade_classifier_cls():
    """Safely return OpenCV's CascadeClassifier class if available in this build."""
    cls = getattr(cv2, "CascadeClassifier", None)
    if cls is not None:
        return cls
    objdet = getattr(cv2, "objdetect", None)
    if objdet is not None:
        return getattr(objdet, "CascadeClassifier", None)
    return None


def _resolve_haarcascade_path(filename: str) -> str | None:
    """Locate a Haar cascade XML file without assuming cv2.data exists."""
    search_dirs: list[Path] = []
    cv_data = getattr(cv2, "data", None)
    haarcascades_dir = getattr(cv_data, "haarcascades", None) if cv_data is not None else None
    if haarcascades_dir:
        search_dirs.append(Path(haarcascades_dir))
    cv_file = getattr(cv2, "__file__", None)
    if cv_file:
        search_dirs.append(Path(cv_file).resolve().parent / "data")
    search_dirs.extend([MODELS_DIR, BASE_DIR / "models", BASE_DIR / "data", BIN_DIR, BASE_DIR])

    for folder in search_dirs:
        try:
            candidate = folder / filename
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    return None


def _resolve_yunet_model_path() -> str | None:
    """Locate an optional YuNet ONNX face detector model if bundled locally."""
    for folder in (MODELS_DIR, BASE_DIR / "models", BIN_DIR, BASE_DIR):
        try:
            if not folder.is_dir():
                continue
            for item in folder.iterdir():
                low = item.name.lower()
                if item.is_file() and low.endswith(".onnx") and "yunet" in low:
                    return str(item)
        except OSError:
            continue
    return None


def _ensure_yunet_model_path() -> str | None:
    """Return a local YuNet ONNX path, downloading it once if missing and online."""
    existing = _resolve_yunet_model_path()
    if existing is not None:
        return existing
    if not hasattr(cv2, "FaceDetectorYN") or not has_internet_connection(timeout=1.5):
        return None
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id="opencv/face_detection_yunet",
            filename="face_detection_yunet_2023mar.onnx",
            local_dir=str(MODELS_DIR),
            token=False,
        )
        return str(downloaded) if Path(downloaded).is_file() else _resolve_yunet_model_path()
    except Exception:
        return None


def is_face_detector_available() -> bool:
    """Return True if at least one face detection backend is usable in this environment."""
    try:
        import mediapipe as mp
        sols = getattr(mp, "solutions", None)
        if sols is not None and (hasattr(sols, "face_mesh") or hasattr(sols, "face_detection")):
            return True
    except Exception:
        pass

    if hasattr(cv2, "FaceDetectorYN") and _resolve_yunet_model_path() is not None:
        return True

    if _get_cascade_classifier_cls() is not None:
        for cname in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml", "haarcascade_profileface.xml"):
            if _resolve_haarcascade_path(cname) is not None:
                return True
    return False


_HAIR_EDIT_RE = re.compile(
    r"\b(hair|hairstyle|haircut|hairline|bangs|fringe|curly|wavy|straighten|"
    r"braid|braids|ponytail|bun|bob|fade|buzz|bald|mullet|afro|dreads|"
    r"blonde|brunette|redhead|ginger|dye|dyed|highlights|beard|mustache|moustache)\b",
    re.IGNORECASE,
)


def _prompt_targets_hair(prompt: str) -> bool:
    return bool(prompt and _HAIR_EDIT_RE.search(prompt))


def build_face_protection_mask(
    original: Image.Image,
    max_detection_side: int = 768,
    include_hair: bool = True,
) -> np.ndarray | None:
    """
    Returns a uint8 mask (H, W) where 255 = protected identity region, 0 = editable region.
    When include_hair is True, fuses face detection with U2-NetP foreground segmentation above
    the chin so hair, ears, and head silhouette stay protected while clothing remains editable.
    """
    try:
        src_rgb_full = np.asarray(original.convert("RGB"))
        full_h, full_w = src_rgb_full.shape[:2]
        scale = min(max_detection_side / float(max(full_w, full_h)), 1.0)
        if scale < 1.0:
            det_w = max(1, int(round(full_w * scale)))
            det_h = max(1, int(round(full_h * scale)))
            src_rgb = cv2.resize(src_rgb_full, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            src_rgb = src_rgb_full
        h, w = src_rgb.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        detected_boxes: list[tuple[int, int, int, int]] = []
        detected = False

        def _draw_face_box(bx: int, by: int, bfw: int, bfh: int):
            if bfw <= 8 or bfh <= 8:
                return False
            detected_boxes.append((bx, by, bfw, bfh))
            if include_hair:
                cx, cy = bx + bfw // 2, by + int(bfh * 0.48)
                rx, ry = int(bfw * 0.52), int(bfh * 0.56)
            else:
                # Tighter inner-face oval leaves forehead hairline and temples free for hair edits.
                cx, cy = bx + bfw // 2, by + int(bfh * 0.53)
                rx, ry = int(bfw * 0.44), int(bfh * 0.48)
            cv2.ellipse(mask, (cx, cy), (max(4, rx), max(4, ry)), 0, 0, 360, 255, -1)
            return True

        try:
            import mediapipe as mp
            sols = getattr(mp, "solutions", None)
            if sols is not None and hasattr(sols, "face_mesh"):
                with sols.face_mesh.FaceMesh(
                    static_image_mode=True, max_num_faces=4, refine_landmarks=False,
                    min_detection_confidence=0.40
                ) as mesh:
                    result = mesh.process(src_rgb)
                if getattr(result, "multi_face_landmarks", None):
                    oval = [
                        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361,
                        288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
                        150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
                    ]
                    for face in result.multi_face_landmarks:
                        pts = np.array(
                            [[int(face.landmark[i].x * w), int(face.landmark[i].y * h)] for i in oval],
                            dtype=np.int32
                        )
                        x0, y0, bw, bh = cv2.boundingRect(pts)
                        if include_hair:
                            cv2.fillPoly(mask, [pts], 255)
                            detected_boxes.append((x0, y0, bw, bh))
                            detected = True
                        else:
                            detected = _draw_face_box(x0, y0, bw, bh) or detected

            if not detected and sols is not None and hasattr(sols, "face_detection"):
                with sols.face_detection.FaceDetection(
                    model_selection=1, min_detection_confidence=0.45
                ) as fd:
                    fd_res = fd.process(src_rgb)
                if getattr(fd_res, "detections", None):
                    for det in fd_res.detections:
                        bbox = det.location_data.relative_bounding_box
                        detected = _draw_face_box(
                            int(bbox.xmin * w), int(bbox.ymin * h),
                            int(bbox.width * w), int(bbox.height * h),
                        ) or detected
        except Exception:
            detected = bool(np.any(mask))

        if not detected and hasattr(cv2, "FaceDetectorYN"):
            try:
                yunet_path = _resolve_yunet_model_path()
                if yunet_path is not None:
                    yn = cv2.FaceDetectorYN.create(yunet_path, "", (w, h), 0.55, 0.3, 5000)
                    bgr = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2BGR)
                    _, faces_yn = yn.detect(bgr)
                    if faces_yn is not None:
                        for row in faces_yn:
                            detected = _draw_face_box(
                                int(row[0]), int(row[1]), int(row[2]), int(row[3])
                            ) or detected
            except Exception:
                detected = bool(np.any(mask))

        if not detected:
            cascade_cls = _get_cascade_classifier_cls()
            if cascade_cls is not None:
                try:
                    gray = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY)
                    for cname in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml", "haarcascade_profileface.xml"):
                        xml_path = _resolve_haarcascade_path(cname)
                        if not xml_path:
                            continue
                        detector = cascade_cls(xml_path)
                        if detector is None or detector.empty():
                            continue
                        faces = detector.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(24, 24))
                        for (x, y, fw, fh) in faces:
                            detected = _draw_face_box(int(x), int(y), int(fw), int(fh)) or detected
                        if detected:
                            break
                except Exception:
                    detected = bool(np.any(mask))

        if not detected:
            return None

        if include_hair and detected_boxes and SEGMENTATION_ENGINE.u2netp.is_available():
            try:
                fg_alpha = SEGMENTATION_ENGINE.u2netp.predict_alpha(src_rgb)
                fg_bin = (fg_alpha >= 0.42).astype(np.uint8) * 255
                hair_mask = np.zeros((h, w), dtype=np.uint8)
                for (bx, by, bfw, bfh) in detected_boxes:
                    hx1 = max(0, int(bx - bfw * 0.70))
                    hx2 = min(w, int(bx + bfw * 1.70))
                    hy1 = max(0, int(by - bfh * 0.85))
                    # Stop at chin level so neck/collar/shoulders remain editable for outfit changes.
                    hy2 = min(h, int(by + bfh * 1.02))
                    if hx2 > hx1 and hy2 > hy1:
                        hair_mask[hy1:hy2, hx1:hx2] = np.maximum(
                            hair_mask[hy1:hy2, hx1:hx2],
                            fg_bin[hy1:hy2, hx1:hx2],
                        )
                mask = np.maximum(mask, hair_mask)
            except Exception:
                pass

        pad_k = max(5, (min(w, h) // 90) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_k, pad_k))
        mask = cv2.dilate(mask, kernel, iterations=1)
        if (w, h) != (full_w, full_h):
            mask = cv2.resize(mask, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
        return mask
    except Exception:
        return None


def preserve_detected_face_pixels(
    original: Image.Image,
    edited: Image.Image,
    face_mask: np.ndarray | None = None,
    edit_strength: float = 0.72,
) -> Image.Image:
    """Blends original facial pixels back with local luminance matching so lighting integrates seamlessly."""
    try:
        src = original.convert("RGBA")
        out = edited.convert("RGBA").resize(src.size, Image.Resampling.LANCZOS)
        w, h = src.size
        if face_mask is None:
            face_mask = build_face_protection_mask(src)
        if face_mask is None:
            return out

        feather = max(9, (min(w, h) // 55) | 1)
        alpha = cv2.GaussianBlur(face_mask, (feather, feather), 0).astype(np.float32) / 255.0
        inner = cv2.erode(face_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (feather, feather)), iterations=1)
        max_lock = 0.96 if edit_strength >= 0.65 else 1.0
        alpha = np.clip(alpha * max_lock, 0.0, max_lock)
        alpha[inner > 0] = max_lock

        src_rgb = np.asarray(src.convert("RGB"), dtype=np.float32)
        out_rgb = np.asarray(out.convert("RGB"), dtype=np.float32)

        # Color/exposure adaptation on the transition ring so face matches scene lighting
        ring = (alpha > 0.05) & (alpha < (max_lock - 0.03))
        if np.any(ring):
            src_mean = src_rgb[ring].mean(axis=0)
            out_mean = out_rgb[ring].mean(axis=0)
            gain = np.clip(out_mean / np.maximum(src_mean, 1.0), 0.78, 1.28)
            adapted_src = np.clip(src_rgb * (0.65 + 0.35 * gain), 0, 255)
        else:
            adapted_src = src_rgb

        blended_rgb = adapted_src * alpha[..., None] + out_rgb * (1.0 - alpha[..., None])
        res = Image.fromarray(np.clip(blended_rgb, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
        res.putalpha(out.split()[3])
        return res
    except Exception:
        return edited.convert("RGBA")

class EditWorker(QThread):
    progress = Signal(int, str, str)
    finished = Signal(str, str)

    def __init__(
        self,
        image_path: str | None,
        prompt: str,
        model_info: dict,
        strength: float,
        target_size: tuple[int, int] | None = None,
        quick_tool: str | None = None,
        extra_param: str | None = None,
        scribble_mask: np.ndarray | None = None,
        cutout_rgba_path: str | None = None,
        crop_box: tuple[int, int, int, int] | None = None,
        fill_transparent: bool = False,
        face_lock: bool = True,
        face_lock_mode: str | None = None,
    ):
        super().__init__()
        self.image_path = image_path
        self.prompt = sanitize_prompt(prompt)
        self.model_info = model_info
        self.strength = strength
        self.target_size = target_size
        self.quick_tool = quick_tool
        self.extra_param = extra_param
        self.scribble_mask = scribble_mask
        self.cutout_rgba_path = cutout_rgba_path
        self.crop_box = crop_box
        self.fill_transparent = fill_transparent
        if face_lock_mode in ("face_hair", "face_only", "off"):
            self.face_lock_mode = face_lock_mode
        else:
            self.face_lock_mode = "face_hair" if face_lock else "off"
        self.face_lock = self.face_lock_mode != "off"
        self._proc = None
        self._cancelled = False

    def cancel(self):
        self._cancelled = True
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass

    def _prepare_inference_image(self, source_image: Image.Image, ts: int, max_side: int = 640) -> tuple[str, int, int]:
        """Prepare a bounded inference copy from an already-decoded source image."""
        rgb = source_image.convert("RGB")
        w, h = rgb.size
        if self.target_size:
            new_w, new_h = self.target_size
            scale = min(max_side / float(max(new_w, new_h)), 1.0)
            new_w = max(64, (int(new_w * scale) // 16) * 16)
            new_h = max(64, (int(new_h * scale) // 16) * 16)
        else:
            scale = min(max_side / float(max(w, h)), 1.0)
            new_w = max(64, (int(w * scale) // 16) * 16)
            new_h = max(64, (int(h * scale) // 16) * 16)
        resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        temp_input = str((SESSION_DIR / f"infer_in_{ts}.png").resolve())
        # A low PNG compression level avoids spending unnecessary CPU time on a temporary file.
        resized.save(temp_input, "PNG", compress_level=1)
        return temp_input, new_w, new_h

    def _run_sd_subprocess(self, cmd: list[str], base_pct: int = 30) -> tuple[bool, str]:
        creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        tail_lines: list[str] = []
        step_re = re.compile(r"(?:step\s+|[\|\s])(\d+)\s*/\s*(\d+)", re.IGNORECASE)

        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(BIN_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
                shell=False,
                creationflags=creation_flags,
            )
            if self._proc.stdout is not None:
                for raw_line in self._proc.stdout:
                    if self._cancelled:
                        self.cancel()
                        return False, "Cancelled by user."
                    line = raw_line.strip()
                    if not line:
                        continue
                    tail_lines.append(line)
                    if len(tail_lines) > 12:
                        tail_lines.pop(0)

                    m = step_re.search(line)
                    if m:
                        cur_s, tot_s = int(m.group(1)), max(1, int(m.group(2)))
                        if 0 < cur_s <= tot_s and tot_s <= 100:
                            pct = min(95, base_pct + int((cur_s / tot_s) * (95 - base_pct)))
                            self.progress.emit(pct, f"Denoising {cur_s}/{tot_s}", f"Diffusion step {cur_s}/{tot_s} (running locally)...")
                    elif "loading" in line.lower() or "vae" in line.lower() or "clip" in line.lower():
                        self.progress.emit(base_pct, "Loading Weights", line[:95])

            rc = self._proc.wait()
            if self._cancelled:
                return False, "Cancelled by user."
            if rc != 0:
                err_detail = tail_lines[-1] if tail_lines else f"Exit code {rc}"
                return False, err_detail
            return True, "OK"
        except Exception as e:
            return False, str(e)
        finally:
            self._proc = None
            gc.collect()

    def _instant_local_edit(self, orig: Image.Image) -> Image.Image:
        edited = orig.copy().convert("RGB")
        p_lower = self.prompt.lower()
        if "warm" in p_lower or "sunset" in p_lower or "golden" in p_lower:
            r, g, b = edited.split()
            r = r.point(lambda i: min(255, int(i * (1 + 0.25 * self.strength))))
            b = b.point(lambda i: int(i * (1 - 0.18 * self.strength)))
            edited = Image.merge("RGB", (r, g, b))
        elif "cool" in p_lower or "cinematic" in p_lower or "blue" in p_lower or "cyber" in p_lower:
            r, g, b = edited.split()
            b = b.point(lambda i: min(255, int(i * (1 + 0.25 * self.strength))))
            edited = Image.merge("RGB", (r, g, b))
        else:
            edited = ImageEnhance.Contrast(edited).enhance(1.0 + 0.25 * self.strength)
            edited = ImageEnhance.Color(edited).enhance(1.0 + 0.20 * self.strength)
        return edited.convert("RGBA")

    def _generate_procedural_placeholder(self, size: tuple[int, int]) -> Image.Image:
        w, h = size
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        p = self.prompt.lower()
        if "sunset" in p or "warm" in p or "gold" in p:
            r = np.clip((0.95 - 0.35 * y) * 255, 0, 255)
            g = np.clip((0.55 - 0.30 * y + 0.15 * x) * 255, 0, 255)
            b = np.clip((0.25 + 0.20 * y) * 255, 0, 255)
        else:
            r = np.clip((0.15 + 0.25 * x) * 255, 0, 255)
            g = np.clip((0.22 + 0.35 * (1 - y)) * 255, 0, 255)
            b = np.clip((0.52 + 0.35 * y) * 255, 0, 255)
        arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB").convert("RGBA")

    def _build_backdrop_image(self, size: tuple[int, int], bg_spec: str) -> Image.Image:
        if bg_spec.startswith("image:") and is_safe_image_path(bg_spec[6:]):
            with Image.open(bg_spec[6:]) as bg_im:
                return ImageOps.fit(bg_im.convert("RGBA"), size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
        if bg_spec == "grad_indigo":
            bg = Image.new("RGBA", size)
            draw = ImageDraw.Draw(bg)
            for yy in range(size[1]):
                t = yy / max(1, size[1])
                draw.line([(0, yy), (size[0], yy)], fill=(int(24 + 35 * t), int(22 + 30 * t), int(68 + 80 * t), 255))
            return bg
        if bg_spec == "grad_warm":
            bg = Image.new("RGBA", size)
            draw = ImageDraw.Draw(bg)
            for yy in range(size[1]):
                t = yy / max(1, size[1])
                draw.line([(0, yy), (size[0], yy)], fill=(int(155 - 65 * t), int(68 - 25 * t), int(22 + 12 * t), 255))
            return bg
        return Image.new("RGBA", size, bg_spec)

    def _build_sd_command(
        self,
        sd_exe: Path,
        paths: dict,
        out_path: str,
        w: int,
        h: int,
        ref_img_path: str | None = None,
        mask_img_path: str | None = None,
    ) -> list[str]:
        mid = self.model_info["id"]
        is_modern_dit = ("flux" in mid) or ("z-image" in mid) or ("qwen-image-edit" in mid) or ("sdxl-lightning" in mid)
        is_fast_distilled = ("lightning" in mid) or ("z-image" in mid) or ("klein" in mid) or ("dreamshaper" in mid)
        # Only dedicated reference-edit models use -r; Flux/Z-Image/SD use -i + --strength (+ --mask) so edits anchor to the input pixels.
        is_ref_editor = (
            ("qwen-image-edit" in mid or "flux2-klein" in mid)
            and self.quick_tool != "crop"
        )
        if self.quick_tool == "crop":
            eff_strength = 1.0
        else:
            raw_s = max(0.20, min(0.95, float(self.strength)))
            eff_strength = raw_s
            if mask_img_path and Path(mask_img_path).exists() and is_modern_dit:
                eff_strength = min(0.95, eff_strength + 0.10)
        uses_img2img_strength = bool(ref_img_path) and not is_ref_editor

        if is_modern_dit:
            cmd = [str(sd_exe), "--diffusion-model", str(Path(paths["diffusion"]).resolve())]
            if "vae" in paths and Path(paths["vae"]).exists():
                cmd += ["--vae", str(Path(paths["vae"]).resolve())]
            if "llm" in paths and Path(paths["llm"]).exists():
                cmd += ["--llm", str(Path(paths["llm"]).resolve())]
            if "llm_vision" in paths and Path(paths["llm_vision"]).exists():
                cmd += ["--llm_vision", str(Path(paths["llm_vision"]).resolve())]
        else:
            cmd = [str(sd_exe), "-m", str(Path(paths["diffusion"]).resolve())]

        if "sdxl-lightning" in mid:
            cmd.append("--force-sdxl-vae-conv-scale")

        # SDXL and SD3-style stacks require external text encoders; attach configured roles.
        for role, flag in (("clip_l", "--clip_l"), ("clip_g", "--clip_g"), ("t5xxl", "--t5xxl")):
            component = paths.get(role)
            if component and Path(component).is_file():
                cmd += [flag, str(Path(component).resolve())]

        if ref_img_path:
            if is_ref_editor:
                cmd += ["-r", ref_img_path]
            else:
                cmd += ["-i", ref_img_path, "--strength", str(round(eff_strength, 2))]
                if mask_img_path and Path(mask_img_path).exists():
                    cmd += ["--mask", mask_img_path]

        effective_prompt = self.prompt
        if ref_img_path and not is_ref_editor:
            effective_prompt = (
                "Edit the provided image according to this instruction: "
                f"{self.prompt}. Preserve the original framing and all unmentioned details."
            )
        if is_ref_editor and ref_img_path:
            edit_instruction = (
                "Edit Picture 1. Apply the requested change to the existing photograph, "
                "not a new scene. Keep the same person and preserve their identity, facial "
                "proportions, eyes, nose, mouth, expression, skin texture, head size, pose, "
                "camera angle and natural lighting. Keep every unmentioned object and region "
                "visually consistent with the source. Make the requested change look naturally "
                "photographed in the original scene; do not paste, duplicate or overlay facial "
                "pixels. "
            )
            # Reference-edit models use reference conditioning (-r), not the img2img --mask
            # path. Preserve the hairstyle explicitly in the instruction when the user has
            # not requested a hair edit; do not composite source-face pixels over the result.
            lock_mode = getattr(self, "face_lock_mode", "face_hair")
            if lock_mode == "face_hair" and not _prompt_targets_hair(self.prompt):
                edit_instruction += (
                    "Keep the original hairstyle unchanged: preserve hairline, parting, "
                    "length, volume, curls, edges and the complete hair silhouette. "
                )
            elif lock_mode == "face_only" or _prompt_targets_hair(self.prompt):
                edit_instruction += (
                    "Preserve facial identity exactly, while allowing only the explicitly "
                    "requested hairstyle change. "
                )
            effective_prompt = (edit_instruction if self.face_lock else "Edit Picture 1. ") + self.prompt
            color_terms = re.findall(
                r"\b(?:royal blue|sky blue|black|white|navy|blue|red|maroon|burgundy|green|olive|emerald|purple|lavender|pink|rose|yellow|mustard|orange|brown|tan|beige|cream|ivory|grey|gray|charcoal|silver|gold|teal|cyan|magenta)\b",
                self.prompt,
                flags=re.IGNORECASE,
            )
            if color_terms:
                requested_color = ", ".join(dict.fromkeys(x.lower() for x in color_terms))
                effective_prompt = (
                    f"Mandatory colour instruction: use exactly the requested colour "
                    f"({requested_color}) on the specified item. Do not substitute a nearby "
                    f"shade or recolour unrelated objects. "
                ) + effective_prompt

        if "qwen-image-edit" in mid:
            cfg_scale = "2.5"
        elif "dreamshaper" in mid:
            cfg_scale = "1.5"
        elif "flux2-klein" in mid or "sdxl-lightning" in mid:
            cfg_scale = "1.0"
        else:
            cfg_scale = "1.0" if is_modern_dit else "5.5"

        if "z-image" in mid:
            step_count = 8
        elif "dreamshaper" in mid:
            step_count = 6
        elif "sdxl-lightning" in mid:
            step_count = 4
        elif is_fast_distilled:
            step_count = max(6, min(14, int(round(5.0 / eff_strength)))) if uses_img2img_strength else 4
        else:
            step_count = max(16, min(28, int(round(14.0 / eff_strength)))) if uses_img2img_strength else 16

        cmd += [
            "-p", effective_prompt,
            "--cfg-scale", cfg_scale,
            "--sampling-method", "lcm" if "dreamshaper" in mid else "euler",
            "--steps", str(step_count),
            "-W", str(w),
            "-H", str(h),
            "--seed", "-1",
            "--vae-tiling",
            "--clip-on-cpu",
            "--offload-to-cpu",
            "-o", out_path,
        ]
        if "qwen-image-edit" in mid:
            cmd += ["--flow-shift", "3"]
        return cmd
    
    def run(self):
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        out_path = str((SESSION_DIR / f"edit_{ts}.png").resolve())
        updated_cutout_path = self.cutout_rgba_path or ""

        if self.quick_tool and self.image_path:
            with Image.open(self.image_path) as im:
                orig = im.convert("RGBA")

            if self.quick_tool == "lens_blur":
                self.progress.emit(35, "Lens Blur", "Computing feathered depth matte & optical lens defocus...")
                subject_alpha = extract_accurate_subject_alpha(self.image_path, self.scribble_mask)
                final_img = apply_portrait_lens_blur(orig, subject_alpha)
                updated_cutout_path = ""
                msg = "Applied Portrait Lens Blur."
            elif self.quick_tool == "remove_bg":
                self.progress.emit(40, "Cutout", "Running U2-NetP edge-guided subject cutout...")
                final_img, _alpha_pil = SEGMENTATION_ENGINE.segment_rgba(
                    self.image_path, scribble_mask=self.scribble_mask, decontaminate_edges=True
                )
                cutout_file = str((SESSION_DIR / f"cutout_{ts}.png").resolve())
                final_img.save(cutout_file, "PNG")
                updated_cutout_path = cutout_file
                msg = "Background removed. Paint with Smart Brush anytime to refine connected objects."
            elif self.quick_tool == "replace_bg":
                self.progress.emit(45, "Compositing", "Compositing preserved foreground onto backdrop...")
                if self.scribble_mask is None and self.cutout_rgba_path and Path(self.cutout_rgba_path).exists():
                    with Image.open(self.cutout_rgba_path) as c_im:
                        fg = c_im.convert("RGBA")
                elif self.scribble_mask is None and orig.getextrema()[3][0] < 250:
                    fg = orig.copy()
                    cutout_file = str((SESSION_DIR / f"cutout_{ts}.png").resolve())
                    fg.save(cutout_file, "PNG")
                    updated_cutout_path = cutout_file
                else:
                    fg, _alpha_pil = SEGMENTATION_ENGINE.segment_rgba(
                        self.image_path, scribble_mask=self.scribble_mask, decontaminate_edges=True
                    )
                    cutout_file = str((SESSION_DIR / f"cutout_{ts}.png").resolve())
                    fg.save(cutout_file, "PNG")
                    updated_cutout_path = cutout_file

                bg_spec = self.extra_param or "#ffffff"
                bg = self._build_backdrop_image(fg.size, bg_spec)
                final_img = Image.alpha_composite(bg, fg)
                msg = "Applied clean studio backdrop."
            elif self.quick_tool == "upscale":
                self.progress.emit(45, "Super-Res 2x", "Running edge-directed 2x super-resolution...")
                w, h = orig.size
                final_img = upscale_2x_super_detail(orig)
                updated_cutout_path = ""
                msg = f"Upscaled 2x with detail reconstruction to {w * 2}x{h * 2} px."
            elif self.quick_tool == "skin_smooth":
                self.progress.emit(50, "Smoothing Skin", "Applying natural frequency-preserving skin smoothing...")
                bgr = cv2.cvtColor(np.asarray(orig.convert("RGB")), cv2.COLOR_RGB2BGR)
                smooth = cv2.bilateralFilter(bgr, d=9, sigmaColor=42, sigmaSpace=9)
                blended = cv2.addWeighted(bgr, 0.45, smooth, 0.55, 0)
                rgb = Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
                final_img = rgb.convert("RGBA")
                final_img.putalpha(orig.split()[3])
                updated_cutout_path = ""
                msg = "Applied Natural Skin Smooth."
            elif self.quick_tool == "relight_warm":
                self.progress.emit(50, "Relighting", "Adding warm golden studio key light...")
                final_img = apply_tone_adjustments(orig, exposure=0.14, warmth=0.36, highlights=0.18, vignette=0.22)
                updated_cutout_path = ""
                msg = "Applied Golden Key Relight."
            elif self.quick_tool == "rotate":
                self.progress.emit(60, "Rotating", "Rotating 90 degrees clockwise...")
                final_img = orig.rotate(-90, expand=True)
                updated_cutout_path = ""
                msg = "Rotated 90 degrees clockwise."
            elif self.quick_tool == "flip":
                self.progress.emit(60, "Flipping", "Flipping horizontally...")
                final_img = ImageOps.mirror(orig)
                updated_cutout_path = ""
                msg = "Flipped horizontally."
            elif self.quick_tool == "crop":
                if self.crop_box is not None:
                    if not self.fill_transparent:
                        self.progress.emit(45, "Cropping", "Applying crop / expanding transparent canvas...")
                        final_img = expand_transparent_canvas(orig, self.crop_box, fill_transparent=False)
                        updated_cutout_path = ""
                        msg = f"Applied crop ({final_img.width}x{final_img.height} px)."
                    else:
                        self.progress.emit(25, "AI Outpaint", "Preparing AI outpaint canvas & mask...")
                        expanded_rgba = expand_transparent_canvas(orig, self.crop_box, fill_transparent=False)
                        ew, eh = expanded_rgba.size
                        alpha_np = np.asarray(expanded_rgba.split()[3], dtype=np.uint8)
                        # 255 where newly expanded transparent border needs AI generation, 0 where original photo is locked
                        outpaint_mask = np.where(alpha_np < 250, 255, 0).astype(np.uint8)

                        # Seed initial canvas with neutral blurred edge context for smooth diffusion transition
                        seed_canvas = expand_transparent_canvas(orig, self.crop_box, fill_transparent=True).convert("RGB")
                        sd_exe = find_valid_sd_binary()
                        paths = get_model_paths(self.model_info)
                        installed_ok, missing_files = get_model_install_status(self.model_info)

                        if sd_exe is not None and installed_ok and paths:
                            scale = min(640.0 / float(max(ew, eh)), 1.0)
                            iw = max(64, (int(ew * scale) // 16) * 16)
                            ih = max(64, (int(eh * scale) // 16) * 16)
                            in_path = str((SESSION_DIR / f"outpaint_in_{ts}.png").resolve())
                            msk_path = str((SESSION_DIR / f"outpaint_msk_{ts}.png").resolve())
                            seed_canvas.resize((iw, ih), Image.Resampling.LANCZOS).save(in_path, "PNG")
                            Image.fromarray(outpaint_mask, mode="L").resize((iw, ih), Image.Resampling.NEAREST).save(msk_path, "PNG")

                            user_p = self.prompt or "seamlessly extend and continue the scene naturally, matching lighting, perspective, and textures"
                            saved_p = self.prompt
                            self.prompt = user_p
                            self.progress.emit(40, "AI Outpaint", f"Generating AI canvas fill ({iw}x{ih})...")
                            cmd = self._build_sd_command(sd_exe, paths, out_path, iw, ih, ref_img_path=in_path, mask_img_path=msk_path)
                            ok, detail = self._run_sd_subprocess(cmd, base_pct=40)
                            self.prompt = saved_p
                            for tmp_f in (in_path, msk_path):
                                try:
                                    Path(tmp_f).unlink(missing_ok=True)
                                except Exception:
                                    pass

                            if ok and Path(out_path).exists():
                                with Image.open(out_path) as gen_im:
                                    gen_full = gen_im.convert("RGBA").resize((ew, eh), Image.Resampling.LANCZOS)
                                # Feather seam and composite exact original pixels back over the center
                                soft_mask = cv2.GaussianBlur(outpaint_mask, (15, 15), 0).astype(np.float32) / 255.0
                                gen_arr = np.asarray(gen_full, dtype=np.float32)
                                base_arr = np.asarray(seed_canvas.convert("RGBA"), dtype=np.float32)
                                merged = gen_arr * soft_mask[..., None] + base_arr * (1.0 - soft_mask[..., None])
                                final_img = Image.fromarray(np.clip(merged, 0, 255).astype(np.uint8), "RGBA")
                                final_img.alpha_composite(expanded_rgba)
                                msg = f"AI Outpaint Fill completed ({ew}x{eh} px)."
                            else:
                                final_img = seed_canvas.convert("RGBA")
                                msg = f"AI Outpaint fallback ({detail}); filled with local edge continuation."
                        else:
                            final_img = seed_canvas.convert("RGBA")
                            msg = "No diffusion model installed; filled with local edge continuation (Download an AI model in Settings for AI Fill)."
                        updated_cutout_path = ""
            else:
                final_img = orig
                msg = "Done."

            final_img.save(out_path, "PNG")
            del orig, final_img
            gc.collect()
            self.progress.emit(100, "Complete", msg)
            self.finished.emit(out_path, updated_cutout_path)
            return

        sd_exe = find_valid_sd_binary()
        paths = get_model_paths(self.model_info)
        installed_ok, missing_files = get_model_install_status(self.model_info)

        # --- TEXT-TO-IMAGE MODE ---
        if not self.image_path:
            self.progress.emit(10, "Preparing Generation", "No source photo detected. Preparing a new text-to-image render...")
            if "qwen-image-edit" in str(self.model_info.get("id", "")).lower():
                self.progress.emit(0, "Model Not Suitable", "Qwen Image Edit requires an imported reference photo. Select a text-to-image model for a new scene.")
                self.finished.emit("", "")
                return
            if sd_exe is None:
                self.progress.emit(0, "Diffusion Engine Missing", "Add a compatible sd-cli.exe (or sd.exe) to the app's bin folder to generate images.")
                self.finished.emit("", "")
                return
            if not installed_ok or not paths or not paths.get("diffusion") or not _is_valid_role_candidate(Path(paths["diffusion"]), "diffusion"):
                detail = ", ".join(missing_files) if missing_files else "no diffusion model is installed for the selected model"
                self.progress.emit(0, "AI Model Needed", f"Cannot generate a new image: {detail}. Open Settings and install a complete diffusion model stack.")
                self.finished.emit("", "")
                return

            w, h = self.target_size if self.target_size else (512, 512)
            self.progress.emit(18, "Loading Model", f"Preparing {self.model_info['id']} for {w}x{h} text-to-image generation...")
            try:
                cmd = self._build_sd_command(sd_exe, paths, out_path, w, h, ref_img_path=None)
                ok, detail = self._run_sd_subprocess(cmd, base_pct=20)
                if self._cancelled:
                    self.progress.emit(0, "Cancelled", "Generation cancelled.")
                    self.finished.emit("", "")
                    return
                if not ok or not Path(out_path).is_file():
                    self.progress.emit(0, "Generation Failed", f"The diffusion engine did not produce an image ({detail}). No placeholder image was saved.")
                    self.finished.emit("", "")
                    return
                try:
                    with Image.open(out_path) as generated:
                        generated.verify()
                except Exception as verify_error:
                    Path(out_path).unlink(missing_ok=True)
                    self.progress.emit(0, "Invalid Output", f"The diffusion engine created an invalid image file: {verify_error}")
                    self.finished.emit("", "")
                    return
                self.progress.emit(100, "Complete", f"Generated a new {w}x{h} image from your prompt locally.")
                self.finished.emit(out_path, "")
                return
            except Exception as exc:
                self.progress.emit(0, "Generation Error", f"Could not start text-to-image generation: {exc}")
                self.finished.emit("", "")
                return

        # --- IMAGE-TO-IMAGE / PROMPT EDIT MODE ---
        self.progress.emit(15, "Preparing Image", "Step 1/2: Opening source image...")
        temp_input_path = None
        face_mask_path = None
        f_mask = None
        try:
            with Image.open(self.image_path) as im:
                orig = im.convert("RGBA")
                orig.load()
            out_size = self.target_size if self.target_size else orig.size
            if self._cancelled:
                self.progress.emit(0, "Cancelled", "Edit cancelled while opening the source image.")
                self.finished.emit("", "")
                return

            status_note = "Done. Processed 100% locally on your device."
            phase_done = "Complete"

            if sd_exe is not None and installed_ok and paths:
                self.progress.emit(17, "Preparing Image", f"Source loaded ({orig.width}x{orig.height}). Creating a balanced inference copy...")
                temp_input_path, infer_w, infer_h = self._prepare_inference_image(orig, ts, max_side=640)
                self.progress.emit(20, "Preparing Image", f"Inference image ready ({infer_w}x{infer_h}).")
                if self._cancelled:
                    self.progress.emit(0, "Cancelled", "Edit cancelled during image preparation.")
                    self.finished.emit("", "")
                    return

                model_id_lower = str(self.model_info.get("id", "")).lower()
                uses_reference_edit = ("qwen-image-edit" in model_id_lower or "flux2-klein" in model_id_lower)
                effective_lock_mode = "off" if uses_reference_edit else self.face_lock_mode
                if effective_lock_mode == "face_hair" and _prompt_targets_hair(self.prompt):
                    effective_lock_mode = "face_only"
                    self.progress.emit(21, "Face Protection", "Hair edit detected: locking inner face only so hairstyle can change...")

                if effective_lock_mode != "off":
                    try:
                        if not is_face_detector_available():
                            self.progress.emit(21, "Face Protection", "Preparing local face detector...")
                            _ensure_yunet_model_path()
                        if is_face_detector_available():
                            self.progress.emit(21, "Face Protection", "Detecting face & hair identity region...")
                            f_mask = build_face_protection_mask(
                                orig,
                                max_detection_side=768,
                                include_hair=(effective_lock_mode == "face_hair"),
                            )
                            if f_mask is not None:
                                # 0 = locked face/hair, 255 = editable region for sd-cli --mask
                                inv_mask = Image.fromarray(255 - f_mask, mode="L").resize(
                                    (infer_w, infer_h), Image.Resampling.NEAREST
                                )
                                face_mask_path = str((SESSION_DIR / f"facemask_{ts}.png").resolve())
                                inv_mask.save(face_mask_path, "PNG", compress_level=1)
                                lock_label = "Face + hair" if effective_lock_mode == "face_hair" else "Inner face"
                                self.progress.emit(23, "Face Protection", f"{lock_label} detected. Mask and identity lock armed...")
                            else:
                                self.progress.emit(23, "Face Protection", "No face detected. Continuing full-frame edit...")
                        else:
                            self.progress.emit(23, "Face Protection", "Face detector unavailable. Continuing without face mask...")
                    except Exception:
                        f_mask = None
                        face_mask_path = None
                        self.progress.emit(23, "Face Protection", "Face detector skipped. Continuing full-frame edit...")

                if self._cancelled:
                    self.progress.emit(0, "Cancelled", "Edit cancelled during face protection.")
                    self.finished.emit("", "")
                    return

                self.progress.emit(25, "Running Diffusion", f"Step 2/2: Running {self.model_info['id']} ({infer_w}x{infer_h}) locally...")
                cmd = self._build_sd_command(sd_exe, paths, out_path, infer_w, infer_h, ref_img_path=temp_input_path, mask_img_path=face_mask_path)
                ok, detail = self._run_sd_subprocess(cmd, base_pct=25)
                for tmp_p in (temp_input_path, face_mask_path):
                    if tmp_p:
                        try:
                            Path(tmp_p).unlink(missing_ok=True)
                        except Exception:
                            pass

                if self._cancelled:
                    self.progress.emit(0, "Cancelled", "Edit cancelled.")
                    self.finished.emit("", "")
                    return

                if ok and Path(out_path).exists():
                    with Image.open(out_path) as ed_im:
                        edited = ed_im.convert("RGBA").resize(out_size, Image.Resampling.LANCZOS)
                else:
                    self.progress.emit(
                        0, "Edit not completed",
                        f"The local AI engine could not finish this edit ({detail}). Your original photo is unchanged."
                    )
                    self.finished.emit("", "")
                    return
            else:
                if missing_files:
                    reason = f"Required model files are missing: {', '.join(missing_files)}. Open Settings to install them."
                elif paths and sd_exe is None:
                    reason = "The local AI engine is missing. Add sd-cli.exe to the app's bin folder."
                else:
                    reason = "Choose and install a local photo-editing model in Settings."
                self.progress.emit(0, "AI model needed", reason + " Your original photo is unchanged.")
                self.finished.emit("", "")
                return

            if out_size != edited.size:
                edited = edited.resize(out_size, Image.Resampling.LANCZOS)
            # Never paste source-face pixels over the AI result. Identity should be
            # maintained by reference conditioning, not a second face composite.
            # For img2img models, the face protection mask remains an engine input.
            edited.save(out_path, "PNG")
            del orig, edited
            gc.collect()
            self.progress.emit(100, phase_done, status_note)
            self.finished.emit(out_path, "")
        except Exception as e:
            for tmp_p in (temp_input_path, face_mask_path):
                if tmp_p:
                    try:
                        Path(tmp_p).unlink(missing_ok=True)
                    except Exception:
                        pass
            self.progress.emit(0, "Image Preparation Error", f"Could not prepare image for inference: {e}")
            self.finished.emit("", "")


class GenerationPreviewDialog(QDialog):
    def __init__(self, image_path: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AI Generation Preview")
        self.resize(820, 680)
        layout = QVBoxLayout(self)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(500, 420)
        self.preview.setStyleSheet("background:#111827; border-radius:10px;")
        pix = QPixmap(image_path)
        if not pix.isNull():
            self.preview.setPixmap(pix.scaled(780, 590, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        layout.addWidget(self.preview, 1)
        info = QLabel(f"{Path(image_path).name}")
        info.setAlignment(Qt.AlignCenter)
        layout.addWidget(info)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class DraggableDock(QFrame):
    def __init__(self, parent: QWidget, object_name: str = "FloatingHUD"):
        super().__init__(parent)
        self.setObjectName(object_name)
        self._drag_offset: QPoint | None = None
        self._user_positioned = False

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_offset = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_offset is not None and self.parentWidget():
            new_pos = self.mapToParent(event.position().toPoint() - self._drag_offset)
            max_x = max(8, self.parentWidget().width() - self.width() - 8)
            max_y = max(8, self.parentWidget().height() - self.height() - 8)
            clamped = QPoint(max(8, min(max_x, new_pos.x())), max(8, min(max_y, new_pos.y())))
            self.move(clamped)
            self._user_positioned = True
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_offset = None
        self.setCursor(Qt.ArrowCursor)
        super().mouseReleaseEvent(event)


class InteractiveViewport(QWidget):
    fileDropped = Signal(str)
    requestOpen = Signal()
    requestGenerateMode = Signal()
    promptSubmitted = Signal()
    cropToggledFromDock = Signal(bool)
    cancelCropRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumSize(460, 460)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

        self.theme_mode = "dark"
        self.split_mode = False
        self.split_ratio = 0.5
        self._dragging_split = False
        self._force_original = False

        self.view_mode = "Fit"
        self.zoom_factor = 1.0
        self.pan_offset = QPoint(0, 0)
        self._panning = False
        self._pan_start = QPoint(0, 0)

        self.brush_mode = "off"
        self.brush_radius = 28
        self._painting_brush = False
        self._last_brush_pt: tuple[int, int] | None = None
        self._hover_pos: QPoint | None = None
        self._scribble_mask: np.ndarray | None = None
        self._mask_overlay_pix: QPixmap | None = None

        self.crop_active = False
        self.crop_aspect: float | None = None
        self.crop_norm_rect = QRectF(0.1, 0.1, 0.8, 0.8)
        self._crop_drag_mode: str | None = None
        self._crop_drag_start_pt = QPointF()
        self._crop_drag_start_rect = QRectF()

        self._orig_pix: QPixmap | None = None
        self._edit_pix: QPixmap | None = None
        self._live_preview_pix: QPixmap | None = None
        self._checker_pix: QPixmap | None = None

        self._is_processing = False
        self._processing_angle = 0
        self._processing_timer = QTimer(self)
        self._processing_timer.setInterval(40)
        self._processing_timer.timeout.connect(self._tick_processing_indicator)

        self._split_anim_timer = QTimer(self)
        self._split_anim_timer.setInterval(16)
        self._split_anim_timer.timeout.connect(self._tick_split_anim)
        self._split_target = 0.5

        self.accent_color = "#F59E0B"
        self.empty_overlay = QWidget(self)
        ov_lay = QVBoxLayout(self.empty_overlay)
        ov_lay.setAlignment(Qt.AlignCenter)
        ov_lay.setSpacing(12)

        self.empty_eyebrow = QLabel("100% LOCAL OFFLINE AI PHOTO & DESIGN STUDIO")
        self.empty_eyebrow.setAlignment(Qt.AlignCenter)

        self.empty_title = QLabel("Edit Privately on Your PC — Zero Cloud Uploads")
        self.empty_title.setAlignment(Qt.AlignCenter)

        self.empty_sub = QLabel(
            "Open a local photograph for instant AI outfit & background editing, 39 film looks,\n"
            "and smart cutout brushes, or drop any image onto the canvas (Ctrl+V)."
        )
        self.empty_sub.setAlignment(Qt.AlignCenter)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(14)
        cards_row.setAlignment(Qt.AlignCenter)

        self.card_open = self._make_onboard_card("Open Local Photo", "Browse JPG, PNG, or WebP\nfrom your computer")
        self.card_gen = self._make_onboard_card("AI Studio Workspace", "Focus the prompt bar below\nto describe any photo edit")

        self.card_open.clicked.connect(self.requestOpen.emit)
        self.card_gen.clicked.connect(self.requestGenerateMode.emit)

        cards_row.addWidget(self.card_open)
        cards_row.addWidget(self.card_gen)

        ov_lay.addWidget(self.empty_eyebrow)
        ov_lay.addWidget(self.empty_title)
        ov_lay.addWidget(self.empty_sub)
        ov_lay.addSpacing(4)
        ov_lay.addLayout(cards_row)
        ov_lay.addSpacing(104)

        self.hud = DraggableDock(self, "TopFloatingHUD")
        hud_lay = QHBoxLayout(self.hud)
        hud_lay.setContentsMargins(8, 5, 8, 5)
        hud_lay.setSpacing(4)

        self.hud_grip = QLabel("::")
        self.hud_grip.setObjectName("DragGrip")
        self.hud_grip.setToolTip("Drag to move toolbar")
        self.hud_grip.setCursor(Qt.OpenHandCursor)

        self.hud_undo = QPushButton("")
        self.hud_undo.setToolTip("Undo (Ctrl+Z)")
        self.hud_undo.setIcon(create_ui_icon("undo"))
        self.hud_redo = QPushButton("")
        self.hud_redo.setToolTip("Redo (Ctrl+Y)")
        self.hud_redo.setIcon(create_ui_icon("redo"))
        self.hud_split = QPushButton("Split Compare")
        self.hud_split.setIcon(create_ui_icon("split"))
        self.hud_split.setCheckable(True)
        self.hud_hold = QPushButton("Hold Original")
        self.hud_hold.setIcon(create_ui_icon("eye"))
        self.hud_clear = QPushButton("Clear")

        self.hud_zoom_out = QPushButton("-")
        self.hud_zoom_out.setFixedWidth(26)
        self.hud_zoom_lbl = QPushButton("100%")
        self.hud_zoom_lbl.setToolTip("Reset Zoom & Pan")
        self.hud_zoom_in = QPushButton("+")
        self.hud_zoom_in.setFixedWidth(26)

        self.hud_view_combo = QComboBox()
        self.hud_view_combo.addItems(["Fit", "1:1", "Fill"])

        self.hud_zoom_out.clicked.connect(lambda: self.adjust_zoom(0.85))
        self.hud_zoom_in.clicked.connect(lambda: self.adjust_zoom(1.18))
        self.hud_zoom_lbl.clicked.connect(self.reset_view)
        self.hud_view_combo.currentTextChanged.connect(self._on_view_mode_changed)

        hud_lay.addWidget(self.hud_grip)
        for b in (
            self.hud_undo, self.hud_redo, self.hud_split, self.hud_hold,
            self.hud_zoom_out, self.hud_zoom_lbl, self.hud_zoom_in
        ):
            b.setCursor(Qt.PointingHandCursor)
            hud_lay.addWidget(b)
        hud_lay.addWidget(self.hud_view_combo)
        self.hud_clear.setCursor(Qt.PointingHandCursor)
        hud_lay.addWidget(self.hud_clear)
        self.hud.hide()

        # One parent owns the idea chips and prompt controls. Moving the dock
        # therefore moves the complete prompt workspace as a single unit.
        self.prompt_dock = DraggableDock(self, "BottomPromptDock")
        pd_lay = QVBoxLayout(self.prompt_dock)
        pd_lay.setContentsMargins(10, 8, 10, 8)
        pd_lay.setSpacing(6)

        self.prompt_input_container = QFrame(self.prompt_dock)
        self.prompt_input_container.setObjectName("PromptInputContainer")
        pic_lay = QVBoxLayout(self.prompt_input_container)
        pic_lay.setContentsMargins(0, 0, 0, 0)
        pic_lay.setSpacing(6)

        self.ideas_strip = QWidget(self.prompt_input_container)
        self.ideas_strip.setObjectName("WorkspaceIdeasStrip")
        ideas_lay = QHBoxLayout(self.ideas_strip)
        ideas_lay.setContentsMargins(0, 0, 0, 0)
        ideas_lay.setSpacing(6)

        self.dock_idea_btns: list[QPushButton] = []
        for _ in range(4):
            ib = QPushButton("✦ Idea")
            ib.setObjectName("IdeaChipBtn")
            ib.setFixedHeight(26)
            ib.setMinimumWidth(0)
            ib.setMaximumWidth(150)
            ib.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            ib.setCursor(Qt.PointingHandCursor)
            ideas_lay.addWidget(ib, 1)
            self.dock_idea_btns.append(ib)

        ideas_lay.addStretch(1)
        self.dock_shuffle_btn = QPushButton("Shuffle")
        self.dock_shuffle_btn.setObjectName("ShufflePillBtn")
        self.dock_shuffle_btn.setFixedHeight(26)
        self.dock_shuffle_btn.setCursor(Qt.PointingHandCursor)
        self.dock_shuffle_btn.setToolTip("Show four new prompt ideas")
        ideas_lay.addWidget(self.dock_shuffle_btn)
        pic_lay.addWidget(self.ideas_strip)

        prompt_row = QHBoxLayout()
        prompt_row.setContentsMargins(0, 0, 0, 0)
        prompt_row.setSpacing(7)

        self.dock_grip = QLabel("::")
        self.dock_grip.setObjectName("DragGrip")
        self.dock_grip.setToolTip("Drag prompt bar")
        self.dock_grip.setCursor(Qt.OpenHandCursor)

        self.prompt_input = WrappingPromptEdit(self.prompt_input_container)
        self.prompt_input.submitRequested.connect(self.promptSubmitted.emit)

        self.recent_btn = QToolButton(self.prompt_input_container)
        self.recent_btn.setObjectName("RecentPromptButton")
        self.recent_btn.setArrowType(Qt.DownArrow)
        self.recent_btn.setToolTip("Recent prompts")
        self.recent_btn.setFixedSize(28, 30)
        self.recent_btn.setPopupMode(QToolButton.InstantPopup)
        self.recent_menu = QMenu(self.recent_btn)
        self.recent_btn.setMenu(self.recent_menu)

        self.dock_ar_combo = QComboBox()
        self.dock_ar_combo.setObjectName("DockSizeCombo")
        self.dock_ar_combo.setFixedSize(112, 30)
        self.dock_ar_combo.setToolTip("Output size")
        for ar_name in ASPECT_RATIOS:
            self.dock_ar_combo.addItem(ar_name)

        self.dock_crop_btn = QPushButton("Crop")
        self.dock_crop_btn.setObjectName("DockCropBtn")
        self.dock_crop_btn.setFixedSize(58, 30)
        self.dock_crop_btn.setCheckable(True)
        self.dock_crop_btn.setCursor(Qt.PointingHandCursor)
        self.dock_crop_btn.setToolTip("Toggle interactive crop canvas (click again or press Enter to apply)")
        self.dock_crop_btn.clicked.connect(lambda checked=False: self.cropToggledFromDock.emit(bool(checked)))

        self.clear_prompt_btn = QPushButton("Clear")
        self.clear_prompt_btn.setObjectName("ClearPromptBtn")
        self.clear_prompt_btn.setFixedSize(54, 30)
        self.clear_prompt_btn.setCursor(Qt.PointingHandCursor)
        self.clear_prompt_btn.clicked.connect(self._on_clear_or_cancel_crop)

        self.dock_run_btn = QPushButton("Generate")
        self.dock_run_btn.setObjectName("DockRunBtn")
        self.dock_run_btn.setFixedSize(104, 32)
        self.dock_run_btn.setCursor(Qt.PointingHandCursor)
        self.dock_run_btn.clicked.connect(self.promptSubmitted.emit)

        prompt_row.addWidget(self.dock_grip)
        prompt_row.addWidget(self.prompt_input, stretch=1)
        prompt_row.addWidget(self.recent_btn)
        prompt_row.addWidget(self.dock_ar_combo)
        prompt_row.addWidget(self.dock_crop_btn)
        prompt_row.addWidget(self.clear_prompt_btn)
        prompt_row.addWidget(self.dock_run_btn)
        pic_lay.addLayout(prompt_row)
        pd_lay.addWidget(self.prompt_input_container)
        self.prompt_input.textChanged.connect(self._position_overlays)
        self.prompt_input.heightAdjusted.connect(lambda _height: self._position_overlays())

        self.apply_theme("dark")

    def set_prompt_mode(self, has_source_image: bool):
        if has_source_image:
            self.prompt_input.setPlaceholderText("Describe the edit you want to make to this photo…")
        else:
            self.prompt_input.setPlaceholderText("Describe a new scene to generate from scratch…")

    def _set_crop_prompt_control(self, active: bool):
        if active:
            self.clear_prompt_btn.setText("Cancel")
            self.clear_prompt_btn.setFixedWidth(66)
            self.clear_prompt_btn.setToolTip("Cancel crop mode without clearing your prompt")
        else:
            self.clear_prompt_btn.setText("Clear")
            self.clear_prompt_btn.setFixedWidth(54)
            self.clear_prompt_btn.setToolTip("Clear the prompt text")
        self._position_overlays()

    def _on_clear_or_cancel_crop(self):
        if self.crop_active:
            self.cancelCropRequested.emit()
        else:
            self.prompt_input.clear()

    def _make_onboard_card(self, title: str, subtitle: str) -> QPushButton:
        btn = QPushButton(f"{title}\n\n{subtitle}")
        btn.setFixedSize(214, 110)
        btn.setCursor(Qt.PointingHandCursor)
        return btn

    def _rebuild_checker_pixmap(self):
        tile = 14
        c1 = QColor("#F4F5F7") if self.theme_mode == "white" else QColor("#15171D")
        c2 = QColor("#E2E5EA") if self.theme_mode == "white" else QColor("#20232B")
        pix = QPixmap(tile * 2, tile * 2)
        painter = QPainter(pix)
        painter.fillRect(0, 0, tile, tile, c1)
        painter.fillRect(tile, 0, tile, tile, c2)
        painter.fillRect(0, tile, tile, tile, c2)
        painter.fillRect(tile, tile, tile, tile, c1)
        painter.end()
        self._checker_pix = pix

    def apply_theme(self, theme: str, accent: str = "#F59E0B"):
        self.theme_mode = theme
        self.accent_color = accent
        accent_q = QColor(accent)
        accent_hover = accent_q.darker(112).name()
        r, g, b, _ = accent_q.getRgb()
        self._rebuild_checker_pixmap()
        if theme == "white":
            self.empty_eyebrow.setStyleSheet("font-size: 10px; font-weight: 800; letter-spacing: 0.6px; color: #2563EB; background: transparent;")
            self.empty_title.setStyleSheet("font-size: 19px; font-weight: 800; color: #111827; background: transparent;")
            self.empty_sub.setStyleSheet("font-size: 12px; color: #4B5563; background: transparent;")
            card_css = f"""
                QPushButton {{
                    background-color: #FFFFFF;
                    color: #111827;
                    border: 1.5px solid #D1D5DB;
                    border-radius: 12px;
                    padding: 12px;
                    font-size: 12px;
                    font-weight: 600;
                }}
                QPushButton:hover {{
                    background-color: #EAECEF;
                    border: 1.5px solid {accent};
                }}
            """
            self.card_open.setStyleSheet(card_css)
            self.card_gen.setStyleSheet(card_css)
            self.hud.setStyleSheet(f"""
                QFrame#TopFloatingHUD {{
                    background-color: rgba(255, 255, 255, 245);
                    border: 1px solid #D1D5DB;
                    border-radius: 10px;
                }}
                QLabel#DragGrip {{ color: #4B5563; font-size: 12px; font-weight: bold; padding: 0 3px; background: transparent; }}
                QPushButton {{ background: transparent; color: #111827; border: 1px solid transparent; border-radius: 7px; padding: 4px 8px; font-size: 11px; font-weight: 600; }}
                QPushButton:hover {{ background: rgba({r}, {g}, {b}, 26); border: 1px solid {accent}; color: #111827; }}
                QPushButton:checked {{ background: rgba({r}, {g}, {b}, 34); color: #111827; border: 1px solid {accent}; }}
                QPushButton:disabled {{ color: #9CA3AF; }}
                QComboBox {{ background-color: #EAECEF; color: #111827; border: 1px solid #D1D5DB; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 600; }}
            """)
            self.ideas_strip.setStyleSheet(f"""
                QPushButton#IdeaChipBtn, QPushButton#ShufflePillBtn {{
                    background-color: rgba(255, 255, 255, 242);
                    color: #111827;
                    border: 1px solid #D1D5DB;
                    border-radius: 13px;
                    padding: 0 10px;
                    font-size: 10.5px;
                    font-weight: 600;
                }}
                QPushButton#IdeaChipBtn:hover, QPushButton#ShufflePillBtn:hover {{
                    border: 1px solid {accent};
                    background-color: #EAECEF;
                }}
            """)
            self.dock_grip.setStyleSheet("color: #4B5563; font-size: 12px; font-weight: 700; background: transparent;")
            self.prompt_dock.setStyleSheet(f"""
                QFrame#BottomPromptDock {{
                    background-color: #FFFFFF;
                    border: 1px solid #D1D5DB;
                    border-radius: 12px;
                }}
                QPlainTextEdit {{
                    background-color: #EAECEF;
                    color: #111827;
                    border: 1px solid transparent;
                    border-radius: 8px;
                    padding: 6px 8px;
                    font-size: 12px;
                }}
                QPlainTextEdit:focus {{ border: 1px solid {accent}; background-color: #FFFFFF; }}
                QPushButton#ClearPromptBtn, QPushButton#DockCropBtn {{
                    background-color: #EAECEF;
                    color: #111827;
                    border: 1px solid #D1D5DB;
                    border-radius: 7px;
                    padding: 4px 9px;
                    font-size: 10.5px;
                    font-weight: 600;
                }}
                QPushButton#ClearPromptBtn:hover, QPushButton#DockCropBtn:hover {{ border-color: {accent}; }}
                QPushButton#DockCropBtn:checked {{ background-color: rgba({r}, {g}, {b}, 34); color: #111827; border: 1px solid {accent}; }}
                QPushButton#DockRunBtn {{
                    background-color: {accent};
                    color: #FFFFFF;
                    border: 1px solid {accent};
                    border-radius: 8px;
                    padding: 5px 12px;
                    font-size: 11.5px;
                    font-weight: 700;
                }}
                QPushButton#DockRunBtn:hover {{ background-color: {accent_hover}; }}
                QComboBox#RecentDockCombo, QComboBox#DockSizeCombo {{
                    background-color: #EAECEF;
                    color: #4B5563;
                    border: 1px solid #D1D5DB;
                    border-radius: 7px;
                    padding: 3px 6px;
                    font-size: 10px;
                    font-weight: 600;
                }}
            """)
            icon_col = "#111827"
        else:
            self.empty_eyebrow.setStyleSheet("font-size: 10px; font-weight: 800; letter-spacing: 0.6px; color: #60A5FA; background: transparent;")
            self.empty_title.setStyleSheet("font-size: 19px; font-weight: 800; color: #E5E7EB; background: transparent;")
            self.empty_sub.setStyleSheet("font-size: 12px; color: #9CA3AF; background: transparent;")
            card_css = f"""
                QPushButton {{
                    background-color: #20232B;
                    color: #E5E7EB;
                    border: 1px solid #323744;
                    border-radius: 12px;
                    padding: 12px;
                    font-size: 12px;
                    font-weight: 600;
                }}
                QPushButton:hover {{
                    background-color: #2A2E39;
                    border: 1.5px solid {accent};
                }}
            """
            self.card_open.setStyleSheet(card_css)
            self.card_gen.setStyleSheet(card_css)
            self.hud.setStyleSheet(f"""
                QFrame#TopFloatingHUD {{
                    background-color: rgba(32, 35, 43, 245);
                    border: 1px solid #323744;
                    border-radius: 10px;
                }}
                QLabel#DragGrip {{ color: #9CA3AF; font-size: 12px; font-weight: bold; padding: 0 3px; background: transparent; }}
                QPushButton {{ background: transparent; color: #E5E7EB; border: 1px solid transparent; border-radius: 7px; padding: 4px 8px; font-size: 11px; font-weight: 600; }}
                QPushButton:hover {{ background: rgba({r}, {g}, {b}, 34); border: 1px solid {accent}; color: #FFFFFF; }}
                QPushButton:checked {{ background: rgba({r}, {g}, {b}, 34); color: #E5E7EB; border: 1px solid {accent}; }}
                QPushButton:disabled {{ color: #6B7280; }}
                QComboBox {{ background-color: #2A2E39; color: #E5E7EB; border: 1px solid #323744; border-radius: 7px; padding: 3px 8px; font-size: 11px; font-weight: 600; }}
            """)
            self.ideas_strip.setStyleSheet(f"""
                QPushButton#IdeaChipBtn, QPushButton#ShufflePillBtn {{
                    background-color: rgba(32, 35, 43, 238);
                    color: #E5E7EB;
                    border: 1px solid #323744;
                    border-radius: 13px;
                    padding: 0 10px;
                    font-size: 10.5px;
                    font-weight: 600;
                }}
                QPushButton#IdeaChipBtn:hover, QPushButton#ShufflePillBtn:hover {{
                    border: 1px solid {accent};
                    background-color: #2A2E39;
                }}
            """)
            self.dock_grip.setStyleSheet("color: #9CA3AF; font-size: 12px; font-weight: 700; background: transparent;")
            self.prompt_dock.setStyleSheet(f"""
                QFrame#BottomPromptDock {{
                    background-color: #20232B;
                    border: 1px solid #323744;
                    border-radius: 12px;
                }}
                QPlainTextEdit {{
                    background-color: #2A2E39;
                    color: #E5E7EB;
                    border: 1px solid transparent;
                    border-radius: 8px;
                    padding: 6px 8px;
                    font-size: 12px;
                }}
                QPlainTextEdit:focus {{ border: 1px solid {accent}; }}
                QPushButton#ClearPromptBtn, QPushButton#DockCropBtn {{
                    background-color: #2A2E39;
                    color: #E5E7EB;
                    border: 1px solid #323744;
                    border-radius: 7px;
                    padding: 4px 9px;
                    font-size: 10.5px;
                    font-weight: 600;
                }}
                QPushButton#ClearPromptBtn:hover, QPushButton#DockCropBtn:hover {{ border-color: {accent}; }}
                QPushButton#DockCropBtn:checked {{ background-color: rgba({r}, {g}, {b}, 34); color: #E5E7EB; border: 1px solid {accent}; }}
                QPushButton#DockRunBtn {{
                    background-color: {accent};
                    color: #111827;
                    border: 1px solid {accent};
                    border-radius: 8px;
                    padding: 5px 12px;
                    font-size: 11.5px;
                    font-weight: 700;
                }}
                QPushButton#DockRunBtn:hover {{ background-color: {accent_hover}; }}
                QComboBox#RecentDockCombo, QComboBox#DockSizeCombo {{
                    background-color: #2A2E39;
                    color: #9CA3AF;
                    border: 1px solid #323744;
                    border-radius: 7px;
                    padding: 3px 6px;
                    font-size: 10px;
                    font-weight: 600;
                }}
            """)
            icon_col = "#E5E7EB"

        self.hud_undo.setIcon(create_ui_icon("undo", icon_col))
        self.hud_redo.setIcon(create_ui_icon("redo", icon_col))
        self.hud_split.setIcon(create_ui_icon("split", icon_col))
        self.hud_hold.setIcon(create_ui_icon("eye", icon_col))
        self.dock_crop_btn.setIcon(create_ui_icon("crop", icon_col, 14))
        self.dock_shuffle_btn.setIcon(create_ui_icon("shuffle", icon_col, 13))
        self.update()

    def start_crop_mode(self, aspect_ratio: float | None):
        active = self._edit_pix or self._orig_pix
        if not active or active.isNull():
            return
        self.brush_mode = "off"
        self.crop_active = True
        self._set_crop_prompt_control(True)
        self.crop_aspect = aspect_ratio
        self.dock_crop_btn.blockSignals(True)
        self.dock_crop_btn.setChecked(True)
        self.dock_crop_btn.blockSignals(False)
        iw, ih = float(active.width()), float(active.height())

        if aspect_ratio is None:
            self.crop_norm_rect = QRectF(0.05, 0.05, 0.90, 0.90)
        else:
            norm_ratio = aspect_ratio * (ih / max(1.0, iw))
            if norm_ratio <= 1.0:
                nh = 0.88
                nw = nh * norm_ratio
            else:
                nw = 0.88
                nh = nw / norm_ratio
            self.crop_norm_rect = QRectF((1.0 - nw) / 2.0, (1.0 - nh) / 2.0, nw, nh)
        self.update()

    def expand_crop_canvas_bounds(self, pad_ratio: float = 0.12):
        if not self.crop_active:
            self.start_crop_mode(None)
        r = self.crop_norm_rect
        dw = r.width() * pad_ratio
        dh = r.height() * pad_ratio
        self.crop_norm_rect = QRectF(r.left() - dw, r.top() - dh, r.width() + 2 * dw, r.height() + 2 * dh)
        self.update()

    def cancel_crop_mode(self):
        self.crop_active = False
        self._set_crop_prompt_control(False)
        self._crop_drag_mode = None
        self.dock_crop_btn.blockSignals(True)
        self.dock_crop_btn.setChecked(False)
        self.dock_crop_btn.blockSignals(False)
        host = self.window()
        if hasattr(host, "current_image"):
            self.dock_ar_combo.setEnabled(not bool(host.current_image or host.edited_image))
        self.setCursor(Qt.ArrowCursor)
        self.update()

    def get_crop_pixel_box(self) -> tuple[int, int, int, int] | None:
        active = self._edit_pix or self._orig_pix
        if not self.crop_active or not active or active.isNull():
            return None
        iw, ih = active.width(), active.height()
        r = self.crop_norm_rect
        left = int(round(r.left() * iw))
        top = int(round(r.top() * ih))
        right = int(round(r.right() * iw))
        bottom = int(round(r.bottom() * ih))
        return (left, top, right, bottom)

    def _crop_widget_rect(self, img_rect: QRectF) -> QRectF:
        r = self.crop_norm_rect
        return QRectF(
            img_rect.left() + r.left() * img_rect.width(),
            img_rect.top() + r.top() * img_rect.height(),
            r.width() * img_rect.width(),
            r.height() * img_rect.height(),
        )

    def _hit_test_crop_handle(self, pos: QPointF, crop_w_rect: QRectF) -> str | None:
        tol = 13.0
        corners = {
            "tl": crop_w_rect.topLeft(),
            "tr": crop_w_rect.topRight(),
            "bl": crop_w_rect.bottomLeft(),
            "br": crop_w_rect.bottomRight(),
        }
        for name, c_pt in corners.items():
            if (pos - c_pt).manhattanLength() <= tol * 1.4:
                return name
        if crop_w_rect.contains(pos):
            return "move"
        return None

    def set_brush_mode(self, mode: str, radius: int = 28):
        self.brush_mode = mode
        self.brush_radius = radius
        if mode != "off":
            self.cancel_crop_mode()
            self.setCursor(Qt.CrossCursor)
            self._init_scribble_mask_if_needed()
        else:
            self.setCursor(Qt.SplitHCursor if self.split_mode else Qt.ArrowCursor)
        self.update()

    def _init_scribble_mask_if_needed(self):
        active = self._edit_pix or self._orig_pix
        if active and not active.isNull():
            w, h = active.width(), active.height()
            if self._scribble_mask is None or self._scribble_mask.shape != (h, w):
                self._scribble_mask = np.full((h, w), 128, dtype=np.uint8)
                self._rebuild_mask_overlay()

    def clear_scribble_mask(self):
        self._scribble_mask = None
        self._mask_overlay_pix = None
        self.update()

    def get_scribble_mask(self) -> np.ndarray | None:
        if self._scribble_mask is None:
            return None
        if np.all(self._scribble_mask == 128):
            return None
        return self._scribble_mask.copy()

    def _rebuild_mask_overlay(self):
        if self._scribble_mask is None:
            self._mask_overlay_pix = None
            return
        h, w = self._scribble_mask.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        restore_px = self._scribble_mask > 200
        erase_px = self._scribble_mask < 55
        rgba[restore_px] = [16, 185, 129, 128]
        rgba[erase_px] = [244, 63, 94, 128]
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
        self._mask_overlay_pix = QPixmap.fromImage(qimg)

    def _paint_scribble_at(self, widget_pos: QPoint):
        active = self._edit_pix or self._orig_pix
        if self._scribble_mask is None or not active or active.isNull():
            return
        r = self._get_drawn_rect(active)
        if r.width() <= 1 or r.height() <= 1:
            return
        nx = (widget_pos.x() - r.left()) / r.width()
        ny = (widget_pos.y() - r.top()) / r.height()
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            return
        h, w = self._scribble_mask.shape
        ix = int(nx * w)
        iy = int(ny * h)
        scaled_radius = max(3, int(self.brush_radius * (w / max(1.0, r.width()))))
        val_map = {"restore": 255, "simple_restore": 218, "erase": 0, "simple_erase": 38}
        val = val_map.get(self.brush_mode, 128)
        if self._last_brush_pt is not None:
            cv2.line(self._scribble_mask, self._last_brush_pt, (ix, iy), val, thickness=scaled_radius * 2)
        cv2.circle(self._scribble_mask, (ix, iy), scaled_radius, val, -1)
        self._last_brush_pt = (ix, iy)
        self._rebuild_mask_overlay()
        self.update()

    def set_processing(self, active: bool):
        self._is_processing = bool(active)
        if self._is_processing:
            self._processing_angle = 0
            self._processing_timer.start()
        else:
            self._processing_timer.stop()
        self.update()

    def _tick_processing_indicator(self):
        # Rotate a small progress ring in the status badge instead of sweeping
        # a blue gradient across and obscuring the photograph.
        self._processing_angle = (self._processing_angle + 18) % 360
        self.update()

    def set_images(self, orig_path: str | None, edit_path: str | None):
        self._orig_pix = QPixmap(orig_path) if orig_path and Path(orig_path).exists() else None
        self._edit_pix = QPixmap(edit_path) if edit_path and Path(edit_path).exists() else None
        self._live_preview_pix = None
        has_any = (self._orig_pix is not None and not self._orig_pix.isNull())
        self.empty_overlay.setVisible(not has_any)
        self.hud.setVisible(has_any)
        self.dock_run_btn.setText("Apply Edit" if has_any else "Generate")
        self.dock_crop_btn.setEnabled(has_any)
        self.dock_ar_combo.setEnabled(not has_any or self.crop_active)
        self._position_overlays()
        self.update()

    def set_live_preview_pixmap(self, pix: QPixmap | None):
        self._live_preview_pix = pix
        self.update()

    def set_split_mode(self, enabled: bool):
        self.split_mode = enabled
        self.setCursor(Qt.SplitHCursor if enabled else (Qt.CrossCursor if self.brush_mode != "off" else Qt.ArrowCursor))
        if enabled:
            self.split_ratio = 0.08
            self._split_target = 0.5
            self._split_anim_timer.start()
        self.update()

    def _tick_split_anim(self):
        diff = self._split_target - self.split_ratio
        if abs(diff) < 0.005:
            self.split_ratio = self._split_target
            self._split_anim_timer.stop()
        else:
            self.split_ratio += diff * 0.22
        self.update()

    def set_force_original(self, val: bool):
        self._force_original = val
        self.update()

    def adjust_zoom(self, factor: float):
        self.zoom_factor = max(0.25, min(5.0, self.zoom_factor * factor))
        self.hud_zoom_lbl.setText(f"{int(round(self.zoom_factor * 100))}%")
        self.update()

    def reset_view(self):
        self.zoom_factor = 1.0
        self.pan_offset = QPoint(0, 0)
        self.hud_zoom_lbl.setText("100%")
        self.update()

    def _on_view_mode_changed(self, txt: str):
        if "1:1" in txt:
            self.view_mode = "1:1"
        elif "Fill" in txt:
            self.view_mode = "Fill"
        else:
            self.view_mode = "Fit"
        self.zoom_factor = 1.0
        self.pan_offset = QPoint(0, 0)
        self.hud_zoom_lbl.setText("100%")
        self.update()

    def wheelEvent(self, event):
        if self._orig_pix and not self._orig_pix.isNull():
            delta = event.angleDelta().y()
            if delta > 0:
                self.adjust_zoom(1.12)
            elif delta < 0:
                self.adjust_zoom(0.89)
            event.accept()
            return
        super().wheelEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_overlays()

    def _position_overlays(self):
        self.empty_overlay.setGeometry(self.rect())

        self.hud.adjustSize()
        if not self.hud._user_positioned:
            hx = (self.width() - self.hud.width()) // 2
            self.hud.move(max(12, hx), 14)
        else:
            max_x = max(8, self.width() - self.hud.width() - 8)
            max_y = max(8, self.height() - self.hud.height() - 8)
            self.hud.move(max(8, min(max_x, self.hud.x())), max(8, min(max_y, self.hud.y())))

        dock_w = min(860, max(380, self.width() - 28))
        self.prompt_dock.setFixedWidth(dock_w)
        self.prompt_dock.adjustSize()
        if not self.prompt_dock._user_positioned:
            px = (self.width() - self.prompt_dock.width()) // 2
            py = self.height() - self.prompt_dock.height() - 12
            self.prompt_dock.move(max(12, px), max(12, py))
        else:
            max_x = max(8, self.width() - self.prompt_dock.width() - 8)
            max_y = max(8, self.height() - self.prompt_dock.height() - 8)
            self.prompt_dock.move(max(8, min(max_x, self.prompt_dock.x())), max(8, min(max_y, self.prompt_dock.y())))

        # Ideas and prompt field are children of the same dock; no separate
        # coordinate positioning is necessary (or allowed to drift out of sync).
        self.prompt_dock.show()
        self.prompt_dock.raise_()
        self.update()

    def _get_drawn_rect(self, pix: QPixmap) -> QRectF:
        top_reserve = 58
        dock = getattr(self, "prompt_dock", None)
        # Keep the photo clear of the prompt dock as its editor grows with text.
        bot_reserve = max(128, dock.height() + 22 if dock is not None else 128)
        pad_x = 34
        avail_w = max(10, self.width() - pad_x * 2)
        avail_h = max(10, self.height() - top_reserve - bot_reserve)

        if self.view_mode == "1:1":
            base_w, base_h = float(pix.width()), float(pix.height())
        elif self.view_mode == "Fill":
            scaled_size = pix.size().scaled(avail_w, avail_h, Qt.KeepAspectRatioByExpanding)
            base_w, base_h = float(scaled_size.width()), float(scaled_size.height())
        else:
            scaled_size = pix.size().scaled(avail_w, avail_h, Qt.KeepAspectRatio)
            base_w, base_h = float(scaled_size.width()), float(scaled_size.height())

        scale_adjust = 0.84 if self.crop_active else 1.0
        w = base_w * self.zoom_factor * scale_adjust
        h = base_h * self.zoom_factor * scale_adjust
        x = (self.width() - w) / 2.0 + self.pan_offset.x()
        y = top_reserve + (avail_h - h) / 2.0 + self.pan_offset.y()
        return QRectF(x, y, w, h)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)

        if self.theme_mode == "white":
            p.setBrush(QBrush(QColor("#E6E8EC")))
            p.setPen(QPen(QColor("#D1D5DB"), 1.2))
        else:
            p.setBrush(QBrush(QColor("#0F1116")))
            p.setPen(QPen(QColor("#323744"), 1.2))
        p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 12, 12)

        active = (
            self._orig_pix
            if self._force_original
            else (self._live_preview_pix or self._edit_pix or self._orig_pix)
        )
        if not active or active.isNull():
            p.end()
            return

        target_rect = self._get_drawn_rect(active)

        p.save()
        p.setClipRect(self.rect().adjusted(4, 4, -4, -4))

        board_rect = target_rect.united(self._crop_widget_rect(target_rect)) if self.crop_active else target_rect
        if self._checker_pix is None or self._checker_pix.isNull():
            self._rebuild_checker_pixmap()
        p.save()
        p.setClipRect(board_rect, Qt.IntersectClip)
        p.drawTiledPixmap(board_rect.toRect(), self._checker_pix)
        p.restore()

        p.save()
        p.setClipRect(target_rect, Qt.IntersectClip)
        if self.split_mode and not self._force_original and self._orig_pix and (self._live_preview_pix or self._edit_pix):
            edit_source = self._live_preview_pix or self._edit_pix
            split_x = target_rect.left() + target_rect.width() * self.split_ratio

            p.setClipRect(QRectF(target_rect.left(), target_rect.top(), split_x - target_rect.left(), target_rect.height()))
            p.drawPixmap(target_rect.toRect(), self._orig_pix)

            p.setClipRect(QRectF(split_x, target_rect.top(), target_rect.right() - split_x, target_rect.height()))
            p.drawPixmap(target_rect.toRect(), edit_source)

            p.setClipRect(target_rect)
            p.setPen(QPen(QColor(self.accent_color), 2.2))
            p.drawLine(int(split_x), int(target_rect.top()), int(split_x), int(target_rect.bottom()))

            cy = int(target_rect.center().y())
            p.setBrush(QBrush(QColor(self.accent_color)))
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.drawEllipse(int(split_x) - 11, cy - 11, 22, 22)
        else:
            p.drawPixmap(target_rect.toRect(), active)

        if self._mask_overlay_pix is not None and self.brush_mode != "off":
            p.drawPixmap(target_rect.toRect(), self._mask_overlay_pix)
        p.restore()

        if self.crop_active:
            cw = self._crop_widget_rect(target_rect)
            outer_path = QPainterPath()
            outer_path.addRect(QRectF(self.rect()))
            inner_path = QPainterPath()
            inner_path.addRect(cw)
            dim_path = outer_path.subtracted(inner_path)
            p.fillPath(dim_path, QBrush(QColor(0, 0, 0, 130)))

            p.setPen(QPen(QColor("#38BDF8"), 2.0))
            p.setBrush(Qt.NoBrush)
            p.drawRect(cw)

            p.setPen(QPen(QColor(255, 255, 255, 110), 1.0, Qt.DashLine))
            for step in (1.0 / 3.0, 2.0 / 3.0):
                gx = cw.left() + cw.width() * step
                gy = cw.top() + cw.height() * step
                p.drawLine(QPointF(gx, cw.top()), QPointF(gx, cw.bottom()))
                p.drawLine(QPointF(cw.left(), gy), QPointF(cw.right(), gy))

            p.setBrush(QBrush(QColor("#ffffff")))
            p.setPen(QPen(QColor("#4f46e5"), 2.0))
            for pt in (cw.topLeft(), cw.topRight(), cw.bottomLeft(), cw.bottomRight()):
                p.drawRect(QRectF(pt.x() - 6.0, pt.y() - 6.0, 12.0, 12.0))

            box_px = self.get_crop_pixel_box()
            if box_px:
                bw = box_px[2] - box_px[0]
                bh = box_px[3] - box_px[1]
                is_exp = box_px[0] < 0 or box_px[1] < 0 or box_px[2] > active.width() or box_px[3] > active.height()
                tag = f"{bw} x {bh} px" + (" (Canvas Expanded)" if is_exp else " (Press Crop or Enter to Apply)")
                p.setPen(QPen(QColor("#ffffff")))
                p.setFont(QFont("Segoe UI", 9, QFont.Bold))
                p.drawText(QPointF(cw.left() + 4, max(76.0, cw.top() - 6)), tag)

        if self.brush_mode != "off" and self._hover_pos is not None:
            ring_col = QColor("#10b981") if "restore" in self.brush_mode else QColor("#f43f5e")
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(ring_col, 2.0))
            p.drawEllipse(self._hover_pos, self.brush_radius, self.brush_radius)

        if self._is_processing:
            # Quiet active-state frame around the image. The image itself stays
            # unobscured; progress is communicated by a compact glass badge.
            accent = QColor(self.accent_color)
            accent.setAlpha(175)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(accent, 1.6))
            p.drawRoundedRect(target_rect.adjusted(1.5, 1.5, -1.5, -1.5), 9, 9)

            badge_w, badge_h = 226.0, 46.0
            badge_x = target_rect.center().x() - badge_w / 2.0
            badge_x = max(10.0, min(self.width() - badge_w - 10.0, badge_x))
            badge_y = max(12.0, target_rect.top() + 14.0)
            badge_rect = QRectF(badge_x, badge_y, badge_w, badge_h)

            if self.theme_mode == "white":
                badge_fill = QColor(255, 255, 255, 242)
                badge_border = QColor(148, 163, 184, 150)
                primary_text = QColor("#111827")
                secondary_text = QColor("#64748B")
            else:
                badge_fill = QColor(17, 20, 29, 238)
                badge_border = QColor(255, 255, 255, 42)
                primary_text = QColor("#F8FAFC")
                secondary_text = QColor("#A1A1AA")

            p.setPen(QPen(badge_border, 1.0))
            p.setBrush(QBrush(badge_fill))
            p.drawRoundedRect(badge_rect, 13, 13)

            ring_rect = QRectF(badge_rect.left() + 14.0, badge_rect.top() + 13.0, 20.0, 20.0)
            ring_pen = QPen(QColor(self.accent_color), 2.3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            p.setBrush(Qt.NoBrush)
            p.setPen(ring_pen)
            p.drawArc(ring_rect, int(-self._processing_angle * 16), int(275 * 16))

            p.setPen(primary_text)
            p.setFont(QFont("Segoe UI", 9, QFont.DemiBold))
            p.drawText(QPointF(badge_rect.left() + 44.0, badge_rect.top() + 21.0), "Applying your changes")
            p.setPen(secondary_text)
            p.setFont(QFont("Segoe UI", 8, QFont.Normal))
            p.drawText(QPointF(badge_rect.left() + 44.0, badge_rect.top() + 35.0), "Your original photo stays untouched")

        p.restore()
        p.end()

    def mousePressEvent(self, event):
        active = self._edit_pix or self._orig_pix
        if self.crop_active and event.button() == Qt.LeftButton and active and not active.isNull():
            img_r = self._get_drawn_rect(active)
            cw = self._crop_widget_rect(img_r)
            mode = self._hit_test_crop_handle(event.position(), cw)
            if mode is not None:
                self._crop_drag_mode = mode
                self._crop_drag_start_pt = event.position()
                self._crop_drag_start_rect = QRectF(self.crop_norm_rect)
                event.accept()
                return

        if self.brush_mode != "off" and event.button() == Qt.LeftButton and active:
            self._painting_brush = True
            self._last_brush_pt = None
            self._paint_scribble_at(event.position().toPoint())
            event.accept()
            return

        if self.split_mode and event.button() == Qt.LeftButton and self._orig_pix:
            self._dragging_split = True
            self._update_split_from_x(event.position().x())
        elif event.button() == Qt.LeftButton and self._orig_pix and (self.zoom_factor > 1.0 or self.view_mode != "Fit"):
            self._panning = True
            self._pan_start = event.position().toPoint() - self.pan_offset
            self.setCursor(Qt.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        self._hover_pos = event.position().toPoint()
        active = self._edit_pix or self._orig_pix

        if self.crop_active and active and not active.isNull():
            img_r = self._get_drawn_rect(active)
            if self._crop_drag_mode is not None:
                dx = (event.position().x() - self._crop_drag_start_pt.x()) / max(1.0, img_r.width())
                dy = (event.position().y() - self._crop_drag_start_pt.y()) / max(1.0, img_r.height())
                sr = self._crop_drag_start_rect
                if self._crop_drag_mode == "move":
                    self.crop_norm_rect = QRectF(sr.left() + dx, sr.top() + dy, sr.width(), sr.height())
                else:
                    l, t, r, b = sr.left(), sr.top(), sr.right(), sr.bottom()
                    if "l" in self._crop_drag_mode:
                        l = min(r - 0.08, l + dx)
                    if "r" in self._crop_drag_mode:
                        r = max(l + 0.08, r + dx)
                    if "t" in self._crop_drag_mode:
                        t = min(b - 0.08, t + dy)
                    if "b" in self._crop_drag_mode:
                        b = max(t + 0.08, b + dy)

                    nw = r - l
                    nh = b - t
                    if self.crop_aspect is not None:
                        iw, ih = float(active.width()), float(active.height())
                        norm_ratio = self.crop_aspect * (ih / max(1.0, iw))
                        nh = nw / max(0.05, norm_ratio)
                        if "t" in self._crop_drag_mode:
                            t = b - nh
                        else:
                            b = t + nh
                    self.crop_norm_rect = QRectF(l, t, nw, nh)
                self.update()
                event.accept()
                return
            else:
                cw = self._crop_widget_rect(img_r)
                hit = self._hit_test_crop_handle(event.position(), cw)
                if hit in ("tl", "br"):
                    self.setCursor(Qt.SizeFDiagCursor)
                elif hit in ("tr", "bl"):
                    self.setCursor(Qt.SizeBDiagCursor)
                elif hit == "move":
                    self.setCursor(Qt.SizeAllCursor)
                else:
                    self.setCursor(Qt.ArrowCursor)

        if self._painting_brush and self.brush_mode != "off":
            self._paint_scribble_at(self._hover_pos)
            event.accept()
            return
        if self.brush_mode != "off":
            self.update()
        if self._dragging_split and self.split_mode:
            self._update_split_from_x(event.position().x())
        elif self._panning:
            self.pan_offset = event.position().toPoint() - self._pan_start
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._crop_drag_mode = None
        self._painting_brush = False
        self._last_brush_pt = None
        self._dragging_split = False
        if self._panning:
            self._panning = False
            self.setCursor(Qt.SplitHCursor if self.split_mode else (Qt.CrossCursor if self.brush_mode != "off" else Qt.ArrowCursor))
        super().mouseReleaseEvent(event)

    def _update_split_from_x(self, mouse_x: float):
        if not self._orig_pix:
            return
        r = self._get_drawn_rect(self._orig_pix)
        rel = (mouse_x - r.left()) / max(1.0, r.width())
        self.split_ratio = max(0.04, min(0.96, rel))
        self.update()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if any(u.isLocalFile() and is_safe_image_path(u.toLocalFile()) for u in urls):
                event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if is_safe_image_path(path):
                self.fileDropped.emit(path)
                break




class BackdropPreviewCanvas(QWidget):
    """Drag-to-position preview for a custom backdrop. Scaling is uniform; never stretches."""
    def __init__(self, image_path: str, output_size: tuple[int, int], parent=None):
        super().__init__(parent)
        self.source = Image.open(image_path).convert("RGBA")
        self._pixmap = pil_rgba_to_qpixmap(self.source)
        self.output_size = output_size
        self.scale = 1.0
        self.offset = QPointF(0, 0)
        self._drag_origin = None
        self._offset_origin = QPointF(0, 0)
        self.setMinimumSize(560, 340)
        self.setMouseTracking(True)

    def _base_rect(self):
        ow, oh = self.output_size
        cw, ch = max(1, self.width()), max(1, self.height())
        scale = max(cw / ow, ch / oh)
        bw, bh = ow * scale, oh * scale
        return QRectF((cw - bw) / 2, (ch - bh) / 2, bw, bh)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor("#111827"))
        base = self._base_rect()
        cx, cy = self.width() / 2, self.height() / 2
        w, h = base.width() * self.scale, base.height() * self.scale
        target = QRectF(cx - w / 2 + self.offset.x(), cy - h / 2 + self.offset.y(), w, h)
        painter.setClipRect(self.rect())
        painter.drawPixmap(target.toRect(), self._pixmap)
        painter.setPen(QPen(QColor("#38bdf8"), 2))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(self.rect().adjusted(1, 1, -2, -2))
        painter.setPen(QColor("#ffffff"))
        painter.drawText(12, 24, "Drag to reposition • use Scale below to zoom the backdrop")
        painter.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_origin = event.position()
            self._offset_origin = QPointF(self.offset)
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_origin is not None:
            delta = event.position() - self._drag_origin
            self.offset = self._offset_origin + delta
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_origin = None
        self.setCursor(Qt.OpenHandCursor)
        super().mouseReleaseEvent(event)

    def set_scale(self, value: int):
        self.scale = max(0.5, min(3.0, value / 100.0))
        self.update()

    def render_image(self) -> Image.Image:
        ow, oh = self.output_size
        cw, ch = max(1, self.width()), max(1, self.height())
        cover = max(ow / self.source.width, oh / self.source.height)
        scale = cover * self.scale
        nw = max(1, int(round(self.source.width * scale)))
        nh = max(1, int(round(self.source.height * scale)))
        resized = self.source.resize((nw, nh), Image.Resampling.LANCZOS)
        out = Image.new("RGBA", (ow, oh), (18, 24, 38, 255))
        # Convert preview-space offsets into output-canvas pixels.
        px_per_out_x = cw / float(ow)
        px_per_out_y = ch / float(oh)
        left = int(round((ow - nw) / 2 + self.offset.x() / px_per_out_x))
        top = int(round((oh - nh) / 2 + self.offset.y() / px_per_out_y))
        out.alpha_composite(resized, (left, top))
        return out


class BackdropPositionDialog(QDialog):
    def __init__(self, image_path: str, output_size: tuple[int, int], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Position Custom Backdrop")
        self.setModal(True)
        self.resize(720, 500)
        layout = QVBoxLayout(self)
        self.canvas = BackdropPreviewCanvas(image_path, output_size, self)
        layout.addWidget(self.canvas, stretch=1)
        scale_row = QHBoxLayout()
        scale_row.addWidget(QLabel("Backdrop Scale"))
        self.scale_slider = QSlider(Qt.Horizontal)
        self.scale_slider.setRange(50, 300)
        self.scale_slider.setValue(100)
        self.scale_slider.valueChanged.connect(self.canvas.set_scale)
        scale_row.addWidget(self.scale_slider, stretch=1)
        layout.addLayout(scale_row)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel | QDialogButtonBox.Ok)
        buttons.button(QDialogButtonBox.Ok).setText("Apply")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def result_image(self) -> Image.Image:
        return self.canvas.render_image()


def _qt_object_is_valid(obj) -> bool:
    """Check the Shiboken wrapper before calling into a Qt C++ object."""
    if obj is None:
        return False
    try:
        return bool(shiboken6.isValid(obj))
    except Exception:
        return False


def _safe_thread_running(worker) -> bool:
    if not _qt_object_is_valid(worker):
        return False
    try:
        return bool(worker.isRunning())
    except RuntimeError:
        return False


class ImikeepWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Imikeep Studio")
        self.resize(int(_CFG.get("window_width", 1400)), int(_CFG.get("window_height", 880)))
        self.setMinimumSize(1120, 700)

        saved_theme = _CFG.get("theme", "dark")
        self.theme_mode = "white" if saved_theme in ("white", "light") else "dark"
        self.simple_mode = bool(_CFG.get("simple_mode", False))
        self.accent_color = "#F59E0B" if self.theme_mode == "dark" else "#B45309"
        self.current_image: str | None = None
        self.edited_image: str | None = None
        self.subject_source_image: str | None = None
        self.cutout_rgba_path: str | None = None

        self.history: list[str] = []
        self.history_idx: int = -1
        self.dl_worker: DownloadWorker | None = None
        self.worker: EditWorker | None = None
        self._retired_workers: list[QThread] = []
        self._is_busy: bool = False
        self.recent_prompts: list[str] = list(_CFG.get("recent_prompts", []))[:3]
        self.ai_generation_history: list[dict] = [
            entry for entry in _CFG.get("ai_generation_history", [])
            if isinstance(entry, dict) and entry.get("path") and entry.get("source")
            and Path(entry.get("path", "")).exists()
        ][-60:]
        self._pending_generation_source: str | None = None
        self.active_filter: str = "Original"
        self.filter_thumbs: dict[str, FilterCardButton] = {}
        self._preset_slots: list = []
        self._action_buttons: list[QPushButton] = []

        self.ram_gb, self.gpu_name = detect_hardware()
        valid_sd = find_valid_sd_binary()
        if valid_sd:
            self.engine_tag = f"Local Diffusion Ready ({valid_sd.name})"
        elif (BIN_DIR / "sd.exe").exists() or (BIN_DIR / "sd-cli.exe").exists():
            self.engine_tag = "Invalid bin/sd.exe"
        else:
            self.engine_tag = "Instant Local Engine"

        central = QWidget()
        central.setObjectName("AppRoot")
        self.setCentralWidget(central)
        outer_lay = QVBoxLayout(central)
        outer_lay.setContentsMargins(8, 6, 8, 6)
        outer_lay.setSpacing(6)

        # Top toolbar.
        self.top_header = QFrame()
        self.top_header.setObjectName("TopChrome")
        self.top_header.setFixedHeight(50)
        th_lay = QHBoxLayout(self.top_header)
        th_lay.setContentsMargins(12, 5, 12, 5)
        th_lay.setSpacing(9)
        self.logo_lbl = QLabel()
        self.logo_lbl.setFixedSize(24, 24)
        self.brand_lbl = QLabel("Imikeep Studio")
        self.brand_lbl.setObjectName("BrandTitle")
        self.brand_lbl.setFont(QFont("Segoe UI", 11, QFont.Bold))
        th_lay.addWidget(self.logo_lbl)
        th_lay.addWidget(self.brand_lbl)
        self.privacy_pill = QLabel("LOCAL ONLY")
        self.privacy_pill.setObjectName("PrivacyPill")
        self.privacy_pill.setAlignment(Qt.AlignCenter)
        self.privacy_pill.setFixedHeight(22)
        th_lay.addWidget(self.privacy_pill)
        th_lay.addStretch()

        self.top_open_btn = QPushButton("Open Photo")
        self.top_open_btn.setIcon(create_ui_icon("open", "#F59E0B", 16))
        self.top_open_btn.clicked.connect(self.open_photo)
        self.top_paste_btn = QPushButton("Paste")
        self.top_paste_btn.setIcon(create_ui_icon("paste", "#9CA3AF", 16))
        self.top_paste_btn.clicked.connect(self.paste_from_clipboard)
        self.top_copy_btn = QPushButton("Copy")
        self.top_copy_btn.setIcon(create_ui_icon("copy", "#9CA3AF", 16))
        self.top_copy_btn.clicked.connect(self.copy_to_clipboard)
        self.top_undo_btn = QPushButton()
        self.top_undo_btn.setFixedWidth(32)
        self.top_undo_btn.setIcon(create_ui_icon("undo", "#9CA3AF", 16))
        self.top_undo_btn.setIconSize(QSize(16, 16))
        self.top_undo_btn.setToolTip("Undo (Ctrl+Z)")
        self.top_undo_btn.clicked.connect(self.undo_edit)
        self.top_redo_btn = QPushButton()
        self.top_redo_btn.setFixedWidth(32)
        self.top_redo_btn.setIcon(create_ui_icon("redo", "#9CA3AF", 16))
        self.top_redo_btn.setIconSize(QSize(16, 16))
        self.top_redo_btn.setToolTip("Redo (Ctrl+Y)")
        self.top_redo_btn.clicked.connect(self.redo_edit)
        self.theme_top_btn = QPushButton("☼")
        self.theme_top_btn.setObjectName("ThemeToggle")
        self.theme_top_btn.setFixedWidth(32)
        self.theme_top_btn.setToolTip("Switch to light theme")
        self.theme_top_btn.setAccessibleName("Toggle light and dark theme")
        self.theme_top_btn.clicked.connect(
            lambda: self.set_theme("white" if self.theme_mode == "dark" else "dark")
        )
        self.save_top_btn = QPushButton("Export Photo")
        self.save_top_btn.setObjectName("PrimaryAction")
        self.save_top_btn.clicked.connect(self.save_photo)
        for btn in (self.top_open_btn, self.top_paste_btn, self.top_copy_btn,
                    self.top_undo_btn, self.top_redo_btn, self.theme_top_btn, self.save_top_btn):
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFixedHeight(30)
            th_lay.addWidget(btn)
        outer_lay.addWidget(self.top_header)

        # Left feature navigation rail — Studio, Tone, Filters, Cutout, Settings.
        body_lay = QHBoxLayout()
        body_lay.setContentsMargins(0, 0, 0, 0)
        body_lay.setSpacing(0)

        self.tool_rail = QFrame()
        self.tool_rail.setObjectName("ToolRail")
        self.tool_rail.setFixedWidth(68)
        rail_lay = QVBoxLayout(self.tool_rail)
        rail_lay.setContentsMargins(6, 8, 6, 8)
        rail_lay.setSpacing(7)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_btns = []
        self.nav_icon_kinds = ["studio", "tone", "filters", "cutout", "settings"]
        nav_specs = [
            ("Studio", 0),
            ("Tone", 1),
            ("Filters", 2),
            ("Cutout", 3),
            ("Settings", 4),
        ]
        for (label_txt, idx), icon_kind in zip(nav_specs, self.nav_icon_kinds):
            nb = QToolButton()
            nb.setObjectName("NavButton")
            nb.setText(label_txt)
            nb.setIcon(create_ui_icon(icon_kind, "#9CA3AF", 19))
            nb.setIconSize(QSize(19, 19))
            nb.setCheckable(True)
            nb.setFixedSize(56, 58)
            nb.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            nb.setCursor(Qt.PointingHandCursor)
            nb.setToolTip(label_txt)
            self.nav_group.addButton(nb, idx)
            rail_lay.addWidget(nb, alignment=Qt.AlignHCenter)
            self.nav_btns.append(nb)
        saved_tab = int(_CFG.get("active_tab", 0))
        saved_tab = saved_tab if 0 <= saved_tab < len(self.nav_btns) else 0
        self.nav_btns[saved_tab].setChecked(True)
        self.nav_group.idClicked.connect(self.switch_inspector_page)
        rail_lay.addStretch(1)
        body_lay.addWidget(self.tool_rail)

        # Central image viewport.
        self.viewport = InteractiveViewport()
        self.viewport.fileDropped.connect(self.load_image_path)
        self.viewport.requestOpen.connect(self.open_photo)
        self.viewport.requestGenerateMode.connect(self.focus_generate_mode)
        self.viewport.promptSubmitted.connect(self.run_edit)
        self.viewport.cropToggledFromDock.connect(self._on_dock_crop_toggled)
        self.viewport.cancelCropRequested.connect(self._cancel_crop_canvas)
        self.viewport.dock_shuffle_btn.clicked.connect(self._populate_random_presets)

        self.viewport.dock_ar_combo.setCurrentText("Original")
        self.viewport.dock_ar_combo.currentTextChanged.connect(self._on_output_size_changed)
        self.viewport.dock_ar_combo.setEnabled(True)
        self.viewport.dock_crop_btn.setEnabled(False)
        self.viewport.hud_undo.clicked.connect(self.undo_edit)
        self.viewport.hud_redo.clicked.connect(self.redo_edit)
        self.viewport.hud_split.toggled.connect(self.toggle_split_compare)
        self.viewport.hud_hold.pressed.connect(lambda: self.viewport.set_force_original(True))
        self.viewport.hud_hold.released.connect(lambda: self.viewport.set_force_original(False))
        self.viewport.hud_clear.clicked.connect(self.clear_canvas)
        self._refresh_recent_combo()
        body_lay.addWidget(self.viewport, stretch=1)

        # Right feature inspector content; navigation is intentionally on the left.
        self.inspector_card = QFrame()
        self.inspector_card.setObjectName("InspectorPanel")
        self.inspector_card.setFixedWidth(320)
        insp_outer = QVBoxLayout(self.inspector_card)
        insp_outer.setContentsMargins(0, 0, 0, 0)
        insp_outer.setSpacing(0)

        self.inspector_hdr_bar = QFrame()
        self.inspector_hdr_bar.setObjectName("InspectorHeaderBar")
        self.inspector_hdr_bar.setFixedHeight(44)
        ih_lay = QHBoxLayout(self.inspector_hdr_bar)
        ih_lay.setContentsMargins(12, 4, 10, 4)
        ih_lay.setSpacing(8)
        self._tab_titles = ["AI Studio", "Tone & Light Adjustments", "Creative & Film Filters", "Cutout, Smart Brush & Crop", "Settings & Local Models"]
        self.inspector_title_lbl = QLabel(self._tab_titles[saved_tab])
        self.inspector_title_lbl.setFont(QFont("Segoe UI", 10, QFont.Bold))
        ih_lay.addWidget(self.inspector_title_lbl)
        ih_lay.addStretch(1)
        self._tab_badges = ["LOCAL", "LOCAL", "39 LUTS", "ONNX", "LOCAL"]
        self.inspector_badge_lbl = QLabel(self._tab_badges[saved_tab])
        self.inspector_badge_lbl.setObjectName("InspectorBadge")
        self.inspector_badge_lbl.setAlignment(Qt.AlignCenter)
        ih_lay.addWidget(self.inspector_badge_lbl)
        insp_outer.addWidget(self.inspector_hdr_bar)

        self.inspector_stack = QStackedWidget()
        self.inspector_stack.addWidget(self._build_ai_studio_page())
        self.inspector_stack.addWidget(self._build_tone_adjust_page())
        self.inspector_stack.addWidget(self._build_filters_page())
        self.inspector_stack.addWidget(self._build_cutout_crop_page())
        self.inspector_stack.addWidget(self._build_settings_page())
        self.inspector_stack.setCurrentIndex(saved_tab)
        self.stack_opacity = QGraphicsOpacityEffect(self.inspector_stack)
        self.inspector_stack.setGraphicsEffect(self.stack_opacity)
        self.stack_fade_anim = QPropertyAnimation(self.stack_opacity, b"opacity", self)
        self.stack_fade_anim.setDuration(180)
        self.stack_fade_anim.setEasingCurve(QEasingCurve.OutCubic)
        insp_outer.addWidget(self.inspector_stack, stretch=1)
        body_lay.addWidget(self.inspector_card)

        # Far-right history rail remains separate from the feature navigation.
        self.history_rail = self._build_history_rail()
        body_lay.addWidget(self.history_rail)
        workspace_body = QWidget()
        workspace_body.setObjectName("WorkspaceBody")
        workspace_body.setLayout(body_lay)
        outer_lay.addWidget(workspace_body, stretch=1)

        # Compact task/status footer.
        self.phase_badge = QLabel("Phase: Idle")
        self.phase_badge.setObjectName("PhaseBadge")
        self.status_label = QLabel("Ready. Open a photo or describe an edit.")
        self.status_label.setMaximumWidth(440)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setCursor(Qt.PointingHandCursor)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self.cancel_active_task)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(112)

        self.footer_frame = QFrame()
        self.footer_frame.setObjectName("StatusFooter")
        self.footer_frame.setFixedHeight(34)
        self.footer_bar = QHBoxLayout(self.footer_frame)
        self.footer_bar.setContentsMargins(10, 3, 10, 3)
        self.footer_bar.setSpacing(9)
        self.footer_res_lbl = QLabel("Canvas: Empty")
        self.footer_engine_lbl = QLabel(f"Engine: {self.engine_tag}")
        self.footer_ram_lbl = QLabel(f"RAM: {self.ram_gb} GB")
        self.footer_bar.addWidget(self.phase_badge)
        self.footer_bar.addWidget(self.status_label, stretch=1)
        self.footer_bar.addWidget(self.progress_bar)
        self.footer_bar.addWidget(self.cancel_btn)
        self.footer_bar.addSpacing(5)
        self.footer_bar.addWidget(self.footer_res_lbl)
        self.footer_bar.addWidget(self.footer_engine_lbl)
        self.footer_bar.addWidget(self.footer_ram_lbl)
        outer_lay.addWidget(self.footer_frame)

        self.toast = ToastNotification(self)
        self.setWindowIcon(create_imikeep_icon(64, self.accent_color))

        QShortcut(QKeySequence.Open, self, activated=self.open_photo)
        QShortcut(QKeySequence.Save, self, activated=self.save_photo)
        QShortcut(QKeySequence.Undo, self, activated=self.undo_edit)
        QShortcut(QKeySequence.Redo, self, activated=self.redo_edit)
        QShortcut(QKeySequence.Paste, self, activated=self.paste_from_clipboard)
        QShortcut(QKeySequence.Copy, self, activated=self.copy_to_clipboard)
        self._tone_preview_proxy: Image.Image | None = None
        self._tone_preview_proxy_src: str | None = None
        self._tone_preview_timer = QTimer(self)
        self._tone_preview_timer.setSingleShot(True)
        self._tone_preview_timer.setInterval(16)
        self._tone_preview_timer.timeout.connect(self._render_live_tone_preview)

        sc_return = QShortcut(QKeySequence(Qt.Key_Return), self.viewport, activated=self._on_global_enter)
        sc_return.setContext(Qt.WidgetWithChildrenShortcut)
        sc_enter = QShortcut(QKeySequence(Qt.Key_Enter), self.viewport, activated=self._on_global_enter)
        sc_enter.setContext(Qt.WidgetWithChildrenShortcut)

        self.ram_timer = QTimer(self)
        self.ram_timer.setInterval(3000)
        self.ram_timer.timeout.connect(self._update_ram_footer)
        self.ram_timer.start()

        self._restore_persisted_preferences()
        self.apply_theme()
        self.update_model_info()
        self._refresh_filter_previews()
        self._populate_random_presets()

    def _restore_persisted_preferences(self):
        self.theme_dark_btn.setChecked(self.theme_mode == "dark")
        self.theme_white_btn.setChecked(self.theme_mode == "white")
        self.mode_toggle_btn.setText("Simple Mode" if self.simple_mode else "Pro Mode")
        if self.simple_mode:
            rec_idx = recommend_model_index(self.ram_gb)
            for i, m in enumerate(MODELS_CATALOG):
                prefix = "[Recommended] " if i == rec_idx else ""
                self.model_combo.setItemText(i, f"{prefix}{m['simple_name']}")

        saved_model_id = _CFG.get("selected_model_id")
        if saved_model_id:
            for i, m in enumerate(MODELS_CATALOG):
                if m["id"] == saved_model_id:
                    self.model_combo.blockSignals(True)
                    self.model_combo.setCurrentIndex(i)
                    self.model_combo.blockSignals(False)
                    break

        saved_strength = int(_CFG.get("edit_strength", 55))
        saved_strength = max(20, min(95, saved_strength))
        self.strength_slider.setValue(saved_strength)
        self._on_strength_changed(saved_strength)

        saved_lock_mode = _CFG.get("face_lock_mode")
        if saved_lock_mode not in ("face_hair", "face_only", "off"):
            saved_lock_mode = "face_hair" if bool(_CFG.get("face_lock", True)) else "off"
        idx_lock = self.face_lock_combo.findData(saved_lock_mode)
        if idx_lock >= 0:
            self.face_lock_combo.blockSignals(True)
            self.face_lock_combo.setCurrentIndex(idx_lock)
            self.face_lock_combo.blockSignals(False)


    def _build_ai_studio_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(10)

        strength_box = QFrame()
        strength_box.setObjectName("PromptCard")
        strength_lay = QVBoxLayout(strength_box)
        strength_lay.setContentsMargins(12, 10, 12, 10)
        strength_lay.setSpacing(9)

        strength_top = QHBoxLayout()
        self.strength_label = QLabel("Edit Strength: 55%")
        self.strength_label.setFont(QFont("Segoe UI", 9, QFont.Bold))
        strength_top.addWidget(self.strength_label)
        strength_top.addStretch(1)
        strength_lay.addLayout(strength_top)

        self.strength_slider = GradientSlider(
            [(0.0, "#60A5FA"), (0.5, "#F59E0B"), (1.0, "#D97706")],
            default_val=55,
        )
        self.strength_slider.setRange(20, 95)
        self.strength_slider.setValue(55)
        self.strength_slider.valueChanged.connect(self._on_strength_changed)
        strength_lay.addWidget(self.strength_slider)

        lock_lbl = QLabel("Identity Protection Lock")
        lock_lbl.setObjectName("FieldLabel")
        strength_lay.addWidget(lock_lbl)
        self.face_lock_combo = QComboBox()
        self.face_lock_combo.addItem("Face + Hair (Recommended)", "face_hair")
        self.face_lock_combo.addItem("Face Only (Allow Hair Edit)", "face_only")
        self.face_lock_combo.addItem("Off (Full Frame Edit)", "off")
        self.face_lock_combo.setToolTip(
            "Face + Hair protects facial identity and the hair silhouette. Face Only allows hairstyle edits. "
            "Off applies edits to the full frame."
        )
        self.face_lock_combo.currentIndexChanged.connect(
            lambda _i: save_config({"face_lock_mode": self.face_lock_combo.currentData()})
        )
        strength_lay.addWidget(self.face_lock_combo)
        lay.addWidget(strength_box)

        quick_box = QFrame()
        quick_box.setObjectName("PromptCard")
        quick_lay = QVBoxLayout(quick_box)
        quick_lay.setContentsMargins(12, 10, 12, 10)
        quick_lay.setSpacing(8)
        quick_hdr = QLabel("1-Click Studio Tools")
        quick_hdr.setFont(QFont("Segoe UI", 10, QFont.Bold))
        quick_lay.addWidget(quick_hdr)
        q_grid = QGridLayout()
        q_grid.setContentsMargins(0, 0, 0, 0)
        q_grid.setHorizontalSpacing(8)
        q_grid.setVerticalSpacing(8)
        quick_specs = [
            ("Portrait Lens Blur", "lens_blur"),
            ("2× Upscale", "upscale"),
            ("Skin Smooth", "skin_smooth"),
            ("Relight Warm", "relight_warm"),
        ]
        for idx, (q_label, q_code) in enumerate(quick_specs):
            qb = QPushButton(q_label)
            qb.setMinimumHeight(36)
            qb.setCursor(Qt.PointingHandCursor)
            qb.clicked.connect(lambda _c=False, tool=q_code: self.run_quick_tool(tool))
            q_grid.addWidget(qb, idx // 2, idx % 2)
            self._action_buttons.append(qb)
        quick_lay.addLayout(q_grid)
        lay.addWidget(quick_box)

        # Prompt starters remain at the bottom and show six choices at once.
        suggestions_box = QFrame()
        suggestions_box.setObjectName("PromptCard")
        suggestions_lay = QVBoxLayout(suggestions_box)
        suggestions_lay.setContentsMargins(12, 10, 12, 10)
        suggestions_lay.setSpacing(8)
        suggestions_header = QHBoxLayout()
        suggestions_title = QLabel("Prompt Suggestions")
        suggestions_title.setFont(QFont("Segoe UI", 10, QFont.Bold))
        self.shuffle_presets_btn = QPushButton("↻")
        self.shuffle_presets_btn.setFixedSize(28, 26)
        self.shuffle_presets_btn.setToolTip("Refresh six prompt suggestions")
        self.shuffle_presets_btn.clicked.connect(self._populate_random_presets)
        suggestions_header.addWidget(suggestions_title)
        suggestions_header.addStretch(1)
        suggestions_header.addWidget(self.shuffle_presets_btn)
        suggestions_lay.addLayout(suggestions_header)

        self.ai_suggestions_grid = QGridLayout()
        self.ai_suggestions_grid.setContentsMargins(0, 0, 0, 0)
        self.ai_suggestions_grid.setHorizontalSpacing(8)
        self.ai_suggestions_grid.setVerticalSpacing(7)
        self.ai_suggestion_btns: list[QPushButton] = []
        for idx in range(6):
            btn = QPushButton("Suggestion")
            btn.setObjectName("AISuggestionButton")
            btn.setMinimumHeight(36)
            btn.setMaximumHeight(44)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, b=btn: self._apply_ai_studio_suggestion(b))
            self.ai_suggestions_grid.addWidget(btn, idx // 2, idx % 2)
            self.ai_suggestion_btns.append(btn)
        suggestions_lay.addLayout(self.ai_suggestions_grid)
        lay.addStretch(1)
        lay.addWidget(suggestions_box)
        return page

    def _apply_ai_studio_suggestion(self, button: QPushButton):
        prompt = button.toolTip().strip()
        if not prompt:
            return
        self.viewport.prompt_input.setPlainText(prompt)
        self.viewport.prompt_input.setFocus()
        self.toast.show_message("Suggestion added to prompt")

    def _populate_ai_studio_suggestions(self):
        buttons = getattr(self, "ai_suggestion_btns", [])
        if not buttons:
            return
        ideas = random.sample(PROMPT_IDEAS_POOL, min(len(buttons), len(PROMPT_IDEAS_POOL)))
        for button, (label_txt, full_prompt) in zip(buttons, ideas):
            button.setText(label_txt)
            button.setToolTip(full_prompt)

    def _refresh_ai_generation_history(self):
        # Generation snapshots are shown in the far-right History rail, not in AI Studio.
        return

    def _record_ai_generation(self, path: str, source: str | None):
        if not source or not Path(path).exists():
            return
        self.ai_generation_history = [x for x in self.ai_generation_history if x.get("path") != path]
        self.ai_generation_history.append({"path": path, "source": source, "created": time.time()})
        self.ai_generation_history = self.ai_generation_history[-60:]
        save_config({"ai_generation_history": self.ai_generation_history})
        self._refresh_ai_generation_history()

    def _selected_generation_path(self) -> str | None:
        if not hasattr(self, "ai_generation_list"):
            return None
        item = self.ai_generation_list.currentItem()
        path = item.data(Qt.UserRole) if item else None
        return path if path and Path(path).exists() else None

    def _preview_selected_generation(self, *_args):
        path = self._selected_generation_path()
        if path:
            GenerationPreviewDialog(path, self).exec()

    def _restore_selected_generation(self):
        path = self._selected_generation_path()
        if not path or self._is_busy:
            return
        self.edited_image = path
        self.subject_source_image = path
        self.cutout_rgba_path = None
        self._push_history(path)
        self.viewport.set_images(self.current_image, self.edited_image)
        self.viewport.set_prompt_mode(bool(self.current_image or self.edited_image))
        self._refresh_filter_previews()
        self._update_resolution_footer(path)
        self.toast.show_message("Restored selected AI generation to the canvas")

    def _build_history_rail(self) -> QFrame:
        rail = QFrame()
        rail.setObjectName("HistoryRail")
        rail.setFixedWidth(68)
        lay = QVBoxLayout(rail)
        lay.setContentsMargins(6, 10, 6, 10)
        lay.setSpacing(8)
        lay.setAlignment(Qt.AlignTop | Qt.AlignHCenter)

        self.history_rail_title = QLabel("HISTORY")
        self.history_rail_title.setAlignment(Qt.AlignCenter)
        self.history_rail_title.setStyleSheet("font-size: 9px; font-weight: 800; letter-spacing: 0.6px;")
        lay.addWidget(self.history_rail_title)

        self.history_add_btn = QPushButton("+")
        self.history_add_btn.setFixedSize(44, 36)
        self.history_add_btn.setCursor(Qt.PointingHandCursor)
        self.history_add_btn.setToolTip("Pin current state to History")
        self.history_add_btn.clicked.connect(self._pin_current_to_history_rail)
        lay.addWidget(self.history_add_btn, alignment=Qt.AlignHCenter)

        self.history_rail_list = QListWidget()
        self.history_rail_list.setViewMode(QListWidget.IconMode)
        self.history_rail_list.setIconSize(QSize(44, 44))
        self.history_rail_list.setGridSize(QSize(52, 52))
        self.history_rail_list.setResizeMode(QListWidget.Adjust)
        self.history_rail_list.setMovement(QListWidget.Static)
        self.history_rail_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.history_rail_list.setStyleSheet("""
            QListWidget { border: none; background: transparent; padding: 0px; outline: none; }
            QListWidget::item { border-radius: 9px; padding: 2px; margin: 1px 0; border: 1.5px solid transparent; }
            QListWidget::item:selected { border: 1.5px solid #F59E0B; background: rgba(245, 158, 11, 28); }
            QListWidget::item:hover { border: 1.5px solid rgba(245, 158, 11, 140); }
        """)
        self.history_rail_list.setToolTip("Click a thumbnail to restore to canvas; double-click to preview")
        self.history_rail_list.itemClicked.connect(self._restore_from_history_rail)
        self.history_rail_list.itemDoubleClicked.connect(self._preview_from_history_rail)
        lay.addWidget(self.history_rail_list, stretch=1)
        return rail

    def _pin_current_to_history_rail(self):
        target = self.edited_image or self.current_image
        if not target or not Path(target).exists():
            self.toast.show_message("Open a photo first to pin a snapshot")
            return
        self._push_history(target)
        self._record_ai_generation(target, self.current_image)
        self.toast.show_message("Pinned snapshot to History rail")

    def _sync_history_rail(self):
        if not hasattr(self, "history_rail_list"):
            return
        self.history_rail_list.blockSignals(True)
        self.history_rail_list.clear()
        total = len(self.history)
        active_row = -1
        for rev_idx, idx in enumerate(range(total - 1, -1, -1)):
            p = self.history[idx]
            if not p or not Path(p).exists():
                continue
            label = "Original" if idx == 0 else f"Step {idx}"
            r_item = QListWidgetItem(
                QIcon(QPixmap(p).scaled(44, 44, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)),
                ""
            )
            r_item.setData(Qt.UserRole, p)
            r_item.setData(Qt.UserRole + 1, idx)
            r_item.setToolTip(f"{label} ({os.path.basename(p)})")
            self.history_rail_list.addItem(r_item)
            if idx == self.history_idx:
                active_row = rev_idx
        if 0 <= active_row < self.history_rail_list.count():
            self.history_rail_list.setCurrentRow(active_row)
        self.history_rail_list.blockSignals(False)

    def _restore_from_history_rail(self, item: QListWidgetItem):
        if not item or self._is_busy:
            return
        path = item.data(Qt.UserRole)
        hist_idx = item.data(Qt.UserRole + 1)
        if not path or not Path(path).exists():
            return
        self._invalidate_tone_preview_proxy()
        if isinstance(hist_idx, int) and 0 <= hist_idx < len(self.history):
            self.history_idx = hist_idx
            self.edited_image = path if hist_idx > 0 else None
        else:
            self.edited_image = path if path != self.current_image else None
            self._push_history(path)
        self.subject_source_image = path
        self.cutout_rgba_path = None
        self._reset_tone_sliders(silent=True)
        self.viewport.set_images(self.current_image, self.edited_image)
        self._refresh_filter_previews()
        self._update_resolution_footer(path)
        self._update_history_buttons()
        self.toast.show_message(f"Jumped to Step {self.history_idx + 1}/{len(self.history)}")

    def _preview_from_history_rail(self, item: QListWidgetItem):
        path = item.data(Qt.UserRole) if item else None
        if path and Path(path).exists():
            GenerationPreviewDialog(path, self).exec()

    def _populate_random_presets(self):
        chosen = random.sample(PROMPT_IDEAS_POOL, min(4, len(PROMPT_IDEAS_POOL)))
        dock_btns = getattr(self.viewport, "dock_idea_btns", [])
        if not hasattr(self, "_dock_preset_slots"):
            self._dock_preset_slots = [None] * len(dock_btns)

        for idx, (btn, (label_txt, full_prompt)) in enumerate(zip(dock_btns, chosen)):
            btn.setText(f"✦ {label_txt}")
            btn.setToolTip(full_prompt)
            if idx < len(self._dock_preset_slots) and self._dock_preset_slots[idx] is not None:
                try:
                    btn.clicked.disconnect(self._dock_preset_slots[idx])
                except (RuntimeError, TypeError):
                    pass
            slot = lambda _c=False, pr=full_prompt: self._set_prompt_from_idea(pr)
            self._dock_preset_slots[idx] = slot
            btn.clicked.connect(slot)

        self._populate_ai_studio_suggestions()

    def _set_prompt_from_idea(self, prompt: str):
        self.viewport.prompt_input.setPlainText(prompt)
        self.viewport.prompt_input.setFocus()

    def _build_tone_adjust_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(10)

        sub = QLabel("Drag sliders to fine-tune light & color. Double-click any bar to reset.")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background: transparent;")

        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        s_lay = QVBoxLayout(inner)
        s_lay.setContentsMargins(4, 8, 8, 8)
        s_lay.setSpacing(10)

        self.tone_sliders = {}
        tone_specs = [
            ("exposure", "Exposure", [(0.0, "#090d16"), (0.5, "#64748b"), (1.0, "#f8fafc")]),
            ("contrast", "Contrast", [(0.0, "#6b7280"), (0.5, "#334155"), (1.0, "#020617")]),
            ("highlights", "Highlights", [(0.0, "#475569"), (0.5, "#cbd5e1"), (1.0, "#fef08a")]),
            ("shadows", "Shadows", [(0.0, "#020617"), (0.5, "#334155"), (1.0, "#94a3b8")]),
            ("whites", "Whites", [(0.0, "#64748b"), (0.5, "#e2e8f0"), (1.0, "#ffffff")]),
            ("blacks", "Blacks", [(0.0, "#000000"), (0.5, "#1e293b"), (1.0, "#64748b")]),
            ("warmth", "Warmth (Temp)", [(0.0, "#2563eb"), (0.5, "#e2e8f0"), (0.78, "#f59e0b"), (1.0, "#92400e")]),
            ("tint", "Tint (Green / Magenta)", [(0.0, "#10b981"), (0.5, "#e2e8f0"), (1.0, "#d946ef")]),
            ("vibrance", "Vibrance", [(0.0, "#64748b"), (0.4, "#0ea5e9"), (0.75, "#6366f1"), (1.0, "#ec4899")]),
            ("saturation", "Saturation", [(0.0, "#52525b"), (0.5, "#10b981"), (1.0, "#f43f5e")]),
            ("clarity", "Clarity (Punch)", [(0.0, "#94a3b8"), (0.5, "#475569"), (1.0, "#0f172a")]),
            ("sharpness", "Sharpness", [(0.0, "#94a3b8"), (0.5, "#38bdf8"), (1.0, "#0284c7")]),
            ("vignette", "Studio Vignette", [(0.0, "#e2e8f0"), (0.5, "#475569"), (1.0, "#090d16")]),
        ]
        tone_groups = (
            ("Light & Exposure", tone_specs[:6]),
            ("Color & Detail", tone_specs[6:]),
        )
        for group_title, group_specs in tone_groups:
            card = QFrame()
            card.setObjectName("PromptCard")
            card_lay = QVBoxLayout(card)
            card_lay.setContentsMargins(12, 10, 12, 10)
            card_lay.setSpacing(7)
            group_lbl = QLabel(group_title)
            group_lbl.setFont(QFont("Segoe UI", 9, QFont.Bold))
            card_lay.addWidget(group_lbl)

            for key, label, stops in group_specs:
                lbl = QLabel(f"{label}: 0%")
                lbl.setStyleSheet("font-size: 11px; font-weight: 600;")

                sld = GradientSlider(stops=stops, default_val=0)
                sld.setRange(-100 if key not in ("vignette", "clarity") else 0, 100)
                sld.setValue(0)
                sld.valueChanged.connect(lambda val, k=key, l=lbl, n=label: self._on_tone_slider_moved(k, val, l, n))
                sld.doubleClicked.connect(lambda k=key, n=label: self.toast.show_message(f"Reset {n} to 0%"))

                card_lay.addWidget(lbl)
                card_lay.addWidget(sld)
                self.tone_sliders[key] = (sld, lbl, label)
            s_lay.addWidget(card)

        s_lay.addStretch()
        scroll.setWidget(inner)
        lay.addWidget(scroll, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.reset_tone_btn = QPushButton("Reset All")
        self.reset_tone_btn.setMinimumHeight(38)
        self.reset_tone_btn.setCursor(Qt.PointingHandCursor)
        self.reset_tone_btn.clicked.connect(self._reset_tone_sliders)

        self.commit_tone_btn = QPushButton("Apply Tone & Filter")
        self.commit_tone_btn.setMinimumHeight(38)
        self.commit_tone_btn.setCursor(Qt.PointingHandCursor)
        self.commit_tone_btn.clicked.connect(self._commit_tone_adjustments)
        self._action_buttons.append(self.commit_tone_btn)

        btn_row.addWidget(self.reset_tone_btn, stretch=1)
        btn_row.addWidget(self.commit_tone_btn, stretch=2)
        lay.addLayout(btn_row)
        return page

    def _build_filters_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(10)

        sub = QLabel("Click any live preview card and adjust Filter Intensity below.")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        self.filter_search = QLineEdit()
        self.filter_search.setPlaceholderText("Search filters…")
        self.filter_search.setClearButtonEnabled(True)
        self.filter_search.textChanged.connect(self._filter_filter_cards)
        lay.addWidget(self.filter_search)

        intensity_box = QFrame()
        intensity_box.setObjectName("PromptCard")
        ib_lay = QVBoxLayout(intensity_box)
        ib_lay.setContentsMargins(12, 10, 12, 10)
        ib_lay.setSpacing(9)

        self.filter_intensity_lbl = QLabel("Filter Intensity: 100%")
        self.filter_intensity_lbl.setStyleSheet("font-size: 11px; font-weight: 700;")
        self.filter_intensity_slider = SimpleResetSlider(Qt.Horizontal, default_val=100)
        self.filter_intensity_slider.setObjectName("FilterIntensitySlider")
        self.filter_intensity_slider.setRange(0, 100)
        self.filter_intensity_slider.setValue(100)
        self.filter_intensity_slider.setFixedHeight(24)
        self.filter_intensity_slider.valueChanged.connect(self._on_filter_intensity_changed)
        self.filter_intensity_slider.doubleClicked.connect(lambda: self.toast.show_message("Filter intensity reset to 100%"))

        ib_lay.addWidget(self.filter_intensity_lbl)
        ib_lay.addWidget(self.filter_intensity_slider)
        lay.addWidget(intensity_box)

        f_scroll = QScrollArea()
        f_scroll.setWidgetResizable(True)
        f_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        f_scroll.setFrameShape(QFrame.NoFrame)
        f_scroll.setStyleSheet("background: transparent;")

        f_container = QWidget()
        f_container.setStyleSheet("background: transparent;")
        f_grid = QGridLayout(f_container)
        f_grid.setContentsMargins(4, 4, 6, 6)
        f_grid.setHorizontalSpacing(10)
        f_grid.setVerticalSpacing(10)

        self.filter_group = QButtonGroup(self)
        self.filter_group.setExclusive(True)
        for idx, fname in enumerate(FILTER_PRESETS):
            fb = FilterCardButton(fname)
            if fname == "Original":
                fb.setChecked(True)
            fb.clicked.connect(lambda _c=False, fn=fname: self._select_filter_preset(fn))
            self.filter_group.addButton(fb)
            f_grid.addWidget(fb, idx // 2, idx % 2)
            self.filter_thumbs[fname] = fb

        f_scroll.setWidget(f_container)
        lay.addWidget(f_scroll, stretch=1)

        f_btn_row = QHBoxLayout()
        f_btn_row.setSpacing(8)
        self.reset_filter_btn = QPushButton("Reset Filter")
        self.reset_filter_btn.setMinimumHeight(38)
        self.reset_filter_btn.setCursor(Qt.PointingHandCursor)
        self.reset_filter_btn.clicked.connect(self._reset_filter_only)

        self.commit_filter_btn = QPushButton("Apply Filter")
        self.commit_filter_btn.setMinimumHeight(38)
        self.commit_filter_btn.setCursor(Qt.PointingHandCursor)
        self.commit_filter_btn.clicked.connect(self._commit_tone_adjustments)
        self._action_buttons.append(self.commit_filter_btn)

        f_btn_row.addWidget(self.reset_filter_btn, stretch=1)
        f_btn_row.addWidget(self.commit_filter_btn, stretch=2)
        lay.addLayout(f_btn_row)
        return page

    def _filter_filter_cards(self, query: str):
        query = (query or "").strip().casefold()
        for name, card in self.filter_thumbs.items():
            card.setVisible(not query or query in name.casefold())

    def _build_cutout_crop_page(self) -> QWidget:
        page = QWidget()
        scroll = QScrollArea(page)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background: transparent;")

        outer_page_lay = QVBoxLayout(page)
        outer_page_lay.setContentsMargins(12, 10, 12, 10)
        outer_page_lay.addWidget(scroll)

        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 4, 0)
        lay.setSpacing(10)

        title = QLabel("Cutout, Smart Brush & Crop")
        title.setFont(QFont("Segoe UI", 13, QFont.Bold))
        lay.addWidget(title)

        self.remove_bg_btn = QPushButton("Auto Remove Background (PNG)")
        self.remove_bg_btn.setMinimumHeight(38)
        self.remove_bg_btn.setCursor(Qt.PointingHandCursor)
        self.remove_bg_btn.clicked.connect(lambda: self.run_quick_tool("remove_bg"))
        self._action_buttons.append(self.remove_bg_btn)
        lay.addWidget(self.remove_bg_btn)

        brush_box = QFrame()
        brush_box.setObjectName("PromptCard")
        bb_lay = QVBoxLayout(brush_box)
        bb_lay.setContentsMargins(12, 10, 12, 10)
        bb_lay.setSpacing(9)

        bb_hdr = QLabel("Smart Object Brush (Auto-detects touched object):")
        bb_hdr.setStyleSheet("font-size: 11px; font-weight: 700;")
        bb_lay.addWidget(bb_hdr)

        brush_btn_grid = QGridLayout()
        brush_btn_grid.setHorizontalSpacing(9)
        brush_btn_grid.setVerticalSpacing(9)
        self.brush_restore_btn = QPushButton("Smart Keep")
        self.brush_erase_btn = QPushButton("Smart Remove")
        self.simple_restore_btn = QPushButton("Simple Keep")
        self.simple_erase_btn = QPushButton("Simple Remove")

        self.brush_mode_group = QButtonGroup(self)
        self.brush_mode_group.setExclusive(False)
        brush_specs = [
            (self.brush_restore_btn, "restore", 0, 0),
            (self.brush_erase_btn, "erase", 0, 1),
            (self.simple_restore_btn, "simple_restore", 1, 0),
            (self.simple_erase_btn, "simple_erase", 1, 1),
        ]
        for b, mode, r, c in brush_specs:
            b.setCheckable(True)
            b.setChecked(False)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda checked=False, m=mode: self._set_mask_brush_mode(m if checked else "off"))
            self.brush_mode_group.addButton(b)
            brush_btn_grid.addWidget(b, r, c)
        bb_lay.addLayout(brush_btn_grid)

        bs_row = QHBoxLayout()
        self.brush_size_lbl = QLabel("Brush Size: 28px")
        self.brush_size_slider = NoWheelSlider(Qt.Horizontal)
        self.brush_size_slider.setRange(8, 80)
        self.brush_size_slider.setValue(28)
        self.brush_size_slider.valueChanged.connect(self._on_brush_size_changed)
        bs_row.addWidget(self.brush_size_lbl)
        bs_row.addWidget(self.brush_size_slider, stretch=1)
        bb_lay.addLayout(bs_row)

        bb_act_row = QHBoxLayout()
        clear_mask_btn = QPushButton("Clear Strokes")
        clear_mask_btn.setCursor(Qt.PointingHandCursor)
        clear_mask_btn.clicked.connect(self._clear_brush_strokes)

        self.apply_brush_cutout_btn = QPushButton("Apply Smart Cutout")
        self.apply_brush_cutout_btn.setCursor(Qt.PointingHandCursor)
        self.apply_brush_cutout_btn.clicked.connect(self._apply_brush_guided_cutout)
        self._action_buttons.append(self.apply_brush_cutout_btn)
        bb_act_row.addWidget(clear_mask_btn)
        bb_act_row.addWidget(self.apply_brush_cutout_btn, stretch=1)
        bb_lay.addLayout(bb_act_row)
        lay.addWidget(brush_box)

        bg_hdr = QHBoxLayout()
        bg_lbl = QLabel("Background Colors")
        bg_lbl.setFont(QFont("Segoe UI", 10, QFont.Bold))
        bg_hdr.addWidget(bg_lbl)
        bg_hdr.addStretch()
        lay.addLayout(bg_hdr)

        # Color-only swatches: no visible preset names or text labels.
        bg_grid = QGridLayout()
        bg_grid.setSpacing(6)
        for idx, (_b_name, b_param, c1, c2) in enumerate(BACKDROP_PRESETS):
            btn = QPushButton()
            btn.setObjectName("BackdropSwatch")
            btn.setIcon(create_swatch_icon(c1, c2, 28))
            btn.setIconSize(QSize(28, 28))
            btn.setFixedSize(44, 36)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip("Apply background color")
            btn.clicked.connect(lambda _c=False, bp=b_param: self.run_quick_tool("replace_bg", bp))
            bg_grid.addWidget(btn, idx // 5, idx % 5)
            self._action_buttons.append(btn)
        lay.addLayout(bg_grid)

        self.bg_img_btn = QPushButton("Choose Custom Backdrop Image...")
        self.bg_img_btn.setMinimumHeight(32)
        self.bg_img_btn.setCursor(Qt.PointingHandCursor)
        self.bg_img_btn.clicked.connect(self._pick_custom_backdrop)
        self._action_buttons.append(self.bg_img_btn)
        lay.addWidget(self.bg_img_btn)

        crop_box = QFrame()
        crop_box.setObjectName("PromptCard")
        cb_lay = QVBoxLayout(crop_box)
        cb_lay.setContentsMargins(12, 10, 12, 10)
        cb_lay.setSpacing(9)

        crop_hdr = QLabel("Locked Crop Canvas & Expand:")
        crop_hdr.setStyleSheet("font-size: 11px; font-weight: 700;")
        cb_lay.addWidget(crop_hdr)

        crop_row = QGridLayout()
        crop_row.setSpacing(6)
        crop_specs = [
            ("1:1 Square", 1.0),
            ("4:5 Portrait", 4.0 / 5.0),
            ("16:9 Wide", 16.0 / 9.0),
            ("Free", None),
        ]
        for idx, (r_txt, r_val) in enumerate(crop_specs):
            cb = QPushButton(r_txt)
            cb.setMinimumHeight(30)
            cb.setCursor(Qt.PointingHandCursor)
            cb.clicked.connect(lambda _c=False, rv=r_val, rt=r_txt: self._activate_locked_crop(rv, rt))
            crop_row.addWidget(cb, idx // 2, idx % 2)
        cb_lay.addLayout(crop_row)

        exp_row = QHBoxLayout()
        self.expand_canvas_btn = QPushButton("+ Expand Canvas (+20%)")
        self.expand_canvas_btn.setCursor(Qt.PointingHandCursor)
        self.expand_canvas_btn.setToolTip("Enlarge canvas outward beyond the photo edges")
        self.expand_canvas_btn.clicked.connect(self._expand_canvas_step)
        exp_row.addWidget(self.expand_canvas_btn)
        cb_lay.addLayout(exp_row)

        crop_act_row = QHBoxLayout()
        self.cancel_crop_btn = QPushButton("Cancel Crop")
        self.cancel_crop_btn.setCursor(Qt.PointingHandCursor)
        self.cancel_crop_btn.clicked.connect(self._cancel_crop_canvas)

        self.apply_crop_btn = QPushButton("Apply Crop / Canvas")
        self.apply_crop_btn.setCursor(Qt.PointingHandCursor)
        self.apply_crop_btn.clicked.connect(self._commit_crop_canvas)
        self._action_buttons.append(self.apply_crop_btn)
        crop_act_row.addWidget(self.cancel_crop_btn)
        crop_act_row.addWidget(self.apply_crop_btn, stretch=1)
        cb_lay.addLayout(crop_act_row)
        lay.addWidget(crop_box)

        tf_row = QHBoxLayout()
        rot_btn = QPushButton("Rotate 90 Deg")
        flip_btn = QPushButton("Flip Horizontal")
        for b in (rot_btn, flip_btn):
            b.setMinimumHeight(32)
            b.setCursor(Qt.PointingHandCursor)
            self._action_buttons.append(b)
        rot_btn.clicked.connect(lambda: self.run_quick_tool("rotate"))
        flip_btn.clicked.connect(lambda: self.run_quick_tool("flip"))
        tf_row.addWidget(rot_btn)
        tf_row.addWidget(flip_btn)
        lay.addLayout(tf_row)

        lay.addStretch()
        scroll.setWidget(inner)
        return page

    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(10)

        ui_box = QFrame()
        ui_box.setObjectName("PromptCard")
        ui_lay = QVBoxLayout(ui_box)
        ui_lay.setContentsMargins(10, 10, 10, 10)
        ui_lay.setSpacing(10)

        ui_hdr = QLabel("Appearance & Workspace")
        ui_hdr.setFont(QFont("Segoe UI", 11, QFont.Bold))
        ui_lay.addWidget(ui_hdr)

        theme_row = QHBoxLayout()
        theme_lbl = QLabel("Studio Theme:")
        self.theme_dark_btn = QPushButton("Dark")
        self.theme_dark_btn.setCheckable(True)
        self.theme_dark_btn.setChecked(True)
        self.theme_white_btn = QPushButton("Light")
        self.theme_white_btn.setCheckable(True)

        self.theme_btn_group = QButtonGroup(self)
        self.theme_btn_group.setExclusive(True)
        self.theme_btn_group.addButton(self.theme_dark_btn)
        self.theme_btn_group.addButton(self.theme_white_btn)

        self.theme_dark_btn.clicked.connect(lambda: self.set_theme("dark"))
        self.theme_white_btn.clicked.connect(lambda: self.set_theme("white"))

        theme_row.addWidget(theme_lbl)
        theme_row.addStretch()
        theme_row.addWidget(self.theme_dark_btn)
        theme_row.addWidget(self.theme_white_btn)
        ui_lay.addLayout(theme_row)

        mode_row = QHBoxLayout()
        mode_lbl = QLabel("Control Labels:")
        self.mode_toggle_btn = QPushButton("Pro Mode")
        self.mode_toggle_btn.setCursor(Qt.PointingHandCursor)
        self.mode_toggle_btn.clicked.connect(self.toggle_user_mode)
        mode_row.addWidget(mode_lbl)
        mode_row.addStretch()
        mode_row.addWidget(self.mode_toggle_btn)
        ui_lay.addLayout(mode_row)
        lay.addWidget(ui_box)

        mdl_hdr = QLabel("Local AI Models & Hardware")
        mdl_hdr.setFont(QFont("Segoe UI", 11, QFont.Bold))
        lay.addWidget(mdl_hdr)

        rec_idx = recommend_model_index(self.ram_gb)
        rec_name = MODELS_CATALOG[rec_idx]["name"]
        self.hw_label = QLabel(
            f"Detected Hardware: {self.ram_gb} GB RAM | {self.gpu_name}\n"
            f"Inference Engine: {self.engine_tag}\n"
            f"Recommended for Your PC: {rec_name}"
        )
        self.hw_label.setWordWrap(True)
        lay.addWidget(self.hw_label)

        self.model_combo = QComboBox()
        for i, m in enumerate(MODELS_CATALOG):
            prefix = "[Recommended] " if i == rec_idx else ""
            self.model_combo.addItem(f"{prefix}{m['name']}")
        self.model_combo.setCurrentIndex(rec_idx)
        self.model_combo.currentIndexChanged.connect(self._on_model_selection_changed)
        lay.addWidget(self.model_combo)

        self.model_info = QLabel()
        self.model_info.setWordWrap(True)
        lay.addWidget(self.model_info)

        self.dl_model_btn = QPushButton("Download Selected Model")
        self.dl_model_btn.setMinimumHeight(40)
        self.dl_model_btn.setCursor(Qt.PointingHandCursor)
        self.dl_model_btn.clicked.connect(self.handle_verify_or_download)
        lay.addWidget(self.dl_model_btn)

        self.folder_btn = QPushButton("Change Models Storage Folder...")
        self.folder_btn.setMinimumHeight(34)
        self.folder_btn.setCursor(Qt.PointingHandCursor)
        self.folder_btn.clicked.connect(self.change_models_folder)
        lay.addWidget(self.folder_btn)

        lay.addStretch()
        return page

    def switch_inspector_page(self, idx: int):
        if not (0 <= idx < self.inspector_stack.count()):
            return
        self.inspector_card.setVisible(True)
        save_config({"active_tab": int(idx)})
        if idx != 3:
            if self.viewport.brush_mode != "off":
                self._set_mask_brush_mode("off")
            if self.viewport.crop_active:
                self.viewport.cancel_crop_mode()
        self.inspector_title_lbl.setText(self._tab_titles[idx])
        self.inspector_badge_lbl.setText(self._tab_badges[idx])
        self.inspector_stack.setCurrentIndex(idx)
        for i, button in enumerate(self.nav_btns):
            is_active = i == idx
            button.setChecked(is_active)
            button.setIcon(create_ui_icon(
                self.nav_icon_kinds[i],
                self.secondary_color if is_active else self._theme_text_muted,
                19,
            ))
        self.stack_fade_anim.stop()
        self.stack_fade_anim.setStartValue(0.55)
        self.stack_fade_anim.setEndValue(1.0)
        self.stack_fade_anim.start()

    def toggle_user_mode(self):
        self.simple_mode = not self.simple_mode
        save_config({"simple_mode": self.simple_mode})
        self.mode_toggle_btn.setText("Simple Mode" if self.simple_mode else "Pro Mode")
        rec_idx = recommend_model_index(self.ram_gb)
        for i, m in enumerate(MODELS_CATALOG):
            prefix = "[Recommended] " if i == rec_idx else ""
            self.model_combo.setItemText(i, f"{prefix}{m['simple_name'] if self.simple_mode else m['name']}")
        self._on_strength_changed(self.strength_slider.value())
        self.toast.show_message("Switched to Simple Labels" if self.simple_mode else "Switched to Pro Labels")

    def _on_strength_changed(self, v: int):
        save_config({"edit_strength": int(v)})
        if self.simple_mode:
            desc = "Subtle" if v < 40 else ("Balanced" if v < 70 else "Strong")
            self.strength_label.setText(f"Edit Intensity: {desc} ({v}%)")
        else:
            self.strength_label.setText(f"Edit Strength: {v}%")

    def _on_output_size_changed(self, text: str):
        save_config({"output_size": text})
        if self.viewport.crop_active:
            ratio_map = {
                "1:1 (512x512)": 1.0,
                "4:5 (512x640)": 4.0 / 5.0,
                "9:16 (448x768)": 9.0 / 16.0,
                "16:9 (768x448)": 16.0 / 9.0,
            }
            self.viewport.start_crop_mode(ratio_map.get(text))

    def _on_model_selection_changed(self, _idx: int):
        m = MODELS_CATALOG[self.model_combo.currentIndex()]
        save_config({"selected_model_id": m["id"]})
        self.update_model_info()

    def set_theme(self, mode: str):
        self.theme_mode = "white" if mode in ("white", "light") else "dark"
        self.accent_color = "#B45309" if self.theme_mode == "white" else "#F59E0B"
        save_config({"theme": self.theme_mode})
        self.theme_dark_btn.setChecked(self.theme_mode == "dark")
        self.theme_white_btn.setChecked(self.theme_mode == "white")
        self.apply_theme()

    def apply_theme(self):
        # Fixed Lumina Darkroom Pro palette from HTML Design 3.
        if self.theme_mode == "white":
            bg = "#F4F5F7"
            surface = "#FFFFFF"
            elevated = "#EAECEF"
            primary = "#B45309"
            primary_hover = "#92400E"
            primary_fg = "#FFFFFF"
            secondary = "#2563EB"
            accent = "#0284C7"
            text_primary = "#111827"
            text_muted = "#4B5563"
            border = "#D1D5DB"
            stage = "#E6E8EC"
        else:
            bg = "#15171D"
            surface = "#20232B"
            elevated = "#2A2E39"
            primary = "#F59E0B"
            primary_hover = "#D97706"
            primary_fg = "#111827"
            secondary = "#60A5FA"
            accent = "#38BDF8"
            text_primary = "#E5E7EB"
            text_muted = "#9CA3AF"
            border = "#323744"
            stage = "#0F1116"

        self.accent_color = primary
        self.secondary_color = secondary
        self._theme_text_muted = text_muted
        self.theme_top_btn.setText("☼" if self.theme_mode == "dark" else "☾")
        self.theme_top_btn.setToolTip(
            "Switch to light theme" if self.theme_mode == "dark" else "Switch to dark theme"
        )
        self.top_open_btn.setIcon(create_ui_icon("open", primary, 16))
        self.top_paste_btn.setIcon(create_ui_icon("paste", text_muted, 16))
        self.top_copy_btn.setIcon(create_ui_icon("copy", text_muted, 16))
        self.top_undo_btn.setIcon(create_ui_icon("undo", text_muted, 16))
        self.top_redo_btn.setIcon(create_ui_icon("redo", text_muted, 16))
        self.setStyleSheet(f"""
            QMainWindow, QWidget#AppRoot {{ background: {bg}; color: {text_primary}; }}
            QWidget {{ font-family: 'Segoe UI'; font-size: 9pt; color: {text_primary}; }}
            QFrame#TopChrome, QFrame#InspectorPanel, QFrame#ToolRail,
            QFrame#HistoryRail, QFrame#CardPanel {{
                background: {surface}; border: 1px solid {border};
            }}
            QFrame#TopChrome {{ border-top: 0; border-left: 0; border-right: 0; }}
            QFrame#InspectorPanel {{ border-top: 0; border-right: 0; border-bottom: 0; }}
            QFrame#ToolRail {{ border-top: 0; border-left: 0; border-bottom: 0; }}
            QFrame#HistoryRail {{ border-top: 0; border-right: 0; border-bottom: 0; }}
            QFrame#PromptCard {{
                background: {elevated}; border: 1px solid {border}; border-radius: 9px;
            }}
            QFrame#InspectorHeaderBar {{
                background: {elevated}; border: 0; border-bottom: 1px solid {border};
            }}
            QFrame#InspectorTabs {{ background: {surface}; border: 0; border-bottom: 1px solid {border}; }}
            QFrame#StatusFooter {{ background: {surface}; border: 0; border-top: 1px solid {border}; }}
            QFrame#PromptInputContainer {{ background: transparent; border: 0; }}
            QLabel#InspectorBadge {{
                color: {secondary}; background: {surface}; border: 1px solid {border};
                border-radius: 8px; padding: 2px 6px; font-size: 8px; font-weight: 800;
                letter-spacing: 0.5px;
            }}
            QToolButton#NavButton {{
                background: {elevated}; color: {text_muted}; border: 1px solid {border};
                border-radius: 8px; padding: 4px 2px; font-size: 8pt; font-weight: 700;
            }}
            QToolButton#NavButton:hover {{ background: {surface}; border-color: {primary}; }}
            QToolButton#NavButton:checked {{ background: rgba(96,165,250,0.15); color: {text_primary}; border: 1px solid {secondary}; }}
            QToolButton#RecentPromptButton {{ padding: 3px; min-width: 26px; max-width: 28px; }}
            QToolButton#RecentPromptButton::menu-indicator {{ image: none; }}
            QPushButton#AISuggestionButton {{ text-align: left; padding: 6px 8px; }}
            QMenu {{ background: {surface}; color: {text_primary}; border: 1px solid {border}; padding: 4px; }}
            QMenu::item {{ padding: 7px 12px; border-radius: 5px; }}
            QMenu::item:selected {{ background: {elevated}; color: {text_primary}; }}
            QLabel {{ color: {text_primary}; border: none; background: transparent; }}
            QLabel#PrivacyPill {{
                color: {text_muted}; border: 1px solid {border}; border-radius: 9px;
                padding: 2px 7px; font-size: 8px; font-weight: 800; letter-spacing: 0.5px;
            }}
            QLabel#BrandTitle {{ color: {text_primary}; font-size: 11pt; font-weight: 700; }}
            QLabel#FieldLabel {{ color: {text_muted}; font-size: 8.5pt; font-weight: 700; }}
            QLabel#SuggestionText {{
                color: {text_primary}; font-size: 9pt; line-height: 1.35;
            }}
            QLabel#PhaseBadge {{
                color: {secondary}; background: {surface}; border: 1px solid {border};
                border-radius: 9px; padding: 2px 7px; font-size: 8px; font-weight: 800;
            }}
            QPushButton, QToolButton {{
                background: {elevated}; color: {text_primary}; border: 1px solid {border};
                border-radius: 7px; padding: 5px 9px; font-size: 8.5pt; font-weight: 600;
            }}
            QPushButton:hover, QToolButton:hover {{
                background: {surface}; border-color: {primary};
            }}
            QPushButton:pressed, QToolButton:pressed {{ background: {elevated}; }}
            QPushButton:checked, QToolButton:checked {{
                background: rgba(96,165,250,0.15); color: {text_primary}; border: 1px solid {secondary};
            }}
            QPushButton:disabled, QToolButton:disabled {{
                color: {text_muted}; background: {elevated}; border-color: {border};
            }}
            QPushButton#PrimaryAction {{
                background: {primary}; color: {primary_fg}; border: 1px solid {primary};
                font-weight: 800;
            }}
            QPushButton#PrimaryAction:hover {{ background: {primary_hover}; border-color: {primary_hover}; }}
            QPushButton#ThemeToggle {{ font-size: 13pt; font-weight: 600; padding: 0; }}
            QComboBox, QLineEdit, QPlainTextEdit, QListWidget {{
                background: {elevated}; color: {text_primary}; border: 1px solid {border};
                border-radius: 7px; padding: 5px 8px;
                selection-background-color: {primary}; selection-color: {primary_fg};
            }}
            QComboBox QAbstractItemView {{
                background: {surface}; color: {text_primary}; border: 1px solid {border};
                selection-background-color: {primary}; selection-color: {primary_fg};
            }}
            QScrollArea {{ border: none; background: transparent; }}
            QScrollBar:vertical {{
                width: 8px; background: transparent; margin: 3px 1px;
            }}
            QScrollBar::handle:vertical {{
                background: {border}; border-radius: 4px; min-height: 28px;
            }}
            QScrollBar::handle:vertical:hover {{ background: {text_muted}; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
                background: transparent; border: none; height: 0;
            }}
            QScrollBar:horizontal {{
                height: 0; background: transparent;
            }}
            QProgressBar {{
                background: {elevated}; border: 1px solid {border}; border-radius: 4px;
                height: 7px; text-align: center; color: {text_primary}; font-size: 7pt;
            }}
            QProgressBar::chunk {{ background: {primary}; border-radius: 4px; }}
            QSlider::groove:horizontal {{ height: 4px; background: {border}; border-radius: 2px; }}
            QSlider::handle:horizontal {{
                width: 13px; margin: -5px 0; border-radius: 6px;
                background: {surface}; border: 2px solid {primary};
            }}
            QToolTip {{
                color: {text_primary}; background: {surface}; border: 1px solid {border}; padding: 5px;
            }}
        """)

        # Keep panel scrolling discoverable without introducing horizontal drift.
        for area in self.findChildren(QScrollArea):
            area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for listing in self.findChildren(QListWidget):
            listing.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            listing.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        for i, button in enumerate(self.nav_btns):
            button.setIcon(create_ui_icon(
                self.nav_icon_kinds[i],
                secondary if button.isChecked() else text_muted,
                19,
            ))

        primary_btn_css = (
            f"QPushButton {{ background: {primary}; color: {primary_fg}; border: 1px solid {primary}; "
            f"font-weight: 800; font-size: 8.5pt; padding: 6px 11px; border-radius: 7px; }} "
            f"QPushButton:hover {{ background: {primary_hover}; border-color: {primary_hover}; }}"
        )
        self.save_top_btn.setStyleSheet(primary_btn_css)
        self._primary_btn_css = primary_btn_css
        for widget in (
            self.commit_tone_btn, self.commit_filter_btn, self.remove_bg_btn,
            self.apply_brush_cutout_btn, self.apply_crop_btn, self.dl_model_btn,
        ):
            widget.setStyleSheet(primary_btn_css)
        self.cancel_btn.setStyleSheet(
            "QPushButton { background: #B83C49; color: #FFFFFF; border: none; "
            "font-weight: 700; border-radius: 7px; padding: 5px 10px; }"
        )
        self.status_label.setStyleSheet(f"color: {text_muted}; font-size: 8pt;")
        self.hw_label.setStyleSheet(
            f"background: {elevated}; color: {text_primary}; padding: 8px; "
            f"border: 1px solid {border}; border-radius: 8px; font-size: 8pt;"
        )
        self.model_info.setStyleSheet(f"color: {text_muted}; font-size: 8pt;")
        for fl in (self.footer_res_lbl, self.footer_engine_lbl, self.footer_ram_lbl):
            fl.setStyleSheet(f"color: {text_muted}; font-size: 8pt;")
        if hasattr(self, "history_rail_title"):
            self.history_rail_title.setStyleSheet(
                f"color: {text_muted}; font-size: 8px; font-weight: 800; letter-spacing: 0.7px;"
            )
        if hasattr(self, "history_rail_list"):
            self.history_rail_list.setStyleSheet(f"""
                QListWidget {{ border: none; background: transparent; padding: 0px; outline: none; }}
                QListWidget::item {{ border-radius: 9px; padding: 2px; margin: 1px 0; border: 1.5px solid transparent; }}
                QListWidget::item:selected {{ border: 1.5px solid {primary}; background: rgba(245,158,11,0.12); }}
                QListWidget::item:hover {{ border: 1.5px solid {primary}; }}
            """)
        self.logo_lbl.setPixmap(create_imikeep_icon(22, primary).pixmap(22, 22))
        ico_path = BASE_DIR / "icon.ico"
        self.setWindowIcon(
            QIcon(str(ico_path)) if ico_path.is_file() else create_imikeep_icon(64, primary)
        )
        self.setWindowIcon(create_imikeep_icon(64, primary))
        self.viewport.apply_theme(self.theme_mode, primary)
        self.toast.apply_theme(self.theme_mode, primary)
        self.update_model_info()

    def _update_ram_footer(self):
        vm = psutil.virtual_memory()
        used_gb = round(vm.used / (1024 ** 3), 1)
        tot_gb = round(vm.total / (1024 ** 3), 1)
        self.footer_ram_lbl.setText(f"RAM: {used_gb}/{tot_gb} GB ({int(vm.percent)}%)")

    def _refresh_recent_combo(self):
        menu = self.viewport.recent_menu
        menu.clear()
        recent = [p for p in self.recent_prompts[:3] if isinstance(p, str) and p.strip()]
        if not recent:
            empty_action = menu.addAction("No recent prompts")
            empty_action.setEnabled(False)
            return
        for prompt in recent:
            action = menu.addAction(prompt)
            action.setToolTip(prompt)
            action.triggered.connect(lambda _checked=False, value=prompt: self._pick_recent_prompt(value))

    def _pick_recent_prompt(self, prompt: str | int):
        if isinstance(prompt, int):
            return
        if prompt:
            self.viewport.prompt_input.setPlainText(prompt)
            self.viewport.prompt_input.setFocus()

    def _record_recent_prompt(self, prompt_txt: str):
        p = sanitize_prompt(prompt_txt)
        if not p:
            return
        if p in self.recent_prompts:
            self.recent_prompts.remove(p)
        self.recent_prompts.insert(0, p)
        self.recent_prompts = self.recent_prompts[:3]
        save_config({"recent_prompts": self.recent_prompts})
        self._refresh_recent_combo()

    def _on_dock_crop_toggled(self, checked: bool):
        active = self.edited_image or self.current_image
        if not active:
            self.viewport.cancel_crop_mode()
            self.toast.show_message("Open a photo first to crop")
            return
        if checked:
            self.viewport.dock_ar_combo.setEnabled(True)
            ratio_map = {
                "1:1 (512x512)": 1.0,
                "4:5 (512x640)": 4.0 / 5.0,
                "9:16 (448x768)": 9.0 / 16.0,
                "16:9 (768x448)": 16.0 / 9.0,
            }
            chosen_ar = ratio_map.get(self.viewport.dock_ar_combo.currentText())
            self._set_mask_brush_mode("off")
            self.viewport.start_crop_mode(chosen_ar)
            self.toast.show_message("Adjust crop box, then click Crop again or press Enter to apply")
        else:
            if self.viewport.crop_active:
                self._commit_crop_canvas()
            self.viewport.dock_ar_combo.setEnabled(False)

    def _on_global_enter(self):
        if self.viewport.crop_active and not self.viewport.prompt_input.hasFocus():
            self._commit_crop_canvas()

    def _activate_locked_crop(self, aspect_ratio: float | None, label: str):
        active = self.edited_image or self.current_image
        if not active:
            self.toast.show_message("Open a photo first to crop or expand canvas")
            return
        self._set_mask_brush_mode("off")
        self.viewport.start_crop_mode(aspect_ratio)
        self.viewport.dock_ar_combo.setEnabled(True)
        self.toast.show_message(f"Crop frame active ({label}) - drag corners or move box")

    def _expand_canvas_step(self):
        active = self.edited_image or self.current_image
        if not active:
            self.toast.show_message("Open a photo first to expand canvas")
            return
        self.viewport.expand_crop_canvas_bounds(0.14)
        self.toast.show_message("Expanded canvas outward - press Crop or Enter when ready")

    def _cancel_crop_canvas(self):
        self.viewport.cancel_crop_mode()
        self.viewport.dock_ar_combo.setEnabled(not bool(self.current_image or self.edited_image))
        self.toast.show_message("Exited crop mode")

    def _commit_crop_canvas(self):
        active = self.edited_image or self.current_image
        if not active or not self.viewport.crop_active:
            self.toast.show_message("Activate Crop and adjust the crop frame first")
            return
        crop_box = self.viewport.get_crop_pixel_box()
        if not crop_box:
            return

        with Image.open(active) as im:
            iw, ih = im.width, im.height

        left, top, right, bottom = crop_box
        has_transparent_expansion = (left < 0) or (top < 0) or (right > iw) or (bottom > ih)
        fill_transparent = False

        if has_transparent_expansion:
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle("Fill Transparent Area")
            msg_box.setText(
                "You expanded the canvas beyond the original photo bounds."
            )
            msg_box.setInformativeText(
                "Fill the expanded area with a local edge-continuation result, or keep it transparent?"
            )
            btn_expand = msg_box.addButton("AI Outpaint Fill", QMessageBox.AcceptRole)
            btn_keep = msg_box.addButton("Keep Transparent", QMessageBox.DestructiveRole)
            btn_cancel = msg_box.addButton("Cancel", QMessageBox.RejectRole)
            msg_box.exec()

            clicked = msg_box.clickedButton()
            if clicked == btn_cancel:
                self.viewport.dock_crop_btn.blockSignals(True)
                self.viewport.dock_crop_btn.setChecked(True)
                self.viewport.dock_crop_btn.blockSignals(False)
                return
            fill_transparent = (clicked == btn_expand)

        self.viewport.cancel_crop_mode()
        self._start_worker(
            source_path=active,
            quick_tool="crop",
            crop_box=crop_box,
            fill_transparent=fill_transparent,
        )

    def _set_mask_brush_mode(self, mode: str):
        all_btns = (
            self.brush_restore_btn,
            self.brush_erase_btn,
            self.simple_restore_btn,
            self.simple_erase_btn,
        )
        if mode != "off" and not (self.edited_image or self.current_image):
            for b in all_btns:
                b.setChecked(False)
            self.viewport.set_brush_mode("off")
            self.toast.show_message("Open a photo first to use Cutout Brush")
            return

        btn_map = {
            "restore": self.brush_restore_btn,
            "erase": self.brush_erase_btn,
            "simple_restore": self.simple_restore_btn,
            "simple_erase": self.simple_erase_btn,
        }
        for m_key, btn in btn_map.items():
            btn.blockSignals(True)
            btn.setChecked(mode == m_key)
            btn.blockSignals(False)

        self.viewport.set_brush_mode(mode, self.brush_size_slider.value())
        if mode == "restore":
            self.toast.show_message("Smart Keep: auto-expands across touched object (green)")
        elif mode == "erase":
            self.toast.show_message("Smart Remove: auto-expands across touched object (red)")
        elif mode == "simple_restore":
            self.toast.show_message("Simple Keep: restores exact painted strokes only")
        elif mode == "simple_erase":
            self.toast.show_message("Simple Remove: erases exact painted strokes only")

    def _on_brush_size_changed(self, val: int):
        self.brush_size_lbl.setText(f"Brush Size: {val}px")
        self.viewport.brush_radius = val
        self.viewport.update()

    def _clear_brush_strokes(self):
        self.viewport.clear_scribble_mask()
        self.toast.show_message("Cleared brush mask strokes")

    def _apply_brush_guided_cutout(self):
        src = self.subject_source_image or self.edited_image or self.current_image
        if not src:
            self.toast.show_message("Open a photo first")
            return
        scribble = self.viewport.get_scribble_mask()
        self._set_mask_brush_mode("off")
        # The worker receives its own copy; clear the on-canvas strokes immediately so
        # old green/red marks never remain over the finished cutout.
        self.viewport.clear_scribble_mask()
        self._start_worker(source_path=src, quick_tool="remove_bg", scribble_mask=scribble)

    def _refresh_filter_previews(self):
        src = self.edited_image or self.current_image
        if src and Path(src).exists():
            with Image.open(src) as im:
                base = ImageOps.fit(im.convert("RGB"), (124, 76), method=Image.Resampling.LANCZOS)
        else:
            base = Image.new("RGB", (124, 76))
            draw = ImageDraw.Draw(base)
            for xx in range(124):
                draw.line([(xx, 0), (xx, 76)], fill=(int(45 + xx * 1.5), int(95 + xx * 0.85), int(185 - xx * 0.94)))

        for fname, btn in self.filter_thumbs.items():
            filtered = apply_color_filter(base, fname, intensity=1.0)
            pix = pil_rgb_to_qpixmap(filtered)
            btn.setIcon(QIcon(pix))
            btn.setIconSize(QSize(124, 76))

    def _select_filter_preset(self, fname: str):
        self.active_filter = fname
        self._update_live_tone_preview()

    def _on_filter_intensity_changed(self, val: int):
        self.filter_intensity_lbl.setText(f"Filter Intensity: {val}%")
        self._update_live_tone_preview()

    def _on_tone_slider_moved(self, key: str, val: int, lbl: QLabel, name: str):
        lbl.setText(f"{name}: {val:+d}%" if val != 0 else f"{name}: 0%")
        self._update_live_tone_preview()

    def _invalidate_tone_preview_proxy(self):
        self._tone_preview_proxy = None
        self._tone_preview_proxy_src = None

    def _get_tone_preview_proxy(self, active_src: str | None) -> Image.Image | None:
        if not active_src:
            self._invalidate_tone_preview_proxy()
            return None
        if self._tone_preview_proxy is not None and self._tone_preview_proxy_src == active_src:
            return self._tone_preview_proxy
        if not Path(active_src).exists():
            self._invalidate_tone_preview_proxy()
            return None
        try:
            with Image.open(active_src) as im:
                proxy = im.convert("RGBA")
                max_side = 1280
                if max(proxy.width, proxy.height) > max_side:
                    proxy.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                self._tone_preview_proxy = proxy
                self._tone_preview_proxy_src = active_src
                return proxy
        except Exception:
            self._invalidate_tone_preview_proxy()
            return None

    def _update_live_tone_preview(self):
        if hasattr(self, "_tone_preview_timer"):
            self._tone_preview_timer.start()
        else:
            self._render_live_tone_preview()

    def _render_live_tone_preview(self):
        active_src = self.edited_image or self.current_image
        proxy = self._get_tone_preview_proxy(active_src)
        if proxy is None:
            return
        adjusted = apply_tone_adjustments(
            proxy,
            exposure=self.tone_sliders["exposure"][0].value() / 100.0,
            contrast=self.tone_sliders["contrast"][0].value() / 100.0,
            highlights=self.tone_sliders["highlights"][0].value() / 100.0,
            shadows=self.tone_sliders["shadows"][0].value() / 100.0,
            whites=self.tone_sliders["whites"][0].value() / 100.0,
            blacks=self.tone_sliders["blacks"][0].value() / 100.0,
            warmth=self.tone_sliders["warmth"][0].value() / 100.0,
            tint=self.tone_sliders["tint"][0].value() / 100.0,
            vibrance=self.tone_sliders["vibrance"][0].value() / 100.0,
            saturation=self.tone_sliders["saturation"][0].value() / 100.0,
            clarity=self.tone_sliders["clarity"][0].value() / 100.0,
            sharpness=self.tone_sliders["sharpness"][0].value() / 100.0,
            vignette=self.tone_sliders["vignette"][0].value() / 100.0,
            filter_name=self.active_filter,
            filter_intensity=self.filter_intensity_slider.value() / 100.0,
        )
        self.viewport.set_live_preview_pixmap(pil_rgba_to_qpixmap(adjusted))

    def _reset_filter_only(self):
        self.active_filter = "Original"
        if "Original" in self.filter_thumbs:
            self.filter_thumbs["Original"].setChecked(True)
        self.filter_intensity_slider.blockSignals(True)
        self.filter_intensity_slider.setValue(100)
        self.filter_intensity_lbl.setText("Filter Intensity: 100%")
        self.filter_intensity_slider.blockSignals(False)
        self._update_live_tone_preview()
        self.toast.show_message("Reset filter to Original")

    def _reset_tone_sliders(self, silent: bool = False):
        for _k, (sld, lbl, name) in self.tone_sliders.items():
            sld.blockSignals(True)
            sld.setValue(0)
            lbl.setText(f"{name}: 0%")
            sld.blockSignals(False)
        self.active_filter = "Original"
        if "Original" in self.filter_thumbs:
            self.filter_thumbs["Original"].setChecked(True)
        self.filter_intensity_slider.blockSignals(True)
        self.filter_intensity_slider.setValue(100)
        self.filter_intensity_lbl.setText("Filter Intensity: 100%")
        self.filter_intensity_slider.blockSignals(False)
        self.viewport.set_live_preview_pixmap(None)
        if not silent:
            self.toast.show_message("Reset all sliders and filters")

    def _commit_tone_adjustments(self):
        active_src = self.edited_image or self.current_image
        if not active_src or self._is_busy:
            return
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        out_path = str((SESSION_DIR / f"tone_{int(time.time() * 1000)}.png").resolve())
        with Image.open(active_src) as im:
            adjusted = apply_tone_adjustments(
                im,
                exposure=self.tone_sliders["exposure"][0].value() / 100.0,
                contrast=self.tone_sliders["contrast"][0].value() / 100.0,
                highlights=self.tone_sliders["highlights"][0].value() / 100.0,
                shadows=self.tone_sliders["shadows"][0].value() / 100.0,
                whites=self.tone_sliders["whites"][0].value() / 100.0,
                blacks=self.tone_sliders["blacks"][0].value() / 100.0,
                warmth=self.tone_sliders["warmth"][0].value() / 100.0,
                tint=self.tone_sliders["tint"][0].value() / 100.0,
                vibrance=self.tone_sliders["vibrance"][0].value() / 100.0,
                saturation=self.tone_sliders["saturation"][0].value() / 100.0,
                clarity=self.tone_sliders["clarity"][0].value() / 100.0,
                sharpness=self.tone_sliders["sharpness"][0].value() / 100.0,
                vignette=self.tone_sliders["vignette"][0].value() / 100.0,
                filter_name=self.active_filter,
                filter_intensity=self.filter_intensity_slider.value() / 100.0,
            )
        adjusted.save(out_path, "PNG")
        self._invalidate_tone_preview_proxy()
        self._reset_tone_sliders(silent=True)
        self.edited_image = out_path
        self.subject_source_image = out_path
        self.cutout_rgba_path = None
        self._push_history(out_path)
        self.viewport.set_images(self.current_image, self.edited_image)
        self._refresh_filter_previews()
        self.on_progress(100, "Complete", "Applied color grade and filter.")
        self.toast.show_message("Applied color grade and filter")

    def _pick_custom_backdrop(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose Custom Backdrop Image", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if not path or not is_safe_image_path(path):
            return
        active = self.subject_source_image or self.edited_image or self.current_image
        if not active:
            self.toast.show_message("Open a photo first to position a custom backdrop")
            return
        try:
            with Image.open(active) as foreground:
                output_size = foreground.size
            dialog = BackdropPositionDialog(path, output_size, self)
            if dialog.exec() != QDialog.Accepted:
                return
            SESSION_DIR.mkdir(parents=True, exist_ok=True)
            positioned_path = str((SESSION_DIR / f"backdrop_positioned_{int(time.time() * 1000)}.png").resolve())
            dialog.result_image().save(positioned_path, "PNG")
            self.run_quick_tool("replace_bg", f"image:{positioned_path}")
        except Exception as exc:
            QMessageBox.warning(self, "Backdrop Error", f"Could not prepare the backdrop: {exc}")

    def change_models_folder(self):
        global MODELS_DIR
        chosen = QFileDialog.getExistingDirectory(self, "Choose Folder to Store Local AI Models", str(MODELS_DIR))
        if chosen:
            MODELS_DIR = Path(chosen)
            save_config({"models_dir": str(MODELS_DIR)})
            self.update_model_info()
            self.toast.show_message(f"Models folder set to {MODELS_DIR}")

    def handle_verify_or_download(self):
        if self._is_busy:
            return
        selected_model = MODELS_CATALOG[self.model_combo.currentIndex()]
        if not selected_model.get("files"):
            self.on_progress(100, "Ready", "Built-in engine requires zero download.")
            self.toast.show_message("Built-in engine requires zero download.")
            return
        installed_ok, missing = get_model_install_status(selected_model)
        if installed_ok:
            self.on_progress(100, "Verified", f"{selected_model['id']} is already installed locally.")
            self.toast.show_message(f"{selected_model['id']} is already installed locally.")
            self.update_model_info()
            return

        free_gb = get_free_gb(MODELS_DIR)
        missing_txt = f"\n- Missing Components: {', '.join(missing)}" if missing else ""
        reply = QMessageBox.question(
            self,
            "Download Selected Model",
            f"Download missing files for this model to your PC?\n\n"
            f"- Model: {selected_model['name']}\n"
            f"- Full Package Size: {selected_model['size']}{missing_txt}\n"
            f"- Model Folder: {model_storage_dir(selected_model)}\n"
            f"- Models Root: {MODELS_DIR} ({free_gb} GB free)",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        if not has_internet_connection():
            QMessageBox.warning(
                self,
                "Internet Connection Needed Once",
                "Connect to the internet once to download this model. "
                "Once downloaded, you can work 100% offline."
            )
            return

        self._set_busy_state(True, "Downloading", "Connecting to Hugging Face...")
        self.dl_worker = DownloadWorker(selected_model)
        self.dl_worker.progress.connect(self.on_progress)
        self.dl_worker.finished.connect(self.on_dl_finished)
        self.dl_worker.finished.connect(self.dl_worker.deleteLater)
        self.dl_worker.start()

    def update_model_info(self):
        m = MODELS_CATALOG[self.model_combo.currentIndex()]
        installed_ok, missing = get_model_install_status(m)
        free_gb = get_free_gb(MODELS_DIR)
        needs_download = False
        if not m.get("files"):
            self.dl_model_btn.setText("Built-in & Ready Offline")
            status_tag = " [Built-in Offline]"
        elif installed_ok:
            self.dl_model_btn.setText("Installed Locally")
            status_tag = " [Installed Locally]"
        else:
            needs_download = True
            total_req = len(m["files"])
            present_cnt = total_req - len(missing)
            if present_cnt > 0:
                self.dl_model_btn.setText(f"Download Missing ({len(missing)}/{total_req} files)")
                status_tag = f" [Partial: missing {', '.join(missing)}]"
            else:
                self.dl_model_btn.setText(f"Download Model ({m['size']})")
                status_tag = f" [{free_gb} GB free]"
        if needs_download and hasattr(self, "_primary_btn_css"):
            self.dl_model_btn.setStyleSheet(self._primary_btn_css)
        else:
            self.dl_model_btn.setStyleSheet("")
        self.model_info.setText(f"Size: {m['size']}{status_tag} | {m['license']}\n{m['desc']}")

    def on_dl_finished(self, ok: bool, _reason: str):
        self._set_busy_state(False)
        self.update_model_info()
        if ok:
            self.toast.show_message("Selected model installed locally")

    def cancel_active_task(self):
        if _safe_thread_running(self.dl_worker):
            try:
                self.dl_worker.cancel()
            except RuntimeError:
                pass
        if _safe_thread_running(self.worker):
            try:
                self.worker.cancel()
            except RuntimeError:
                pass
        self.phase_badge.setText("Phase: Cancelling...")

    def open_photo(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Local Photo", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if path and is_safe_image_path(path):
            self.load_image_path(path)

    def focus_generate_mode(self):
        if not self.current_image:
            self.open_photo()
        if self.current_image:
            self.nav_btns[0].setChecked(True)
            self.switch_inspector_page(0)
            self.viewport.prompt_input.setFocus()
            self.toast.show_message("Describe the change you want to make, then select Apply Edit")

    def paste_from_clipboard(self):
        cb = QApplication.clipboard()
        img = cb.image()
        if not img.isNull():
            SESSION_DIR.mkdir(parents=True, exist_ok=True)
            paste_path = str((SESSION_DIR / f"clipboard_{int(time.time() * 1000)}.png").resolve())
            img.save(paste_path, "PNG")
            self.load_image_path(paste_path)
            self.toast.show_message("Pasted image from clipboard")
        else:
            self.toast.show_message("No image found in clipboard")

    def copy_to_clipboard(self):
        target = self.edited_image or self.current_image
        if target and Path(target).exists():
            QApplication.clipboard().setPixmap(QPixmap(target))
            self.toast.show_message("Copied image to clipboard")

    def load_image_path(self, path: str):
        self._invalidate_tone_preview_proxy()
        self.current_image = path
        self.edited_image = None
        self.subject_source_image = path
        self.cutout_rgba_path = None
        self._get_tone_preview_proxy(path)
        self.history = [path]
        self.history_idx = 0
        self.viewport.reset_view()
        self.viewport.clear_scribble_mask()
        self.viewport.cancel_crop_mode()
        self._reset_tone_sliders(silent=True)
        self._update_history_buttons()
        self.viewport.set_images(self.current_image, None)
        self.viewport.set_prompt_mode(True)
        self.viewport.dock_crop_btn.setEnabled(True)
        self.viewport.dock_ar_combo.setEnabled(False)
        self._refresh_filter_previews()
        self._refresh_ai_generation_history()
        self._update_resolution_footer(path)
        self.on_progress(0, "Ready", f"Loaded: {os.path.basename(path)}")

    def _update_resolution_footer(self, path: str | None):
        if not path or not Path(path).exists():
            self.footer_res_lbl.setText("Canvas: Empty")
            return
        with Image.open(path) as im:
            self.footer_res_lbl.setText(f"Resolution: {im.width} x {im.height} px ({im.mode})")

    def clear_canvas(self):
        self._invalidate_tone_preview_proxy()
        cleared_src = self.current_image
        self.current_image = None
        self.edited_image = None
        self.subject_source_image = None
        self.cutout_rgba_path = None
        self.history.clear()
        self.history_idx = -1
        self._set_mask_brush_mode("off")
        self.viewport.clear_scribble_mask()
        self.viewport.cancel_crop_mode()
        self._reset_tone_sliders(silent=True)
        self._update_history_buttons()
        self.viewport.hud_split.setChecked(False)
        self.viewport.set_split_mode(False)
        self.viewport.set_images(None, None)
        self.viewport.set_prompt_mode(False)
        self.viewport.dock_crop_btn.setEnabled(False)
        self.viewport.dock_ar_combo.setEnabled(True)
        self._refresh_filter_previews()
        if cleared_src:
            self.ai_generation_history = [x for x in self.ai_generation_history if x.get("source") != cleared_src]
            save_config({"ai_generation_history": self.ai_generation_history})
        self._refresh_ai_generation_history()
        self._update_resolution_footer(None)
        self.on_progress(0, "Idle", "Canvas cleared. Ready for Text-to-Image or a new photo.")

    def _push_history(self, new_path: str):
        if self.history_idx < len(self.history) - 1:
            self.history = self.history[:self.history_idx + 1]
        self.history.append(new_path)
        self.history_idx = len(self.history) - 1
        self._update_history_buttons()

    def _update_history_buttons(self):
        can_undo = self.history_idx > 0
        can_redo = 0 <= self.history_idx < len(self.history) - 1
        self.viewport.hud_undo.setEnabled(can_undo)
        self.viewport.hud_redo.setEnabled(can_redo)
        if hasattr(self, "top_undo_btn"):
            self.top_undo_btn.setEnabled(can_undo)
            self.top_redo_btn.setEnabled(can_redo)
        self._sync_history_rail()

    def undo_edit(self):
        if self._is_busy:
            return
        if self.history_idx > 0:
            self._invalidate_tone_preview_proxy()
            self.history_idx -= 1
            step_path = self.history[self.history_idx]
            self.edited_image = step_path if self.history_idx > 0 else None
            self.subject_source_image = step_path
            self.cutout_rgba_path = None
            self.viewport.set_images(self.current_image, self.edited_image)
            self._refresh_filter_previews()
            self._update_resolution_footer(step_path)
            self._update_history_buttons()
            self.toast.show_message(f"Undo ({self.history_idx + 1}/{len(self.history)})")

    def redo_edit(self):
        if self._is_busy:
            return
        if 0 <= self.history_idx < len(self.history) - 1:
            self._invalidate_tone_preview_proxy()
            self.history_idx += 1
            step_path = self.history[self.history_idx]
            self.edited_image = step_path
            self.subject_source_image = step_path
            self.cutout_rgba_path = None
            self.viewport.set_images(self.current_image, self.edited_image)
            self._refresh_filter_previews()
            self._update_resolution_footer(step_path)
            self._update_history_buttons()
            self.toast.show_message(f"Redo ({self.history_idx + 1}/{len(self.history)})")

    def toggle_split_compare(self, checked: bool):
        if checked and (not self.current_image or not self.edited_image):
            self.viewport.hud_split.setChecked(False)
            self.toast.show_message("Apply an edit first to compare Before & After")
            return
        self.viewport.set_split_mode(checked)

    def _set_busy_state(self, busy: bool, phase: str = "Idle", detail: str | None = None):
        self._is_busy = busy
        self.viewport.dock_run_btn.setEnabled(not busy)
        self.dl_model_btn.setEnabled(not busy)
        for btn in self._action_buttons:
            btn.setEnabled(not busy)
        self.cancel_btn.setVisible(busy)
        self.viewport.set_processing(busy)
        self.phase_badge.setText(f"Phase: {phase}")
        if detail:
            self.status_label.setText(detail)
        if busy:
            self.progress_bar.setRange(0, 0)
        else:
            if self.progress_bar.maximum() == 0:
                self.progress_bar.setRange(0, 100)

    def run_quick_tool(self, tool_name: str, extra_param: str | None = None):
        if self._is_busy:
            self.toast.show_message("Please wait for the current action to finish")
            return
        if tool_name in ("remove_bg", "replace_bg"):
            active_source = self.subject_source_image or self.edited_image or self.current_image
        else:
            active_source = self.edited_image or self.current_image

        if not active_source:
            self.toast.show_message("Open a photo first")
            return
        scribble = self.viewport.get_scribble_mask() if tool_name in ("remove_bg", "replace_bg", "lens_blur") else None
        self._start_worker(
            source_path=active_source,
            quick_tool=tool_name,
            extra_param=extra_param,
            scribble_mask=scribble,
            cutout_rgba_path=self.cutout_rgba_path if tool_name == "replace_bg" else None,
        )

    def run_edit(self):
        if self.viewport.crop_active:
            self._commit_crop_canvas()
            return
        if self._is_busy:
            self.toast.show_message("Please wait for the current AI task to finish")
            return

        active_source = self.edited_image or self.current_image
        prompt_txt = sanitize_prompt(self.viewport.prompt_input.toPlainText())
        if not prompt_txt:
            self.viewport.prompt_input.setFocus()
            self.toast.show_message("Describe a scene to generate or an edit to apply")
            return

        selected_model = MODELS_CATALOG[self.model_combo.currentIndex()]
        if not active_source and "qwen-image-edit" in str(selected_model.get("id", "")).lower():
            self.toast.show_message(
                "Qwen Image Edit is reference-photo only. Choose a text-to-image model to create a new scene."
            )
            return

        self._record_recent_prompt(prompt_txt)
        if active_source:
            self.toast.show_message("Applying your prompt to the imported photo…")
        else:
            self.toast.show_message("Generating a new image from your scene prompt…")
        self._start_worker(source_path=active_source, quick_tool=None)

    def _start_worker(
        self,
        source_path: str | None,
        quick_tool: str | None,
        extra_param: str | None = None,
        scribble_mask: np.ndarray | None = None,
        cutout_rgba_path: str | None = None,
        crop_box: tuple[int, int, int, int] | None = None,
        fill_transparent: bool = False,
    ):
        if self._is_busy:
            return
        m = MODELS_CATALOG[self.model_combo.currentIndex()]
        self._pending_generation_source = self.current_image if quick_tool is None else None
        has_source_image = bool(source_path)
        target_size = ASPECT_RATIOS[self.viewport.dock_ar_combo.currentText()] if not has_source_image else None
        init_phase = f"Running {quick_tool.replace('_', ' ').title()}" if quick_tool else "Starting AI Engine"
        self._set_busy_state(True, init_phase, "Initializing local worker...")

        w = EditWorker(
            source_path,
            self.viewport.prompt_input.toPlainText().strip(),
            m,
            self.strength_slider.value() / 100.0,
            target_size=target_size,
            quick_tool=quick_tool,
            extra_param=extra_param,
            scribble_mask=scribble_mask,
            cutout_rgba_path=cutout_rgba_path,
            crop_box=crop_box,
            fill_transparent=fill_transparent,
            face_lock=(self.face_lock_combo.currentData() != "off"),
            face_lock_mode=self.face_lock_combo.currentData(),
        )
        self.worker = w
        self._retired_workers.append(w)
        w.progress.connect(self.on_progress)
        w.finished.connect(self.on_finished)
        w.finished.connect(lambda _o, _c, ref=w: self._cleanup_worker_ref(ref))
        w.finished.connect(w.deleteLater)
        w.start()

    def _cleanup_worker_ref(self, ref: QThread):
        if ref in self._retired_workers:
            self._retired_workers.remove(ref)
        if self.worker is ref:
            self.worker = None

    def on_progress(self, val: int, phase: str, msg: str):
        if self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(max(0, min(100, val)))
        self.phase_badge.setText(f"Phase: {phase}")
        self.status_label.setText(msg)

    def on_finished(self, out_path: str, updated_cutout_path: str):
        self._set_busy_state(False)
        if not out_path or not Path(out_path).exists():
            self._pending_generation_source = None
            return
        generation_source = self._pending_generation_source
        self._pending_generation_source = None
        self._invalidate_tone_preview_proxy()

        if not self.current_image:
            self.current_image = out_path
            self.edited_image = None
            self.subject_source_image = out_path
            self.cutout_rgba_path = None
            self.history = [out_path]
            self.history_idx = 0
            self._update_history_buttons()
        else:
            self.edited_image = out_path
            if updated_cutout_path:
                self.cutout_rgba_path = updated_cutout_path
            else:
                self.subject_source_image = out_path
                self.cutout_rgba_path = None
            self._push_history(out_path)

        if generation_source:
            self._record_ai_generation(out_path, generation_source)
        self._refresh_ai_generation_history()
        self.viewport.set_images(self.current_image, self.edited_image)
        self.viewport.set_prompt_mode(bool(self.current_image or self.edited_image))
        self._refresh_filter_previews()
        self._update_resolution_footer(out_path)
        self.toast.show_message("Completed locally")

    def save_photo(self):
        target = self.edited_image or self.current_image
        if not target or not Path(target).exists():
            self.toast.show_message("Nothing to export yet")
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Export Photo", "imikeep_output.png",
            "PNG Lossless (*.png);;JPEG High Quality (*.jpg);;WebP (*.webp)"
        )
        if not save_path:
            return

        with Image.open(target) as im:
            ext = Path(save_path).suffix.lower()
            if ext in (".jpg", ".jpeg"):
                im.convert("RGB").save(save_path, quality=95, optimize=True)
            elif ext == ".webp":
                im.save(save_path, quality=92)
            else:
                im.save(save_path, "PNG")

        self.on_progress(100, "Exported", f"Exported locally to {save_path}")
        self.toast.show_message(f"Saved {os.path.basename(save_path)}")

    def closeEvent(self, event):
        try:
            save_config({
                "window_width": self.width(),
                "window_height": self.height(),
                "active_tab": self.inspector_stack.currentIndex(),
                "theme": self.theme_mode,
                "simple_mode": self.simple_mode,
                "edit_strength": self.strength_slider.value(),
                "output_size": self.viewport.dock_ar_combo.currentText(),
                "selected_model_id": MODELS_CATALOG[self.model_combo.currentIndex()]["id"],
                "face_lock_mode": self.face_lock_combo.currentData(),
            })
        except (RuntimeError, AttributeError, IndexError):
            pass

        # A Qt deferred-delete can invalidate the Python wrapper while the attribute
        # still exists. Validate before every QThread call to avoid Shiboken errors.
        for worker in (self.dl_worker, self.worker):
            if not _safe_thread_running(worker):
                continue
            try:
                worker.cancel()
                if not worker.wait(5000):
                    event.ignore()
                    self.status_label.setText(
                        "A background task is still stopping. Please close again in a moment."
                    )
                    return
            except RuntimeError:
                continue

        try:
            self.ram_timer.stop()
        except (RuntimeError, AttributeError):
            pass

        if SESSION_DIR.exists():
            shutil.rmtree(SESSION_DIR, ignore_errors=True)
        event.accept()



if __name__ == "__main__":

    def _qt_msg_filter(mode, context, message):
        """Filter a known harmless Qt font warning."""
        if "QFont::setPointSize" in str(message):
            return

        sys.stderr.write(str(message) + "\n")

    # Install the Qt message handler exactly once.
    qInstallMessageHandler(_qt_msg_filter)

    # Initialize the application.
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))

    # Application icon.
    ico_path = BASE_DIR / "icon.ico"

    app_icon = (
        QIcon(str(ico_path))
        if ico_path.is_file()
        else create_imikeep_icon(64, "#F59E0B")
    )

    app.setWindowIcon(app_icon)

    # Initialize and display Imikeep.
    win = ImikeepWindow()
    win.setWindowIcon(app_icon)
    win.show()

    # Start the Qt event loop.
    sys.exit(app.exec())
