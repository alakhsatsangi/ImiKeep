import os
import sys
import json
import time
import random
import socket
import shutil
import logging
import subprocess
from pathlib import Path

# Silence non-critical unauthenticated HF Hub terminal warning while keeping zero-API-key support
os.environ["HF_HUB_VERBOSITY"] = "error"
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

import psutil
import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageOps, ImageDraw
from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm as base_tqdm

from PySide6.QtCore import (
    Qt, QThread, Signal, QTimer, QRectF, QPoint, QSize,
    QPropertyAnimation, QEasingCurve, QEvent
)
from PySide6.QtGui import (
    QPixmap, QFont, QIcon, QPainter, QColor, QPen, QBrush,
    QPainterPath, QKeySequence, QShortcut, QLinearGradient, QImage
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QCheckBox, QSlider,
    QFileDialog, QProgressBar, QFrame, QMessageBox, QSizePolicy,
    QGraphicsOpacityEffect, QStackedWidget, QButtonGroup, QSpinBox,
    QScrollArea, QPlainTextEdit, QGridLayout
)

# Resolve base folder reliably whether running from Python or compiled PyInstaller .exe
BASE_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
BIN_DIR = BASE_DIR / "bin"
SESSION_DIR = BASE_DIR / ".imikeep_session"
CONFIG_FILE = BASE_DIR / "imikeep_config.json"


def load_config() -> dict:
    try:
        if CONFIG_FILE.exists():
            return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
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
        "simple_name": "Instant Studio Tools (Every PC • Built-in)",
        "name": "Tier 1: Instant Face-Safe Enhance (Every PC • 0 MB)",
        "repo": "builtin/local-opencv",
        "size": "Built-in (0 MB)",
        "license": "MIT (No API Key)",
        "desc": "Instant local relighting, subject bokeh, bg removal & 2x upscale (<1 sec).",
        "files": []
    },
    {
        "id": "flux2-klein-4b-q4",
        "simple_name": "Fast Balanced AI (16 GB+ RAM • ~5.2 GB)",
        "name": "Tier 2: FLUX.2-klein-4B Q4_0 (16-24 GB RAM • ~5.2 GB)",
        "repo": "leejet/FLUX.2-klein-4B-GGUF",
        "size": "~5.2 GB total",
        "license": "Apache 2.0 (No API Key)",
        "desc": "Full local diffusion: Edit photos or generate new images from text prompts.",
        "files": [
            {"role": "diffusion", "repo": "leejet/FLUX.2-klein-4B-GGUF", "filename": "flux-2-klein-4b-Q4_0.gguf"},
            {"role": "vae", "repo": "Comfy-Org/flux2-dev", "filename": "split_files/vae/flux2-vae.safetensors"},
            {"role": "llm", "repo": "unsloth/Qwen3-4B-GGUF", "filename": "Qwen3-4B-Q4_K_M.gguf"},
        ]
    },
    {
        "id": "flux2-klein-4b-q8",
        "simple_name": "Maximum Detail AI (24 GB+ RAM • ~7.1 GB)",
        "name": "Tier 3: FLUX.2-klein-4B Q8_0 High Precision (~7.1 GB)",
        "repo": "leejet/FLUX.2-klein-4B-GGUF",
        "size": "~7.1 GB total",
        "license": "Apache 2.0 (No API Key)",
        "desc": "Higher precision 8-bit weights for maximum detail on 24 GB+ RAM systems.",
        "files": [
            {"role": "diffusion", "repo": "leejet/FLUX.2-klein-4B-GGUF", "filename": "flux-2-klein-4b-Q8_0.gguf"},
            {"role": "vae", "repo": "Comfy-Org/flux2-dev", "filename": "split_files/vae/flux2-vae.safetensors"},
            {"role": "llm", "repo": "unsloth/Qwen3-4B-GGUF", "filename": "Qwen3-4B-Q4_K_M.gguf"},
        ]
    }
]

PRESET_PROMPTS = [
    ("🌅 Golden Sunset", "warm golden sunset lighting, soft rim light, natural skin tones"),
    ("📸 Studio Portrait", "professional studio softbox portrait lighting, clean neutral backdrop"),
    ("🧥 Dark Blazer", "wearing a tailored dark charcoal blazer, crisp editorial lighting"),
    ("🎬 Cinematic Cool", "cinematic cool twilight color grade, subtle depth of field"),
]

ASPECT_RATIOS = {
    "Original (Match Photo)": None,
    "Square 1:1 (512×512)": (512, 512),
    "Portrait 4:5 (512×640)": (512, 640),
    "Story 9:16 (448×768)": (448, 768),
    "Widescreen 16:9 (768×448)": (768, 448),
}

BACKDROP_PRESETS = [
    ("Studio White", "#ffffff", "#ffffff", "#e2e8f0"),
    ("Pitch Black", "#09090b", "#09090b", "#27272a"),
    ("Charcoal Slate", "#1e293b", "#1e293b", "#334155"),
    ("Warm Ivory", "#faf5eb", "#faf5eb", "#e7dcc8"),
    ("ID Royal Blue", "#1d4ed8", "#1d4ed8", "#3b82f6"),
    ("Studio Crimson", "#991b1b", "#991b1b", "#dc2626"),
    ("Emerald Aura", "grad_emerald", "#065f46", "#10b981"),
    ("Sunset Glow", "grad_sunset", "#9a3412", "#f59e0b"),
]


def has_internet_connection(timeout: float = 2.5) -> bool:
    try:
        with socket.create_connection(("huggingface.co", 443), timeout=timeout):
            return True
    except OSError:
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


def find_valid_sd_binary():
    for candidate in (BIN_DIR / "sd-cli.exe", BIN_DIR / "sd.exe"):
        try:
            if candidate.exists() and candidate.is_file() and candidate.stat().st_size > 100_000:
                with open(candidate, "rb") as f:
                    if f.read(2) == b"MZ":
                        return candidate
        except OSError:
            continue
    return None


def create_imikeep_icon(size: int = 64) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)

    bg_grad = QLinearGradient(0, 0, size, size)
    bg_grad.setColorAt(0.0, QColor("#0f172a"))
    bg_grad.setColorAt(1.0, QColor("#1e1b4b"))
    p.setBrush(QBrush(bg_grad))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(0, 0, size, size, size * 0.24, size * 0.24)

    shield = QPainterPath()
    w, h = float(size), float(size)
    shield.moveTo(w * 0.50, h * 0.16)
    shield.lineTo(w * 0.80, h * 0.28)
    shield.lineTo(w * 0.80, h * 0.52)
    shield.quadTo(w * 0.80, h * 0.74, w * 0.50, h * 0.86)
    shield.quadTo(w * 0.20, h * 0.74, w * 0.20, h * 0.52)
    shield.lineTo(w * 0.20, h * 0.28)
    shield.closeSubpath()

    sh_grad = QLinearGradient(0, 0, size, size)
    sh_grad.setColorAt(0.0, QColor("#10b981"))
    sh_grad.setColorAt(1.0, QColor("#06b6d4"))
    p.setBrush(QBrush(sh_grad))
    p.setPen(QPen(QColor("#6ee7b7"), max(1.5, size * 0.03)))
    p.drawPath(shield)

    p.setBrush(QBrush(QColor("#0f172a")))
    p.setPen(QPen(QColor("#ecfdf5"), max(1.5, size * 0.035)))
    r = w * 0.16
    p.drawEllipse(QRectF(w * 0.50 - r, h * 0.49 - r, r * 2, r * 2))

    p.setBrush(QBrush(QColor("#38bdf8")))
    p.setPen(Qt.NoPen)
    r2 = w * 0.065
    p.drawEllipse(QRectF(w * 0.50 - r2, h * 0.49 - r2, r2 * 2, r2 * 2))
    p.end()
    return QIcon(pix)


def create_swatch_icon(c1: str, c2: str, size: int = 18) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    grad = QLinearGradient(0, 0, size, size)
    grad.setColorAt(0.0, QColor(c1))
    grad.setColorAt(1.0, QColor(c2))
    p.setBrush(QBrush(grad))
    p.setPen(QPen(QColor("#94a3b8"), 1.2))
    p.drawRoundedRect(1, 1, size - 2, size - 2, 5, 5)
    p.end()
    return QIcon(pix)


def create_builtin_sample_portrait() -> str:
    """Generates a clean built-in sample portrait in session storage for 1-click onboarding."""
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    sample_path = SESSION_DIR / "sample_studio_portrait.png"
    if sample_path.exists():
        return str(sample_path.resolve())

    w, h = 640, 800
    img = Image.new("RGB", (w, h), "#1e293b")
    draw = ImageDraw.Draw(img)

    for y in range(h):
        t = y / float(h)
        r = int(28 + 24 * (1 - t))
        g = int(42 + 34 * (1 - t))
        b = int(64 + 42 * (1 - t))
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    draw.ellipse([90, 60, 550, 520], fill=(45, 68, 96))
    draw.pieslice([120, 470, 520, 960], start=180, end=360, fill=(24, 32, 46))
    draw.polygon([(275, 480), (365, 480), (320, 630)], fill=(235, 240, 245))
    draw.rectangle([282, 395, 358, 505], fill=(214, 165, 134))
    draw.ellipse([215, 155, 425, 415], fill=(28, 24, 26))
    draw.ellipse([235, 185, 405, 410], fill=(228, 178, 146))
    draw.pieslice([230, 165, 410, 310], start=180, end=360, fill=(24, 20, 22))
    draw.arc([262, 262, 304, 282], start=190, end=350, fill=(35, 28, 28), width=4)
    draw.arc([336, 262, 378, 282], start=190, end=350, fill=(35, 28, 28), width=4)
    draw.ellipse([272, 278, 294, 294], fill=(38, 30, 30))
    draw.ellipse([346, 278, 368, 294], fill=(38, 30, 30))
    draw.ellipse([277, 281, 283, 287], fill=(255, 255, 255))
    draw.ellipse([351, 281, 357, 287], fill=(255, 255, 255))
    draw.arc([308, 305, 332, 336], start=10, end=170, fill=(184, 132, 104), width=3)
    draw.arc([292, 342, 348, 372], start=15, end=165, fill=(168, 92, 88), width=4)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    img.save(sample_path)
    return str(sample_path.resolve())


def detect_hardware():
    ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    gpu_name = "Integrated / CPU"
    try:
        out = subprocess.check_output(
            ["wmic", "path", "win32_VideoController", "get", "Name"],
            text=True, stderr=subprocess.DEVNULL
        )
        gpus = [line.strip() for line in out.splitlines() if line.strip() and "Name" not in line]
        if gpus:
            gpu_name = " + ".join(gpus)
    except Exception:
        pass
    return ram_gb, gpu_name


def get_model_paths(model_info: dict) -> dict:
    paths = {}
    for f in model_info.get("files", []):
        paths[f["role"]] = MODELS_DIR / f["filename"]
    return paths


def is_model_installed(model_info: dict) -> bool:
    if not model_info.get("files"):
        return True
    return all(p.exists() and p.stat().st_size > 1024 for p in get_model_paths(model_info).values())


def detect_face_mask(image_path: str) -> Image.Image:
    img_bgr = cv2.imread(image_path)
    h, w = img_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    for (x, y, fw, fh) in faces:
        cx, cy = x + fw // 2, y + fh // 2
        axes = (int(fw * 0.55), int(fh * 0.68))
        cv2.ellipse(mask, (cx, cy), axes, 0, 0, 360, 255, -1)

    return Image.fromarray(mask, mode="L").filter(ImageFilter.GaussianBlur(radius=18))


def extract_accurate_subject_alpha(image_path: str) -> Image.Image:
    """
    Uses MediaPipe Selfie Segmentation (if available) or OpenCV GrabCut initialized
    from face/torso detection so the person stays razor-sharp and never blurs.
    """
    img_bgr = cv2.imread(image_path)
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    try:
        import mediapipe as mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "selfie_segmentation"):
            with mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1) as seg:
                res = seg.process(img_rgb)
                if res.segmentation_mask is not None:
                    alpha = np.clip(res.segmentation_mask * 255.0, 0, 255).astype(np.uint8)
                    alpha = cv2.GaussianBlur(alpha, (7, 7), 0)
                    return Image.fromarray(alpha, mode="L")
    except Exception:
        pass

    scale = min(1.0, 480.0 / max(w, h))
    small_bgr = cv2.resize(img_bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small_bgr.shape[:2]

    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    border_x = max(4, int(sw * 0.06))
    border_y = max(4, int(sh * 0.06))
    gc_mask[:border_y, :] = cv2.GC_BGD
    gc_mask[:, :border_x] = cv2.GC_BGD
    gc_mask[:, sw - border_x:] = cv2.GC_BGD

    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))

    if len(faces) > 0:
        for (fx, fy, fw, fh) in faces:
            cx, cy = fx + fw // 2, fy + fh // 2
            cv2.ellipse(gc_mask, (cx, cy), (int(fw * 0.85), int(fh * 1.05)), 0, 0, 360, cv2.GC_PR_FGD, -1)
            cv2.ellipse(gc_mask, (cx, min(sh - 1, cy + int(fh * 1.8))), (int(fw * 1.8), int(fh * 1.7)), 0, 0, 360, cv2.GC_PR_FGD, -1)
            cv2.ellipse(gc_mask, (cx, cy), (int(fw * 0.42), int(fh * 0.52)), 0, 0, 360, cv2.GC_FGD, -1)
    else:
        cv2.ellipse(gc_mask, (sw // 2, int(sh * 0.55)), (int(sw * 0.30), int(sh * 0.40)), 0, 0, 360, cv2.GC_PR_FGD, -1)
        cv2.ellipse(gc_mask, (sw // 2, int(sh * 0.50)), (int(sw * 0.14), int(sh * 0.20)), 0, 0, 360, cv2.GC_FGD, -1)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small_bgr, gc_mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
        fg_binary = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except Exception:
        fg_binary = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_binary = cv2.morphologyEx(fg_binary, cv2.MORPH_CLOSE, kernel)
    fg_binary = cv2.morphologyEx(fg_binary, cv2.MORPH_OPEN, kernel)
    alpha_full = cv2.resize(fg_binary, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha_full = cv2.GaussianBlur(alpha_full, (11, 11), 0)
    return Image.fromarray(alpha_full, mode="L")


def apply_tone_adjustments(
    img: Image.Image,
    exposure: float = 0.0,
    contrast: float = 0.0,
    highlights: float = 0.0,
    shadows: float = 0.0,
    warmth: float = 0.0,
    tint: float = 0.0,
    vibrance: float = 0.0,
    sharpness: float = 0.0,
    vignette: float = 0.0,
) -> Image.Image:
    """Fast non-destructive 9-parameter tone & color grading pipeline (<35 ms)."""
    has_alpha = img.mode == "RGBA"
    alpha_band = img.split()[3] if has_alpha else None
    rgb = img.convert("RGB")

    if abs(exposure) > 0.01:
        rgb = ImageEnhance.Brightness(rgb).enhance(1.0 + exposure * 0.45)
    if abs(contrast) > 0.01:
        rgb = ImageEnhance.Contrast(rgb).enhance(1.0 + contrast * 0.45)
    if abs(vibrance) > 0.01:
        rgb = ImageEnhance.Color(rgb).enhance(1.0 + vibrance * 0.60)
    if abs(sharpness) > 0.01:
        factor = 1.0 + sharpness * 1.25 if sharpness > 0 else max(0.1, 1.0 + sharpness * 0.85)
        rgb = ImageEnhance.Sharpness(rgb).enhance(factor)

    arr = np.asarray(rgb, dtype=np.float32)

    # Highlights & Shadows tonal curve
    if abs(highlights) > 0.01 or abs(shadows) > 0.01:
        lum = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0
        if abs(highlights) > 0.01:
            hi_mask = np.clip((lum - 0.5) * 2.0, 0.0, 1.0)[..., None]
            arr += hi_mask * (highlights * 58.0)
        if abs(shadows) > 0.01:
            sh_mask = np.clip((0.5 - lum) * 2.0, 0.0, 1.0)[..., None]
            arr += sh_mask * (shadows * 58.0)

    # Warmth (Blue <-> Yellow/Amber) & Tint (Green <-> Magenta)
    if abs(warmth) > 0.01:
        arr[..., 0] *= (1.0 + 0.18 * warmth)
        arr[..., 1] *= (1.0 + 0.05 * warmth)
        arr[..., 2] *= (1.0 - 0.18 * warmth)
    if abs(tint) > 0.01:
        arr[..., 0] *= (1.0 + 0.10 * tint)
        arr[..., 1] *= (1.0 - 0.14 * tint)
        arr[..., 2] *= (1.0 + 0.10 * tint)

    # Studio Vignette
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


class GradientSlider(QSlider):
    """
    Custom color-graded slider that visually reflects the parameter's effect
    (e.g., Blue -> Yellow/Brown for Warmth, Green -> Magenta for Tint) and
    resets back to 0 when double-clicked!
    """
    doubleClicked = Signal()

    def __init__(self, stops: list[tuple[float, str]], default_val: int = 0, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self.stops = stops
        self.default_val = default_val
        self.setFixedHeight(22)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Drag to adjust • Double-click bar to reset this slider")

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

        margin = 9
        track_h = 8
        track_y = (self.height() - track_h) / 2.0
        track_w = max(10.0, self.width() - margin * 2)
        track_rect = QRectF(margin, track_y, track_w, track_h)

        grad = QLinearGradient(track_rect.left(), 0, track_rect.right(), 0)
        for pos, hex_col in self.stops:
            grad.setColorAt(pos, QColor(hex_col))

        p.setBrush(QBrush(grad))
        p.setPen(QPen(QColor(255, 255, 255, 55), 1.0))
        p.drawRoundedRect(track_rect, 4.0, 4.0)

        # Center tick mark if range spans negative to positive
        span = max(1, self.maximum() - self.minimum())
        if self.minimum() < 0 < self.maximum():
            zero_ratio = (0 - self.minimum()) / float(span)
            zx = margin + zero_ratio * track_w
            p.setPen(QPen(QColor(255, 255, 255, 160), 1.5))
            p.drawLine(int(zx), int(track_y - 2), int(zx), int(track_y + track_h + 2))

        # Thumb handle
        val_ratio = (self.value() - self.minimum()) / float(span)
        hx = margin + val_ratio * track_w
        hy = self.height() / 2.0

        p.setBrush(QBrush(QColor("#ffffff")))
        p.setPen(QPen(QColor("#10b981"), 2.4))
        p.drawEllipse(QRectF(hx - 7.5, hy - 7.5, 15.0, 15.0))
        p.end()


class WrappingPromptEdit(QPlainTextEdit):
    """Adobe Express-style multi-line wrapping prompt box (Enter submits, Shift+Enter adds newline)."""
    submitRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWordWrapMode(self.wordWrapMode().WrapAtWordBoundaryOrAnywhere)
        self.setPlaceholderText("✨ Describe an edit (e.g. 'golden sunset rim light') or type a prompt to generate a new image...")
        self.setFixedHeight(78)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not (event.modifiers() & Qt.ShiftModifier):
            self.submitRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class ToastNotification(QFrame):
    """Non-blocking animated floating toast pill in the bottom-right corner."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("ToastPill")
        self.setStyleSheet("""
            QFrame#ToastPill {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0f172a, stop:1 #1e1b4b);
                border: 1.5px solid #10b981;
                border-radius: 11px;
            }
            QLabel {
                color: #ecfdf5;
                font-size: 12px;
                font-weight: 600;
                background: transparent;
                border: none;
            }
        """)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 9, 14, 9)
        self.dot = QLabel("✦")
        self.dot.setStyleSheet("color: #34d399; font-size: 12px;")
        self.lbl = QLabel("")
        lay.addWidget(self.dot)
        lay.addWidget(self.lbl)

        self.opacity_eff = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.opacity_eff)
        self.anim_op = QPropertyAnimation(self.opacity_eff, b"opacity", self)
        self.anim_op.setDuration(220)
        self.anim_op.setEasingCurve(QEasingCurve.OutCubic)

        self.hide_timer = QTimer(self)
        self.hide_timer.setSingleShot(True)
        self.hide_timer.timeout.connect(self._fade_out)
        self.hide()

    def show_message(self, text: str, duration_ms: int = 2600):
        self.lbl.setText(text)
        self.adjustSize()
        p = self.parentWidget()
        if p:
            x = max(16, p.width() - self.width() - 28)
            y = max(16, p.height() - self.height() - 48)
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
    progress = Signal(int, str)
    finished = Signal(bool, str)

    def __init__(self, model_info: dict):
        super().__init__()
        self.model_info = model_info
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        files = self.model_info.get("files", [])
        if not files:
            self.progress.emit(100, "Tier 1 is built-in and ready offline!")
            self.finished.emit(True, "builtin")
            return

        if is_model_installed(self.model_info):
            self.progress.emit(100, "Verified locally! All model files are already on your PC (100% offline ready).")
            self.finished.emit(True, str(MODELS_DIR))
            return

        if not has_internet_connection():
            msg = (
                "No internet connection detected. Please turn ON your Wi-Fi to download the AI model once. "
                "After downloading, you can turn OFF your Wi-Fi and edit images 100% locally."
            )
            self.progress.emit(0, msg)
            self.finished.emit(False, "offline")
            return

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        total_files = len(files)
        worker_ref = self

        for idx, item in enumerate(files):
            if self._cancelled:
                self.progress.emit(0, "Download cancelled by user.")
                self.finished.emit(False, "cancelled")
                return

            short_name = Path(item["filename"]).name
            local_target = MODELS_DIR / item["filename"]
            step_prefix = f"[{idx + 1}/{total_files}] {short_name}"

            if local_target.exists() and local_target.stat().st_size > 1024:
                self.progress.emit(int(((idx + 1) / total_files) * 100), f"{step_prefix}: Already cached locally ✓")
                continue

            self.progress.emit(int((idx / total_files) * 100), f"Connecting: {step_prefix}...")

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
                            f"{step_prefix}: {int(file_pct * 100)}% ({done_mb:.0f}/{total_mb:.0f} MB • {speed_mb:.1f} MB/s)"
                        )

            try:
                hf_hub_download(
                    repo_id=item["repo"],
                    filename=item["filename"],
                    local_dir=str(MODELS_DIR),
                    token=os.getenv("HF_TOKEN") or None,
                    tqdm_class=QtTqdm
                )
            except InterruptedError:
                self.progress.emit(0, "Download cancelled. Partial progress is saved for resume.")
                self.finished.emit(False, "cancelled")
                return
            except Exception as e:
                self.progress.emit(0, f"Download paused/failed on {short_name}: {e}")
                self.finished.emit(False, str(e))
                return

        self.progress.emit(100, "Model installed locally! You can now turn off Wi-Fi and edit offline.")
        self.finished.emit(True, str(MODELS_DIR))


class EditWorker(QThread):
    progress = Signal(int, str)
    finished = Signal(str)

    def __init__(
        self,
        image_path: str | None,
        prompt: str,
        model_info: dict,
        face_lock: bool,
        strength: float,
        target_size: tuple[int, int] | None = None,
        seed: int = -1,
        quick_tool: str | None = None,
        extra_param: str | None = None
    ):
        super().__init__()
        self.image_path = image_path
        self.prompt = prompt
        self.model_info = model_info
        self.face_lock = face_lock
        self.strength = strength
        self.target_size = target_size
        self.seed = seed
        self.quick_tool = quick_tool
        self.extra_param = extra_param
        self._proc = None
        self._cancelled = False

    def cancel(self):
        self._cancelled = True
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass

    def _instant_local_edit(self, orig: Image.Image) -> Image.Image:
        edited = orig.copy().convert("RGB")
        p_lower = self.prompt.lower()
        if "warm" in p_lower or "sunset" in p_lower or "golden" in p_lower:
            r, g, b = edited.split()
            r = r.point(lambda i: min(255, int(i * (1 + 0.25 * self.strength))))
            b = b.point(lambda i: int(i * (1 - 0.18 * self.strength)))
            edited = Image.merge("RGB", (r, g, b))
        elif "cool" in p_lower or "cinematic" in p_lower or "blue" in p_lower:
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
            r = np.clip((0.12 + 0.28 * x) * 255, 0, 255)
            g = np.clip((0.35 + 0.45 * (1 - y)) * 255, 0, 255)
            b = np.clip((0.55 + 0.35 * y) * 255, 0, 255)
        arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB").convert("RGBA")

    def run(self):
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        out_path = str((SESSION_DIR / f"edit_{int(time.time() * 1000)}.png").resolve())

        # --- FAST LOCAL QUICK TOOLS ---
        if self.quick_tool and self.image_path:
            orig = Image.open(self.image_path).convert("RGBA")
            if self.quick_tool == "bokeh":
                self.progress.emit(35, "Segmenting subject silhouette & applying natural DSLR bokeh...")
                subject_alpha = extract_accurate_subject_alpha(self.image_path)
                blur_radius = max(6, min(16, int(orig.width * 0.012)))
                blurred_bg = orig.filter(ImageFilter.GaussianBlur(radius=blur_radius))
                final_img = Image.composite(orig, blurred_bg, subject_alpha)
                msg = "Applied DSLR Portrait Bokeh (Subject kept sharp)."
            elif self.quick_tool == "remove_bg":
                self.progress.emit(40, "Isolating subject & removing background locally...")
                subject_alpha = extract_accurate_subject_alpha(self.image_path)
                final_img = orig.copy()
                final_img.putalpha(subject_alpha)
                msg = "Background removed! Save as PNG or pick a backdrop swatch."
            elif self.quick_tool == "replace_bg":
                self.progress.emit(45, "Compositing subject onto new studio backdrop...")
                subject_alpha = extract_accurate_subject_alpha(self.image_path) if orig.getextrema()[3][0] == 255 else orig.split()[3]
                fg = orig.copy()
                fg.putalpha(subject_alpha)
                bg_spec = self.extra_param or "#ffffff"
                if bg_spec.startswith("image:") and Path(bg_spec[6:]).exists():
                    bg = Image.open(bg_spec[6:]).convert("RGBA").resize(orig.size, Image.Resampling.LANCZOS)
                elif bg_spec == "grad_emerald":
                    bg = Image.new("RGBA", orig.size)
                    draw = ImageDraw.Draw(bg)
                    for yy in range(orig.height):
                        t = yy / max(1, orig.height)
                        draw.line([(0, yy), (orig.width, yy)], fill=(int(10 + 18 * t), int(58 + 55 * t), int(52 + 45 * t), 255))
                elif bg_spec == "grad_sunset":
                    bg = Image.new("RGBA", orig.size)
                    draw = ImageDraw.Draw(bg)
                    for yy in range(orig.height):
                        t = yy / max(1, orig.height)
                        draw.line([(0, yy), (orig.width, yy)], fill=(int(180 - 65 * t), int(68 - 25 * t), int(42 + 45 * t), 255))
                else:
                    bg = Image.new("RGBA", orig.size, bg_spec)
                final_img = Image.alpha_composite(bg, fg)
                msg = "Applied custom studio backdrop locally."
            elif self.quick_tool == "enhance":
                self.progress.emit(50, "Balancing local contrast, exposure & crispness...")
                rgb = orig.convert("RGB")
                rgb = ImageEnhance.Contrast(rgb).enhance(1.16)
                rgb = ImageEnhance.Color(rgb).enhance(1.14)
                rgb = ImageEnhance.Sharpness(rgb).enhance(1.25)
                final_img = rgb.convert("RGBA")
                msg = "Applied Auto-Enhance (100% local)."
            elif self.quick_tool == "upscale":
                self.progress.emit(50, "Upscaling resolution 2x with crisp detail sharpening...")
                w, h = orig.size
                up = orig.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
                up = up.filter(ImageFilter.UnsharpMask(radius=1.4, percent=120, threshold=3))
                final_img = up
                msg = f"Upscaled 2x to {w * 2}×{h * 2} px."
            elif self.quick_tool == "rotate":
                final_img = orig.rotate(-90, expand=True)
                msg = "Rotated 90° clockwise."
            elif self.quick_tool == "flip":
                final_img = ImageOps.mirror(orig)
                msg = "Flipped horizontally."
            elif self.quick_tool == "crop":
                w, h = orig.size
                ratio_str = self.extra_param or "1:1"
                rw, rh = map(int, ratio_str.split(":"))
                target_ratio = rw / float(rh)
                cur_ratio = w / float(h)
                if cur_ratio > target_ratio:
                    new_w = int(h * target_ratio)
                    left = (w - new_w) // 2
                    box = (left, 0, left + new_w, h)
                else:
                    new_h = int(w / target_ratio)
                    top = (h - new_h) // 2
                    box = (0, top, w, top + new_h)
                final_img = orig.crop(box)
                msg = f"Cropped to {ratio_str} ({final_img.width}×{final_img.height} px)."
            else:
                final_img = orig
                msg = "Done."

            final_img.save(out_path)
            self.progress.emit(100, msg)
            self.finished.emit(out_path)
            return

        # --- TEXT-TO-IMAGE MODE ---
        sd_exe = find_valid_sd_binary()
        paths = get_model_paths(self.model_info)

        if not self.image_path:
            self.progress.emit(25, "Generating new image from prompt locally...")
            w, h = self.target_size if self.target_size else (512, 512)
            if sd_exe is not None and is_model_installed(self.model_info) and paths:
                cmd = [
                    str(sd_exe),
                    "--diffusion-model", str(paths["diffusion"]),
                    "--vae", str(paths["vae"]),
                    "--llm", str(paths["llm"]),
                    "-p", self.prompt or "cinematic portrait, soft studio lighting, high detail",
                    "--cfg-scale", "1.0",
                    "--sampling-method", "euler",
                    "--steps", "4",
                    "-W", str(w),
                    "-H", str(h),
                    "--seed", str(self.seed),
                    "--offload-to-cpu",
                    "-o", out_path
                ]
                creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                self._proc = subprocess.Popen(cmd, cwd=str(BIN_DIR), creationflags=creation_flags)
                self._proc.wait()
                if self._cancelled:
                    self.progress.emit(0, "Generation cancelled.")
                    self.finished.emit("")
                    return
                if Path(out_path).exists():
                    self.progress.emit(100, f"Generated {w}×{h} image 100% locally!")
                    self.finished.emit(out_path)
                    return

            fallback = self._generate_procedural_placeholder((w, h))
            fallback.save(out_path)
            self.progress.emit(100, "Generated preview canvas (Install Tier 2 model + bin/sd-cli.exe for full AI generation).")
            self.finished.emit(out_path)
            return

        # --- IMAGE EDITING MODE ---
        self.progress.emit(15, "Step 1/3: Preparing local image & optional face mask...")
        orig = Image.open(self.image_path).convert("RGBA")
        out_size = self.target_size if self.target_size else orig.size
        face_mask = detect_face_mask(self.image_path) if self.face_lock else Image.new("L", orig.size, 0)

        self.progress.emit(45, f"Step 2/3: Running {self.model_info['id']} locally on your PC...")
        status_note = "Done! 100% processed locally on your device."

        if sd_exe is not None and is_model_installed(self.model_info) and paths:
            cmd = [
                str(sd_exe),
                "--diffusion-model", str(paths["diffusion"]),
                "--vae", str(paths["vae"]),
                "--llm", str(paths["llm"]),
                "-r", self.image_path,
                "-p", self.prompt or "studio portrait lighting, natural colors",
                "--strength", str(round(self.strength, 2)),
                "--cfg-scale", "1.0",
                "--sampling-method", "euler",
                "--steps", "4",
                "--seed", str(self.seed),
                "--offload-to-cpu",
                "-o", out_path
            ]
            try:
                creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                self._proc = subprocess.Popen(cmd, cwd=str(BIN_DIR), creationflags=creation_flags)
                self._proc.wait()
                if self._cancelled:
                    self.progress.emit(0, "Edit cancelled.")
                    self.finished.emit("")
                    return
                if Path(out_path).exists():
                    edited = Image.open(out_path).convert("RGBA").resize(orig.size)
                else:
                    edited = self._instant_local_edit(orig)
                    status_note = "Diffusion engine exited without output; applied Instant Local Mode."
            except OSError as e:
                edited = self._instant_local_edit(orig)
                status_note = f"Invalid bin/sd.exe ({e}); used Instant Local Mode instead."
        else:
            edited = self._instant_local_edit(orig)
            if paths and not is_model_installed(self.model_info):
                status_note = "Done (Instant Mode). Install the selected model first for Diffusion edits."
            elif paths and sd_exe is None:
                status_note = "Done (Instant Mode). Add valid win-x64 sd-cli.exe/sd.exe in bin/ for Diffusion."

        self.progress.emit(85, "Step 3/3: Finalizing local output...")
        final_img = Image.composite(orig, edited, face_mask) if self.face_lock else edited
        if out_size != final_img.size:
            final_img = final_img.resize(out_size, Image.Resampling.LANCZOS)
        final_img.save(out_path)
        self.progress.emit(100, status_note)
        self.finished.emit(out_path)


class DraggableHUD(QFrame):
    """Floating glassmorphic toolbar that the user can freely drag anywhere over the canvas."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("FloatingHUD")
        self._drag_offset: QPoint | None = None
        self._user_positioned = False

        self.setStyleSheet("""
            QFrame#FloatingHUD {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 rgba(15, 23, 42, 235),
                    stop:0.5 rgba(23, 37, 84, 230),
                    stop:1 rgba(15, 23, 42, 235));
                border: 1.5px solid #38bdf8;
                border-radius: 20px;
            }
            QLabel#DragGrip {
                color: #94a3b8;
                font-size: 13px;
                font-weight: bold;
                padding: 0 4px;
                background: transparent;
            }
            QPushButton {
                background: transparent;
                color: #f1f5f9;
                border: 1px solid transparent;
                border-radius: 12px;
                padding: 5px 9px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                background: rgba(56, 189, 248, 55);
                border: 1px solid #38bdf8;
                color: #ffffff;
            }
            QPushButton:checked {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #10b981, stop:1 #06b6d4);
                color: #ffffff;
                border: 1px solid #6ee7b7;
            }
            QPushButton:disabled {
                color: #475569;
            }
            QComboBox {
                background-color: rgba(30, 41, 59, 220);
                color: #f8fafc;
                border: 1px solid #475569;
                border-radius: 10px;
                padding: 3px 8px;
                font-size: 11px;
                font-weight: 600;
            }
        """)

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
    """
    Studio viewport with:
    - Drag & drop image loading
    - Animated processing scanline sweep during AI operations
    - Interactive Split Compare slider with spring animation
    - Mouse-wheel & HUD Zoom + Drag-to-Pan + View-As modes (Fit / 1:1 / Fill)
    - First-time interactive Onboarding Cards when empty
    - Draggable floating glassmorphic HUD bar
    """
    fileDropped = Signal(str)
    requestOpen = Signal()
    requestSample = Signal()
    requestGenerateMode = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumSize(420, 420)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.split_mode = False
        self.split_ratio = 0.5
        self._dragging_split = False
        self._force_original = False

        # Zoom & Pan state
        self.view_mode = "Fit"  # "Fit" | "1:1" | "Fill"
        self.zoom_factor = 1.0
        self.pan_offset = QPoint(0, 0)
        self._panning = False
        self._pan_start = QPoint(0, 0)

        self._orig_pix: QPixmap | None = None
        self._edit_pix: QPixmap | None = None
        self._live_preview_pix: QPixmap | None = None

        # Processing sweep animation state
        self._is_processing = False
        self._sweep_pos = 0.0
        self._sweep_timer = QTimer(self)
        self._sweep_timer.setInterval(16)
        self._sweep_timer.timeout.connect(self._tick_sweep)

        # Split-slider smooth intro animation
        self._split_anim_timer = QTimer(self)
        self._split_anim_timer.setInterval(16)
        self._split_anim_timer.timeout.connect(self._tick_split_anim)
        self._split_target = 0.5

        # Empty-state Onboarding Overlay
        self.empty_overlay = QWidget(self)
        ov_lay = QVBoxLayout(self.empty_overlay)
        ov_lay.setAlignment(Qt.AlignCenter)
        ov_lay.setSpacing(14)

        self.empty_title = QLabel("✦ Imikeep Local AI Studio ✦")
        self.empty_title.setAlignment(Qt.AlignCenter)
        self.empty_title.setStyleSheet("font-size: 22px; font-weight: bold; color: #f8fafc; background: transparent;")

        self.empty_sub = QLabel("Drag & drop any portrait or photo here, or choose a quick start:")
        self.empty_sub.setAlignment(Qt.AlignCenter)
        self.empty_sub.setStyleSheet("font-size: 12px; color: #cbd5e1; background: transparent;")

        cards_row = QHBoxLayout()
        cards_row.setSpacing(14)
        cards_row.setAlignment(Qt.AlignCenter)

        self.card_open = self._make_onboard_card("📂  Open Photo", "Browse JPG, PNG, WebP\nor press Ctrl+V to paste", "#0ea5e9")
        self.card_sample = self._make_onboard_card("🧪  Sample Portrait", "Test Bokeh & Cutout\nin 3 seconds offline", "#10b981")
        self.card_gen = self._make_onboard_card("✨  Text-to-Image", "Create a new image\nfrom a text prompt", "#a855f7")

        self.card_open.clicked.connect(self.requestOpen.emit)
        self.card_sample.clicked.connect(self.requestSample.emit)
        self.card_gen.clicked.connect(self.requestGenerateMode.emit)

        cards_row.addWidget(self.card_open)
        cards_row.addWidget(self.card_sample)
        cards_row.addWidget(self.card_gen)

        ov_lay.addWidget(self.empty_title)
        ov_lay.addWidget(self.empty_sub)
        ov_lay.addLayout(cards_row)

        # Draggable Floating Glassmorphic HUD
        self.hud = DraggableHUD(self)
        hud_lay = QHBoxLayout(self.hud)
        hud_lay.setContentsMargins(10, 5, 10, 5)
        hud_lay.setSpacing(4)

        self.hud_grip = QLabel("⋮⋮")
        self.hud_grip.setObjectName("DragGrip")
        self.hud_grip.setToolTip("Drag to move toolbar anywhere on canvas")
        self.hud_grip.setCursor(Qt.OpenHandCursor)

        self.hud_undo = QPushButton("↶ Undo")
        self.hud_redo = QPushButton("↷ Redo")
        self.hud_split = QPushButton("◫ Split")
        self.hud_split.setCheckable(True)
        self.hud_hold = QPushButton("👁 Original")
        self.hud_clear = QPushButton("✕ Clear")

        self.hud_zoom_out = QPushButton("−")
        self.hud_zoom_out.setFixedWidth(28)
        self.hud_zoom_out.setToolTip("Zoom Out")
        self.hud_zoom_lbl = QPushButton("100%")
        self.hud_zoom_lbl.setToolTip("Click to Reset Zoom & Pan")
        self.hud_zoom_in = QPushButton("+")
        self.hud_zoom_in.setFixedWidth(28)
        self.hud_zoom_in.setToolTip("Zoom In")

        self.hud_view_combo = QComboBox()
        self.hud_view_combo.addItems(["View: Fit", "View: 1:1", "View: Fill"])
        self.hud_view_combo.setToolTip("Change Canvas View Mode")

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

    def _make_onboard_card(self, title: str, subtitle: str, accent: str) -> QPushButton:
        btn = QPushButton(f"{title}\n\n{subtitle}")
        btn.setFixedSize(178, 110)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setStyleSheet(f"""
            QPushButton {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #172033, stop:1 #0f172a);
                color: #f8fafc;
                border: 1.5px solid #334155;
                border-radius: 14px;
                padding: 12px;
                font-size: 12px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #1e293b, stop:1 #1e1b4b);
                border: 2px solid {accent};
            }}
        """)
        return btn

    def set_processing(self, active: bool):
        self._is_processing = active
        if active:
            self._sweep_pos = 0.0
            self._sweep_timer.start()
        else:
            self._sweep_timer.stop()
        self.update()

    def _tick_sweep(self):
        self._sweep_pos += 0.018
        if self._sweep_pos > 1.25:
            self._sweep_pos = -0.25
        self.update()

    def set_images(self, orig_path: str | None, edit_path: str | None):
        self._orig_pix = QPixmap(orig_path) if orig_path and Path(orig_path).exists() else None
        self._edit_pix = QPixmap(edit_path) if edit_path and Path(edit_path).exists() else None
        self._live_preview_pix = None
        has_any = (self._orig_pix is not None and not self._orig_pix.isNull())
        self.empty_overlay.setVisible(not has_any)
        self.hud.setVisible(has_any)
        self._position_overlays()
        self.update()

    def set_live_preview_pixmap(self, pix: QPixmap | None):
        self._live_preview_pix = pix
        self.update()

    def set_split_mode(self, enabled: bool):
        self.split_mode = enabled
        self.setCursor(Qt.SplitHCursor if enabled else Qt.ArrowCursor)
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
            hy = self.height() - self.hud.height() - 16
            self.hud.move(max(12, hx), max(12, hy))
        else:
            max_x = max(8, self.width() - self.hud.width() - 8)
            max_y = max(8, self.height() - self.hud.height() - 8)
            self.hud.move(max(8, min(max_x, self.hud.x())), max(8, min(max_y, self.hud.y())))

    def _get_drawn_rect(self, pix: QPixmap) -> QRectF:
        pad = 24
        avail_w = max(10, self.width() - pad * 2)
        avail_h = max(10, self.height() - pad * 2 - 44)

        if self.view_mode == "1:1":
            base_w, base_h = float(pix.width()), float(pix.height())
        elif self.view_mode == "Fill":
            scaled_size = pix.size().scaled(avail_w, avail_h, Qt.KeepAspectRatioByExpanding)
            base_w, base_h = float(scaled_size.width()), float(scaled_size.height())
        else:
            scaled_size = pix.size().scaled(avail_w, avail_h, Qt.KeepAspectRatio)
            base_w, base_h = float(scaled_size.width()), float(scaled_size.height())

        w = base_w * self.zoom_factor
        h = base_h * self.zoom_factor
        x = (self.width() - w) / 2.0 + self.pan_offset.x()
        y = (self.height() - 36 - h) / 2.0 + self.pan_offset.y()
        return QRectF(x, y, w, h)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)

        # Stage background with subtle radial/diagonal depth
        stage_grad = QLinearGradient(0, 0, self.width(), self.height())
        stage_grad.setColorAt(0.0, QColor("#090d16"))
        stage_grad.setColorAt(1.0, QColor("#111827"))
        p.setBrush(QBrush(stage_grad))
        p.setPen(QPen(QColor("#28354d"), 1.5))
        p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 12, 12)

        active = self._live_preview_pix or (
            self._orig_pix if self._force_original else (self._edit_pix or self._orig_pix)
        )
        if not active or active.isNull():
            p.end()
            return

        target_rect = self._get_drawn_rect(active)

        p.save()
        p.setClipRect(self.rect().adjusted(4, 4, -4, -4))
        p.setClipRect(target_rect, Qt.IntersectClip)

        # Checkerboard transparency grid behind image
        tile = 14
        c1, c2 = QColor("#162032"), QColor("#1f2d44")
        x0, y0 = int(target_rect.left()), int(target_rect.top())
        x1, y1 = int(target_rect.right()) + tile, int(target_rect.bottom()) + tile
        for yy in range(y0, y1, tile):
            for xx in range(x0, x1, tile):
                p.fillRect(xx, yy, tile, tile, c1 if (((xx - x0) // tile + (yy - y0) // tile) % 2 == 0) else c2)

        if self.split_mode and not self._force_original and self._orig_pix and (self._live_preview_pix or self._edit_pix):
            edit_source = self._live_preview_pix or self._edit_pix
            split_x = target_rect.left() + target_rect.width() * self.split_ratio

            # Left: Original
            p.setClipRect(QRectF(target_rect.left(), target_rect.top(), split_x - target_rect.left(), target_rect.height()))
            p.drawPixmap(target_rect.toRect(), self._orig_pix)

            # Right: Edited
            p.setClipRect(QRectF(split_x, target_rect.top(), target_rect.right() - split_x, target_rect.height()))
            p.drawPixmap(target_rect.toRect(), edit_source)

            p.setClipRect(target_rect)
            p.setPen(QPen(QColor("#38bdf8"), 2.5))
            p.drawLine(int(split_x), int(target_rect.top()), int(split_x), int(target_rect.bottom()))

            cy = int(target_rect.center().y())
            p.setBrush(QBrush(QColor("#0ea5e9")))
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.drawEllipse(int(split_x) - 12, cy - 12, 24, 24)
        else:
            p.drawPixmap(target_rect.toRect(), active)

        # Animated Cyan-Emerald Scanline Sweep during active AI processing
        if self._is_processing:
            sweep_x = target_rect.left() + target_rect.width() * self._sweep_pos
            grad = QLinearGradient(sweep_x - 80, 0, sweep_x + 80, 0)
            grad.setColorAt(0.0, QColor(56, 189, 248, 0))
            grad.setColorAt(0.5, QColor(16, 185, 129, 95))
            grad.setColorAt(1.0, QColor(168, 85, 247, 0))
            p.fillRect(target_rect, QBrush(grad))
            p.setPen(QPen(QColor("#38bdf8"), 2))
            p.drawLine(int(sweep_x), int(target_rect.top()), int(sweep_x), int(target_rect.bottom()))

        p.restore()
        p.end()

    def mousePressEvent(self, event):
        if self.split_mode and event.button() == Qt.LeftButton and self._orig_pix:
            self._dragging_split = True
            self._update_split_from_x(event.position().x())
        elif event.button() == Qt.LeftButton and self._orig_pix and (self.zoom_factor > 1.0 or self.view_mode != "Fit"):
            self._panning = True
            self._pan_start = event.position().toPoint() - self.pan_offset
            self.setCursor(Qt.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging_split and self.split_mode:
            self._update_split_from_x(event.position().x())
        elif self._panning:
            self.pan_offset = event.position().toPoint() - self._pan_start
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._dragging_split = False
        if self._panning:
            self._panning = False
            self.setCursor(Qt.SplitHCursor if self.split_mode else Qt.ArrowCursor)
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
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                self.fileDropped.emit(path)
                break


class ImikeepWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Imikeep — Local Face-Safe AI Photo Studio")
        self.setWindowIcon(create_imikeep_icon(64))
        self.resize(1380, 860)

        self.theme_mode = "aurora"  # "aurora" | "sunset" | "cyber" | "light" | "contrast"
        self.simple_mode = False
        self.current_image: str | None = None
        self.edited_image: str | None = None
        self.history: list[str] = []
        self.history_idx: int = -1
        self.dl_worker: DownloadWorker | None = None
        self.worker: EditWorker | None = None
        self.recent_prompts: list[str] = _CFG.get("recent_prompts", [])

        ram_gb, gpu_name = detect_hardware()
        valid_sd = find_valid_sd_binary()
        if valid_sd:
            self.engine_tag = f"Vulkan GPU Ready ({valid_sd.name})"
        elif (BIN_DIR / "sd.exe").exists() or (BIN_DIR / "sd-cli.exe").exists():
            self.engine_tag = "Invalid bin/sd.exe"
        else:
            self.engine_tag = "Instant Local Engine"

        central = QWidget()
        self.setCentralWidget(central)
        outer_lay = QVBoxLayout(central)
        outer_lay.setContentsMargins(12, 12, 12, 8)
        outer_lay.setSpacing(10)

        # --- TOP STUDIO HEADER BAR ---
        self.top_header = QFrame()
        self.top_header.setObjectName("CardPanel")
        th_lay = QHBoxLayout(self.top_header)
        th_lay.setContentsMargins(14, 8, 14, 8)
        th_lay.setSpacing(10)

        logo_lbl = QLabel()
        logo_lbl.setPixmap(create_imikeep_icon(30).pixmap(30, 30))

        self.brand_lbl = QLabel("Imikeep")
        self.brand_lbl.setFont(QFont("Segoe UI", 15, QFont.Bold))

        self.privacy_pill = QLabel("🔒 100% Local Offline • Zero Cloud Uploads")

        self.open_top_btn = QPushButton("📂 Open Photo (Ctrl+O)")
        self.open_top_btn.setCursor(Qt.PointingHandCursor)
        self.open_top_btn.clicked.connect(self.open_photo)

        self.paste_top_btn = QPushButton("📋 Paste (Ctrl+V)")
        self.paste_top_btn.setCursor(Qt.PointingHandCursor)
        self.paste_top_btn.clicked.connect(self.paste_from_clipboard)

        self.mode_toggle_btn = QPushButton("Mode: Pro")
        self.mode_toggle_btn.setCursor(Qt.PointingHandCursor)
        self.mode_toggle_btn.setToolTip("Switch between Beginner Plain-English labels and Pro technical labels")
        self.mode_toggle_btn.clicked.connect(self.toggle_user_mode)

        self.theme_btn = QPushButton("🎨 Theme: Aurora")
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(self.cycle_theme)

        self.strip_exif_cb = QCheckBox("Strip EXIF")
        self.strip_exif_cb.setChecked(True)
        self.strip_exif_cb.setToolTip("Remove camera GPS & device metadata when saving")

        self.save_top_btn = QPushButton("💾 Export Photo (Ctrl+S)")
        self.save_top_btn.setCursor(Qt.PointingHandCursor)
        self.save_top_btn.clicked.connect(self.save_photo)

        th_lay.addWidget(logo_lbl)
        th_lay.addWidget(self.brand_lbl)
        th_lay.addWidget(self.privacy_pill)
        th_lay.addStretch()
        th_lay.addWidget(self.open_top_btn)
        th_lay.addWidget(self.paste_top_btn)
        th_lay.addWidget(self.mode_toggle_btn)
        th_lay.addWidget(self.theme_btn)
        th_lay.addWidget(self.strip_exif_cb)
        th_lay.addWidget(self.save_top_btn)
        outer_lay.addWidget(self.top_header)

        # --- 3-PANE STUDIO BODY ---
        body_lay = QHBoxLayout()
        body_lay.setSpacing(12)

        # 1. LEFT TOOL RAIL
        self.tool_rail = QFrame()
        self.tool_rail.setObjectName("CardPanel")
        self.tool_rail.setFixedWidth(106)
        rail_lay = QVBoxLayout(self.tool_rail)
        rail_lay.setContentsMargins(8, 12, 8, 12)
        rail_lay.setSpacing(8)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_btns = []
        nav_specs = [
            ("✨\nAI Studio", 0),
            ("🎚\nTone &\nColor", 1),
            ("✂\nCutout &\nCrop", 2),
            ("📦\nLocal\nModels", 3),
        ]
        for label_txt, idx in nav_specs:
            nb = QPushButton(label_txt)
            nb.setCheckable(True)
            nb.setFixedHeight(70)
            nb.setCursor(Qt.PointingHandCursor)
            self.nav_group.addButton(nb, idx)
            rail_lay.addWidget(nb)
            self.nav_btns.append(nb)

        self.nav_btns[0].setChecked(True)
        self.nav_group.idClicked.connect(self.switch_inspector_page)
        rail_lay.addStretch()
        body_lay.addWidget(self.tool_rail)

        # 2. CENTER INTERACTIVE CANVAS
        self.viewport = InteractiveViewport()
        self.viewport.fileDropped.connect(self.load_image_path)
        self.viewport.requestOpen.connect(self.open_photo)
        self.viewport.requestSample.connect(self.load_sample_portrait)
        self.viewport.requestGenerateMode.connect(self.focus_generate_mode)

        self.viewport.hud_undo.clicked.connect(self.undo_edit)
        self.viewport.hud_redo.clicked.connect(self.redo_edit)
        self.viewport.hud_split.toggled.connect(self.toggle_split_compare)
        self.viewport.hud_hold.pressed.connect(lambda: self.viewport.set_force_original(True))
        self.viewport.hud_hold.released.connect(lambda: self.viewport.set_force_original(False))
        self.viewport.hud_clear.clicked.connect(self.clear_canvas)
        body_lay.addWidget(self.viewport, stretch=1)

        # 3. RIGHT CONTEXT INSPECTOR (Wider for comfortable Adobe Express-style prompt & sliders)
        self.inspector_card = QFrame()
        self.inspector_card.setObjectName("CardPanel")
        self.inspector_card.setFixedWidth(405)
        insp_outer = QVBoxLayout(self.inspector_card)
        insp_outer.setContentsMargins(14, 14, 14, 14)
        insp_outer.setSpacing(10)

        self.inspector_stack = QStackedWidget()
        self.inspector_stack.addWidget(self._build_ai_studio_page())
        self.inspector_stack.addWidget(self._build_tone_adjust_page())
        self.inspector_stack.addWidget(self._build_cutout_crop_page())
        self.inspector_stack.addWidget(self._build_models_page(ram_gb, gpu_name))

        self.stack_opacity = QGraphicsOpacityEffect(self.inspector_stack)
        self.inspector_stack.setGraphicsEffect(self.stack_opacity)
        self.stack_fade_anim = QPropertyAnimation(self.stack_opacity, b"opacity", self)
        self.stack_fade_anim.setDuration(190)
        self.stack_fade_anim.setEasingCurve(QEasingCurve.OutCubic)

        insp_outer.addWidget(self.inspector_stack, stretch=1)

        # Shared Progress & Cancel Strip at bottom of Right Inspector
        prog_box = QVBoxLayout()
        prog_box.setSpacing(6)
        prog_top = QHBoxLayout()
        self.status_label = QLabel("Ready. Open a photo or enter a prompt.")
        self.status_label.setWordWrap(True)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setCursor(Qt.PointingHandCursor)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self.cancel_active_task)
        prog_top.addWidget(self.status_label, stretch=1)
        prog_top.addWidget(self.cancel_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        prog_box.addLayout(prog_top)
        prog_box.addWidget(self.progress_bar)
        insp_outer.addLayout(prog_box)

        body_lay.addWidget(self.inspector_card)
        outer_lay.addLayout(body_lay, stretch=1)

        # --- BOTTOM TELEMETRY FOOTER ---
        self.footer_bar = QHBoxLayout()
        self.footer_res_lbl = QLabel("Canvas: Empty")
        self.footer_engine_lbl = QLabel(f"Engine: {self.engine_tag}")
        self.footer_ram_lbl = QLabel(f"System RAM: {ram_gb} GB")
        self.footer_bar.addWidget(self.footer_res_lbl)
        self.footer_bar.addStretch()
        self.footer_bar.addWidget(self.footer_engine_lbl)
        self.footer_bar.addWidget(QLabel("  •  "))
        self.footer_bar.addWidget(self.footer_ram_lbl)
        outer_lay.addLayout(self.footer_bar)

        # Floating Toast Notification
        self.toast = ToastNotification(self)

        # Global Keyboard Shortcuts
        QShortcut(QKeySequence.Open, self, activated=self.open_photo)
        QShortcut(QKeySequence.Save, self, activated=self.save_photo)
        QShortcut(QKeySequence.Undo, self, activated=self.undo_edit)
        QShortcut(QKeySequence.Redo, self, activated=self.redo_edit)
        QShortcut(QKeySequence.Paste, self, activated=self.paste_from_clipboard)
        QShortcut(QKeySequence.Copy, self, activated=self.copy_to_clipboard)

        # Live RAM telemetry timer
        self.ram_timer = QTimer(self)
        self.ram_timer.setInterval(3000)
        self.ram_timer.timeout.connect(self._update_ram_footer)
        self.ram_timer.start()

        self.apply_theme()
        self.update_model_info()
        QTimer.singleShot(400, self.check_first_run_model)

    # --- INSPECTOR PAGE 0: ADOBE EXPRESS-STYLE AI STUDIO ---
    def _build_ai_studio_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        self.p0_title = QLabel("✨ AI Photo Edit & Generation")
        self.p0_title.setFont(QFont("Segoe UI", 13, QFont.Bold))
        lay.addWidget(self.p0_title)

        # 2x2 Grid of colorful quick style pills so labels never truncate
        preset_grid = QGridLayout()
        preset_grid.setSpacing(6)
        self.preset_btns = []
        for idx, (label_txt, full_prompt) in enumerate(PRESET_PROMPTS):
            pbtn = QPushButton(label_txt)
            pbtn.setCursor(Qt.PointingHandCursor)
            pbtn.setMinimumHeight(32)
            pbtn.clicked.connect(lambda _c=False, pr=full_prompt: self.prompt_input.setPlainText(pr))
            preset_grid.addWidget(pbtn, idx // 2, idx % 2)
            self.preset_btns.append(pbtn)
        lay.addLayout(preset_grid)

        # Adobe Express-inspired gradient prompt card with wrapping text
        self.prompt_card = QFrame()
        self.prompt_card.setObjectName("PromptCard")
        pc_lay = QVBoxLayout(self.prompt_card)
        pc_lay.setContentsMargins(10, 8, 10, 8)
        pc_lay.setSpacing(6)

        pc_hdr = QHBoxLayout()
        pc_lbl = QLabel("AI Prompt (Wraps automatically • Enter to Run)")
        pc_lbl.setStyleSheet("font-size: 11px; font-weight: 700; color: #38bdf8;")
        self.clear_prompt_btn = QPushButton("Clear")
        self.clear_prompt_btn.setFixedHeight(22)
        self.clear_prompt_btn.setCursor(Qt.PointingHandCursor)
        self.clear_prompt_btn.clicked.connect(lambda: self.prompt_input.clear())
        pc_hdr.addWidget(pc_lbl)
        pc_hdr.addStretch()
        pc_hdr.addWidget(self.clear_prompt_btn)
        pc_lay.addLayout(pc_hdr)

        self.prompt_input = WrappingPromptEdit()
        self.prompt_input.submitRequested.connect(self.run_edit)
        pc_lay.addWidget(self.prompt_input)
        lay.addWidget(self.prompt_card)

        # Recent Prompts Dropdown
        self.recent_combo = QComboBox()
        self.recent_combo.addItem("🕘 Recent prompts...")
        for rp in self.recent_prompts:
            self.recent_combo.addItem(rp)
        self.recent_combo.currentIndexChanged.connect(self._pick_recent_prompt)
        lay.addWidget(self.recent_combo)

        ar_row = QHBoxLayout()
        self.ar_lbl = QLabel("Output Size:")
        self.ar_combo = QComboBox()
        for ar_name in ASPECT_RATIOS:
            self.ar_combo.addItem(ar_name)
        ar_row.addWidget(self.ar_lbl)
        ar_row.addWidget(self.ar_combo, stretch=1)
        lay.addLayout(ar_row)

        self.face_lock_cb = QCheckBox("Strict Face-Lock (Protect eyes, nose & lips)")
        self.face_lock_cb.setChecked(False)
        lay.addWidget(self.face_lock_cb)

        self.strength_label = QLabel("Edit Strength: 55%")
        lay.addWidget(self.strength_label)

        self.strength_slider = GradientSlider(
            [(0.0, "#38bdf8"), (0.5, "#10b981"), (1.0, "#a855f7")],
            default_val=55
        )
        self.strength_slider.setRange(15, 90)
        self.strength_slider.setValue(55)
        self.strength_slider.valueChanged.connect(self._on_strength_changed)
        lay.addWidget(self.strength_slider)

        # Seed Control Row
        seed_row = QHBoxLayout()
        self.seed_lbl = QLabel("Seed:")
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(-1, 2147483647)
        self.seed_spin.setValue(-1)
        self.seed_spin.setSpecialValueText("Random")
        self.seed_rand_btn = QPushButton("🎲")
        self.seed_rand_btn.setFixedWidth(36)
        self.seed_rand_btn.setToolTip("Pick a fixed random seed for reproducible edits")
        self.seed_rand_btn.clicked.connect(lambda: self.seed_spin.setValue(random.randint(1000, 99999999)))
        seed_row.addWidget(self.seed_lbl)
        seed_row.addWidget(self.seed_spin, stretch=1)
        seed_row.addWidget(self.seed_rand_btn)
        lay.addLayout(seed_row)

        # Wide Primary Action Button
        self.run_btn = QPushButton("✨ Generate New AI Image")
        self.run_btn.setMinimumHeight(44)
        self.run_btn.setCursor(Qt.PointingHandCursor)
        self.run_btn.clicked.connect(self.run_edit)
        lay.addWidget(self.run_btn)

        # Quick 1-click Portrait Helpers
        self.quick_hdr = QLabel("1-Click Local Portrait Helpers")
        self.quick_hdr.setFont(QFont("Segoe UI", 11, QFont.Bold))
        lay.addWidget(self.quick_hdr)

        q_grid = QHBoxLayout()
        self.bokeh_btn = QPushButton("📷 DSLR Bokeh")
        self.enhance_btn = QPushButton("🪄 Auto-Enhance")
        self.upscale_btn = QPushButton("🔍 2x Upscale")
        for b, t in ((self.bokeh_btn, "bokeh"), (self.enhance_btn, "enhance"), (self.upscale_btn, "upscale")):
            b.setMinimumHeight(34)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, tool=t: self.run_quick_tool(tool))
            q_grid.addWidget(b)
        lay.addLayout(q_grid)

        lay.addStretch()
        return page

    # --- INSPECTOR PAGE 1: REAL-TIME COLOR-GRADED TONE & ADJUSTMENTS ---
    def _build_tone_adjust_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        title = QLabel("🎚 Non-Destructive Tone & Color")
        title.setFont(QFont("Segoe UI", 13, QFont.Bold))
        lay.addWidget(title)

        sub = QLabel("Real-time preview (<35 ms). Double-click any bar to reset it individually.")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background: transparent;")

        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        s_lay = QVBoxLayout(inner)
        s_lay.setContentsMargins(0, 2, 6, 2)
        s_lay.setSpacing(6)

        self.tone_sliders = {}
        tone_specs = [
            ("exposure", "Exposure", [(0.0, "#090d16"), (0.5, "#64748b"), (1.0, "#f8fafc")]),
            ("contrast", "Contrast", [(0.0, "#6b7280"), (0.5, "#334155"), (1.0, "#020617")]),
            ("highlights", "Highlights", [(0.0, "#475569"), (0.5, "#cbd5e1"), (1.0, "#fef08a")]),
            ("shadows", "Shadows", [(0.0, "#020617"), (0.5, "#334155"), (1.0, "#94a3b8")]),
            ("warmth", "Warmth (Temp)", [(0.0, "#2563eb"), (0.5, "#e2e8f0"), (0.78, "#f59e0b"), (1.0, "#92400e")]),
            ("tint", "Tint (Green ↔ Magenta)", [(0.0, "#10b981"), (0.5, "#e2e8f0"), (1.0, "#d946ef")]),
            ("vibrance", "Vibrance", [(0.0, "#64748b"), (0.35, "#06b6d4"), (0.7, "#10b981"), (1.0, "#f43f5e")]),
            ("sharpness", "Sharpness", [(0.0, "#94a3b8"), (0.5, "#38bdf8"), (1.0, "#0284c7")]),
            ("vignette", "Studio Vignette", [(0.0, "#e2e8f0"), (0.5, "#475569"), (1.0, "#090d16")]),
        ]
        for key, label, stops in tone_specs:
            hdr = QHBoxLayout()
            lbl = QLabel(f"{label}: 0%")
            lbl.setStyleSheet("font-size: 11px; font-weight: 600;")
            hdr.addWidget(lbl)
            hdr.addStretch()

            sld = GradientSlider(stops=stops, default_val=0)
            sld.setRange(-100 if key != "vignette" else 0, 100)
            sld.setValue(0)
            sld.valueChanged.connect(lambda val, k=key, l=lbl, n=label: self._on_tone_slider_moved(k, val, l, n))
            sld.doubleClicked.connect(lambda k=key, n=label: self.toast.show_message(f"Reset {n} to 0%"))

            s_lay.addLayout(hdr)
            s_lay.addWidget(sld)
            self.tone_sliders[key] = (sld, lbl, label)

        s_lay.addStretch()
        scroll.setWidget(inner)
        lay.addWidget(scroll, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.reset_tone_btn = QPushButton("↺ Reset All Sliders")
        self.reset_tone_btn.setMinimumHeight(38)
        self.reset_tone_btn.setCursor(Qt.PointingHandCursor)
        self.reset_tone_btn.clicked.connect(self._reset_tone_sliders)

        self.commit_tone_btn = QPushButton("✓ Apply Tone")
        self.commit_tone_btn.setMinimumHeight(38)
        self.commit_tone_btn.setCursor(Qt.PointingHandCursor)
        self.commit_tone_btn.clicked.connect(self._commit_tone_adjustments)

        btn_row.addWidget(self.reset_tone_btn, stretch=1)
        btn_row.addWidget(self.commit_tone_btn, stretch=2)
        lay.addLayout(btn_row)
        return page

    # --- INSPECTOR PAGE 2: CUTOUT, BACKDROP PREVIEWS & CROP ---
    def _build_cutout_crop_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        title = QLabel("✂ Cutout, Backdrop & Framing")
        title.setFont(QFont("Segoe UI", 13, QFont.Bold))
        lay.addWidget(title)

        # Wide primary Remove Background CTA
        self.remove_bg_btn = QPushButton("✂ Remove Background (Transparent PNG)")
        self.remove_bg_btn.setMinimumHeight(42)
        self.remove_bg_btn.setCursor(Qt.PointingHandCursor)
        self.remove_bg_btn.clicked.connect(lambda: self.run_quick_tool("remove_bg"))
        lay.addWidget(self.remove_bg_btn)

        bg_lbl = QLabel("Instant Studio Backdrops (Click to Apply):")
        bg_lbl.setFont(QFont("Segoe UI", 11, QFont.Bold))
        lay.addWidget(bg_lbl)

        # 2-column grid of backdrop cards with visual color/gradient swatches
        bg_grid = QGridLayout()
        bg_grid.setSpacing(6)
        self.backdrop_btns = []
        for idx, (b_name, b_param, c1, c2) in enumerate(BACKDROP_PRESETS):
            btn = QPushButton(f"  {b_name}")
            btn.setIcon(create_swatch_icon(c1, c2, 18))
            btn.setIconSize(QSize(18, 18))
            btn.setMinimumHeight(36)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, bp=b_param: self.run_quick_tool("replace_bg", bp))
            bg_grid.addWidget(btn, idx // 2, idx % 2)
            self.backdrop_btns.append(btn)
        lay.addLayout(bg_grid)

        self.bg_img_btn = QPushButton("🖼 Choose Custom Backdrop Image...")
        self.bg_img_btn.setMinimumHeight(36)
        self.bg_img_btn.setCursor(Qt.PointingHandCursor)
        self.bg_img_btn.clicked.connect(self._pick_custom_backdrop)
        lay.addWidget(self.bg_img_btn)

        crop_lbl = QLabel("Aspect-Ratio Crop & Transform:")
        crop_lbl.setFont(QFont("Segoe UI", 11, QFont.Bold))
        lay.addWidget(crop_lbl)

        crop_row = QHBoxLayout()
        for r_txt in ("1:1", "4:5", "16:9"):
            cb = QPushButton(f"Crop {r_txt}")
            cb.setMinimumHeight(34)
            cb.setCursor(Qt.PointingHandCursor)
            cb.clicked.connect(lambda _c=False, rt=r_txt: self.run_quick_tool("crop", rt))
            crop_row.addWidget(cb)
        lay.addLayout(crop_row)

        tf_row = QHBoxLayout()
        rot_btn = QPushButton("↻ Rotate 90°")
        flip_btn = QPushButton("⇄ Flip Horizontal")
        for b in (rot_btn, flip_btn):
            b.setMinimumHeight(34)
            b.setCursor(Qt.PointingHandCursor)
        rot_btn.clicked.connect(lambda: self.run_quick_tool("rotate"))
        flip_btn.clicked.connect(lambda: self.run_quick_tool("flip"))
        tf_row.addWidget(rot_btn)
        tf_row.addWidget(flip_btn)
        lay.addLayout(tf_row)

        lay.addStretch()
        return page

    # --- INSPECTOR PAGE 3: LOCAL MODELS & STORAGE ---
    def _build_models_page(self, ram_gb: float, gpu_name: str) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        title = QLabel("📦 Local Models & Hardware")
        title.setFont(QFont("Segoe UI", 13, QFont.Bold))
        lay.addWidget(title)

        self.hw_label = QLabel(f"PC: {ram_gb} GB RAM | {gpu_name}\nEngine: {self.engine_tag}")
        self.hw_label.setWordWrap(True)
        lay.addWidget(self.hw_label)

        self.model_combo = QComboBox()
        for m in MODELS_CATALOG:
            self.model_combo.addItem(m["name"])
        self.model_combo.setCurrentIndex(1 if ram_gb >= 16 else 0)
        self.model_combo.currentIndexChanged.connect(self.update_model_info)
        lay.addWidget(self.model_combo)

        self.model_info = QLabel()
        self.model_info.setWordWrap(True)
        lay.addWidget(self.model_info)

        self.dl_model_btn = QPushButton("Verify / Download Model")
        self.dl_model_btn.setMinimumHeight(38)
        self.dl_model_btn.setCursor(Qt.PointingHandCursor)
        self.dl_model_btn.clicked.connect(self.handle_verify_or_download)
        lay.addWidget(self.dl_model_btn)

        self.folder_btn = QPushButton("Change Models Storage Folder...")
        self.folder_btn.setMinimumHeight(34)
        self.folder_btn.setCursor(Qt.PointingHandCursor)
        self.folder_btn.clicked.connect(self.change_models_folder)
        lay.addWidget(self.folder_btn)

        self.delete_cache_cb = QCheckBox("Delete downloaded model cache on exit")
        self.delete_cache_cb.setChecked(False)
        lay.addWidget(self.delete_cache_cb)

        lay.addStretch()
        return page

    def switch_inspector_page(self, idx: int):
        self.inspector_stack.setCurrentIndex(idx)
        self.stack_fade_anim.stop()
        self.stack_fade_anim.setStartValue(0.25)
        self.stack_fade_anim.setEndValue(1.0)
        self.stack_fade_anim.start()

    def toggle_user_mode(self):
        self.simple_mode = not self.simple_mode
        self.mode_toggle_btn.setText("Mode: Simple" if self.simple_mode else "Mode: Pro")
        for i, m in enumerate(MODELS_CATALOG):
            self.model_combo.setItemText(i, m["simple_name"] if self.simple_mode else m["name"])
        self._on_strength_changed(self.strength_slider.value())
        self.toast.show_message("Switched to Simple Beginner Labels" if self.simple_mode else "Switched to Pro Technical Labels")

    def _on_strength_changed(self, v: int):
        if self.simple_mode:
            desc = "Subtle Touch-up" if v < 40 else ("Balanced Edit" if v < 70 else "Strong Restyle")
            self.strength_label.setText(f"Edit Intensity: {desc} ({v}%)")
        else:
            self.strength_label.setText(f"Edit Strength: {v}%")

    def cycle_theme(self):
        order = ["aurora", "sunset", "cyber", "light", "contrast"]
        self.theme_mode = order[(order.index(self.theme_mode) + 1) % len(order)]
        self.apply_theme()

    def apply_theme(self):
        if self.theme_mode == "aurora":
            bg_win = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #070b14, stop:0.5 #0d1628, stop:1 #13112b)"
            bg_card = "qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #131d31, stop:1 #0d1422)"
            border_card = "#283854"
            bg_input = "#19243b"
            border_input = "#384c70"
            text_primary = "#f8fafc"
            text_muted = "#94a3b8"
            badge_bg = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #065f46, stop:1 #0e7490)"
            badge_fg = "#a7f3d0"
            sec_btn = "qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #1e293b, stop:1 #162033)"
            sec_hover = "#273652"
            primary_grad = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #10b981, stop:0.5 #06b6d4, stop:1 #3b82f6)"
            primary_hover = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #34d399, stop:0.5 #22d3ee, stop:1 #60a5fa)"
            accent_border = "#38bdf8"
            self.theme_btn.setText("🎨 Theme: Aurora")
        elif self.theme_mode == "sunset":
            bg_win = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #140b18, stop:0.5 #241123, stop:1 #2b141a)"
            bg_card = "qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #261529, stop:1 #1a0f1d)"
            border_card = "#52284a"
            bg_input = "#331b36"
            border_input = "#6b345c"
            text_primary = "#fff7ed"
            text_muted = "#fed7aa"
            badge_bg = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #9a3412, stop:1 #be185d)"
            badge_fg = "#ffedd5"
            sec_btn = "qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3b1d3e, stop:1 #2a142d)"
            sec_hover = "#4e2652"
            primary_grad = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #f97316, stop:0.5 #ec4899, stop:1 #a855f7)"
            primary_hover = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #fb923c, stop:0.5 #f472b6, stop:1 #c084fc)"
            accent_border = "#f472b6"
            self.theme_btn.setText("🎨 Theme: Sunset")
        elif self.theme_mode == "cyber":
            bg_win = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #090514, stop:1 #160b2e)"
            bg_card = "qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #190e36, stop:1 #100824)"
            border_card = "#4c1d95"
            bg_input = "#23144a"
            border_input = "#6d28d9"
            text_primary = "#f5f3ff"
            text_muted = "#c4b5fd"
            badge_bg = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #5b21b6, stop:1 #0284c7)"
            badge_fg = "#e0f2fe"
            sec_btn = "#261652"
            sec_hover = "#351f70"
            primary_grad = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #8b5cf6, stop:0.5 #ec4899, stop:1 #06b6d4)"
            primary_hover = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #a78bfa, stop:0.5 #f472b6, stop:1 #22d3ee)"
            accent_border = "#a78bfa"
            self.theme_btn.setText("🎨 Theme: Cyber")
        elif self.theme_mode == "light":
            bg_win = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #eef2ff, stop:1 #e0f2fe)"
            bg_card = "qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #ffffff, stop:1 #f8fafc)"
            border_card = "#cbd5e1"
            bg_input = "#f1f5f9"
            border_input = "#94a3b8"
            text_primary = "#0f172a"
            text_muted = "#475569"
            badge_bg = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #d1fae5, stop:1 #e0f2fe)"
            badge_fg = "#047857"
            sec_btn = "#f1f5f9"
            sec_hover = "#e2e8f0"
            primary_grad = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #059669, stop:1 #0284c7)"
            primary_hover = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #10b981, stop:1 #0ea5e9)"
            accent_border = "#0284c7"
            self.theme_btn.setText("🎨 Theme: Daylight")
        else:  # High-Contrast Accessibility Mode
            bg_win = "#000000"
            bg_card = "#09090b"
            border_card = "#ffffff"
            bg_input = "#18181b"
            border_input = "#facc15"
            text_primary = "#ffffff"
            text_muted = "#fde047"
            badge_bg = "#064e3b"
            badge_fg = "#6ee7b7"
            sec_btn = "#18181b"
            sec_hover = "#27272a"
            primary_grad = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #059669, stop:1 #047857)"
            primary_hover = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #10b981, stop:1 #059669)"
            accent_border = "#facc15"
            self.theme_btn.setText("🎨 Theme: Contrast")

        self.setStyleSheet(f"""
            QMainWindow {{ background: {bg_win}; }}
            QFrame#CardPanel {{
                background: {bg_card};
                border: 1.5px solid {border_card};
                border-radius: 14px;
            }}
            QFrame#PromptCard {{
                background: {bg_input};
                border: 1.5px solid {accent_border};
                border-radius: 12px;
            }}
            QLabel {{ color: {text_primary}; border: none; background: transparent; }}
            QCheckBox {{ color: {text_primary}; font-size: 11px; font-weight: 600; }}
            QPushButton {{
                background: {sec_btn};
                color: {text_primary};
                border: 1px solid {border_input};
                border-radius: 8px;
                padding: 6px 10px;
                font-size: 11px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background-color: {sec_hover};
                border: 1.5px solid {accent_border};
            }}
            QPushButton:focus {{
                border: 2px solid {accent_border};
            }}
            QPushButton:checked {{
                background: {primary_grad};
                color: #ffffff;
                border: 1.5px solid #ffffff;
            }}
            QPushButton:disabled {{ opacity: 0.45; }}
            QComboBox, QSpinBox, QPlainTextEdit {{
                background-color: {bg_input};
                color: {text_primary};
                border: 1px solid {border_input};
                border-radius: 8px;
                padding: 6px 9px;
                font-size: 12px;
                font-weight: 500;
            }}
            QPlainTextEdit {{
                border: none;
                padding: 2px;
            }}
            QComboBox:focus, QSpinBox:focus {{
                border: 2px solid {accent_border};
            }}
            QComboBox QAbstractItemView {{
                background-color: #151d2e;
                color: #f8fafc;
                selection-background-color: #059669;
            }}
            QProgressBar {{
                background-color: {bg_input};
                border: 1px solid {border_input};
                border-radius: 7px;
                height: 15px;
                text-align: center;
                font-size: 10px;
                font-weight: bold;
                color: {text_primary};
            }}
            QProgressBar::chunk {{
                background: {primary_grad};
                border-radius: 6px;
            }}
        """)

        primary_btn_css = (
            f"QPushButton {{ background: {primary_grad}; color: #ffffff; border: 1.5px solid {accent_border}; "
            f"font-weight: bold; font-size: 12px; padding: 10px 14px; border-radius: 9px; }} "
            f"QPushButton:hover {{ background: {primary_hover}; }}"
        )
        self.privacy_pill.setStyleSheet(f"background: {badge_bg}; color: {badge_fg}; padding: 5px 11px; border-radius: 9px; font-weight: bold; font-size: 11px;")
        self.save_top_btn.setStyleSheet(primary_btn_css)
        self.run_btn.setStyleSheet(primary_btn_css)
        self.commit_tone_btn.setStyleSheet(primary_btn_css)
        self.remove_bg_btn.setStyleSheet(primary_btn_css)
        self.cancel_btn.setStyleSheet("background: #b91c1c; color: #ffffff; font-weight: bold; border-radius: 7px; padding: 6px 10px;")
        self.status_label.setStyleSheet(f"color: {text_muted}; font-size: 11px;")
        self.hw_label.setStyleSheet(f"background: {bg_input}; color: {text_primary}; padding: 8px; border-radius: 8px; font-size: 11px;")
        self.model_info.setStyleSheet(f"color: {text_muted}; font-size: 11px;")
        for fl in (self.footer_res_lbl, self.footer_engine_lbl, self.footer_ram_lbl):
            fl.setStyleSheet(f"color: {text_muted}; font-size: 11px;")

    def _update_ram_footer(self):
        vm = psutil.virtual_memory()
        used_gb = round(vm.used / (1024 ** 3), 1)
        tot_gb = round(vm.total / (1024 ** 3), 1)
        self.footer_ram_lbl.setText(f"RAM: {used_gb}/{tot_gb} GB ({int(vm.percent)}%)")

    def _pick_recent_prompt(self, idx: int):
        if idx > 0:
            self.prompt_input.setPlainText(self.recent_combo.itemText(idx))
            self.recent_combo.setCurrentIndex(0)

    def _record_recent_prompt(self, prompt_txt: str):
        p = prompt_txt.strip()
        if not p:
            return
        if p in self.recent_prompts:
            self.recent_prompts.remove(p)
        self.recent_prompts.insert(0, p)
        self.recent_prompts = self.recent_prompts[:15]
        save_config({"recent_prompts": self.recent_prompts})
        self.recent_combo.blockSignals(True)
        self.recent_combo.clear()
        self.recent_combo.addItem("🕘 Recent prompts...")
        for item in self.recent_prompts:
            self.recent_combo.addItem(item)
        self.recent_combo.blockSignals(False)

    # --- TONE SLIDERS ---
    def _on_tone_slider_moved(self, key: str, val: int, lbl: QLabel, name: str):
        lbl.setText(f"{name}: {val:+d}%" if val != 0 else f"{name}: 0%")
        active_src = self.edited_image or self.current_image
        if not active_src or not Path(active_src).exists():
            return
        img = Image.open(active_src)
        adjusted = apply_tone_adjustments(
            img,
            exposure=self.tone_sliders["exposure"][0].value() / 100.0,
            contrast=self.tone_sliders["contrast"][0].value() / 100.0,
            highlights=self.tone_sliders["highlights"][0].value() / 100.0,
            shadows=self.tone_sliders["shadows"][0].value() / 100.0,
            warmth=self.tone_sliders["warmth"][0].value() / 100.0,
            tint=self.tone_sliders["tint"][0].value() / 100.0,
            vibrance=self.tone_sliders["vibrance"][0].value() / 100.0,
            sharpness=self.tone_sliders["sharpness"][0].value() / 100.0,
            vignette=self.tone_sliders["vignette"][0].value() / 100.0,
        )
        data = adjusted.tobytes("raw", "RGBA")
        qimg = QImage(data, adjusted.width, adjusted.height, QImage.Format_RGBA8888)
        self.viewport.set_live_preview_pixmap(QPixmap.fromImage(qimg))

    def _reset_tone_sliders(self):
        for k, (sld, lbl, name) in self.tone_sliders.items():
            sld.blockSignals(True)
            sld.setValue(0)
            lbl.setText(f"{name}: 0%")
            sld.blockSignals(False)
        self.viewport.set_live_preview_pixmap(None)
        self.toast.show_message("All tone sliders reset to 0%")

    def _commit_tone_adjustments(self):
        active_src = self.edited_image or self.current_image
        if not active_src:
            return
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        out_path = str((SESSION_DIR / f"tone_{int(time.time() * 1000)}.png").resolve())
        adjusted = apply_tone_adjustments(
            Image.open(active_src),
            exposure=self.tone_sliders["exposure"][0].value() / 100.0,
            contrast=self.tone_sliders["contrast"][0].value() / 100.0,
            highlights=self.tone_sliders["highlights"][0].value() / 100.0,
            shadows=self.tone_sliders["shadows"][0].value() / 100.0,
            warmth=self.tone_sliders["warmth"][0].value() / 100.0,
            tint=self.tone_sliders["tint"][0].value() / 100.0,
            vibrance=self.tone_sliders["vibrance"][0].value() / 100.0,
            sharpness=self.tone_sliders["sharpness"][0].value() / 100.0,
            vignette=self.tone_sliders["vignette"][0].value() / 100.0,
        )
        adjusted.save(out_path)
        for k, (sld, lbl, name) in self.tone_sliders.items():
            sld.blockSignals(True)
            sld.setValue(0)
            lbl.setText(f"{name}: 0%")
            sld.blockSignals(False)
        self.viewport.set_live_preview_pixmap(None)
        self.edited_image = out_path
        self._push_history(out_path)
        self.viewport.set_images(self.current_image, self.edited_image)
        self.toast.show_message("Tone adjustments saved to history")

    def _pick_custom_backdrop(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose Custom Backdrop Image", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if path:
            self.run_quick_tool("replace_bg", f"image:{path}")

    # --- MODEL MANAGEMENT ---
    def change_models_folder(self):
        global MODELS_DIR
        chosen = QFileDialog.getExistingDirectory(self, "Choose Folder to Store Local AI Models", str(MODELS_DIR))
        if chosen:
            MODELS_DIR = Path(chosen)
            save_config({"models_dir": str(MODELS_DIR)})
            self.update_model_info()
            self.toast.show_message(f"Models folder set to {MODELS_DIR}")

    def check_first_run_model(self):
        m = MODELS_CATALOG[self.model_combo.currentIndex()]
        if not m.get("files"):
            return
        if is_model_installed(m):
            self.progress_bar.setValue(100)
            self.status_label.setText(f"✓ {m['id']} verified locally.")
            return
        self.prompt_download_model(m)

    def handle_verify_or_download(self):
        m = MODELS_CATALOG[self.model_combo.currentIndex()]
        if not m.get("files"):
            self.progress_bar.setValue(100)
            self.toast.show_message("Tier 1 is built-in and ready offline!")
            return
        if is_model_installed(m):
            self.progress_bar.setValue(100)
            self.toast.show_message("Model verified locally! Ready 100% offline.")
            self.update_model_info()
            return
        self.prompt_download_model(m)

    def prompt_download_model(self, m: dict):
        free_gb = get_free_gb(MODELS_DIR)
        reply = QMessageBox.question(
            self,
            "Model Not Found Locally",
            f"The selected AI model is not installed on this PC yet:\n\n"
            f"• Model: {m['name']}\n"
            f"• Size: {m['size']} (Free, no API key required)\n"
            f"• Target Folder: {MODELS_DIR} ({free_gb} GB free)\n\n"
            f"Would you like to download it from the internet now?\n"
            f"(Once downloaded, you can turn off Wi-Fi and work 100% offline.)",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            self.status_label.setText("Download skipped. Instant Studio Tools remain ready offline.")
            return

        if not has_internet_connection():
            QMessageBox.warning(
                self,
                "Wi-Fi / Internet Is Off",
                "Please turn ON your Wi-Fi to download the AI model once.\n"
                "Once downloaded, you can turn OFF your Wi-Fi and edit images 100% locally."
            )
            return

        self.dl_model_btn.setEnabled(False)
        self.run_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.progress_bar.setValue(0)
        self.dl_worker = DownloadWorker(m)
        self.dl_worker.progress.connect(self.on_progress)
        self.dl_worker.finished.connect(self.on_dl_finished)
        self.dl_worker.start()

    def update_model_info(self):
        m = MODELS_CATALOG[self.model_combo.currentIndex()]
        installed = is_model_installed(m) and bool(m.get("files"))
        free_gb = get_free_gb(MODELS_DIR)
        cached_tag = " [✓ Installed]" if installed else f" [{free_gb} GB free]"
        self.dl_model_btn.setText("✓ Verified Locally" if installed else "Verify / Download Model")
        self.model_info.setText(f"{m['size']}{cached_tag} | {m['license']}\n{m['desc']}")

    def on_dl_finished(self, ok: bool, reason: str):
        self.dl_model_btn.setEnabled(True)
        self.run_btn.setEnabled(True)
        self.cancel_btn.setVisible(False)
        self.update_model_info()
        if ok:
            self.toast.show_message("Model installed locally! Offline ready.")

    def cancel_active_task(self):
        if self.dl_worker and self.dl_worker.isRunning():
            self.dl_worker.cancel()
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
        self.viewport.set_processing(False)
        self.cancel_btn.setVisible(False)

    # --- IMAGE LOADING, CLIPBOARD & HISTORY ---
    def open_photo(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Local Photo", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if path:
            self.load_image_path(path)

    def load_sample_portrait(self):
        sample_path = create_builtin_sample_portrait()
        self.load_image_path(sample_path)
        self.toast.show_message("Loaded built-in sample portrait")

    def focus_generate_mode(self):
        self.clear_canvas()
        self.nav_btns[0].setChecked(True)
        self.switch_inspector_page(0)
        self.prompt_input.setFocus()
        self.toast.show_message("Enter a prompt on the right and click Generate")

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
        self.current_image = path
        self.edited_image = None
        self.history = [path]
        self.history_idx = 0
        self.viewport.reset_view()
        for k, (sld, lbl, name) in self.tone_sliders.items():
            sld.blockSignals(True)
            sld.setValue(0)
            lbl.setText(f"{name}: 0%")
            sld.blockSignals(False)
        self.viewport.set_live_preview_pixmap(None)
        self._update_history_buttons()
        self.run_btn.setText("✨ Apply Local AI Edit")
        self.viewport.set_images(self.current_image, None)
        self._update_resolution_footer(path)
        self.status_label.setText(f"Loaded: {os.path.basename(path)}")

    def _update_resolution_footer(self, path: str | None):
        if not path or not Path(path).exists():
            self.footer_res_lbl.setText("Canvas: Empty")
            return
        with Image.open(path) as im:
            self.footer_res_lbl.setText(f"Resolution: {im.width} × {im.height} px ({im.mode})")

    def clear_canvas(self):
        self.current_image = None
        self.edited_image = None
        self.history.clear()
        self.history_idx = -1
        for k, (sld, lbl, name) in self.tone_sliders.items():
            sld.blockSignals(True)
            sld.setValue(0)
            lbl.setText(f"{name}: 0%")
            sld.blockSignals(False)
        self.viewport.set_live_preview_pixmap(None)
        self._update_history_buttons()
        self.viewport.hud_split.setChecked(False)
        self.viewport.set_split_mode(False)
        self.run_btn.setText("✨ Generate New AI Image")
        self.viewport.set_images(None, None)
        self._update_resolution_footer(None)
        self.status_label.setText("Canvas cleared. Ready for Text-to-Image or a new photo.")

    def _push_history(self, new_path: str):
        if self.history_idx < len(self.history) - 1:
            self.history = self.history[:self.history_idx + 1]
        self.history.append(new_path)
        self.history_idx = len(self.history) - 1
        self._update_history_buttons()

    def _update_history_buttons(self):
        self.viewport.hud_undo.setEnabled(self.history_idx > 0)
        self.viewport.hud_redo.setEnabled(0 <= self.history_idx < len(self.history) - 1)

    def undo_edit(self):
        if self.history_idx > 0:
            self.history_idx -= 1
            step_path = self.history[self.history_idx]
            self.edited_image = step_path if self.history_idx > 0 else None
            self.viewport.set_images(self.current_image, self.edited_image)
            self._update_resolution_footer(step_path)
            self._update_history_buttons()
            self.toast.show_message(f"Undo ({self.history_idx + 1}/{len(self.history)})")

    def redo_edit(self):
        if 0 <= self.history_idx < len(self.history) - 1:
            self.history_idx += 1
            step_path = self.history[self.history_idx]
            self.edited_image = step_path
            self.viewport.set_images(self.current_image, self.edited_image)
            self._update_resolution_footer(step_path)
            self._update_history_buttons()
            self.toast.show_message(f"Redo ({self.history_idx + 1}/{len(self.history)})")

    def toggle_split_compare(self, checked: bool):
        if checked and (not self.current_image or not self.edited_image):
            self.viewport.hud_split.setChecked(False)
            self.toast.show_message("Apply an edit first to compare Before & After")
            return
        self.viewport.set_split_mode(checked)

    # --- EXECUTION ---
    def run_quick_tool(self, tool_name: str, extra_param: str | None = None):
        active_source = self.edited_image or self.current_image
        if not active_source:
            self.toast.show_message("Open a photo or load the Sample Portrait first")
            return
        self._start_worker(source_path=active_source, quick_tool=tool_name, extra_param=extra_param)

    def run_edit(self):
        active_source = self.edited_image or self.current_image
        prompt_txt = self.prompt_input.toPlainText().strip()
        if not active_source and not prompt_txt:
            self.toast.show_message("Enter a prompt to generate, or open a photo to edit")
            return
        self._record_recent_prompt(prompt_txt)
        self._start_worker(source_path=active_source, quick_tool=None)

    def _start_worker(self, source_path: str | None, quick_tool: str | None, extra_param: str | None = None):
        m = MODELS_CATALOG[self.model_combo.currentIndex()]
        target_size = ASPECT_RATIOS[self.ar_combo.currentText()]
        self.run_btn.setEnabled(False)
        self.dl_model_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.viewport.set_processing(True)

        self.worker = EditWorker(
            source_path,
            self.prompt_input.toPlainText().strip(),
            m,
            self.face_lock_cb.isChecked(),
            self.strength_slider.value() / 100.0,
            target_size=target_size,
            seed=self.seed_spin.value(),
            quick_tool=quick_tool,
            extra_param=extra_param
        )
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.start()

    def on_progress(self, val: int, msg: str):
        self.progress_bar.setValue(val)
        self.status_label.setText(msg)

    def on_finished(self, out_path: str):
        self.run_btn.setEnabled(True)
        self.dl_model_btn.setEnabled(True)
        self.cancel_btn.setVisible(False)
        self.viewport.set_processing(False)
        if not out_path or not Path(out_path).exists():
            return

        if not self.current_image:
            self.current_image = out_path
            self.edited_image = None
            self.history = [out_path]
            self.history_idx = 0
            self._update_history_buttons()
            self.run_btn.setText("✨ Apply Local AI Edit")
        else:
            self.edited_image = out_path
            self._push_history(out_path)

        self.viewport.set_images(self.current_image, self.edited_image)
        self._update_resolution_footer(out_path)
        self.toast.show_message("Completed locally ✓")

    def save_photo(self):
        target = self.edited_image or self.current_image
        if not target:
            self.toast.show_message("Nothing to export yet")
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Export Photo", "imikeep_output.png",
            "PNG Lossless (*.png);;JPEG High Quality (*.jpg);;WebP (*.webp)"
        )
        if not save_path:
            return

        img = Image.open(target)
        ext = Path(save_path).suffix.lower()
        if ext in (".jpg", ".jpeg"):
            img = img.convert("RGB")
            img.save(save_path, quality=95, optimize=True)
        elif ext == ".webp":
            img.save(save_path, quality=92)
        else:
            img.save(save_path, "PNG")

        self.status_label.setText(f"Exported locally to {save_path}")
        self.toast.show_message(f"Saved {os.path.basename(save_path)} ✓")

    def closeEvent(self, event):
        if self.delete_cache_cb.isChecked() and MODELS_DIR.exists():
            shutil.rmtree(MODELS_DIR, ignore_errors=True)
        if SESSION_DIR.exists():
            shutil.rmtree(SESSION_DIR, ignore_errors=True)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = ImikeepWindow()
    win.show()
    sys.exit(app.exec())