#!/usr/bin/env python3
"""Environment sanity check for Computer Vision & Perceptive AI.

Verifies Python, OpenCV, and PyTorch installation, reports active compute device
(CUDA / MPS / CPU), and passes a synthetic (or user-provided) image through a
PyTorch tensor of shape (1, 3, H, W).
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path


def detect_device(torch_module) -> str:
    if torch_module.cuda.is_available():
        name = torch_module.cuda.get_device_name(0)
        return f"cuda ({name})"
    if hasattr(torch_module.backends, "mps") and torch_module.backends.mps.is_available():
        return "mps (Apple Silicon)"
    return "cpu"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Python, OpenCV, and PyTorch setup.")
    parser.add_argument("--image", type=Path, default=None, help="Optional path to a sample image.")
    parser.add_argument("--size", type=int, default=640, help="Synthetic image square size if --image is omitted.")
    args = parser.parse_args()

    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")

    try:
        import numpy as np
        print(f"NumPy:  {np.__version__}")
    except ImportError:
        print("NumPy:  NOT INSTALLED")
        return 1

    try:
        import cv2
        print(f"OpenCV: {cv2.__version__}")
    except ImportError:
        print("OpenCV: NOT INSTALLED")
        return 1

    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        device_desc = detect_device(torch)
        print(f"Device: {device_desc}")
    except ImportError:
        print("PyTorch: NOT INSTALLED")
        return 1

    if args.image is not None:
        bgr = cv2.imread(str(args.image))
        if bgr is None:
            print(f"ERROR: Could not read image at {args.image}")
            return 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        source_desc = f"image '{args.image}'"
    else:
        rgb = np.random.randint(0, 256, size=(args.size, args.size, 3), dtype=np.uint8)
        source_desc = f"synthetic {args.size}x{args.size} RGB image"

    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    print(f"Loaded {source_desc} -> tensor shape={tuple(tensor.shape)}, dtype={tensor.dtype}, "
          f"min={tensor.min().item():.3f}, max={tensor.max().item():.3f}")
    print("Environment check PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
