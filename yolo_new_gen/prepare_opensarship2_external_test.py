"""Convert OpenSARShip2 two-channel PATCH_CAL TIFFs to a YOLO test set."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labels import CLASS_NAMES, map_ship_class
from yolo_exp.bbox_utils import axis_aligned_bbox_local, bbox_to_yolo, dual_pol_to_rgb_uint8

DEFAULT_METADATA = PROJECT_ROOT / "opensarship2" / "metadata.csv"
DEFAULT_IMAGE_DIR = PROJECT_ROOT / "opensarship2" / "PATCH_CAL"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "opensarship2_external_test_yolo"
REQUIRED_COLUMNS = [
    "category", "Center_x", "Center_y", "Head_x", "Head_y", "Tail_x", "Tail_y",
    "UpperLeft_x", "UpperLeft_y", "LowerRight_x", "LowerRight_y",
]


def read_polarizations(path: Path, vv_channel: int, vh_channel: int):
    """Return VV/VH arrays while accepting channel-last or channel-first TIFFs."""
    patch = np.asarray(tifffile.imread(path))
    shape = tuple(int(value) for value in patch.shape)
    if patch.ndim != 3:
        raise ValueError(f"expected a 3D TIFF, got {shape}")
    required = max(vv_channel, vh_channel) + 1
    last_possible = required <= patch.shape[-1] <= 4
    first_possible = required <= patch.shape[0] <= 4
    if last_possible and not first_possible:
        channel_last, axes = patch, "YXS"
    elif first_possible and not last_possible:
        channel_last, axes = np.moveaxis(patch, 0, -1), "SYX"
    elif last_possible and first_possible:
        raise ValueError(f"ambiguous channel axis for TIFF shape {shape}")
    else:
        raise ValueError(f"no plausible sample axis in TIFF shape {shape}")
    vv = np.asarray(channel_last[..., vv_channel])
    vh = np.asarray(channel_last[..., vh_channel])
    if vv.shape != vh.shape or vv.ndim != 2:
        raise ValueError(f"invalid VV/VH shapes: {vv.shape}, {vh.shape}")
    if not np.isfinite(vv).all() or not np.isfinite(vh).all():
        raise ValueError("TIFF contains NaN or infinite values")
    return vv, vh, shape, axes


def yolo_line(label: int, coords) -> str:
    coords = tuple(float(value) for value in coords)
    if label not in range(len(CLASS_NAMES)):
        raise ValueError(f"invalid class id: {label}")
    if len(coords) != 4 or not all(0.0 <= value <= 1.0 for value in coords):
        raise ValueError(f"invalid normalized bbox: {coords}")
    if coords[2] <= 0.0 or coords[3] <= 0.0:
        raise ValueError(f"non-positive bbox: {coords}")
    return f"{label} " + " ".join(f"{value:.6f}" for value in coords)
