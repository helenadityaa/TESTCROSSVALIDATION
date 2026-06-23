"""Robust CLI entry point for the OpenSARShip2 external-test converter."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolo_exp.bbox_utils import patch_scene_size
from yolo_new_gen import prepare_opensarship2 as converter

_axis_aligned_bbox_local = converter.axis_aligned_bbox_local


def checked_bbox(row, image_shape=None, pad=None):
    width, height = patch_scene_size(row)
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"invalid metadata patch size: width={width}, height={height}")
    return _axis_aligned_bbox_local(row, image_shape=image_shape, pad=pad)


converter.axis_aligned_bbox_local = checked_bbox

if __name__ == "__main__":
    converter.main()
