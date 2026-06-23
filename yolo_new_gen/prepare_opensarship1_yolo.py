"""Prepare OpenSARShip1 PATCH_CAL as a strictly separate YOLO external test set."""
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

SOURCE_ROOT = (PROJECT_ROOT / "opensarship1").resolve()
METADATA = SOURCE_ROOT / "metadata.csv"
IMAGE_DIR = SOURCE_ROOT / "PATCH_CAL"
OUTPUT_DIR = (PROJECT_ROOT / "opensarship1_external_test_yolo").resolve()
REQUIRED = [
    "scene", "category", "patch_cal", "Center_x", "Center_y", "Head_x", "Head_y",
    "Tail_x", "Tail_y", "UpperLeft_x", "UpperLeft_y", "LowerRight_x", "LowerRight_y",
]


def read_patch(path: Path, vv_channel: int, vh_channel: int):
    patch = np.asarray(tifffile.imread(path))
    shape = tuple(int(v) for v in patch.shape)
    if patch.ndim != 3:
        raise ValueError(f"expected 3D TIFF, got {shape}")
    required = max(vv_channel, vh_channel) + 1
    last = required <= patch.shape[-1] <= 4
    first = required <= patch.shape[0] <= 4
    if last and not first:
        data, axes = patch, "YXS"
    elif first and not last:
        data, axes = np.moveaxis(patch, 0, -1), "SYX"
    else:
        raise ValueError(f"missing or ambiguous channel axis: {shape}")
    vv, vh = np.asarray(data[..., vv_channel]), np.asarray(data[..., vh_channel])
    if vv.ndim != 2 or vv.shape != vh.shape:
        raise ValueError(f"invalid VV/VH shapes: {vv.shape}/{vh.shape}")
    if not np.isfinite(vv).all() or not np.isfinite(vh).all():
        raise ValueError("TIFF contains NaN or infinite values")
    return vv, vh, shape, axes


def make_label(label: int, coords) -> str:
    values = tuple(float(v) for v in coords)
    if label not in range(len(CLASS_NAMES)):
        raise ValueError(f"invalid class id: {label}")
    if len(values) != 4 or not all(0.0 <= v <= 1.0 for v in values):
        raise ValueError(f"invalid normalized bbox: {values}")
    if min(values[2:]) <= 0.0:
        raise ValueError(f"non-positive bbox: {values}")
    return f"{label} " + " ".join(f"{v:.6f}" for v in values)


def write_configs(output: Path, args, source_rows: int, exported_rows: int) -> None:
    root = output.as_posix()
    data = [f'path: "{root}"', "train: test/images", "val: test/images", "test: test/images",
            "", "nc: 3", "names:", "  0: Fishing", "  1: Cargo", "  2: Passenger"]
    (output / "data.yaml").write_text("\n".join(data) + "\n", encoding="utf-8")
    quote = lambda v: "'" + str(v).replace("'", "''") + "'"
    prep = [
        "source_dataset: OpenSARShip1", "source_format: PATCH_CAL",
        f"source_root: {quote(SOURCE_ROOT)}", f"metadata: {quote(METADATA)}",
        f"image_dir: {quote(IMAGE_DIR)}", f"vv_channel: {args.vv_channel}",
        f"vh_channel: {args.vh_channel}", "rgb_mapping: 'R=VV, G=VH, B=mean(VV,VH)'",
        "normalization: 'per-channel percentile 1-99 to uint8'", f"imgsz: {args.imgsz}",
        "split: test", "class_mapping: 'Fishing=0, Cargo=1, Passenger=2'",
        "non_target_policy: excluded", f"source_rows: {source_rows}",
        f"exported_rows: {exported_rows}", "isolation: 'OpenSARShip1 only; no OpenSARShip2 path used'",
    ]
    (output / "preprocessing.yaml").write_text("\n".join(prep) + "\n", encoding="utf-8")


def validate(output: Path, manifest, imgsz: int) -> None:
    images = sorted((output / "test/images").glob("*.png"))
    labels = sorted((output / "test/labels").glob("*.txt"))
    if len(images) != len(labels) or len(images) != len(manifest):
        raise RuntimeError(f"count mismatch: images={len(images)}, labels={len(labels)}, manifest={len(manifest)}")
    if {p.stem for p in images} != {p.stem for p in labels}:
        raise RuntimeError("image/label names do not match")
    if any(row["source_dataset"] != "OpenSARShip1" for row in manifest):
        raise RuntimeError("dataset identity contamination in manifest")
    if any(Path(row["source_path"]).parent.resolve() != IMAGE_DIR for row in manifest):
        raise RuntimeError("manifest contains a source outside OpenSARShip1/PATCH_CAL")
    for image in images:
        with Image.open(image) as im:
            if im.mode != "RGB" or im.size != (imgsz, imgsz):
                raise RuntimeError(f"invalid image: {image}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--vv-channel", type=int, default=1)
    parser.add_argument("--vh-channel", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=192)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not METADATA.is_file() or not IMAGE_DIR.is_dir():
        raise FileNotFoundError("OpenSARShip1 metadata.csv or PATCH_CAL directory is missing")
    if output in {PROJECT_ROOT.resolve(), SOURCE_ROOT, IMAGE_DIR} or "opensarship2" in str(output).lower():
        raise ValueError(f"unsafe or mixed output path: {output}")
    if args.imgsz <= 0 or min(args.vv_channel, args.vh_channel) < 0 or args.vv_channel == args.vh_channel:
        raise ValueError("invalid image size or channel indices")
    df = pd.read_csv(METADATA)
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise KeyError("metadata columns missing: " + ", ".join(missing))

    test = output / "test"
    if test.exists() and any(test.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"output exists: {test}; use --overwrite")
        shutil.rmtree(test)
    images_dir, labels_dir = test / "images", test / "labels"
    images_dir.mkdir(parents=True, exist_ok=True); labels_dir.mkdir(parents=True, exist_ok=True)
    manifest, seen, counts, skipped = [], set(), Counter(), Counter()
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    print(f"OpenSARShip1 -> isolated YOLO external test: {output}")
    print(f"source locked to: {SOURCE_ROOT}")
    for row_no, (_, row) in enumerate(df.iterrows(), start=2):
        label = map_ship_class(row)
        if label is None:
            skipped["non_target_class"] += 1; continue
        name = str(row["patch_cal"]).strip()
        path = (IMAGE_DIR / name).resolve()
        if path.parent != IMAGE_DIR:
            skipped["unsafe_source_path"] += 1; continue
        key = str(path).lower()
        if key in seen:
            skipped["duplicate_patch"] += 1; continue
        seen.add(key)
        if not path.is_file():
            skipped["missing_patch_file"] += 1; continue
        try:
            vv, vh, shape, axes = read_patch(path, args.vv_channel, args.vh_channel)
            scene_w = abs(float(row["UpperLeft_x"]) - float(row["LowerRight_x"]))
            scene_h = abs(float(row["UpperLeft_y"]) - float(row["LowerRight_y"]))
            if scene_w <= 0.0 or scene_h <= 0.0:
                raise ValueError(f"invalid metadata patch size: {scene_w}x{scene_h}")
            coords = bbox_to_yolo(axis_aligned_bbox_local(row, image_shape=vv.shape), vv.shape)
            label_line = make_label(int(label), coords)
            rgb = dual_pol_to_rgb_uint8(vv, vh)
        except (OSError, ValueError, tifffile.TiffFileError) as error:
            skipped["invalid_patch_or_bbox"] += 1
            print(f"WARNING row {row_no}, {path.name}: {error}"); continue
        out_name = f"{path.stem}_vv_vh_rgb.png"
        Image.fromarray(rgb).resize((args.imgsz, args.imgsz), resampling).save(images_dir / out_name)
        (labels_dir / f"{Path(out_name).stem}.txt").write_text(label_line + "\n", encoding="utf-8")
        counts[int(label)] += 1
        manifest.append({
            "source_dataset": "OpenSARShip1", "split": "test", "scene": str(row["scene"]),
            "category": str(row["category"]), "image_mode": "patch_cal_vv_vh_rgb",
            "image_name": out_name, "source_patch_name": name, "source_path": str(path),
            "source_patch_shape": "x".join(map(str, shape)), "source_axes": axes,
            "vv_channel": args.vv_channel, "vh_channel": args.vh_channel,
            "label": int(label), "class_name": CLASS_NAMES[int(label)], "yolo_bbox": label_line,
        })
    if not manifest:
        raise ValueError("no OpenSARShip1 target samples exported")
    with (output / "external_test_manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest[0])); writer.writeheader(); writer.writerows(manifest)
    write_configs(output, args, len(df), len(manifest))
    validate(output, manifest, args.imgsz)
    print(f"PASS: {len(manifest)} isolated OpenSARShip1 images/labels")
    for class_id, name in enumerate(CLASS_NAMES):
        print(f"  {class_id} {name}: {counts[class_id]}")
    print("Skipped: " + ", ".join(f"{k}={v}" for k, v in sorted(skipped.items())))
    print(f"data.yaml: {output / 'data.yaml'}")


if __name__ == "__main__":
    main()
