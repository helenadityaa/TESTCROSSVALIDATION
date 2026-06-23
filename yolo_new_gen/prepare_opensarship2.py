"""Prepare OpenSARShip2 PATCH_CAL as a YOLO external test-only dataset."""
import argparse, csv, shutil
from collections import Counter
from pathlib import Path

import pandas as pd
import tifffile
from PIL import Image

from labels import CLASS_NAMES, map_ship_class
from yolo_exp.bbox_utils import axis_aligned_bbox_local, bbox_to_yolo, dual_pol_to_rgb_uint8
from yolo_new_gen.prepare_opensarship2_external_test import (
    DEFAULT_IMAGE_DIR, DEFAULT_METADATA, DEFAULT_OUTPUT_DIR, PROJECT_ROOT,
    REQUIRED_COLUMNS, read_polarizations, yolo_line,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    p.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--patch-column", default="patch_cal")
    p.add_argument("--vv-channel", type=int, default=1)
    p.add_argument("--vh-channel", type=int, default=0)
    p.add_argument("--imgsz", type=int, default=192)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    metadata_path, image_dir, output_dir = a.metadata.resolve(), a.image_dir.resolve(), a.output_dir.resolve()
    if not metadata_path.is_file() or not image_dir.is_dir():
        raise FileNotFoundError("OpenSARShip2 metadata.csv or PATCH_CAL was not found")
    if a.imgsz <= 0 or min(a.vv_channel, a.vh_channel) < 0 or a.vv_channel == a.vh_channel:
        raise ValueError("invalid image size or VV/VH channel indices")
    if output_dir in {PROJECT_ROOT.resolve(), image_dir, image_dir.parent}:
        raise ValueError(f"refusing protected output path: {output_dir}")
    df = pd.read_csv(metadata_path)
    missing = [c for c in REQUIRED_COLUMNS + [a.patch_column] if c not in df]
    if missing:
        raise KeyError("metadata columns missing: " + ", ".join(missing))

    test_dir = output_dir / "test"
    if test_dir.exists() and any(test_dir.iterdir()):
        if not a.overwrite:
            raise FileExistsError(f"output exists: {test_dir}; use --overwrite")
        shutil.rmtree(test_dir)
    images_dir, labels_dir = test_dir / "images", test_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True); labels_dir.mkdir(parents=True, exist_ok=True)
    manifest, seen, counts, skipped = [], set(), Counter(), Counter()
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    print(f"OpenSARShip2 -> YOLO external test: {output_dir}")
    print(f"channels {a.vv_channel}=VV, {a.vh_channel}=VH; RGB=VV/VH/mean; imgsz={a.imgsz}")
    for row_no, (_, row) in enumerate(df.iterrows(), 2):
        label = map_ship_class(row)
        if label is None:
            skipped["non_target_class"] += 1; continue
        name = row.get(a.patch_column)
        if pd.isna(name) or not str(name).strip():
            skipped["blank_patch_name"] += 1; continue
        path = (image_dir / str(name)).resolve(); key = str(path).lower()
        if key in seen:
            skipped["duplicate_patch"] += 1; continue
        seen.add(key)
        if not path.is_file():
            skipped["missing_patch_file"] += 1; continue
        try:
            vv, vh, shape, axes = read_polarizations(path, a.vv_channel, a.vh_channel)
            bbox = yolo_line(int(label), bbox_to_yolo(
                axis_aligned_bbox_local(row, image_shape=vv.shape), vv.shape))
            rgb = dual_pol_to_rgb_uint8(vv, vh)
        except (OSError, ValueError, tifffile.TiffFileError) as error:
            skipped["invalid_patch_or_bbox"] += 1
            print(f"WARNING row {row_no}, {path.name}: {error}"); continue
        out_name = f"{Path(str(name)).stem}_vv_vh_rgb.png"
        Image.fromarray(rgb).resize((a.imgsz, a.imgsz), resampling).save(images_dir / out_name)
        (labels_dir / f"{Path(out_name).stem}.txt").write_text(bbox + "\n", encoding="utf-8")
        counts[int(label)] += 1
        manifest.append({"split":"test", "scene":str(row.get("scene", "")),
            "category":str(row["category"]), "image_mode":"patch_cal_vv_vh_rgb",
            "image_name":out_name, "source_patch_name":str(name),
            "source_patch_shape":"x".join(map(str, shape)), "source_axes":axes,
            "vv_channel":a.vv_channel, "vh_channel":a.vh_channel,
            "label":int(label), "class_name":CLASS_NAMES[int(label)], "yolo_bbox":bbox})

    if not manifest: raise ValueError("no target-class samples exported")
    with (output_dir / "external_test_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
    root = output_dir.as_posix()
    lines = [f'path: "{root}"', "train: test/images", "val: test/images", "test: test/images",
             "", "nc: 3", "names:", "  0: Fishing", "  1: Cargo", "  2: Passenger"]
    (output_dir / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = ["source_dataset: OpenSARShip2", "source_format: PATCH_CAL", f"vv_channel: {a.vv_channel}",
             f"vh_channel: {a.vh_channel}", "rgb_mapping: 'R=VV, G=VH, B=mean(VV,VH)'",
             "normalization: 'per-channel percentile 1-99 to uint8'", f"imgsz: {a.imgsz}",
             "split: test", "class_mapping: 'Fishing=0, Cargo=1, Passenger=2'",
             "non_target_policy: excluded", f"source_rows: {len(df)}", f"exported_rows: {len(manifest)}"]
    (output_dir / "preprocessing.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ni, nl = len(list(images_dir.glob("*.png"))), len(list(labels_dir.glob("*.txt")))
    if ni != len(manifest) or nl != ni: raise RuntimeError(f"output count mismatch: {ni}/{nl}/{len(manifest)}")
    print(f"PASS: {ni} images and labels; " + ", ".join(f"{CLASS_NAMES[i]}={counts[i]}" for i in range(3)))
    print("Skipped: " + ", ".join(f"{k}={v}" for k, v in sorted(skipped.items())))
    print(f"data.yaml: {output_dir / 'data.yaml'}")


if __name__ == "__main__": main()
