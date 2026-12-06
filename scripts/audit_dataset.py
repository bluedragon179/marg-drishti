"""Audit YOLO dataset integrity, pairing, bounding boxes, and class distribution."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
DATASET_DIR = Path(__file__).resolve().parent.parent / "datasets" / "indian_signs"


@dataclass
class SplitAudit:
    """Audit metrics collected for a single dataset split."""

    name: str
    image_count: int = 0
    label_count: int = 0
    empty_labels: int = 0
    duplicate_stems: list[str] = field(default_factory=list)
    missing_labels: list[str] = field(default_factory=list)
    orphan_labels: list[str] = field(default_factory=list)
    malformed_lines: list[str] = field(default_factory=list)
    invalid_classes: list[str] = field(default_factory=list)
    out_of_bounds_boxes: list[str] = field(default_factory=list)
    non_positive_dims: list[str] = field(default_factory=list)
    clipped_corners: list[str] = field(default_factory=list)
    class_counts: Counter[int] = field(default_factory=Counter)


def parse_data_yaml(yaml_path: Path) -> tuple[dict[str, Path], int, list[str]]:
    """Parse split paths, class count, and class names from data.yaml."""
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Missing data.yaml at {yaml_path}")

    raw_values: dict[str, str] = {}
    for raw_line in yaml_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if value:
            raw_values[key] = value

    base_dir = yaml_path.parent
    if "path" in raw_values:
        configured_path = Path(raw_values["path"].strip("'\""))
        base_dir = configured_path if configured_path.is_absolute() else (yaml_path.parent / configured_path).resolve()

    split_image_dirs: dict[str, Path] = {}
    for split in SPLITS:
        if split not in raw_values:
            raise ValueError(f"Missing '{split}' key in {yaml_path}")
        rel_or_abs = Path(raw_values[split].strip("'\""))
        split_image_dirs[split] = (
            rel_or_abs if rel_or_abs.is_absolute() else (base_dir / rel_or_abs).resolve()
        )

    nc = int(raw_values["nc"])
    names = ast.literal_eval(raw_values["names"])
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("Expected 'names' in data.yaml to be a list of strings")

    return split_image_dirs, nc, names


def derive_labels_dir(images_dir: Path) -> Path:
    """Resolve the YOLO labels directory corresponding to an images directory."""
    if images_dir.name == "images":
        return images_dir.parent / "labels"
    return images_dir.parent / "labels"


def audit_split(split_name: str, images_dir: Path, num_classes: int) -> SplitAudit:
    """Check 1:1 image/label pairing, validate bboxes, and count class instances."""
    result = SplitAudit(name=split_name)
    labels_dir = derive_labels_dir(images_dir)

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing images directory for '{split_name}': {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Missing labels directory for '{split_name}': {labels_dir}")

    image_stems: dict[str, Path] = {}
    for path in sorted(images_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            result.image_count += 1
            if path.stem in image_stems:
                result.duplicate_stems.append(path.name)
            else:
                image_stems[path.stem] = path

    label_stems: dict[str, Path] = {}
    for path in sorted(labels_dir.iterdir()):
        if path.is_file() and path.suffix.lower() == ".txt":
            result.label_count += 1
            label_stems[path.stem] = path

    image_keys = set(image_stems)
    label_keys = set(label_stems)
    result.missing_labels = sorted(image_keys - label_keys)
    result.orphan_labels = sorted(label_keys - image_keys)

    for stem in sorted(label_keys):
        label_path = label_stems[stem]
        lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            result.empty_labels += 1
            continue

        for line_no, line in enumerate(lines, start=1):
            parts = line.split()
            loc = f"{label_path.name}:{line_no}"
            if len(parts) != 5:
                result.malformed_lines.append(f"{loc} (expected 5 fields, got {len(parts)})")
                continue

            try:
                class_id = int(parts[0])
                xc, yc, w, h = (float(x) for x in parts[1:])
            except ValueError:
                result.malformed_lines.append(f"{loc} (non-numeric value)")
                continue

            if not (0 <= class_id < num_classes):
                result.invalid_classes.append(f"{loc} (class_id={class_id})")
                continue

            coords = (xc, yc, w, h)
            if any(not math.isfinite(v) or v < 0.0 or v > 1.0 for v in coords):
                result.out_of_bounds_boxes.append(f"{loc} ({coords})")
            if w <= 0.0 or h <= 0.0:
                result.non_positive_dims.append(f"{loc} (w={w}, h={h})")

            eps = 1e-6
            if (
                xc - w / 2.0 < -eps
                or xc + w / 2.0 > 1.0 + eps
                or yc - h / 2.0 < -eps
                or yc + h / 2.0 > 1.0 + eps
            ):
                result.clipped_corners.append(f"{loc} ({coords})")

            result.class_counts[class_id] += 1

    return result


def print_split_summary(audit: SplitAudit) -> bool:
    """Print pairing and bounding-box audit summary for one split; return True if clean."""
    pairing_ok = (
        not audit.duplicate_stems
        and not audit.missing_labels
        and not audit.orphan_labels
        and audit.image_count == audit.label_count
    )
    boxes_ok = (
        not audit.malformed_lines
        and not audit.invalid_classes
        and not audit.out_of_bounds_boxes
        and not audit.non_positive_dims
    )

    total_instances = sum(audit.class_counts.values())
    print(f"[{audit.name.upper()}]")
    print(
        f"  Images: {audit.image_count} | Labels: {audit.label_count} | "
        f"Empty labels: {audit.empty_labels} | Instances: {total_instances}"
    )
    print(f"  1:1 Pairing : {'PASS' if pairing_ok else 'FAIL'}")
    if audit.duplicate_stems:
        print(f"    - Duplicate image stems ({len(audit.duplicate_stems)}): {audit.duplicate_stems[:5]}")
    if audit.missing_labels:
        print(f"    - Images missing labels ({len(audit.missing_labels)}): {audit.missing_labels[:5]}")
    if audit.orphan_labels:
        print(f"    - Orphan labels ({len(audit.orphan_labels)}): {audit.orphan_labels[:5]}")

    print(f"  BBox [0, 1] : {'PASS' if boxes_ok else 'FAIL'}")
    if audit.malformed_lines:
        print(f"    - Malformed lines ({len(audit.malformed_lines)}): {audit.malformed_lines[:5]}")
    if audit.invalid_classes:
        print(f"    - Invalid class IDs ({len(audit.invalid_classes)}): {audit.invalid_classes[:5]}")
    if audit.out_of_bounds_boxes:
        print(f"    - Out of [0, 1] coords ({len(audit.out_of_bounds_boxes)}): {audit.out_of_bounds_boxes[:5]}")
    if audit.non_positive_dims:
        print(f"    - Non-positive width/height ({len(audit.non_positive_dims)}): {audit.non_positive_dims[:5]}")
    if audit.clipped_corners:
        print(
            f"    - Note: {len(audit.clipped_corners)} boxes have corners slightly outside [0, 1] "
            f"(e.g. {audit.clipped_corners[0]})"
        )

    return pairing_ok and boxes_ok


def print_class_table(names: list[str], audits: dict[str, SplitAudit]) -> None:
    """Print a formatted table of instance counts per class across all splits."""
    name_width = max(len("Class Name"), *(len(n) for n in names))
    header = f"{'ID':>4}  {'Class Name':<{name_width}}  {'Train':>7}  {'Val':>7}  {'Test':>7}  {'Total':>7}"
    divider = "-" * len(header)

    print("\nInstance Counts Per Class")
    print(divider)
    print(header)
    print(divider)

    totals = {"train": 0, "val": 0, "test": 0}
    zero_classes: list[str] = []

    for idx, class_name in enumerate(names):
        tr = audits["train"].class_counts[idx]
        va = audits["val"].class_counts[idx]
        te = audits["test"].class_counts[idx]
        row_total = tr + va + te
        totals["train"] += tr
        totals["val"] += va
        totals["test"] += te
        if row_total == 0:
            zero_classes.append(class_name)
        print(f"{idx:>4}  {class_name:<{name_width}}  {tr:>7}  {va:>7}  {te:>7}  {row_total:>7}")

    grand_total = sum(totals.values())
    print(divider)
    print(
        f"{'':>4}  {'TOTAL':<{name_width}}  {totals['train']:>7}  "
        f"{totals['val']:>7}  {totals['test']:>7}  {grand_total:>7}"
    )
    if zero_classes:
        print(f"\nClasses with 0 instances ({len(zero_classes)}): {', '.join(zero_classes)}")


def main() -> int:
    yaml_path = DATASET_DIR / "data.yaml"
    split_dirs, nc, names = parse_data_yaml(yaml_path)

    print(f"Dataset YAML: {yaml_path}")
    print(f"Declared classes (nc={nc}, len(names)={len(names)})")
    if nc != len(names):
        print(f"ERROR: nc ({nc}) != len(names) ({len(names)})")
        return 1

    print()
    audits: dict[str, SplitAudit] = {}
    all_clean = True
    for split in SPLITS:
        audit = audit_split(split, split_dirs[split], len(names))
        audits[split] = audit
        if not print_split_summary(audit):
            all_clean = False

    print_class_table(names, audits)
    print(f"\nOverall audit status: {'PASS' if all_clean else 'FAIL'}")
    return 0 if all_clean else 1


if __name__ == "__main__":
    sys.exit(main())
