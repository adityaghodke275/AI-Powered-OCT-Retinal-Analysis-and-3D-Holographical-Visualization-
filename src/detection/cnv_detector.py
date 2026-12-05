"""CNV-associated OCT candidate detector (classical image-processing baseline).

Detects and visualizes:
  * IRF-like dark intraretinal spaces (cyan)
  * SRF-like dark subretinal spaces (blue)
  * Hyperreflective tissue candidates (orange)

Requires a Stage-1 NPZ containing `ilm` and `rpe` arrays.
This is an experimental candidate detector, not a clinically validated model.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import ndimage as ndi


def load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return image


def load_boundaries(path: Path, h: int, w: int):
    if not path.exists():
        raise FileNotFoundError(f"Stage-1 archive missing: {path}. Run outer_boundary_detector.py first.")
    with np.load(path, allow_pickle=True) as data:
        ilm = next((np.asarray(data[k]).squeeze() for k in ("ilm", "ILM", "upper_boundary", "upper") if k in data), None)
        rpe = next((np.asarray(data[k]).squeeze() for k in ("rpe", "RPE", "lower_boundary", "lower") if k in data), None)
    if ilm is None or rpe is None:
        raise KeyError("NPZ must contain `ilm` and `rpe` arrays.")
    ilm, rpe = np.asarray(ilm, np.float32).ravel(), np.asarray(rpe, np.float32).ravel()
    if len(ilm) != w:
        ilm = np.interp(np.linspace(0, 1, w), np.linspace(0, 1, len(ilm)), ilm)
    if len(rpe) != w:
        rpe = np.interp(np.linspace(0, 1, w), np.linspace(0, 1, len(rpe)), rpe)
    ilm = np.clip(ndi.median_filter(ilm, size=7), 0, h - 1)
    rpe = np.clip(ndi.median_filter(rpe, size=7), 0, h - 1)
    return ilm, rpe


def normalize(image: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(image, [1, 99.5])
    scaled = np.clip((image.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=1.7, tileGridSize=(8, 8)).apply(scaled)


def anatomy_masks(h: int, w: int, ilm: np.ndarray, rpe: np.ndarray):
    y = np.arange(h, dtype=np.float32)[:, None]
    top, bottom = ilm[None, :], rpe[None, :]
    thick = np.maximum(bottom - top, 12)
    # Avoid the brightest boundary bands themselves.
    irf_band = (y >= top + 0.12 * thick) & (y <= bottom - 0.12 * thick)
    # Approximate subretinal interval immediately above RPE. ILM/RPE alone cannot
    # identify the true photoreceptor/RPE sublayers, so this is deliberately broad.
    srf_band = (y >= bottom - 0.30 * thick) & (y <= bottom - 0.025 * thick)
    # Candidate hyperreflective tissue in outer retina, excluding a narrow RPE edge.
    tissue_band = (y >= bottom - 0.42 * thick) & (y <= bottom - 0.08 * thick)
    return irf_band, srf_band, tissue_band


def component_filter(mask: np.ndarray, min_area: int, max_area_fraction: float,
                     min_width: int = 4, min_height: int = 4,
                     max_components: int = 8):
    """Keep plausible compact regions and discard tiny speckle/scan artefacts."""
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    h, w = mask.shape
    candidates = []
    for i in range(1, count):
        x, y, bw, bh, area = map(int, stats[i])
        if area < min_area or area > h * w * max_area_fraction:
            continue
        if bw < min_width or bh < min_height:
            continue
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if aspect > 5.5:
            continue
        comp = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        perimeter = cv2.arcLength(contours[0], True)
        circularity = (4.0 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0
        # Remove thin, fragmented structures; retain rounded/irregular enclosed spaces.
        if circularity < 0.035:
            continue
        candidates.append((area, i, x, y, bw, bh, aspect, centers[i]))
    candidates.sort(key=lambda item: item[0], reverse=True)
    kept = np.zeros(mask.shape, np.uint8)
    records = []
    for area, i, x, y, bw, bh, aspect, center in candidates[:max_components]:
        kept[labels == i] = 1
        records.append({
            "id": len(records) + 1,
            "bbox_xywh": [x, y, bw, bh],
            "area_pixels": area,
            "centroid_xy": [round(float(center[0]), 1), round(float(center[1]), 1)],
            "aspect_ratio": round(float(aspect), 2),
        })
    return kept.astype(bool), records


def dark_candidate(norm: np.ndarray, band: np.ndarray, min_area: int,
                   absolute_limit: int, local_drop: float, max_area: float):
    f = norm.astype(np.float32)
    # Local background adapts to scan brightness and avoids one global threshold.
    local = cv2.GaussianBlur(f, (0, 0), 7.0)
    darkness = local - f
    # Require both local hyporeflectivity and a moderately dark absolute signal.
    raw = band & (f < absolute_limit) & (darkness > local_drop)
    raw = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 7)))
    raw = ndi.binary_fill_holes(raw > 0)
    return component_filter(raw, min_area, max_area, max_components=6)


def bright_tissue_candidate(norm: np.ndarray, band: np.ndarray, min_area: int):
    f = norm.astype(np.float32)
    local = cv2.GaussianBlur(f, (0, 0), 8.0)
    bright = f - local
    raw = band & (f > 165) & (bright > 11.0)
    raw = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5)))
    # Keep compact/irregular tissue blobs; remove long continuous bright bands.
    return component_filter(raw > 0, min_area, 0.06, min_width=5, min_height=4, max_components=4)


def save_mask(path: Path, mask: np.ndarray):
    cv2.imwrite(str(path), mask.astype(np.uint8) * 255)


def draw_contours(ax, mask: np.ndarray, color: str, label: str, min_label_area: int = 25):
    """Draw every retained contour, but place only one label per finding type."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    labelled = False
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 3:
            continue
        pts = contour[:, 0, :]
        ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=2.0,
                label=label if not labelled else None)
        if not labelled and area >= min_label_area:
            moments = cv2.moments(contour)
            if moments["m00"]:
                cx = moments["m10"] / moments["m00"]
                cy = moments["m01"] / moments["m00"]
                ax.text(cx, cy, label, color="white", fontsize=8,
                        ha="center", va="center",
                        bbox={"facecolor": "black", "alpha": 0.72, "pad": 2})
                labelled = True


def make_overlay(gray, ilm, rpe, irf, srf, tissue, path: Path):
    h, w = gray.shape
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.imshow(gray, cmap="gray", vmin=0, vmax=255, origin="upper")
    x = np.arange(w)
    ax.plot(x, ilm, color="#00ff55", linewidth=1.4, label="ILM")
    ax.plot(x, rpe, color="#ff3333", linewidth=1.4, label="RPE")
    draw_contours(ax, irf, "#00e5ff", "Possible IRF")
    draw_contours(ax, srf, "#3685ff", "Possible SRF")
    draw_contours(ax, tissue, "#ff9d00", "Possible CNV-associated tissue")
    ax.set_title("CNV OCT | Candidate lesion boundaries")
    ax.set_xlabel("A-scan / image column (pixels)")
    ax.set_ylabel("Depth (pixels)")
    ax.set_xlim(0, w - 1)
    ax.set_ylim(h - 1, 0)
    ax.legend(loc="upper right", fontsize=8)
    # No grid: it obscures subtle OCT structures and candidate boundaries.
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run(image_path: Path, archive_path: Path, output_dir: Path,
        min_area: int = 28, irf_darkness: int = 105, srf_darkness: int = 112):
    gray = load_image(image_path)
    h, w = gray.shape
    ilm, rpe = load_boundaries(archive_path, h, w)
    norm = normalize(gray)
    irf_band, srf_band, tissue_band = anatomy_masks(h, w, ilm, rpe)

    irf, irf_info = dark_candidate(norm, irf_band, min_area, irf_darkness, 8.0, 0.08)
    srf, srf_info = dark_candidate(norm, srf_band, max(8, min_area // 2), srf_darkness, 6.0, 0.08)
    srf &= ~irf
    tissue, tissue_info = bright_tissue_candidate(norm, tissue_band, max(8, min_area // 2))

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    paths = {
        "overlay": output_dir / f"{stem}_cnv_overlay.png",
        "irf_mask": output_dir / f"{stem}_irf_mask.png",
        "srf_mask": output_dir / f"{stem}_srf_mask.png",
        "tissue_mask": output_dir / f"{stem}_cnv_tissue_mask.png",
        "report": output_dir / f"{stem}_cnv_report.json",
    }
    save_mask(paths["irf_mask"], irf)
    save_mask(paths["srf_mask"], srf)
    save_mask(paths["tissue_mask"], tissue)
    make_overlay(gray, ilm, rpe, irf, srf, tissue, paths["overlay"])

    report: dict[str, Any] = {
        "image": str(image_path), "stage1_archive": str(archive_path),
        "image_shape_hw": [h, w],
        "warning": "Research candidate segmentation only; not a diagnosis or expert-validated lesion mask.",
        "candidate_counts": {"IRF_like": len(irf_info), "SRF_like": len(srf_info), "CNV_associated_hyperreflective_tissue_like": len(tissue_info)},
        "pixel_counts": {"IRF_like": int(irf.sum()), "SRF_like": int(srf.sum()), "CNV_associated_hyperreflective_tissue_like": int(tissue.sum())},
        "regions": {"IRF_like": irf_info, "SRF_like": srf_info, "CNV_associated_hyperreflective_tissue_like": tissue_info},
        "outputs": {k: str(v) for k, v in paths.items()},
    }
    paths["report"].write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nCNV DETECTION COMPLETE (candidate regions)")
    print(f"Image: {image_path}\nStage-1 archive: {archive_path}")
    for name, count in report["candidate_counts"].items():
        print(f"{name:43s}: {count}")
    print("\nOutputs:")
    for name, path in paths.items():
        print(f"{name:12s}: {path}")
    print("\nReview the contours. These are candidates, not ground-truth labels.")
    return report


def main():
    parser = argparse.ArgumentParser(description="CNV-associated OCT candidate detector")
    parser.add_argument("--image", required=True)
    parser.add_argument("--archive", default=None, help="Defaults to outputs/boundaries/<image_stem>_outer.npz")
    parser.add_argument("--output-dir", default="outputs/lesions/CNV")
    parser.add_argument("--min-area", type=int, default=28)
    parser.add_argument("--irf-darkness", type=int, default=105)
    parser.add_argument("--srf-darkness", type=int, default=112)
    args = parser.parse_args()
    image_path = Path(args.image).expanduser().resolve()
    if not image_path.exists():
        parser.error(f"Image not found: {image_path}")
    archive = Path(args.archive).expanduser().resolve() if args.archive else (Path("outputs/boundaries") / f"{image_path.stem}_outer.npz").resolve()
    try:
        run(image_path, archive, Path(args.output_dir), args.min_area, args.irf_darkness, args.srf_darkness)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
