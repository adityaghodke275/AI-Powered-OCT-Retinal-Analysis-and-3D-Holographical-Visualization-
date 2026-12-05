from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Input and boundary loading
# ---------------------------------------------------------------------------

def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read OCT image: {path}")
    if image.ndim != 2:
        raise ValueError("Expected a single-channel grayscale OCT B-scan.")
    return image


def load_outer(path: Path, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    height, width = shape
    if not path.exists():
        raise FileNotFoundError(
            f"Stage-1 archive not found: {path}\n"
            "Run outer_boundary_detector.py on this exact image first."
        )

    with np.load(path, allow_pickle=True) as data:
        if "ilm" not in data or "rpe" not in data:
            raise KeyError("Stage-1 archive must contain 'ilm' and 'rpe'.")
        ilm = np.asarray(data["ilm"], dtype=np.float32).squeeze()
        rpe = np.asarray(data["rpe"], dtype=np.float32).squeeze()

    if ilm.shape != (width,) or rpe.shape != (width,):
        raise ValueError(
            f"Boundary length mismatch. Expected {width}; "
            f"received ILM={ilm.shape}, RPE={rpe.shape}."
        )
    if not np.all(np.isfinite(ilm)) or not np.all(np.isfinite(rpe)):
        raise ValueError("ILM/RPE contain NaN or infinite values.")

    ilm = np.clip(ilm, 0, height - 1)
    rpe = np.clip(rpe, 0, height - 1)

    if np.any(rpe <= ilm):
        raise ValueError("Invalid boundaries: RPE must be below ILM.")

    thickness = rpe - ilm
    if np.percentile(thickness, 5) < 8:
        raise ValueError(
            "Stage-1 boundaries are too close in part of the image. "
            "Review the outer-boundary overlay before lesion detection."
        )

    return ilm, rpe


def load_internal(
    path: Path, width: int, height: int
) -> Optional[np.ndarray]:
    if not path.exists():
        return None

    curves = np.asarray(np.load(path), dtype=np.float32)
    if curves.ndim != 2:
        raise ValueError("Internal-boundary file must be a 2D array.")
    if curves.shape == (width, 11):
        curves = curves.T
    if curves.shape[1] != width:
        raise ValueError(
            f"Internal-boundary width mismatch: got {curves.shape}, "
            f"expected second dimension {width}."
        )
    return np.clip(curves, 0, height - 1)


# ---------------------------------------------------------------------------
# Anatomical masks and swelling-guided ROI
# ---------------------------------------------------------------------------

def make_retinal_mask(
    shape: tuple[int, int],
    ilm: np.ndarray,
    rpe: np.ndarray,
    margin: int = 2,
) -> np.ndarray:
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)

    for x in range(width):
        top = int(np.ceil(ilm[x] + margin))
        bottom = int(np.floor(rpe[x] - margin))
        top = int(np.clip(top, 0, height - 1))
        bottom = int(np.clip(bottom, 0, height - 1))
        if bottom > top:
            mask[top:bottom + 1, x] = 1

    return mask


def moving_median(values: np.ndarray, window: int) -> np.ndarray:
    window = max(5, int(window))
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.asarray(
        [np.median(padded[i:i + window]) for i in range(len(values))],
        dtype=np.float32,
    )


def contiguous_segments(binary: np.ndarray) -> list[tuple[int, int]]:
    ids = np.flatnonzero(binary)
    if ids.size == 0:
        return []
    segments = []
    start = previous = int(ids[0])
    for value in ids[1:]:
        value = int(value)
        if value > previous + 1:
            segments.append((start, previous))
            start = value
        previous = value
    segments.append((start, previous))
    return segments


def make_search_roi(
    shape: tuple[int, int],
    ilm: np.ndarray,
    rpe: np.ndarray,
    retinal_mask: np.ndarray,
    swelling_threshold: float = 7.0,
    depth_top: float = 0.08,
    depth_bottom: float = 0.90,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Estimate a horizontal search window from retinal thickness elevation.

    If no meaningful swelling segment is found, use the complete valid retinal
    mask instead of inventing a narrow ROI around a noisy maximum.
    """
    height, width = shape
    thickness = np.maximum(rpe - ilm, 1.0)
    baseline = moving_median(thickness, max(31, width // 7))
    swelling = thickness - baseline

    selected = swelling >= float(swelling_threshold)
    gap_kernel = max(9, (width // 35) | 1)
    selected = cv2.morphologyEx(
        selected.astype(np.uint8)[None, :],
        cv2.MORPH_CLOSE,
        np.ones((1, gap_kernel), dtype=np.uint8),
    )[0].astype(bool)

    segments = contiguous_segments(selected)
    min_width = max(12, int(width * 0.18))

    # Require a segment of reasonable width and positive thickness evidence.
    valid_segments = [
        (a, b) for a, b in segments
        if (b - a + 1) >= max(6, int(width * 0.04))
        and float(np.max(swelling[a:b + 1])) >= swelling_threshold
    ]

    if valid_segments:
        x0, x1 = max(
            valid_segments,
            key=lambda s: (
                (s[1] - s[0] + 1)
                * max(0.0, float(np.max(swelling[s[0]:s[1] + 1])))
            ),
        )
        if x1 - x0 + 1 < min_width:
            centre = (x0 + x1) // 2
            x0 = centre - min_width // 2
            x1 = centre + min_width // 2
        margin = max(8, int(width * 0.045))
        x0 = max(0, x0 - margin)
        x1 = min(width - 1, x1 + margin)
        roi_mode = "swelling_guided"
    else:
        # Safe fallback: don't miss cysts merely because swelling is subtle.
        x0, x1 = 0, width - 1
        roi_mode = "full_retinal_fallback"

    roi = np.zeros((height, width), dtype=np.uint8)
    for x in range(x0, x1 + 1):
        local_thickness = max(float(rpe[x] - ilm[x]), 1.0)
        y0 = int(round(ilm[x] + depth_top * local_thickness))
        y1 = int(round(ilm[x] + depth_bottom * local_thickness))
        y0 = int(np.clip(y0, 0, height - 1))
        y1 = int(np.clip(y1, 0, height - 1))
        if y1 > y0:
            roi[y0:y1 + 1, x] = 1

    roi = cv2.bitwise_and(roi, retinal_mask)
    columns = np.zeros(width, dtype=bool)
    columns[x0:x1 + 1] = True
    return roi, swelling, columns, roi_mode


# ---------------------------------------------------------------------------
# Candidate segmentation
# ---------------------------------------------------------------------------

def component_solidity(component: np.ndarray) -> float:
    ys, xs = np.where(component > 0)
    if len(xs) < 3:
        return 0.0
    points = np.column_stack((xs, ys)).astype(np.int32)
    hull = cv2.convexHull(points)
    hull_area = float(cv2.contourArea(hull))
    pixel_area = float(np.count_nonzero(component))
    return pixel_area / hull_area if hull_area > 0 else 0.0


def component_circularity(component: np.ndarray, area: int) -> float:
    contours, _ = cv2.findContours(
        component.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    perimeter = float(cv2.arcLength(contour, True))
    if perimeter <= 0:
        return 0.0
    return float(4.0 * np.pi * area / (perimeter * perimeter))


def detect_candidates(
    image: np.ndarray,
    roi: np.ndarray,
    min_area: int = 18,
    max_area: int = 2400,
    local_window: int = 31,
    darkness_z: float = 0.48,
    min_contrast: float = 8.0,
    max_aspect: float = 4.0,
    min_solidity: float = 0.24,
    max_candidates: int = 30,
) -> tuple[np.ndarray, list[dict], np.ndarray]:
    """
    Segment candidate dark interiors.

    Compared with a simple dark-pixel threshold, v3 additionally evaluates
    the local bright tissue ring around each component. Long thin streaks are
    penalized, but moderately irregular/elongated cysts are retained.
    """
    height, width = image.shape
    smooth = cv2.GaussianBlur(image, (5, 5), 1.0).astype(np.float32)

    win = max(15, int(local_window) | 1)
    local_mean = cv2.boxFilter(smooth, -1, (win, win), normalize=True)
    local_sq = cv2.boxFilter(smooth * smooth, -1, (win, win), normalize=True)
    local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 1.0))

    darkness = local_mean - smooth
    cutoff = np.maximum(float(min_contrast), float(darkness_z) * local_std)

    roi_values = smooth[roi > 0]
    if roi_values.size < 20:
        return np.zeros((height, width), np.uint8), [], darkness

    # Percentile is computed inside the ROI only, not across the black
    # background outside the retina.
    dark_limit = float(np.percentile(roi_values, 30))
    dark_pixels = (
        (darkness >= cutoff)
        & (smooth <= dark_limit)
        & (roi > 0)
    ).astype(np.uint8)

    # Close small gaps in cyst interiors, then remove isolated speckles.
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(dark_pixels, cv2.MORPH_CLOSE, close_kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel)
    binary[roi == 0] = 0

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    accepted: list[dict] = []
    for component_id in range(1, count):
        x, y, box_w, box_h, area = map(int, stats[component_id])

        if area < min_area or area > max_area:
            continue
        if box_w < 4 or box_h < 4:
            continue

        aspect = max(box_w / float(box_h), box_h / float(box_w))
        if aspect > max_aspect:
            continue

        component = (labels == component_id).astype(np.uint8)
        solidity = component_solidity(component)
        if solidity < min_solidity:
            continue

        inside = component > 0
        expanded = cv2.dilate(
            component,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
        )
        ring = (expanded > 0) & (~inside) & (roi > 0)
        if np.count_nonzero(ring) < 8:
            continue

        interior_mean = float(smooth[inside].mean())
        ring_mean = float(smooth[ring].mean())
        contrast = ring_mean - interior_mean
        if contrast < min_contrast:
            continue

        circularity = component_circularity(component, area)

        # Reject very thin, irregular streaks, but don't require a perfect oval.
        if circularity < 0.055:
            continue

        # A candidate should have dark evidence in its interior, not only
        # along its perimeter.
        interior_darkness = float(darkness[inside].mean())
        if interior_darkness < max(3.0, min_contrast * 0.45):
            continue

        # Components touching the top/bottom edge of the ROI are more likely
        # to be retinal-band artifacts. Retain them only with stronger contrast.
        ys, xs = np.where(inside)
        touches_roi_edge = (
            np.any(roi[np.maximum(ys - 1, 0), xs] == 0)
            or np.any(roi[np.minimum(ys + 1, height - 1), xs] == 0)
        )
        if touches_roi_edge and contrast < (min_contrast * 1.5):
            continue

        cx, cy = centroids[component_id]
        # Score prioritizes contrast and meaningful area; shape contributes
        # gently so irregular cystoid spaces are not automatically discarded.
        shape_factor = 0.65 + 0.35 * min(solidity, 1.0)
        score = contrast * np.sqrt(area) * shape_factor

        accepted.append({
            "component_id": component_id,
            "bbox_xywh": [x, y, box_w, box_h],
            "centroid_xy": [round(float(cx), 2), round(float(cy), 2)],
            "area_pixels": int(area),
            "aspect_ratio": round(float(aspect), 3),
            "solidity": round(float(solidity), 3),
            "circularity": round(float(circularity), 3),
            "mean_intensity": round(interior_mean, 2),
            "surrounding_mean_intensity": round(ring_mean, 2),
            "local_contrast": round(contrast, 2),
            "interior_darkness_response": round(interior_darkness, 2),
            "touches_roi_edge": bool(touches_roi_edge),
            "score": round(float(score), 2),
        })

    accepted.sort(key=lambda item: item["score"], reverse=True)
    accepted = accepted[:max_candidates]

    final_mask = np.zeros((height, width), dtype=np.uint8)
    detections = []
    for number, item in enumerate(accepted, start=1):
        component_id = item.pop("component_id")
        final_mask[labels == component_id] = 1
        item["id"] = number
        item["label"] = "possible_intraretinal_fluid_candidate"
        detections.append(item)

    final_mask[roi == 0] = 0
    return final_mask, detections, darkness


# ---------------------------------------------------------------------------
# Optional provisional layer overlap
# ---------------------------------------------------------------------------

def add_layer_overlap(
    detections: list[dict],
    mask: np.ndarray,
    curves: Optional[np.ndarray],
) -> None:
    if curves is None or curves.shape[0] < 2:
        for item in detections:
            item["overlapping_provisional_regions"] = None
        return

    height, width = mask.shape
    for item in detections:
        x, y, box_w, box_h = item["bbox_xywh"]
        x0, x1 = max(0, x), min(width, x + box_w)
        y0, y1 = max(0, y), min(height, y + box_h)
        local = mask[y0:y1, x0:x1] > 0
        overlaps: dict[str, int] = {}

        for local_x in range(x1 - x0):
            column = x0 + local_x
            ys = np.flatnonzero(local[:, local_x]) + y0
            for band in range(curves.shape[0] - 1):
                count = int(np.count_nonzero(
                    (ys >= curves[band, column])
                    & (ys < curves[band + 1, column])
                ))
                if count:
                    key = str(band + 1)
                    overlaps[key] = overlaps.get(key, 0) + count

        item["provisional_region_pixel_counts"] = overlaps
        item["overlapping_provisional_regions"] = sorted(
            int(key) for key in overlaps
        )


# ---------------------------------------------------------------------------
# Output generation
# ---------------------------------------------------------------------------

def save_results(
    image: np.ndarray,
    image_path: Path,
    output_dir: Path,
    ilm: np.ndarray,
    rpe: np.ndarray,
    roi: np.ndarray,
    mask: np.ndarray,
    detections: list[dict],
    darkness: np.ndarray,
    curves: Optional[np.ndarray],
    swelling: np.ndarray,
    columns: np.ndarray,
    roi_mode: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    height, width = image.shape
    x = np.arange(width)

    overlay_path = output_dir / f"{stem}_dme_detection_overlay.png"
    mask_png_path = output_dir / f"{stem}_dme_fluid_mask.png"
    mask_npy_path = output_dir / f"{stem}_dme_fluid_mask.npy"
    candidate_path = output_dir / f"{stem}_dme_candidate_map.png"
    evidence_path = output_dir / f"{stem}_dme_dark_evidence.png"
    roi_path = output_dir / f"{stem}_dme_roi.png"
    profile_path = output_dir / f"{stem}_dme_swelling_profile.png"
    report_path = output_dir / f"{stem}_dme_detections.json"

    cv2.imwrite(str(mask_png_path), mask * 255)
    np.save(mask_npy_path, mask.astype(np.uint8))

    # Main overlay: cyan is candidate mask, not a confirmed fluid label.
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(image, cmap="gray", vmin=0, vmax=255, origin="upper")
    ax.imshow(np.ma.masked_where(roi == 0, roi), cmap="summer", alpha=0.10)
    ax.imshow(np.ma.masked_where(mask == 0, mask), cmap="cool", alpha=0.58)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for contour in contours:
        if len(contour) >= 3:
            ax.plot(
                contour[:, 0, 0], contour[:, 0, 1],
                color="cyan", linewidth=1.4,
            )
    ax.plot(x, ilm, color="lime", linewidth=1.2, label="ILM")
    ax.plot(x, rpe, color="red", linewidth=1.2, label="RPE")

    if curves is not None:
        for index in range(1, curves.shape[0] - 1):
            ax.plot(
                x, curves[index], color="deepskyblue",
                linewidth=0.45, alpha=0.35,
            )

    for item in detections:
        bx, by, bw, bh = item["bbox_xywh"]
        ax.text(
            bx, max(0, by - 3), f"F{item['id']}",
            color="yellow", fontsize=6,
            bbox={"facecolor": "black", "alpha": 0.55, "pad": 1},
        )

    ax.set_title(
        f"DME OCT | {len(detections)} possible fluid candidates | {roi_mode}"
    )
    ax.set_xlabel("A-scan / image column (pixels)")
    ax.set_ylabel("Depth (pixels)")
    ax.set_xlim(0, width - 1)
    ax.set_ylim(height - 1, 0)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(overlay_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Candidate map.
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.imshow(image, cmap="gray", vmin=0, vmax=255, origin="upper")
    ax.imshow(np.ma.masked_where(mask == 0, mask), cmap="cool", alpha=0.75)
    ax.set_title("DME candidate regions")
    ax.set_xlabel("Image column (pixels)")
    ax.set_ylabel("Depth (pixels)")
    ax.set_ylim(height - 1, 0)
    fig.tight_layout()
    fig.savefig(candidate_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ROI preview.
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.imshow(image, cmap="gray", vmin=0, vmax=255, origin="upper")
    ax.imshow(np.ma.masked_where(roi == 0, roi), cmap="summer", alpha=0.35)
    ax.plot(x, ilm, color="lime", label="ILM")
    ax.plot(x, rpe, color="red", label="RPE")
    ax.set_title(f"DME search ROI ({roi_mode})")
    ax.set_xlim(0, width - 1)
    ax.set_ylim(height - 1, 0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(roi_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Darkness evidence map.
    evidence = np.clip(darkness, 0, 65)
    evidence[roi == 0] = 0
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.imshow(evidence, cmap="inferno", origin="upper")
    ax.set_title("Local hyporeflective evidence inside DME ROI")
    ax.set_xlabel("Image column (pixels)")
    ax.set_ylabel("Depth (pixels)")
    fig.colorbar(ax.images[0], ax=ax, label="Local darkness response")
    fig.tight_layout()
    fig.savefig(evidence_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Thickness profile.
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(x, swelling, color="purple", linewidth=1)
    ax.axhline(0, color="black", linewidth=0.7)
    if np.any(columns):
        ids = np.flatnonzero(columns)
        ax.axvspan(
            int(ids[0]), int(ids[-1]),
            color="gold", alpha=0.25, label="Selected search columns",
        )
    ax.set_title("Retinal thickness deviation from local median")
    ax.set_xlabel("Image column")
    ax.set_ylabel("Thickness deviation (pixels)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(profile_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    report = {
        "image": str(image_path),
        "image_shape": [int(height), int(width)],
        "detector": "DME OCT candidate detector v3",
        "roi_mode": roi_mode,
        "roi_pixels": int(roi.sum()),
        "candidate_pixels": int(mask.sum()),
        "candidate_count": len(detections),
        "selected_roi_x_range": (
            [int(np.flatnonzero(columns)[0]), int(np.flatnonzero(columns)[-1])]
            if np.any(columns) else None
        ),
        "detections": detections,
        "warning": (
            "Experimental candidate segmentation only. These are not "
            "clinically validated fluid labels or a diagnosis. Stage-2 "
            "equal-spaced boundaries, if loaded, are provisional regions."
        ),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nDME OCT INPUT")
    print("-----------------------------------")
    print(f"Image       : {image_path}")
    print(f"Dimensions  : {image.shape}")
    print(f"ROI mode    : {roi_mode}")
    print(f"ROI pixels  : {int(roi.sum())}")

    print("\nDME DETECTOR OUTPUTS")
    print("-----------------------------------")
    print(f"Candidate regions : {len(detections)}")
    print(f"Segmented pixels  : {int(mask.sum())}")
    print(f"overlay           : {overlay_path}")
    print(f"mask_png          : {mask_png_path}")
    print(f"mask_npy          : {mask_npy_path}")
    print(f"candidates        : {candidate_path}")
    print(f"evidence          : {evidence_path}")
    print(f"ROI preview       : {roi_path}")
    print(f"swelling profile  : {profile_path}")
    print(f"report            : {report_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experimental DME OCT cystoid-fluid candidate detector v3."
    )
    parser.add_argument("--image", required=True, help="Input OCT B-scan.")
    parser.add_argument("--archive", default=None, help="Matching Stage-1 NPZ.")
    parser.add_argument(
        "--internal-boundaries", default=None,
        help="Optional Stage-2 11-boundary NPY file.",
    )
    parser.add_argument(
        "--output-dir", default="outputs/lesions/DME",
        help="Output directory.",
    )
    parser.add_argument("--swelling-threshold", type=float, default=7.0)
    parser.add_argument("--roi-depth-start", type=float, default=0.08)
    parser.add_argument("--roi-depth-end", type=float, default=0.90)
    parser.add_argument("--min-area", type=int, default=18)
    parser.add_argument("--max-area", type=int, default=2400)
    parser.add_argument("--local-window", type=int, default=31)
    parser.add_argument("--darkness-z", type=float, default=0.48)
    parser.add_argument("--min-local-contrast", type=float, default=8.0)
    parser.add_argument("--max-aspect-ratio", type=float, default=4.0)
    parser.add_argument("--min-solidity", type=float, default=0.24)
    parser.add_argument("--max-candidates", type=int, default=30)
    args = parser.parse_args()

    if not 0 <= args.roi_depth_start < args.roi_depth_end <= 1:
        parser.error("ROI depth fractions must satisfy 0 <= start < end <= 1.")
    if args.min_area < 1 or args.max_area <= args.min_area:
        parser.error("Area limits must satisfy 1 <= min-area < max-area.")
    if args.max_candidates < 1:
        parser.error("--max-candidates must be at least 1.")

    image_path = Path(args.image).expanduser().resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = read_image(image_path)
    project_root = Path(__file__).resolve().parents[2]

    archive_path = (
        Path(args.archive).expanduser().resolve()
        if args.archive
        else project_root / "outputs" / "boundaries"
             / f"{image_path.stem}_outer.npz"
    )
    ilm, rpe = load_outer(archive_path, image.shape)

    internal_path = (
        Path(args.internal_boundaries).expanduser().resolve()
        if args.internal_boundaries
        else project_root / "outputs" / "boundaries"
             / f"{image_path.stem}_11_equal_boundaries.npy"
    )
    curves = load_internal(internal_path, image.shape[1], image.shape[0])

    retinal = make_retinal_mask(image.shape, ilm, rpe, margin=2)
    roi, swelling, columns, roi_mode = make_search_roi(
        image.shape,
        ilm,
        rpe,
        retinal,
        swelling_threshold=args.swelling_threshold,
        depth_top=args.roi_depth_start,
        depth_bottom=args.roi_depth_end,
    )

    mask, detections, darkness = detect_candidates(
        image,
        roi,
        min_area=args.min_area,
        max_area=args.max_area,
        local_window=args.local_window,
        darkness_z=args.darkness_z,
        min_contrast=args.min_local_contrast,
        max_aspect=args.max_aspect_ratio,
        min_solidity=args.min_solidity,
        max_candidates=args.max_candidates,
    )
    add_layer_overlap(detections, mask, curves)

    print("\nBOUNDARY INPUT")
    print("-----------------------------------")
    print(f"Stage-1 NPZ : {archive_path}")
    print(f"Stage-2     : {'loaded (provisional bands)' if curves is not None else 'not found (optional)'}")

    save_results(
        image=image,
        image_path=image_path,
        output_dir=Path(args.output_dir),
        ilm=ilm,
        rpe=rpe,
        roi=roi,
        mask=mask,
        detections=detections,
        darkness=darkness,
        curves=curves,
        swelling=swelling,
        columns=columns,
        roi_mode=roi_mode,
    )

    print("\nReminder: candidate regions require expert review; this is not clinical validation.")


if __name__ == "__main__":
    main()
