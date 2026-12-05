
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from scipy.ndimage import (
    gaussian_filter1d,
    binary_closing,
    label
)
from scipy.signal import find_peaks, peak_widths


# ============================================================
# CONFIGURATION
# ============================================================

REFERENCE_SIGMA = 30.0
PROFILE_SMOOTHING = 2.0

ELEVATION_THRESHOLD = 3.0
MIN_PEAK_PROMINENCE = 2.0
MIN_REGION_WIDTH = 5
MAX_TIPS = 30

# Join small gaps between nearby candidate pixels.
CLOSING_GAP = 3


# ============================================================
# IMAGE LOADING
# ============================================================

def load_oct_image(image_path):

    image = Image.open(image_path).convert("L")
    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 2:
        raise ValueError("Expected a grayscale OCT image.")

    return image


# ============================================================
# LOAD STAGE 1 RPE BOUNDARY
# ============================================================

def load_rpe_boundary(archive_path, image_width):

    archive_path = Path(archive_path)

    if not archive_path.exists():
        raise FileNotFoundError(
            f"Boundary archive not found: {archive_path}"
        )

    with np.load(archive_path, allow_pickle=True) as data:

        if "rpe" not in data:
            raise KeyError(
                "The archive does not contain an 'rpe' array."
            )

        rpe = np.asarray(data["rpe"], dtype=np.float32).squeeze()

    if rpe.ndim != 1:
        raise ValueError(
            f"Expected a 1D RPE curve, got shape {rpe.shape}."
        )

    if len(rpe) < 2:
        raise ValueError("RPE boundary contains too few points.")

    # Adapt the curve if its width differs from the image width.
    if len(rpe) != image_width:

        old_x = np.linspace(0, image_width - 1, len(rpe))
        new_x = np.arange(image_width)

        rpe = np.interp(new_x, old_x, rpe)

    if not np.all(np.isfinite(rpe)):
        raise ValueError("RPE boundary contains invalid values.")

    return rpe


# ============================================================
# RPE ELEVATION PROFILE
# ============================================================

def calculate_elevation(rpe):

    # Smooth reference represents the broad RPE trend.
    reference = gaussian_filter1d(
        rpe,
        sigma=REFERENCE_SIGMA,
        mode="nearest"
    )

    # Smaller Y means higher in an OCT image.
    # Positive elevation therefore means upward displacement.
    elevation = reference - rpe

    # Remove small pixel-level fluctuations.
    elevation = gaussian_filter1d(
        elevation,
        sigma=PROFILE_SMOOTHING,
        mode="nearest"
    )

    return reference, elevation


# ============================================================
# CANDIDATE REGION DETECTION
# ============================================================

def detect_candidate_regions(elevation):

    candidate_mask = elevation > ELEVATION_THRESHOLD

    # Connect very small gaps in an otherwise continuous elevation.
    structure = np.ones(CLOSING_GAP + 1, dtype=bool)

    candidate_mask = binary_closing(
        candidate_mask,
        structure=structure
    )

    labels, number = label(candidate_mask)

    regions = []

    for region_id in range(1, number + 1):

        positions = np.where(labels == region_id)[0]

        if len(positions) == 0:
            continue

        start = int(positions[0])
        end = int(positions[-1])

        width = end - start + 1

        if width < MIN_REGION_WIDTH:
            continue

        # Find the highest point in this elevation region.
        local_values = elevation[start:end + 1]

        tip_x = start + int(np.argmax(local_values))
        tip_height = float(elevation[tip_x])

        if tip_height <= ELEVATION_THRESHOLD:
            continue

        regions.append({
            "start_x": start,
            "end_x": end,
            "width": width,
            "tip_x": tip_x,
            "tip_elevation": tip_height
        })

    return regions


# ============================================================
# TIP DETECTION
# ============================================================

def detect_tips(elevation, regions):

    tips = []

    for region in regions:

        start = region["start_x"]
        end = region["end_x"]

        # Restrict peak search to this candidate region.
        local_profile = elevation[start:end + 1]

        peaks, properties = find_peaks(
            local_profile,
            prominence=MIN_PEAK_PROMINENCE,
            distance=4
        )

        if len(peaks) == 0:

            # Retain the strongest point in the region.
            peaks = np.array([
                int(np.argmax(local_profile))
            ])

            prominences = np.array([
                float(local_profile[peaks[0]])
            ])

        else:
            prominences = properties["prominences"]

        for peak_index, prominence in zip(peaks, prominences):

            tip_x = start + int(peak_index)

            tips.append({
                "x": tip_x,
                "elevation": float(elevation[tip_x]),
                "prominence": float(prominence)
            })

    # Remove tips that are too close together.
    tips.sort(
        key=lambda item: item["prominence"],
        reverse=True
    )

    selected = []

    for tip in tips:

        if all(
            abs(tip["x"] - existing["x"]) >= 8
            for existing in selected
        ):
            selected.append(tip)

        if len(selected) >= MAX_TIPS:
            break

    return sorted(selected, key=lambda item: item["x"])


# ============================================================
# VISUALIZATION
# ============================================================

def create_overlay(
    image,
    rpe,
    reference,
    elevation,
    regions,
    tips,
    output_path
):

    height, width = image.shape
    x = np.arange(width)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(16, 10),
        gridspec_kw={"height_ratios": [3, 1]}
    )

    ax = axes[0]

    ax.imshow(
        image,
        cmap="gray",
        origin="upper",
        vmin=0,
        vmax=255,
        aspect="auto"
    )

    # Stage 1 RPE boundary.
    ax.plot(
        x,
        rpe,
        color="red",
        linewidth=1.8,
        label="Experimental RPE"
    )

    # Broad reference RPE.
    ax.plot(
        x,
        reference,
        color="yellow",
        linestyle="--",
        linewidth=1.5,
        label="Coarse RPE reference"
    )

    # Mark candidate elevation spans.
    for index, region in enumerate(regions):

        start = region["start_x"]
        end = region["end_x"]

        ax.axvspan(
            start,
            end,
            color="orange",
            alpha=0.20
        )

        ax.plot(
            [start, end],
            [rpe[start], rpe[end]],
            color="orange",
            linewidth=2
        )

    # Mark individual tips.
    if tips:

        tip_x = np.array([
            tip["x"] for tip in tips
        ])

        tip_y = rpe[tip_x]

        ax.scatter(
            tip_x,
            tip_y,
            color="lime",
            edgecolors="black",
            linewidths=0.7,
            s=55,
            zorder=5,
            label="Detected RPE tips"
        )

        for index, tip in enumerate(tips, start=1):

            ax.annotate(
                f"T{index}",
                (tip["x"], rpe[tip["x"]]),
                xytext=(0, -13),
                textcoords="offset points",
                color="lime",
                fontsize=8,
                ha="center"
            )

    ax.set_xlim(0, width - 1)
    ax.set_ylim(height - 1, 0)

    ax.set_title(
        "DRUSEN OCT | RPE Elevation and Tip Detection"
    )

    ax.set_xlabel("A-scan / image column (pixels)")
    ax.set_ylabel("Depth (pixels)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.12)

    # Elevation profile.
    profile_ax = axes[1]

    profile_ax.plot(
        x,
        elevation,
        color="blue",
        linewidth=1.4,
        label="RPE upward deviation"
    )

    profile_ax.axhline(
        ELEVATION_THRESHOLD,
        color="red",
        linestyle="--",
        label=f"Threshold ({ELEVATION_THRESHOLD}px)"
    )

    profile_ax.fill_between(
        x,
        0,
        elevation,
        where=elevation > ELEVATION_THRESHOLD,
        color="orange",
        alpha=0.35,
        label="Candidate elevation"
    )

    if tips:
        profile_ax.scatter(
            [tip["x"] for tip in tips],
            [tip["elevation"] for tip in tips],
            color="lime",
            edgecolors="black",
            s=35,
            zorder=5,
            label="Tips"
        )

    profile_ax.set_xlabel("A-scan / image column (pixels)")
    profile_ax.set_ylabel("Elevation (pixels)")
    profile_ax.set_title("RPE Elevation Profile")
    profile_ax.legend(loc="upper right")
    profile_ax.grid(alpha=0.2)

    plt.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    output_dir,
    image_name,
    rpe,
    reference,
    elevation,
    regions,
    tips
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save numerical curves and tip positions.
    np.savez_compressed(
        output_dir / f"{image_name}_drusen_data.npz",
        rpe=rpe,
        reference=reference,
        elevation=elevation,
        regions=np.array(regions, dtype=object),
        tips=np.array(tips, dtype=object)
    )

    # Save readable JSON.
    result = {
        "image": image_name,
        "candidate_region_count": len(regions),
        "tip_count": len(tips),
        "regions": regions,
        "tips": tips,
        "threshold_pixels": ELEVATION_THRESHOLD,
        "status": "Exploratory candidate detection"
    }

    with open(
        output_dir / f"{image_name}_drusen_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )


# ============================================================
# MAIN DETECTION PIPELINE
# ============================================================

def run_detection(image_path, archive_path, output_root):

    image_path = Path(image_path)
    image_name = image_path.stem

    print("\n" + "=" * 60)
    print("DRUSEN RPE ELEVATION DETECTOR")
    print("=" * 60)

    image = load_oct_image(image_path)

    height, width = image.shape

    print("Image shape:", image.shape)

    rpe = load_rpe_boundary(
        archive_path,
        width
    )

    print("RPE boundary loaded:", rpe.shape)

    reference, elevation = calculate_elevation(rpe)

    regions = detect_candidate_regions(elevation)

    tips = detect_tips(
        elevation,
        regions
    )

    output_dir = Path(output_root) / "DRUSEN"

    overlay_path = (
        output_dir /
        f"{image_name}_drusen_overlay.png"
    )

    create_overlay(
        image,
        rpe,
        reference,
        elevation,
        regions,
        tips,
        overlay_path
    )

    save_results(
        output_dir,
        image_name,
        rpe,
        reference,
        elevation,
        regions,
        tips
    )

    print("\nDETECTION SUMMARY")
    print("-" * 45)

    print("Candidate elevation regions:", len(regions))
    print("Detected RPE tips:", len(tips))

    if tips:

        for index, tip in enumerate(tips, start=1):

            print(
                f"Tip {index}: "
                f"X={tip['x']}, "
                f"elevation={tip['elevation']:.2f}px"
            )

    else:
        print("No prominent RPE elevation tips detected.")

    print("\nSaved overlay:", overlay_path)
    print("Saved results:", output_dir)

    print("\nReview the contours before interpreting them.")
    print("These are candidate RPE elevations, not confirmed drusen.")


# ============================================================
# COMMAND LINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Detect candidate drusen-related RPE elevations."
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the OCT image."
    )

    parser.add_argument(
        "--archive",
        required=True,
        help="Stage 1 outer-boundary NPZ archive."
    )

    parser.add_argument(
        "--output",
        default="outputs/lesions",
        help="Output directory."
    )

    args = parser.parse_args()

    run_detection(
        image_path=args.image,
        archive_path=args.archive,
        output_root=args.output
    )


if __name__ == "__main__":
    main()
