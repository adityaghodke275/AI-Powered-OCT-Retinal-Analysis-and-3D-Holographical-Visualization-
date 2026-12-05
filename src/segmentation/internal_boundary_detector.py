"""
OCT Internal Boundary Layering
==============================

Stage 2:
    Load the Stage 1 ILM and RPE curves.
    Generate 9 internal curves by equal interpolation between ILM and RPE.
    Display all 11 boundaries over the original OCT B-scan.
    Save the boundary array and visualization.

This version intentionally uses equal spacing:
    B_i(x) = ILM(x) + (i / 10) * (RPE(x) - ILM(x))

The 11 curves define 10 equally spaced geometric regions at every image
column. The intermediate curves inherit the shape of the ILM and RPE curves.

Important:
    This is geometric layer partitioning, not image-driven anatomical
    segmentation. Internal curves are not independently detected from OCT
    intensity or tissue interfaces.
"""

from pathlib import Path
import argparse

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# 1. Load Stage 1 output
# ---------------------------------------------------------------------

def load_outer_boundaries(archive_path):
    archive_path = Path(archive_path)

    if not archive_path.exists():
        raise FileNotFoundError(
            f"Stage 1 archive not found: {archive_path}"
        )

    with np.load(archive_path, allow_pickle=False) as data:
        required = {"ilm", "rpe", "image_path", "image_shape"}
        missing = required.difference(data.files)

        if missing:
            raise KeyError(
                f"Archive is missing required fields: {sorted(missing)}"
            )

        ilm = np.asarray(data["ilm"], dtype=np.float32)
        rpe = np.asarray(data["rpe"], dtype=np.float32)
        image_path = str(data["image_path"].item())
        expected_shape = tuple(
            np.asarray(data["image_shape"], dtype=int).tolist()
        )

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(
            f"Could not read original OCT image: {image_path}"
        )

    if image.shape != expected_shape:
        raise ValueError(
            f"Image shape mismatch. Archive: {expected_shape}, "
            f"actual image: {image.shape}"
        )

    height, width = image.shape

    if ilm.shape != (width,) or rpe.shape != (width,):
        raise ValueError(
            "ILM and RPE must each contain exactly one y-coordinate "
            "for every image column."
        )

    if not np.all(np.isfinite(ilm)) or not np.all(np.isfinite(rpe)):
        raise ValueError("ILM or RPE contains NaN/Inf values.")

    if np.any(ilm < 0) or np.any(rpe >= height):
        raise ValueError(
            "ILM/RPE coordinates fall outside the image."
        )

    if np.any(rpe <= ilm):
        bad_columns = np.where(rpe <= ilm)[0]
        raise ValueError(
            "ILM and RPE cross or overlap at image columns "
            f"{bad_columns[:10].tolist()}."
        )

    print("\nSTAGE 1 DATA LOADED")
    print("-----------------------------------")
    print(f"Image path       : {image_path}")
    print(f"Image dimensions : {image.shape}")
    print(f"ILM points       : {len(ilm)}")
    print(f"RPE points       : {len(rpe)}")
    print(f"ILM range        : {ilm.min():.2f} - {ilm.max():.2f}")
    print(f"RPE range        : {rpe.min():.2f} - {rpe.max():.2f}")

    return image, ilm, rpe, image_path


# ---------------------------------------------------------------------
# 2. Generate equally spaced internal boundaries
# ---------------------------------------------------------------------

def generate_equal_boundaries(ilm, rpe, number_of_internal=9):
    """
    Create 11 ordered curves:
        B1  = ILM
        B2-B10 = 9 equally interpolated internal curves
        B11 = RPE

    Equal spacing is enforced independently at every image column.
    Therefore, each of the 10 regions has the same vertical thickness
    at a given x-coordinate.

    The curves follow the local shape of ILM and RPE because interpolation
    is performed column by column between the two outer curves.
    """
    ilm = np.asarray(ilm, dtype=np.float32)
    rpe = np.asarray(rpe, dtype=np.float32)

    if ilm.ndim != 1 or rpe.ndim != 1 or ilm.shape != rpe.shape:
        raise ValueError("ILM and RPE must be 1D arrays of equal length.")

    if number_of_internal < 1:
        raise ValueError("At least one internal boundary is required.")

    if np.any(rpe <= ilm):
        raise ValueError("RPE must remain below ILM at every column.")

    number_of_total_boundaries = number_of_internal + 2

    # Fractions 0.0 and 1.0 reproduce ILM and RPE exactly.
    fractions = np.linspace(
        0.0,
        1.0,
        number_of_total_boundaries,
        dtype=np.float32
    )

    # Shape: (number_of_total_boundaries, image_width)
    boundaries = np.stack(
        [
            ilm + fraction * (rpe - ilm)
            for fraction in fractions
        ],
        axis=0
    ).astype(np.float32)

    # Explicitly preserve the original Stage 1 outer curves.
    boundaries[0] = ilm
    boundaries[-1] = rpe

    return boundaries


# ---------------------------------------------------------------------
# 3. Validate equal spacing and boundary ordering
# ---------------------------------------------------------------------

def validate_boundaries(boundaries, ilm, rpe, tolerance=1e-3):
    boundaries = np.asarray(boundaries, dtype=np.float32)

    expected_shape = (11, len(ilm))
    if boundaries.shape != expected_shape:
        raise ValueError(
            f"Expected boundary array shape {expected_shape}, "
            f"received {boundaries.shape}."
        )

    if not np.allclose(boundaries[0], ilm, atol=tolerance):
        raise ValueError("First boundary does not match the ILM curve.")

    if not np.allclose(boundaries[-1], rpe, atol=tolerance):
        raise ValueError("Last boundary does not match the RPE curve.")

    gaps = np.diff(boundaries, axis=0)

    if np.any(gaps <= 0):
        raise ValueError("Boundary curves cross or overlap.")

    # Since the interpolation fractions are evenly spaced, the 10 gaps
    # at any given x-coordinate should be equal (within float tolerance).
    gap_difference = np.max(
        np.abs(gaps - gaps[0:1, :])
    )

    if gap_difference > 1e-3:
        raise ValueError(
            "Equal-spacing validation failed. "
            f"Maximum gap difference: {gap_difference:.6f} pixels."
        )

    return gaps


# ---------------------------------------------------------------------
# 4. Visualize all 11 boundaries over the OCT image
# ---------------------------------------------------------------------

def visualize_all_boundaries(
    image,
    boundaries,
    output_path,
    show_plot=False
):
    height, width = image.shape
    x = np.arange(width)

    names = [
        "B1 - ILM",
        "B2 - Internal 1",
        "B3 - Internal 2",
        "B4 - Internal 3",
        "B5 - Internal 4",
        "B6 - Internal 5",
        "B7 - Internal 6",
        "B8 - Internal 7",
        "B9 - Internal 8",
        "B10 - Internal 9",
        "B11 - RPE"
    ]

    colors = plt.cm.turbo(
        np.linspace(0.02, 0.98, len(boundaries))
    )

    fig, ax = plt.subplots(figsize=(16, 8))

    ax.imshow(
        image,
        cmap="gray",
        aspect="auto",
        origin="upper",
        interpolation="nearest"
    )

    for index, (curve, color, name) in enumerate(
        zip(boundaries, colors, names)
    ):
        ax.plot(
            x,
            curve,
            color=color,
            linewidth=1.35,
            label=name,
            antialiased=True
        )

    top = max(0, int(np.floor(np.min(boundaries[0]))) - 12)
    bottom = min(
        height - 1,
        int(np.ceil(np.max(boundaries[-1]))) + 12
    )

    ax.set_xlim(0, width - 1)
    ax.set_ylim(bottom, top)
    ax.set_xlabel("A-scan / image column (pixels)")
    ax.set_ylabel("Depth (pixels)")
    ax.set_title("OCT B-scan with 11 Equally Spaced Boundaries")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=8,
        frameon=True
    )

    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_path,
        dpi=260,
        bbox_inches="tight"
    )

    if show_plot:
        plt.show()

    plt.close(fig)
    print(f"Boundary visualization saved: {output_path}")


# ---------------------------------------------------------------------
# 5. Save boundary array
# ---------------------------------------------------------------------

def save_boundary_array(boundaries, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(output_path, boundaries)

    print(f"Boundary array saved: {output_path}")


# ---------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create 9 equally spaced internal OCT boundaries "
            "between Stage 1 ILM and RPE."
        )
    )

    parser.add_argument(
        "--archive",
        required=True,
        help="Path to the Stage 1 *_outer.npz archive."
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot after saving it."
    )

    args = parser.parse_args()

    # Load original OCT image and Stage 1 outer boundaries.
    image, ilm, rpe, image_path = load_outer_boundaries(
        args.archive
    )

    stem = Path(image_path).stem

    figure_dir = Path("outputs/figures")
    boundary_dir = Path("outputs/boundaries")

    figure_dir.mkdir(parents=True, exist_ok=True)
    boundary_dir.mkdir(parents=True, exist_ok=True)

    # Generate 11 curves: ILM + 9 internal + RPE.
    boundaries = generate_equal_boundaries(
        ilm,
        rpe,
        number_of_internal=9
    )

    # Validate ordering and equal spacing.
    gaps = validate_boundaries(boundaries, ilm, rpe)

    # Save overlay visualization.
    visualization_path = (
        figure_dir / f"{stem}_11_equal_boundaries.png"
    )

    visualize_all_boundaries(
        image,
        boundaries,
        visualization_path,
        show_plot=args.show
    )

    # Save numerical boundary coordinates.
    array_path = (
        boundary_dir / f"{stem}_11_equal_boundaries.npy"
    )

    save_boundary_array(boundaries, array_path)

    # Report metrics.
    print("\nEQUAL-SPACING VALIDATION")
    print("-----------------------------------")
    print("Total boundaries          :", boundaries.shape[0])
    print("Internal boundaries       :", boundaries.shape[0] - 2)
    print("Geometric regions         :", boundaries.shape[0] - 1)
    print("Image columns             :", boundaries.shape[1])
    print("All curves within ILM-RPE : PASS")
    print("No boundary crossings     : PASS")
    print("Equal spacing             : PASS")
    print(
        "Minimum region thickness : "
        f"{gaps.min():.2f} pixels"
    )
    print(
        "Maximum region thickness : "
        f"{gaps.max():.2f} pixels"
    )
    print(
        "Mean region thickness    : "
        f"{gaps.mean():.2f} pixels"
    )
    print(
        "Maximum gap variation at same column : "
        f"{np.max(np.abs(gaps - gaps[0:1, :])):.6f} pixels"
    )

    print("\nStage 2 equal geometric layering completed.")
    print(
        "Note: internal curves are equally interpolated between ILM "
        "and RPE; they are not independently detected anatomical interfaces."
    )


if __name__ == "__main__":
    main()
