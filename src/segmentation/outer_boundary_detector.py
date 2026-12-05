
from pathlib import Path
import argparse

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d


# ---------------------------------------------------------
# 1. IMAGE INSPECTION AND PREPROCESSING
# ---------------------------------------------------------

def inspect_image(image):
    if image is None or image.ndim != 2:
        raise ValueError("A valid grayscale OCT image is required.")

    height, width = image.shape

    if height < 64 or width < 64:
        raise ValueError("Image dimensions are too small.")

    print("\nIMAGE INFORMATION")
    print("-" * 45)
    print(f"Width              : {width}")
    print(f"Height             : {height}")
    print(f"Aspect ratio       : {width / height:.3f}")
    print(f"Minimum intensity  : {image.min()}")
    print(f"Maximum intensity  : {image.max()}")
    print(f"Mean intensity     : {image.mean():.2f}")

    return height, width


def preprocess_image(image):
    image_float = image.astype(np.float32) / 255.0

    # Gaussian filtering based on the original NORMAL notebook.
    smoothed = gaussian_filter(
        image_float,
        sigma=(1.2, 0.8)
    )

    return smoothed


# ---------------------------------------------------------
# 2. ADAPTIVE RETINAL TISSUE LOCALIZATION
# ---------------------------------------------------------

def locate_retinal_region(image):
    height, width = image.shape

    smoothed = cv2.GaussianBlur(
        image.astype(np.float32),
        (0, 0),
        sigmaX=2.0,
        sigmaY=2.0
    )

    # Vertical structural gradient
    gradient = np.abs(
        cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3)
    )

    # Calculate row-wise structural and intensity profiles
    intensity_profile = np.mean(smoothed, axis=1)
    gradient_profile = np.mean(gradient, axis=1)

    intensity_profile = gaussian_filter1d(intensity_profile, sigma=5)
    gradient_profile = gaussian_filter1d(gradient_profile, sigma=5)

    # Normalize both profiles
    intensity_norm = (
        intensity_profile - intensity_profile.min()
    ) / (np.ptp(intensity_profile) + 1e-6)

    gradient_norm = (
        gradient_profile - gradient_profile.min()
    ) / (np.ptp(gradient_profile) + 1e-6)

    score = 0.45 * intensity_norm + 0.55 * gradient_norm

    # Search for the strongest continuous retinal-sized region
    window = int(height * 0.35)
    window = max(20, min(window, height - 1))

    start_limit = int(height * 0.10)
    end_limit = int(height * 0.80)

    best_score = -np.inf
    tissue_top = None

    for top in range(start_limit, end_limit):
        bottom = top + window

        if bottom >= height:
            break

        current_score = np.mean(score[top:bottom])

        if current_score > best_score:
            best_score = current_score
            tissue_top = top

    if tissue_top is None:
        raise RuntimeError("Retinal localization failed.")

    tissue_bottom = tissue_top + window

    margin = int(window * 0.20)

    search_top = max(0, tissue_top - margin)
    search_bottom = min(height, tissue_bottom + margin)

    print("\nRETINAL REGION ESTIMATE")
    print("---------------------------------------------")
    print(f"Tissue top          : {tissue_top}")
    print(f"Tissue bottom       : {tissue_bottom}")
    print(f"Estimated thickness : {tissue_bottom - tissue_top}")
    print(f"Localization score  : {best_score:.4f}")
    print(f"Adaptive search     : {search_top} to {search_bottom}")

    return tissue_top, tissue_bottom, search_top, search_bottom


# ---------------------------------------------------------
# 3. CONTINUITY-CONSTRAINED DYNAMIC PROGRAMMING
# ---------------------------------------------------------


def track_boundary(
    score,
    y_start,
    y_end,
    max_step=6,
    smoothness=0.08,
      curvature_penalty=0.15
):
    """
    Track a high-scoring boundary using dynamic programming
    with movement and curvature penalties.
    """

    height, width = score.shape

    y_start = max(0, int(y_start))
    y_end = min(height, int(y_end))

    if y_end - y_start < 3:
        raise ValueError("Boundary search region is too narrow.")

    region_score = np.clip(
        score[y_start:y_end, :], 0, 1
    )

    cost = 1.0 - region_score
    region_height = cost.shape[0]

    offsets = np.arange(-max_step, max_step + 1)

    dp = np.full(
        (region_height, region_height, width),
        np.inf,
        dtype=np.float32
    )

    backtrack = np.zeros(
        (region_height, region_height, width),
        dtype=np.int32
    )

    # First two columns establish the initial direction.
    for y0 in range(region_height):
        for y1 in range(
            max(0, y0 - max_step),
            min(region_height, y0 + max_step + 1)
        ):
            movement = y1 - y0

            dp[y0, y1, 1] = (
                cost[y0, 0]
                + cost[y1, 1]
                + smoothness * movement ** 2
            )

    # Dynamic programming with curvature regularization.
    for x in range(2, width):

        for previous_y in range(region_height):

            for current_y in range(
                max(0, previous_y - max_step),
                min(region_height, previous_y + max_step + 1)
            ):

                movement = current_y - previous_y

                best_cost = np.inf
                best_previous = 0

                for previous_previous_y in range(
                    max(0, previous_y - max_step),
                    min(region_height, previous_y + max_step + 1)
                ):

                    previous_movement = (
                        previous_y - previous_previous_y
                    )

                    curvature = (
                        movement - previous_movement
                    )

                    candidate = (
                        dp[previous_previous_y, previous_y, x - 1]
                        + smoothness * movement ** 2
                        + curvature_penalty * curvature ** 2
                    )

                    if candidate < best_cost:
                        best_cost = candidate
                        best_previous = previous_previous_y

                dp[previous_y, current_y, x] = (
                    best_cost + cost[current_y, x]
                )

                backtrack[previous_y, current_y, x] = best_previous

    # Recover optimal path.
    last_state = np.unravel_index(
        np.argmin(dp[:, :, -1]),
        dp[:, :, -1].shape
    )

    path = np.zeros(width, dtype=np.int32)

    previous_y, current_y = last_state

    path[-1] = current_y
    path[-2] = previous_y

    for x in range(width - 1, 1, -1):
        previous_previous_y = backtrack[
            previous_y, current_y, x
        ]

        path[x - 2] = previous_previous_y

        current_y = previous_y
        previous_y = previous_previous_y

    return path + y_start


# ---------------------------------------------------------
# 4. ILM DETECTION
# ---------------------------------------------------------

def detect_ilm(smoothed, search_top, tissue_top):

    height, width = smoothed.shape

    # 1. Calculate vertical gradient
    vertical_gradient = np.gradient(
        smoothed.astype(np.float32),
        axis=0
    )

    positive_edges = np.maximum(vertical_gradient, 0)

    edge_strength = gaussian_filter(
        positive_edges,
        sigma=(1.0, 1.0)
    )

    # 2. Local contrast enhancement
    local_mean = gaussian_filter(
        smoothed.astype(np.float32),
        sigma=(5.0, 5.0)
    )

    local_contrast = smoothed.astype(np.float32) - local_mean

    # 3. Normalize features
    edge_strength = edge_strength / (
        np.percentile(edge_strength, 99) + 1e-8
    )
    edge_strength = np.clip(edge_strength, 0, 1)

    contrast_strength = np.maximum(local_contrast, 0)
    contrast_strength = contrast_strength / (
        np.percentile(contrast_strength, 99) + 1e-8
    )
    contrast_strength = np.clip(contrast_strength, 0, 1)

    # 4. ILM candidate score
    ilm_score = (
        0.75 * edge_strength +
        0.25 * contrast_strength
    )

    # 5. Restrict search to the upper retinal surface
    upper_start = max(
        0,
        tissue_top - int(height * 0.02)
    )

    upper_end = min(
        height,
        tissue_top + int(height * 0.20)
    )

    # 6. Dynamic programming boundary tracking
    ilm = track_boundary(
        ilm_score,
        upper_start,
        upper_end,
        max_step=max(2, int(height * 0.012)),
        smoothness=0.25
    )

    return ilm


# ---------------------------------------------------------
# 5. RPE DETECTION
# ---------------------------------------------------------


def detect_rpe(smoothed, tissue_bottom, ilm):

    height, width = smoothed.shape

    # Smooth noise while preserving narrow reflective structures.
    bright_band = gaussian_filter(
        smoothed.astype(np.float32),
        sigma=(1.2, 0.8)
    )

    # --------------------------------------------------
    # 1. LOCAL REFLECTIVE BAND RESPONSE
    # --------------------------------------------------

    offset = 4

    above = np.vstack([
        bright_band[:offset, :],
        bright_band[:-offset, :]
    ])

    below = np.vstack([
        bright_band[offset:, :],
        bright_band[-offset:, :]
    ])

    # A true reflective band should be brighter than
    # the tissue immediately above and below it.
    band_response = (
        bright_band - 0.5 * (above + below)
    )

    band_response = np.maximum(band_response, 0)

    # Robust normalization.
    band_scale = np.percentile(band_response, 99)

    band_score = np.clip(
        band_response / (band_scale + 1e-8),
        0,
        1
    )

    # --------------------------------------------------
    # 2. GRADIENT EVIDENCE
    # --------------------------------------------------

    vertical_gradient = np.gradient(
        bright_band,
        axis=0
    )

    positive_edges = np.maximum(
        vertical_gradient, 0
    )

    negative_edges = np.maximum(
        -vertical_gradient, 0
    )

    positive_edges = gaussian_filter(
        positive_edges,
        sigma=(1.0, 0.7)
    )

    negative_edges = gaussian_filter(
        negative_edges,
        sigma=(1.0, 0.7)
    )

    positive_scale = np.percentile(positive_edges, 99)
    negative_scale = np.percentile(negative_edges, 99)

    positive_score = np.clip(
        positive_edges / (positive_scale + 1e-8),
        0,
        1
    )

    negative_score = np.clip(
        negative_edges / (negative_scale + 1e-8),
        0,
        1
    )

    edge_score = (
        0.5 * positive_score +
        0.5 * negative_score
    )

    # --------------------------------------------------
    # 3. COMBINED RPE EVIDENCE
    # --------------------------------------------------

    rpe_score = (
        0.70 * band_score +
        0.30 * edge_score
    )

    # --------------------------------------------------
    # 4. ADAPTIVE SEARCH REGION
    # --------------------------------------------------

    median_ilm = int(np.median(ilm))

    tissue_thickness = max(
        1,
        tissue_bottom - median_ilm
    )

    lower_start = max(
        0,
        median_ilm + int(tissue_thickness * 0.50)
    )

    lower_end = min(
        height,
        tissue_bottom + max(
            8,
            int(tissue_thickness * 0.20)
        )
    )

    if lower_end - lower_start < 3:
        raise RuntimeError(
            "Invalid adaptive RPE search region."
        )

    # --------------------------------------------------
    # 5. CONTINUOUS BOUNDARY TRACKING
    # --------------------------------------------------

    rpe = track_boundary(
        rpe_score,
        lower_start,
        lower_end,
        max_step=max(3, int(height * 0.012)),
        smoothness=0.12
    )

    # Preserve local elevations while removing pixel noise.
    rpe = gaussian_filter1d(
        rpe.astype(np.float32),
        sigma=1.2
    )

    return rpe


# ---------------------------------------------------------
# 6. JOINT ANATOMICAL VALIDATION
# ---------------------------------------------------------

def validate_boundaries(ilm, rpe, image_shape):

    height, width = image_shape

    if len(ilm) != width or len(rpe) != width:
        raise RuntimeError(
            "Boundary width does not match image width."
        )

    if not (
        np.all(np.isfinite(ilm))
        and np.all(np.isfinite(rpe))
    ):
        raise RuntimeError(
            "Non-finite boundary coordinates detected."
        )

    if (
        np.any(ilm < 0)
        or np.any(ilm >= height)
        or np.any(rpe < 0)
        or np.any(rpe >= height)
    ):
        raise RuntimeError(
            "A boundary extends outside the image."
        )

    thickness = rpe - ilm

    if np.any(thickness <= 0):
        raise RuntimeError(
            "ILM and RPE overlap or cross."
        )

    if np.percentile(thickness, 10) < height * 0.04:
        raise RuntimeError(
            "Retinal thickness is implausibly small. "
            "Review the detected boundaries."
        )

    if np.percentile(thickness, 90) > height * 0.65:
        raise RuntimeError(
            "Retinal thickness is implausibly large. "
            "Review the detected boundaries."
        )

    print("\nBOUNDARY VALIDATION")
    print("-" * 45)
    print("Anatomical ordering   : PASS")
    print("Image coordinate range: PASS")
    print("Boundary dimensions   : PASS")
    print(
        f"Minimum thickness     : {thickness.min():.1f} pixels"
    )
    print(
        f"Maximum thickness     : {thickness.max():.1f} pixels"
    )

    return True


# ---------------------------------------------------------
# 7. COMPLETE STAGE 1 PIPELINE
# ---------------------------------------------------------

def detect_outer_boundaries(image):

    inspect_image(image)

    smoothed = preprocess_image(image)

    (
        tissue_top,
        tissue_bottom,
        search_top,
        search_bottom
    ) = locate_retinal_region(image)

    ilm = detect_ilm(
        smoothed,
        search_top,
        tissue_top
    )

    rpe = detect_rpe(
        smoothed,
        tissue_bottom,
        ilm
    )

    validate_boundaries(
        ilm,
        rpe,
        image.shape
    )

    return ilm, rpe


# ---------------------------------------------------------
# 8. VISUALIZATION
# ---------------------------------------------------------


def visualize_boundaries(
    image,
    ilm,
    rpe,
    output_path,
    internal_boundaries=None
):
    visualization = cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2BGR
    )

    width = image.shape[1]

    def draw_boundary(curve, color, thickness=2):
        points = np.column_stack((
            np.arange(width),
            np.round(curve)
        )).astype(np.int32)

        cv2.polylines(
            visualization,
            [points],
            False,
            color,
            thickness,
            lineType=cv2.LINE_AA
        )

    # Outer boundaries
    draw_boundary(ilm, (0, 255, 0), 2)   # Green: ILM
    draw_boundary(rpe, (0, 0, 255), 2)   # Red: RPE

    # Internal boundaries
    if internal_boundaries is not None:

        colors = [
            (255, 165, 0),
            (255, 0, 255),
            (0, 255, 255),
            (255, 255, 0),
            (128, 0, 255),
            (0, 165, 255),
            (255, 100, 100),
            (100, 255, 100),
            (200, 200, 0)
        ]

        for index, boundary in enumerate(internal_boundaries):
            draw_boundary(
                boundary,
                colors[index % len(colors)],
                1
            )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(
        str(output_path),
        visualization
    )

    print(f"\nVisualization saved: {output_path}")




def save_outer_boundaries(image_path, image, ilm, rpe, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / (Path(image_path).stem + "_outer.npz")

    np.savez_compressed(
        output_file,
        ilm=np.asarray(ilm, dtype=np.float32),
        rpe=np.asarray(rpe, dtype=np.float32),
        image_path=str(image_path),
        image_shape=np.asarray(image.shape)
    )

    print(f"Outer boundaries saved: {output_file}")
    return output_file

# ---------------------------------------------------------
# 9. COMMAND LINE ENTRY POINT
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Adaptive OCT ILM and RPE detection."
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Input OCT image path"
    )

    parser.add_argument(
        "--output",
        default="outputs/figures/outer_boundaries.png",
        help="Output visualization path"
    )

    args = parser.parse_args()

    image = cv2.imread(
        args.image,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise FileNotFoundError(args.image)

    ilm, rpe = detect_outer_boundaries(image)

    visualize_boundaries(
        image,
        ilm,
        rpe,
        args.output
    )

    save_outer_boundaries(
        args.image,
        image,
        ilm,
        rpe,
        "outputs/boundaries"
    )
    print("\nStage 1 completed.")


if __name__ == "__main__":
    main()








