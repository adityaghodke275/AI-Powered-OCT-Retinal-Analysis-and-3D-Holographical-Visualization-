
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter, gaussian_filter1d


BOUNDARY_NAMES = [
    "ILM",
    "RNFL_GCL",
    "GCL_IPL",
    "IPL_INL",
    "INL_OPL",
    "OPL_ONL",
    "ONL_ELM",
    "ELM",
    "ELLIPSOID_ZONE",
    "INTERDIGITATION_ZONE",
    "RPE_BRUCH_COMPLEX",
]

# Fractional positions between ILM and RPE.
# These are initialization positions, not anatomical ground truth.
DEFAULT_LAYER_FRACTIONS = np.array([
    0.00, 0.09, 0.18, 0.28, 0.38,
    0.49, 0.60, 0.70, 0.79, 0.88, 1.00
], dtype=np.float32)

# Reference coordinates from the supplied 750 x 376 example.
REFERENCE_WIDTH = 750
REFERENCE_HEIGHT = 376

ILM_ANCHORS = np.array([
    [0, 162], [100, 165], [200, 163],
    [270, 165], [310, 180], [350, 202],
    [380, 188], [410, 155], [450, 125],
    [500, 95], [600, 60], [700, 35], [749, 20]
], dtype=np.float32)

RPE_ANCHORS = np.array([
    [0, 250], [100, 265], [200, 278],
    [280, 280], [330, 275], [380, 263],
    [430, 250], [500, 230], [600, 205],
    [680, 175], [749, 145]
], dtype=np.float32)


class RetinalSegmenter:

    def __init__(
        self,
        search_radius=9,
        gaussian_sigma=(1.0, 0.8),
        edge_sigma=(1.0, 0.5),
        curve_sigma=3.0,
        layer_fractions=None,
        reference_anchors=True,
    ):
        self.search_radius = search_radius
        self.gaussian_sigma = gaussian_sigma
        self.edge_sigma = edge_sigma
        self.curve_sigma = curve_sigma

        self.layer_fractions = (
            DEFAULT_LAYER_FRACTIONS.copy()
            if layer_fractions is None
            else np.asarray(layer_fractions, dtype=np.float32)
        )

        if len(self.layer_fractions) != 11:
            raise ValueError("Exactly 11 layer fractions are required.")

        if np.any(np.diff(self.layer_fractions) <= 0):
            raise ValueError("Layer fractions must be strictly increasing.")

        self.reference_anchors = reference_anchors

    @staticmethod
    def _prepare_image(image):
        if image is None or image.ndim != 2:
            raise ValueError("Expected a grayscale OCT image.")

        image = image.astype(np.float32)

        if image.max() > 1.0:
            image /= 255.0

        return np.clip(image, 0.0, 1.0)

    @staticmethod
    def _scale_anchors(anchors, width, height):
        """Scale reference anchor coordinates to image dimensions."""

        scaled = anchors.copy()

        scaled[:, 0] *= (width - 1) / (REFERENCE_WIDTH - 1)
        scaled[:, 1] *= (height - 1) / (REFERENCE_HEIGHT - 1)

        return scaled

    @staticmethod
    def _interpolate_anchors(anchors, width):
        x_all = np.arange(width)

        return np.interp(
            x_all,
            anchors[:, 0],
            anchors[:, 1]
        ).astype(np.float32)

    def _make_edge_map(self, image):
        # Gaussian smoothing before edge detection.
        smooth = gaussian_filter(
            image,
            sigma=self.gaussian_sigma
        )

        # Vertical gradient: retinal boundaries are mainly
        # intensity transitions along the depth direction.
        gradient = np.abs(
            np.gradient(smooth, axis=0)
        )

        gradient = gaussian_filter(
            gradient,
            sigma=self.edge_sigma
        )

        gradient /= gradient.max() + 1e-8

        return smooth, gradient

    def _track_boundary(
        self,
        edge_map,
        expected_curve,
        radius,
        previous_curve=None,
        minimum_gap=None,
        maximum_gap=None,
    ):
        height, width = edge_map.shape
        tracked = np.zeros(width, dtype=np.float32)

        for x in range(width):
            center = int(round(expected_curve[x]))

            y0 = max(0, center - radius)
            y1 = min(height, center + radius + 1)

            if previous_curve is not None:
                if minimum_gap is not None:
                    y0 = max(
                        y0,
                        int(np.ceil(previous_curve[x] + minimum_gap))
                    )

                if maximum_gap is not None:
                    y1 = min(
                        y1,
                        int(np.floor(previous_curve[x] + maximum_gap)) + 1
                    )

            if y1 <= y0:
                tracked[x] = np.clip(center, 0, height - 1)
                continue

            candidates = np.arange(y0, y1)

            strengths = edge_map[candidates, x]

            # Prefer strong edges close to the expected anatomical
            # position instead of choosing unrelated distant edges.
            distance_penalty = (
                np.abs(candidates - expected_curve[x])
                / max(radius, 1)
            )

            scores = strengths - 0.12 * distance_penalty

            tracked[x] = candidates[np.argmax(scores)]

        return gaussian_filter1d(
            tracked,
            sigma=self.curve_sigma
        )

    def segment(
        self,
        image,
        ilm_anchors=None,
        rpe_anchors=None,
        boundary_anchors=None,
    ):
        image = self._prepare_image(image)
        height, width = image.shape

        smooth, edge_map = self._make_edge_map(image)

        # Use supplied anchors or the reference example anchors.
        if ilm_anchors is None:
            if not self.reference_anchors:
                raise ValueError("ILM anchors must be supplied.")
            ilm_anchors = self._scale_anchors(
                ILM_ANCHORS, width, height
            )

        if rpe_anchors is None:
            if not self.reference_anchors:
                raise ValueError("RPE anchors must be supplied.")
            rpe_anchors = self._scale_anchors(
                RPE_ANCHORS, width, height
            )

        ilm_expected = self._interpolate_anchors(
            np.asarray(ilm_anchors), width
        )

        rpe_expected = self._interpolate_anchors(
            np.asarray(rpe_anchors), width
        )

        # Track the two outer boundaries first.
        ilm_curve = self._track_boundary(
            edge_map,
            ilm_expected,
            self.search_radius
        )

        rpe_curve = self._track_boundary(
            edge_map,
            rpe_expected,
            self.search_radius
        )

        # Ensure a valid retinal region.
        invalid = rpe_curve <= ilm_curve + 10

        if np.any(invalid):
            ilm_curve[invalid] = ilm_expected[invalid]
            rpe_curve[invalid] = rpe_expected[invalid]

        # Generate expected positions for all 11 boundaries.
        expected_curves = []

        for fraction in self.layer_fractions:
            expected = (
                ilm_curve * (1.0 - fraction)
                + rpe_curve * fraction
            )
            expected_curves.append(expected)

        # Optional individual anatomical anchor points.
        if boundary_anchors is not None:
            for name, anchors in boundary_anchors.items():
                if name not in BOUNDARY_NAMES:
                    raise ValueError(f"Unknown boundary: {name}")

                index = BOUNDARY_NAMES.index(name)

                expected_curves[index] = self._interpolate_anchors(
                    np.asarray(anchors, dtype=np.float32),
                    width
                )

        # Track internal boundaries from top to bottom.
        curves = [ilm_curve]

        for index in range(1, 10):
            expected = expected_curves[index]

            upper_curve = curves[-1]

            remaining = 10 - index
            minimum_gap = 2
            maximum_gap = max(
                minimum_gap,
                int(np.median(
                    (rpe_curve - upper_curve) / remaining
                ) * 1.8)
            )

            curve = self._track_boundary(
                edge_map,
                expected,
                self.search_radius,
                previous_curve=upper_curve,
                minimum_gap=minimum_gap,
                maximum_gap=maximum_gap,
            )

            curves.append(curve)

        curves.append(rpe_curve)

        # Enforce strict boundary ordering.
        for index in range(1, len(curves)):
            curves[index] = np.maximum(
                curves[index],
                curves[index - 1] + 2
            )

        # Avoid curves extending outside the image.
        curves[-1] = np.minimum(curves[-1], height - 1)

        # Re-enforce ordering from bottom to top if necessary.
        for index in range(len(curves) - 2, -1, -1):
            curves[index] = np.minimum(
                curves[index],
                curves[index + 1] - 2
            )

        curves = [
            np.clip(np.rint(curve), 0, height - 1).astype(np.int32)
            for curve in curves
        ]

        boundaries = {
            name: curve
            for name, curve in zip(BOUNDARY_NAMES, curves)
        }

        # Create 10 layer labels between 11 boundaries.
        layer_map = np.zeros((height, width), dtype=np.uint8)

        for layer_index in range(10):
            top = curves[layer_index]
            bottom = curves[layer_index + 1]

            for x in range(width):
                y1 = top[x]
                y2 = bottom[x]

                if y2 > y1:
                    layer_map[y1:y2 + 1, x] = layer_index + 1

        return {
            "enhanced": smooth,
            "edge_map": edge_map,
            "boundaries": boundaries,
            "layer_map": layer_map,
        }


def create_overlay(image, boundaries):
    image = np.asarray(image)

    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8)

    overlay = cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2BGR
    )

    colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 255, 255),
        (0, 165, 255),
        (255, 0, 255),
        (255, 255, 0),
        (128, 255, 0),
        (255, 128, 0),
        (128, 0, 255),
        (0, 128, 255),
        (255, 255, 255),
    ]

    height, width = image.shape

    for name, color in zip(BOUNDARY_NAMES, colors):
        curve = boundaries[name]

        points = np.column_stack((
            np.arange(width),
            curve
        )).astype(np.int32)

        cv2.polylines(
            overlay,
            [points],
            False,
            color,
            1,
            cv2.LINE_AA
        )

    return overlay


def save_segmentation(image, result, output_dir, image_name="oct"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    boundaries = result["boundaries"]

    overlay = create_overlay(image, boundaries)

    cv2.imwrite(
        str(output_dir / f"{image_name}_overlay.png"),
        overlay
    )

    cv2.imwrite(
        str(output_dir / f"{image_name}_edges.png"),
        (result["edge_map"] * 255).astype(np.uint8)
    )

    np.save(
        output_dir / f"{image_name}_layer_map.npy",
        result["layer_map"]
    )

    np.savez_compressed(
        output_dir / f"{image_name}_boundaries.npz",
        **boundaries
    )

    # Save coordinates in CSV for later analysis and 3D reconstruction.
    coordinates = pd.DataFrame({
        "X": np.arange(image.shape[1]),
        **boundaries
    })

    coordinates.to_csv(
        output_dir / f"{image_name}_boundaries.csv",
        index=False
    )

    print("Segmentation saved:", output_dir)
    print("Boundary count:", len(boundaries))
    print("Layer map:", result["layer_map"].shape)
