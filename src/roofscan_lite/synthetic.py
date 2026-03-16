from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon, box

from roofscan_lite.config import SceneConfig


@dataclass(slots=True)
class SyntheticScene:
    points: np.ndarray
    parcels: gpd.GeoDataFrame


def _sample_plane(
    rng: np.random.Generator,
    center_x: float,
    center_y: float,
    width: float,
    height: float,
    slope_x: float,
    slope_y: float,
    base_height: float,
    intensity_mean: float,
    n_points: int,
    occlusion_fraction: float,
) -> np.ndarray:
    x = rng.uniform(center_x - width / 2.0, center_x + width / 2.0, n_points)
    y = rng.uniform(center_y - height / 2.0, center_y + height / 2.0, n_points)
    z = (
        base_height
        + slope_x * (x - center_x)
        + slope_y * (y - center_y)
        + rng.normal(0.0, 0.12, n_points)
    )
    intensity = np.clip(rng.normal(intensity_mean, 0.08, n_points), 0.05, 0.98)

    if occlusion_fraction > 0.0:
        occlusion_center = np.array(
            [
                rng.uniform(center_x - width / 3.0, center_x + width / 3.0),
                rng.uniform(center_y - height / 3.0, center_y + height / 3.0),
            ]
        )
        occlusion_radius = min(width, height) * 0.16
        mask = (
            (x - occlusion_center[0]) ** 2 + (y - occlusion_center[1]) ** 2
        ) > occlusion_radius**2
        keep = mask | (rng.random(n_points) > occlusion_fraction)
        x, y, z, intensity = x[keep], y[keep], z[keep], intensity[keep]

    return np.column_stack([x, y, z, intensity])


def _ground_points(
    rng: np.random.Generator,
    polygon: Polygon,
    n_points: int,
) -> np.ndarray:
    min_x, min_y, max_x, max_y = polygon.bounds
    x = rng.uniform(min_x, max_x, n_points)
    y = rng.uniform(min_y, max_y, n_points)
    z = rng.normal(0.0, 0.05, n_points)
    intensity = np.clip(rng.normal(0.22, 0.04, n_points), 0.01, 0.5)
    return np.column_stack([x, y, z, intensity])


def build_synthetic_scene(config: SceneConfig) -> SyntheticScene:
    rng = np.random.default_rng(config.random_seed)
    parcels = []
    point_groups: list[np.ndarray] = []

    parcel_idx = 1
    styles = ("gable", "hip", "shed")

    for row in range(config.parcels_y):
        for col in range(config.parcels_x):
            min_x = col * config.parcel_width
            min_y = row * config.parcel_height
            polygon = box(
                min_x,
                min_y,
                min_x + config.parcel_width,
                min_y + config.parcel_height,
            )

            parcels.append(
                {
                    "parcel_id": f"P{parcel_idx:03d}",
                    "address_hint": f"{1100 + parcel_idx} Sample Ave",
                    "geometry": polygon,
                }
            )
            parcel_idx += 1

            point_groups.append(_ground_points(rng, polygon, config.ground_points_per_parcel))

            cx = min_x + config.parcel_width * rng.uniform(0.4, 0.6)
            cy = min_y + config.parcel_height * rng.uniform(0.42, 0.58)
            roof_w = config.parcel_width * rng.uniform(0.42, 0.56)
            roof_h = config.parcel_height * rng.uniform(0.38, 0.5)
            style = styles[(row + col) % len(styles)]
            base = rng.uniform(6.0, 8.8)

            if style == "gable":
                point_groups.append(
                    _sample_plane(
                        rng,
                        cx - roof_w * 0.12,
                        cy,
                        roof_w * 0.48,
                        roof_h,
                        -0.18,
                        0.03,
                        base,
                        0.68,
                        config.roof_points_per_plane,
                        config.occlusion_fraction,
                    )
                )
                point_groups.append(
                    _sample_plane(
                        rng,
                        cx + roof_w * 0.12,
                        cy,
                        roof_w * 0.48,
                        roof_h,
                        0.16,
                        -0.02,
                        base,
                        0.65,
                        config.roof_points_per_plane,
                        config.occlusion_fraction,
                    )
                )
            elif style == "hip":
                for dx, dy, sx, sy in (
                    (-0.16, -0.12, -0.12, -0.08),
                    (0.16, -0.12, 0.14, -0.06),
                    (-0.16, 0.12, -0.11, 0.07),
                    (0.16, 0.12, 0.13, 0.09),
                ):
                    point_groups.append(
                        _sample_plane(
                            rng,
                            cx + roof_w * dx,
                            cy + roof_h * dy,
                            roof_w * 0.38,
                            roof_h * 0.38,
                            sx,
                            sy,
                            base,
                            0.6,
                            int(config.roof_points_per_plane * 0.7),
                            config.occlusion_fraction,
                        )
                    )
            else:
                point_groups.append(
                    _sample_plane(
                        rng,
                        cx,
                        cy,
                        roof_w,
                        roof_h,
                        0.18,
                        0.04,
                        base,
                        0.58,
                        config.roof_points_per_plane * 2,
                        config.occlusion_fraction,
                    )
                )

            if (row + col) % 2 == 0:
                garage = _sample_plane(
                    rng,
                    cx + roof_w * 0.52,
                    cy - roof_h * 0.45,
                    roof_w * 0.34,
                    roof_h * 0.28,
                    0.08,
                    0.02,
                    base - 1.1,
                    0.52,
                    int(config.roof_points_per_plane * 0.45),
                    config.occlusion_fraction * 0.5,
                )
                point_groups.append(garage)

    parcel_frame = gpd.GeoDataFrame(parcels, geometry="geometry", crs="EPSG:3857")
    points = np.vstack(point_groups)
    return SyntheticScene(points=points, parcels=parcel_frame)
