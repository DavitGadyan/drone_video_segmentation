from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import open3d as o3d
from shapely.geometry import MultiPoint, Polygon
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

from roofscan_lite.config import AppConfig
from roofscan_lite.scoring import score_plane
from roofscan_lite.synthetic import build_synthetic_scene


@dataclass(slots=True)
class PlaneFit:
    plane_id: str
    slope_degrees: float
    roughness: float
    mean_intensity: float
    point_count: int
    geometry: Polygon


def _downsample_points(points: np.ndarray, voxel_size: float = 0.45) -> np.ndarray:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points[:, :3])
    reduced = cloud.voxel_down_sample(voxel_size=voxel_size)
    reduced_xyz = np.asarray(reduced.points)
    if len(reduced_xyz) == 0:
        return points

    matcher = NearestNeighbors(n_neighbors=1)
    matcher.fit(points[:, :3])
    indices = matcher.kneighbors(reduced_xyz, return_distance=False).ravel()
    return points[indices]


def _fit_plane(cluster: np.ndarray, plane_id: str) -> PlaneFit | None:
    if len(cluster) < 12:
        return None

    a = np.column_stack([cluster[:, 0], cluster[:, 1], np.ones(len(cluster))])
    coeffs, *_ = np.linalg.lstsq(a, cluster[:, 2], rcond=None)
    residuals = cluster[:, 2] - (a @ coeffs)
    slope = float(np.degrees(np.arctan(np.linalg.norm(coeffs[:2]))))

    hull = MultiPoint(cluster[:, :2]).convex_hull
    if hull.is_empty:
        return None

    geometry = hull.buffer(0.4).simplify(0.2)
    return PlaneFit(
        plane_id=plane_id,
        slope_degrees=slope,
        roughness=float(np.std(residuals)),
        mean_intensity=float(np.mean(cluster[:, 3])),
        point_count=int(len(cluster)),
        geometry=geometry,
    )


def segment_roof_planes(
    points: np.ndarray,
    min_height_above_ground: float,
    eps: float,
    min_cluster_size: int,
) -> list[PlaneFit]:
    elevated = points[points[:, 2] > min_height_above_ground]
    if len(elevated) == 0:
        return []

    reduced = _downsample_points(elevated)
    labels = DBSCAN(eps=eps, min_samples=min_cluster_size).fit_predict(reduced[:, :2])

    planes: list[PlaneFit] = []
    for cluster_idx in sorted(set(labels)):
        if cluster_idx < 0:
            continue
        cluster = reduced[labels == cluster_idx]
        fit = _fit_plane(cluster, plane_id=f"roof_plane_{cluster_idx:03d}")
        if fit is not None:
            planes.append(fit)
    return planes


def planes_to_frame(planes: list[PlaneFit]) -> gpd.GeoDataFrame:
    if not planes:
        return gpd.GeoDataFrame(
            columns=[
                "plane_id",
                "slope_degrees",
                "roughness",
                "mean_intensity",
                "point_count",
                "geometry",
            ],
            geometry="geometry",
            crs="EPSG:3857",
        )

    frame = gpd.GeoDataFrame(
        [
            {
                "plane_id": plane.plane_id,
                "slope_degrees": plane.slope_degrees,
                "roughness": plane.roughness,
                "mean_intensity": plane.mean_intensity,
                "point_count": plane.point_count,
                "geometry": plane.geometry,
            }
            for plane in planes
        ],
        geometry="geometry",
        crs="EPSG:3857",
    )
    return frame


def assign_planes_to_parcels(
    planes: gpd.GeoDataFrame,
    parcels: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    if planes.empty:
        return gpd.GeoDataFrame(
            columns=[*planes.columns, "parcel_id", "overlap_area"],
            geometry="geometry",
            crs=planes.crs,
        )

    rows = []
    for _, plane in planes.iterrows():
        best_parcel_id = None
        best_overlap = 0.0

        for _, parcel in parcels.iterrows():
            overlap = plane.geometry.intersection(parcel.geometry).area
            if overlap > best_overlap:
                best_overlap = overlap
                best_parcel_id = parcel["parcel_id"]

        plane_record = plane.to_dict()
        plane_record["parcel_id"] = best_parcel_id
        plane_record["overlap_area"] = best_overlap
        rows.append(plane_record)

    return gpd.GeoDataFrame(rows, geometry="geometry", crs=planes.crs)


def score_planes(
    planes: gpd.GeoDataFrame,
    config: AppConfig,
) -> tuple[gpd.GeoDataFrame, list[dict]]:
    if planes.empty:
        return (
            gpd.GeoDataFrame(columns=[*planes.columns], geometry="geometry", crs=planes.crs),
            [],
        )

    scored_rows = []
    property_rollups: dict[str, list[dict]] = {}

    for _, plane in planes.iterrows():
        assessment = score_plane(
            slope_degrees=float(plane["slope_degrees"]),
            roughness=float(plane["roughness"]),
            mean_intensity=float(plane["mean_intensity"]),
            point_count=int(plane["point_count"]),
            config=config.scoring,
        )
        row = plane.to_dict()
        row.update(asdict(assessment))
        scored_rows.append(row)
        property_rollups.setdefault(plane["parcel_id"], []).append(asdict(assessment))

    plane_frame = gpd.GeoDataFrame(scored_rows, geometry="geometry", crs=planes.crs)

    property_scores = []
    for parcel_id, items in property_rollups.items():
        weighted_confidence = sum(item["confidence"] for item in items) / len(items)
        average_years = sum(item["serviceability_years"] for item in items) / len(items)
        severity_order = {"healthy": 0, "watch": 1, "poor": 2}
        condition_rank = max(
            items,
            key=lambda item: severity_order[item["condition_band"]],
        )["condition_band"]
        property_scores.append(
            {
                "parcel_id": parcel_id,
                "condition_band": condition_rank,
                "serviceability_years": round(average_years, 1),
                "confidence": round(weighted_confidence, 3),
                "plane_count": len(items),
            }
        )

    return plane_frame, property_scores


def export_results(
    planes: gpd.GeoDataFrame,
    property_scores: list[dict],
    config: AppConfig,
) -> None:
    planes_path = Path(config.outputs.planes_geojson)
    scores_path = Path(config.outputs.property_scores_json)
    planes_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.parent.mkdir(parents=True, exist_ok=True)

    planes.to_file(planes_path, driver="GeoJSON")
    with scores_path.open("w", encoding="utf-8") as handle:
        json.dump(property_scores, handle, indent=2)


def run_demo(config: AppConfig) -> tuple[gpd.GeoDataFrame, list[dict]]:
    scene = build_synthetic_scene(config.scene)
    planes = segment_roof_planes(
        points=scene.points,
        min_height_above_ground=config.segmentation.min_height_above_ground,
        eps=config.segmentation.cluster_eps,
        min_cluster_size=config.segmentation.min_cluster_size,
    )
    plane_frame = planes_to_frame(planes)
    joined = assign_planes_to_parcels(plane_frame, scene.parcels)
    scored_planes, property_scores = score_planes(joined, config)
    export_results(scored_planes, property_scores, config)
    return scored_planes, property_scores
