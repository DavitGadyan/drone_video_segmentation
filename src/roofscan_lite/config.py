from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(slots=True)
class SceneConfig:
    random_seed: int
    parcels_x: int
    parcels_y: int
    parcel_width: float
    parcel_height: float
    roof_points_per_plane: int
    ground_points_per_parcel: int
    occlusion_fraction: float


@dataclass(slots=True)
class SegmentationConfig:
    min_height_above_ground: float
    cluster_eps: float
    min_cluster_size: int


@dataclass(slots=True)
class ScoringConfig:
    base_service_life_years: int
    high_roughness_threshold: float
    moderate_roughness_threshold: float


@dataclass(slots=True)
class OutputConfig:
    planes_geojson: str
    property_scores_json: str


@dataclass(slots=True)
class AppConfig:
    scene: SceneConfig
    segmentation: SegmentationConfig
    scoring: ScoringConfig
    outputs: OutputConfig


def load_config(config_path: str | Path) -> AppConfig:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    return AppConfig(
        scene=SceneConfig(**raw["scene"]),
        segmentation=SegmentationConfig(**raw["segmentation"]),
        scoring=ScoringConfig(**raw["scoring"]),
        outputs=OutputConfig(**raw["outputs"]),
    )
