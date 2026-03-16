from __future__ import annotations

from dataclasses import dataclass

from roofscan_lite.config import ScoringConfig


@dataclass(slots=True)
class PlaneAssessment:
    condition_band: str
    serviceability_years: int
    surface_type: str
    confidence: float


def _surface_type(mean_intensity: float) -> str:
    if mean_intensity >= 0.66:
        return "composite_shingle_like"
    if mean_intensity >= 0.56:
        return "architectural_mixed"
    return "low_reflectance_roof"


def score_plane(
    slope_degrees: float,
    roughness: float,
    mean_intensity: float,
    point_count: int,
    config: ScoringConfig,
) -> PlaneAssessment:
    if roughness >= config.high_roughness_threshold:
        condition_band = "poor"
        years_penalty = 12
    elif roughness >= config.moderate_roughness_threshold:
        condition_band = "watch"
        years_penalty = 7
    else:
        condition_band = "healthy"
        years_penalty = 2

    slope_penalty = 2 if slope_degrees > 32 else 0
    serviceability_years = max(
        3,
        config.base_service_life_years - years_penalty - slope_penalty,
    )

    confidence = min(
        0.97,
        0.45
        + min(point_count / 220.0, 0.3)
        + min(max(0.0, 0.2 - roughness), 0.15)
        + (0.07 if 8 <= slope_degrees <= 35 else 0.0),
    )

    return PlaneAssessment(
        condition_band=condition_band,
        serviceability_years=int(round(serviceability_years)),
        surface_type=_surface_type(mean_intensity),
        confidence=round(confidence, 3),
    )
