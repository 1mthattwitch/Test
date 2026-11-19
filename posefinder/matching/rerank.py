def blend(geo_score: float, vlm_score: float | None, weight: float) -> float:
    """weight 0 = geometry only, 1 = VLM only. Falls back to geometry if the VLM gave nothing."""
    if vlm_score is None:
        return geo_score
    return (1 - weight) * geo_score + weight * vlm_score
