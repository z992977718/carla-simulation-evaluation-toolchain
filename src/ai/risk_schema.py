"""风险模型训练与推理共享的轻量字段定义。"""

FEATURE_NAMES = (
    "ego_target_speed_kmh",
    "lead_gap_m",
    "lead_target_speed_kmh",
    "brake_trigger_time_s",
    "brake_intensity",
    "ego_collision_avoidance_enabled",
)
RISK_LEVELS = ("low", "medium", "high")
RISK_TO_INDEX = {name: index for index, name in enumerate(RISK_LEVELS)}
