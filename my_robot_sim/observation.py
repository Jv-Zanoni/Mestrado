"""Utilities for building agent observations independent from pygame."""


def get_observation(node):
    """Build observation vector; append lidar readings only when enabled."""
    base_obs = [
        float(node.x or 0.0),
        float(node.y or 0.0),
        float(node.theta or 0.0),
        float(node.goal_x or 0.0),
        float(node.goal_y or 0.0),
    ]
    if getattr(node, "use_lidar", False):
        return base_obs + list(getattr(node, "lidar_readings", []))
    return base_obs