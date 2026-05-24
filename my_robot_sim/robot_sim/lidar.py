import math
import random
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple



@dataclass
class LidarConfig:
    num_beams: int = 72
    fov_degrees: float = 360.0
    max_range: float = 180.0
    noise_std: float = 0.0
    normalize: bool = True


class Lidar2D:
    """Sensor LIDAR 2D simples baseado em ray casting contra pygame.Rect."""

    def __init__(self, config: Optional[LidarConfig] = None):
        self.config = config or LidarConfig()
        if self.config.num_beams <= 0:
            raise ValueError("num_beams deve ser > 0")
        if self.config.max_range <= 0:
            raise ValueError("max_range deve ser > 0")

    def beam_angles(self) -> List[float]:
        if self.config.num_beams == 1:
            return [0.0]
        fov_rad = math.radians(self.config.fov_degrees)
        start = -fov_rad / 2.0
        step = fov_rad / (self.config.num_beams - 1)
        return [start + i * step for i in range(self.config.num_beams)]

    def scan(
        self,
        origin: Tuple[float, float],
        heading: float,
        obstacles: Sequence[Any],
    ) -> List[float]:
        distances: List[float] = []
        for rel_angle in self.beam_angles():
            beam_angle = heading + rel_angle
            dist = self._cast_single_ray(origin, beam_angle, obstacles)
            if self.config.noise_std > 0:
                dist += random.gauss(0.0, self.config.noise_std)
                dist = min(max(dist, 0.0), self.config.max_range)
            if self.config.normalize:
                distances.append(dist / self.config.max_range)
            else:
                distances.append(dist)
        return distances

    def endpoints(
        self,
        origin: Tuple[float, float],
        heading: float,
        distances: Sequence[float],
        normalized: Optional[bool] = None,
    ) -> List[Tuple[Tuple[float, float], bool]]:
        is_normalized = self.config.normalize if normalized is None else normalized
        points = []
        for rel_angle, d in zip(self.beam_angles(), distances):
            ray_distance = d * self.config.max_range if is_normalized else d
            angle = heading + rel_angle
            px = origin[0] + ray_distance * math.cos(angle)
            py = origin[1] + ray_distance * math.sin(angle)
            hit = ray_distance < self.config.max_range - 1e-6
            points.append(((px, py), hit))
        return points

    def _cast_single_ray(self, origin, angle, obstacles: Sequence[Any]) -> float:
        ox, oy = origin
        dx, dy = math.cos(angle), math.sin(angle)
        min_dist = self.config.max_range

        for ob in obstacles:
            hit_dist = _intersect_ray_rect((ox, oy), (dx, dy), ob)
            if hit_dist is not None and 0 <= hit_dist < min_dist:
                min_dist = hit_dist

        return min_dist


def _intersect_ray_rect(
    origin: Tuple[float, float],
    direction: Tuple[float, float],
    rect: Any,
) -> Optional[float]:
    ox, oy = origin
    dx, dy = direction

    tx_min, tx_max = -math.inf, math.inf
    ty_min, ty_max = -math.inf, math.inf

    if abs(dx) < 1e-12:
        if ox < rect.left or ox > rect.right:
            return None
    else:
        tx1 = (rect.left - ox) / dx
        tx2 = (rect.right - ox) / dx
        tx_min, tx_max = min(tx1, tx2), max(tx1, tx2)

    if abs(dy) < 1e-12:
        if oy < rect.top or oy > rect.bottom:
            return None
    else:
        ty1 = (rect.top - oy) / dy
        ty2 = (rect.bottom - oy) / dy
        ty_min, ty_max = min(ty1, ty2), max(ty1, ty2)

    t_enter = max(tx_min, ty_min)
    t_exit = min(tx_max, ty_max)

    if t_exit < 0 or t_enter > t_exit:
        return None

    if t_enter < 0:
        return 0.0
    return t_enter