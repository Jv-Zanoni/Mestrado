import pytest
pygame = pytest.importorskip("pygame")

from dataclasses import dataclass
from types import SimpleNamespace

from my_robot_sim.robot_sim.lidar import Lidar2D, LidarConfig
from my_robot_sim.robot_sim.simulation_logic import get_observation


@dataclass
class FakeRect:
    left: float
    top: float
    width: float
    height: float

    @property
    def right(self):
        return self.left + self.width

    @property
    def bottom(self):
        return self.top + self.height


def test_lidar_sem_obstaculos_retorna_alcance_maximo():
    lidar = Lidar2D(LidarConfig(num_beams=36, fov_degrees=180, max_range=100, normalize=False))
    distances = lidar.scan((0, 0), 0.0, [])
    assert len(distances) == 36
    assert all(abs(d - 100.0) < 1e-6 for d in distances)


def test_lidar_obstaculo_a_frente_detecta_distancia_menor():
    lidar = Lidar2D(LidarConfig(num_beams=3, fov_degrees=20, max_range=100, normalize=False))
    obstacles = [FakeRect(20, -5, 10, 10)]
    distances = lidar.scan((0, 0), 0.0, obstacles)
    assert min(distances) < 100.0


def test_lidar_obstaculo_fora_do_alcance():
    lidar = Lidar2D(LidarConfig(num_beams=5, fov_degrees=60, max_range=50, normalize=False))
    obstacles = [FakeRect(120, -10, 20, 20)]
    distances = lidar.scan((0, 0), 0.0, obstacles)
    assert all(abs(d - 50.0) < 1e-6 for d in distances)


def test_observacao_com_lidar_dimensao_correta():
    node = SimpleNamespace(x=1.0, y=2.0, theta=0.1, goal_x=5.0, goal_y=6.0, use_lidar=True, lidar_readings=[0.1] * 72)
    assert len(get_observation(node)) == 77


def test_modo_legado_sem_lidar():
    node = SimpleNamespace(x=1.0, y=2.0, theta=0.1, goal_x=5.0, goal_y=6.0, use_lidar=False, lidar_readings=[0.1] * 72)
    assert len(get_observation(node)) == 5
