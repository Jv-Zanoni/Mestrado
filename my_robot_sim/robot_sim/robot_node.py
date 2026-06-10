#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import pygame
import random
import numpy as np
from .constants import *
from .simulation_logic import move_robot_and_trailer, get_state, has_reached_goal
from .observation import get_observation
from .rendering import draw_scene
from .lidar import Lidar2D, LidarConfig
from .event_handling import handle_events
import math

class RobotSim(Node):
    def __init__(self):
        # Classe RobotSim tem herança da classe Node - ROS2
        super().__init__('robot_sim_node')
        # Inicia a página de simulação
        pygame.init()
        # Define o tamanho da tela
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        # Título da tela
        pygame.display.set_caption("Robô com Reboque e Colisões - Aprendizagem por Reforço")
        # Timer pra simulação
        self.clock = pygame.time.Clock()
        # Tamanho e fonte das letras na tela de simulação
        self.font = pygame.font.SysFont(None, 28)

        # Define o número de obstáculos
        self.num_obstaculos = 3
        self.input_text = str(self.num_obstaculos)
        self.input_active = False
        self.input_box = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 450, 160, 40)
        # Define o número de treinamentos
        self.total_trainings = 10
        self.input_trainings_text = str(self.total_trainings)
        self.input_trainings_active = False
        self.input_trainings_box = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 520, 160, 40)
        # Cria lista de obstáculos
        self.obstacles = []
        # Define estado inicial da simulação como esperando partida
        self.state = "waiting_start"
        # Define o modo de planejamento de trajetória (padrão: Q-Learning simples)
        self.planning_mode = "q_learning"
        # Timer ROS que chama a função update a cada 0.03 segundos
        self.timer = self.create_timer(0.03, self.update)

        # Definições Q-Learning (grid: x, y, theta, ação)
        state_space_size = (GRID_WIDTH, GRID_HEIGHT, NUM_ANGLES)
        action_space_size = len(ACTIONS)
        self.q_table = np.zeros(state_space_size + (action_space_size,))
        # Episódio atual
        self.episode = 0
        # Taxa de exploração (epsilon)
        self.epsilon = INITIAL_EPSILON

        # Variáveis para treinamento
        self.training = False           # Indica se o robô está em treinamento
        self.train_count = 0            # Contador de episódios de treinamento
        self.training_finished = False  # Indica se o treinamento acabou
        self.training_finished_time = 0 # Tempo que o treinamento acabou
        self.has_trained = False        # Indica se o robô já foi treinado

        # Estados usados pelo renderizador (geometria "visível")
        self.x = None
        self.y = None
        self.theta = 0.0

        self.trailer_x = None
        self.trailer_y = None
        self.trailer_theta = 0.0

        self.hitch_x = None
        self.hitch_y = None
        self.hitch_theta = 0.0

        self.goal_x = None
        self.goal_y = None

        self.path = []
        self.trailer_path = []
        self.hitch_path = []
        # Distância translacional acumulada pelo ponto de engate na trajetória atual (pixels)
        self.distance_traveled = 0.0

        # -----------------------------
        # ESTADOS DO MODELO CINEMÁTICO
        # -----------------------------
        # Eixo traseiro do trator
        self.x0 = 0.0
        self.y0 = 0.0
        self.theta0 = 0.0
        # Articulação trator–reboque
        self.beta1 = 0.0
        # Ângulo de direção (esterçamento) do trator
        self.gamma_F = 0.0

        # Configuração de percepção e visualização do LIDAR
        self.use_lidar = USE_LIDAR
        self.lidar_render = LIDAR_RENDER
        self.lidar_sweep_hz = LIDAR_SWEEP_HZ
        self.lidar_sensor = Lidar2D(LidarConfig(
            num_beams=LIDAR_NUM_BEAMS,
            fov_degrees=LIDAR_FOV_DEGREES,
            max_range=LIDAR_MAX_RANGE,
            noise_std=LIDAR_NOISE_STD,
            normalize=LIDAR_NORMALIZE,
        ))
        self.lidar_readings = []
        self.lidar_hits = []
        self.min_lidar_distance = None
        
        # Chama reset() depois de todas as inicializações
        self.reset()

    def reset(self):
        """Reseta as variáveis do robô e simulação."""
        # Seta a posição x, y e orientação theta do trator
        self.x = None
        self.y = None
        self.theta = 0.0
        # Seta a posição x, y e orientação theta do reboque
        self.trailer_x = None
        self.trailer_y = None
        self.trailer_theta = 0.0
        # Seta a posição x, y e orientação theta do ponto de engate
        self.hitch_x = None
        self.hitch_y = None
        self.hitch_theta = 0.0
        # Seta a posição x, y do ponto de destino
        self.goal_x = None
        self.goal_y = None
        # Seta o histórico de movimento
        self.path = []
        self.trailer_path = []
        self.hitch_path = []
        self.distance_traveled = 0.0
        self.lidar_readings = []
        self.lidar_hits = []
        self.min_lidar_distance = None

        # Reseta estados do modelo cinemático
        self.x0 = 0.0
        self.y0 = 0.0
        self.theta0 = 0.0
        self.beta1 = 0.0
        self.gamma_F = 0.0

        # Retorna true se está em modo treinamento e false caso contrário
        training = getattr(self, 'training', False)
        # Se o robô não está treinando e não foi treinado, limpa a lista de obstáculos
        if not training and not self.has_trained:
            self.obstacles = []

    def gerar_obstaculos(self):
        """Gera obstáculos aleatórios."""
        self.obstacles = []
        for _ in range(self.num_obstaculos):
            w, h = random.randint(50, 120), random.randint(50, 120)
            x = random.randint(0, WIDTH - CONTROL_WIDTH - w)
            y = random.randint(0, HEIGHT - h)
            self.obstacles.append(pygame.Rect(x, y, w, h))

    def is_point_valid(self, x, y):
        """Verifica se um ponto está fora dos obstáculos."""
        point_rect = pygame.Rect(x - 5, y - 5, 10, 10)
        return not any(point_rect.colliderect(ob) for ob in self.obstacles)

    def generate_valid_point(self):
        """Gera um ponto válido (não dentro de obstáculos)."""
        while True:
            x = random.randint(0, WIDTH - CONTROL_WIDTH)
            y = random.randint(0, HEIGHT)
            if self.is_point_valid(x, y):
                return x, y

    def start_training(self):
        """Inicia o processo de treinamento com o número de trajetórias definido."""
        # Define treinamento como true
        self.training = True
        # Contador de quantos treinamentos foram feitos
        self.train_count = 0

        # Lê quantos obstáculos foram definidos - caso seja entrada inválida usa 0 obstáculos
        try:
            self.num_obstaculos = max(0, int(self.input_text))
        except ValueError:
            self.num_obstaculos = 0
        self.input_text = str(self.num_obstaculos)

        # Lê quantos treinos foram definidos - caso inválido usa 10 (mínimo 1)
        try:
            self.total_trainings = max(1, int(self.input_trainings_text))
        except ValueError:
            self.total_trainings = 10
        self.input_trainings_text = str(self.total_trainings)

        # Aplica um reset
        self.reset()
        # Gera obstáculos
        self.gerar_obstaculos()
        # Define que houve treinamento
        self.has_trained = True
        # Inicia o primeiro episódio de treinamento
        self.run_next_training()

    def run_next_training(self):
        """Executa a próxima trajetória de treinamento."""
        # Verifica se já terminou os episódios de treinamento
        if self.train_count >= self.total_trainings:
            self.training = False
            self.state = "waiting_start"
            self.training_finished = True
            self.training_finished_time = pygame.time.get_ticks()
            return

        # Gera pontos de origem da trajetória (ponto de engate)
        self.hitch_x, self.hitch_y = self.generate_valid_point()
        self.theta = 0.0
        self.hitch_theta = self.theta
        self.trailer_theta = self.theta

        # Posição do trator (centro) a partir do engate
        self.x = self.hitch_x + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.cos(self.theta)
        self.y = self.hitch_y + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.sin(self.theta)

        # Posição do trailer (centro) a partir do engate
        self.trailer_x = self.hitch_x - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.cos(self.trailer_theta)
        self.trailer_y = self.hitch_y - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.sin(self.trailer_theta)

        # Inicializa o estado do modelo cinemático a partir do ponto de engate
        self.theta0 = self.theta
        self.x0 = self.hitch_x + Lh1 * math.cos(self.theta0)
        self.y0 = self.hitch_y + Lh1 * math.sin(self.theta0)
        self.beta1 = 0.0
        self.gamma_F = 0.0

        # Gera ponto de destino da trajetória
        self.goal_x, self.goal_y = self.generate_valid_point()

        # Históricos de trajetória
        self.path = [(self.x, self.y)]
        self.trailer_path = [(self.trailer_x, self.trailer_y)]
        self.hitch_path = [(self.hitch_x, self.hitch_y)]
        self.distance_traveled = 0.0

        # Atualiza o estado do robô para se movendo
        self.state = "moving"
        # Incrementa o número de episódio
        self.episode += 1

    def skip_current_training(self):
        """Pula a trajetória atual do treinamento."""
        if self.training:
            self.train_count += 1
            self.run_next_training()

    # Função executada ciclicamente pelo ROS
    def update(self):
        """Atualiza a simulação."""
        # Eventos do usuário
        handle_events(self)

        # Move o robô e o trailer com base no modo de planejamento
        move_robot_and_trailer(self, self.obstacles)

        # Atualiza observação e leituras de LIDAR para agente/depuração
        self.current_observation = get_observation(self)

        # Durante o treinamento, verifica se o robô atingiu o objetivo
        if self.training and self.state == "moving":
            if (self.x is not None and self.y is not None and self.theta is not None and
                self.goal_x is not None and self.goal_y is not None):
                if has_reached_goal(self.x, self.y, self.theta, self.goal_x, self.goal_y):
                    self.train_count += 1
                    self.run_next_training()

        # Desenha todo o cenário
        draw_scene(self)

# Função main
def main(args=None):
    # Inicia o cliente ROS
    rclpy.init(args=args)
    # Cria uma instância da classe RobotSim
    node = RobotSim()
    # Roda a simulação
    rclpy.spin(node)
    # Destroi o RobotSim
    node.destroy_node()
    # Encerra rclpy
    rclpy.shutdown()
    # Encerra o programa
    pygame.quit()

if __name__ == '__main__':
    main()
