#!/usr/bin/env python3


import rclpy
from rclpy.node import Node
import pygame
import random
import numpy as np
from .constants import WIDTH, HEIGHT, CONTROL_WIDTH, ROBOT_WIDTH, ROBOT_LENGTH, TRAILER_WIDTH, TRAILER_LENGTH, HITCH_ARM_LENGTH
from .simulation_logic import move_robot_and_trailer, get_state, has_reached_goal
from .rendering import draw_scene
from .event_handling import handle_events
import math


class RobotSim(Node):
    def __init__(self):
        super().__init__('robot_sim_node')
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Robô com Reboque e Colisões - Aprendizagem por Reforço")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 28)


        self.num_obstaculos = 3
        self.input_text = str(self.num_obstaculos)
        self.input_active = False
        self.input_box = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 420, 160, 40)  # Ajustado para y=460
        self.total_trainings = 10
        self.input_trainings_text = str(self.total_trainings)
        self.input_trainings_active = False
        self.input_trainings_box = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 490, 160, 40)  # Ajustado para y=500
        self.obstacles = []
        self.state = "waiting_start"
        self.planning_mode = "q_learning"  # Modo padrão: Q-Learning
        self.timer = self.create_timer(0.03, self.update)


        state_space_size = (10, 10, 4)
        action_space_size = 3
        self.q_table = np.zeros(state_space_size + (action_space_size,))
        self.episode = 0
        self.epsilon = 0.5


        # Variáveis para treinamento
        self.training = False
        self.train_count = 0
        self.training_finished = False
        self.training_finished_time = 0
        self.has_trained = False


        # Chama reset() depois de todas as inicializações
        self.reset()


    def reset(self):
        """Reseta as variáveis do robô e simulação."""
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
        training = getattr(self, 'training', False)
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
        self.training = True
        self.train_count = 0
        try:
            self.num_obstaculos = max(0, int(self.input_text))
        except ValueError:
            self.num_obstaculos = 0
        self.input_text = str(self.num_obstaculos)
        try:
            self.total_trainings = max(1, int(self.input_trainings_text))
        except ValueError:
            self.total_trainings = 10
        self.input_trainings_text = str(self.total_trainings)
        self.reset()
        self.gerar_obstaculos()
        self.has_trained = True
        self.run_next_training()


    def run_next_training(self):
        """Executa a próxima trajetória de treinamento."""
        if self.train_count >= self.total_trainings:
            self.training = False
            self.state = "waiting_start"
            self.training_finished = True
            self.training_finished_time = pygame.time.get_ticks()
            return


        # Gera pontos de origem e destino válidos
        self.hitch_x, self.hitch_y = self.generate_valid_point()
        self.theta = 0.0
        self.hitch_theta = self.theta
        self.x = self.hitch_x + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.cos(self.theta)
        self.y = self.hitch_y + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.sin(self.theta)
        self.trailer_theta = self.theta
        self.trailer_x = self.hitch_x - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.cos(self.trailer_theta)
        self.trailer_y = self.hitch_y - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.sin(self.trailer_theta)


        self.goal_x, self.goal_y = self.generate_valid_point()


        self.path = [(self.x, self.y)]
        self.trailer_path = [(self.trailer_x, self.trailer_y)]
        self.hitch_path = [(self.hitch_x, self.hitch_y)]
        self.state = "moving"
        self.episode += 1


    def skip_current_training(self):
        """Pula a trajetória atual do treinamento."""
        if self.training:
            self.train_count += 1
            self.run_next_training()


    def update(self):
        """Atualiza a simulação."""
        handle_events(self)
        robot_rect = pygame.Rect(0, 0, 0, 0)
        trailer_rect = pygame.Rect(0, 0, 0, 0)


        # Move o robô e o trailer com base no modo de planejamento
        move_robot_and_trailer(self, robot_rect, trailer_rect, self.obstacles)


        # Durante o treinamento, verifica se o robô atingiu o objetivo
        if self.training and self.state == "moving":
            if (self.x is not None and self.y is not None and self.theta is not None and
                self.goal_x is not None and self.goal_y is not None):
                if has_reached_goal(self.x, self.y, self.theta, self.goal_x, self.goal_y):
                    self.train_count += 1
                    self.run_next_training()


        draw_scene(self)


def main(args=None):
    rclpy.init(args=args)
    node = RobotSim()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
    pygame.quit()


if __name__ == '__main__':
    main()
