import math
import rclpy
import pygame
from .constants import WIDTH, CONTROL_WIDTH, HITCH_ARM_LENGTH, ROBOT_WIDTH, TRAILER_WIDTH




def handle_events(node):
    """Lida com eventos do usuário (cliques, teclado)."""
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            rclpy.shutdown()
            pygame.quit()




        elif event.type == pygame.MOUSEBUTTONDOWN:
            mx, my = event.pos
            # Verifica clique no campo de número de obstáculos
            if node.input_box.collidepoint(mx, my):
                node.input_active = True
                node.input_trainings_active = False
            # Verifica clique no campo de número de treinamentos
            elif node.input_trainings_box.collidepoint(mx, my):
                node.input_trainings_active = True
                node.input_active = False
            else:
                node.input_active = False
                node.input_trainings_active = False




            if mx >= WIDTH - CONTROL_WIDTH:
                if 20 <= my <= 60:  # Botão "Q-Learning"
                    node.planning_mode = "q_learning"
                elif 70 <= my <= 110:  # Botão "Straight Line"
                    node.planning_mode = "straight_line"
                elif 120 <= my <= 160:  # Botão "Iniciar"
                    try:
                        node.num_obstaculos = max(0, int(node.input_text))
                    except ValueError:
                        node.num_obstaculos = 0
                    node.reset()
                    if not node.has_trained:
                        node.gerar_obstaculos()
                    node.train_count = 0
                    node.state = "waiting_origin"
                elif 170 <= my <= 210:  # Botão "Parar"
                    node.reset()
                    node.state = "waiting_start"
                elif 220 <= my <= 260:  # Botão "Limpar Trajetória"
                    node.path.clear()
                    node.trailer_path.clear()
                    node.hitch_path.clear()
                elif 270 <= my <= 310:  # Botão "Treinar"
                    if not hasattr(node, 'training') or not node.training:
                        node.start_training()
                elif 320 <= my <= 360 and node.training:  # Botão "Pular Treino"
                    node.skip_current_training()
                return




            if node.state == "waiting_origin":
                node.hitch_x, node.hitch_y = mx, my
                node.theta = 0.0
                node.hitch_theta = node.theta
                node.x = node.hitch_x + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.cos(node.theta)
                node.y = node.hitch_y + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.sin(node.theta)
                node.trailer_theta = node.theta
                node.trailer_x = node.hitch_x - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.cos(node.trailer_theta)
                node.trailer_y = node.hitch_y - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.sin(node.trailer_theta)
                node.state = "moving"
                node.path = [(node.x, node.y)]
                node.trailer_path = [(node.trailer_x, node.trailer_y)]
                node.hitch_path = [(node.hitch_x, node.hitch_y)]
            elif node.state == "moving":
                node.goal_x, node.goal_y = mx, my
                node.episode += 1




        elif event.type == pygame.KEYDOWN:
            if node.input_active:
                if event.key == pygame.K_RETURN:
                    node.input_active = False
                elif event.key == pygame.K_BACKSPACE:
                    node.input_text = node.input_text[:-1]
                elif event.unicode.isdigit():
                    node.input_text += event.unicode
            elif node.input_trainings_active:
                if event.key == pygame.K_RETURN:
                    node.input_trainings_active = False
                elif event.key == pygame.K_BACKSPACE:
                    node.input_trainings_text = node.input_trainings_text[:-1]
                elif event.unicode.isdigit():
                    node.input_trainings_text += event.unicode