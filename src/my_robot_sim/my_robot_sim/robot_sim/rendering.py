import math
import pygame
from .constants import WIDTH, HEIGHT, CONTROL_WIDTH, ROBOT_WIDTH, ROBOT_LENGTH, TRAILER_WIDTH, TRAILER_LENGTH, HITCH_ARM_LENGTH




def draw_button(screen, font, text, rect, color=(200, 200, 200)):
    """Desenha um botão na interface."""
    pygame.draw.rect(screen, color, rect)
    label = font.render(text, True, (0, 0, 0))
    label_rect = label.get_rect(center=rect.center)
    screen.blit(label, label_rect)




def draw_rotated_rect(screen, cx, cy, angle, w, h, color):
    """Desenha um retângulo rotacionado."""
    rect = pygame.Surface((w, h), pygame.SRCALPHA)
    rect.fill(color)
    rotated = pygame.transform.rotate(rect, -math.degrees(angle))
    rect_center = rotated.get_rect(center=(int(cx), int(cy)))
    screen.blit(rotated, rect_center)
    return pygame.Rect(rect_center.x, rect_center.y, rect_center.width, rect_center.height)




def draw_scene(node):
    """Desenha todos os elementos da simulação."""
    node.screen.fill((255, 255, 255))
    pygame.draw.rect(node.screen, (240, 240, 240), (0, 0, WIDTH - CONTROL_WIDTH, HEIGHT))




    for ob in node.obstacles:
        pygame.draw.rect(node.screen, (80, 80, 80), ob)




    if len(node.path) > 1:
        pygame.draw.lines(node.screen, (100, 100, 255), False, [(int(x), int(y)) for x, y in node.path], 1)




    if len(node.trailer_path) > 1:
        pygame.draw.lines(node.screen, (150, 180, 255), False, [(int(x), int(y)) for x, y in node.trailer_path], 1)




    if len(node.hitch_path) > 1:
        pygame.draw.lines(node.screen, (50, 50, 50), False, [(int(x), int(y)) for x, y in node.hitch_path], 1)




    if node.trailer_x is not None:
        draw_rotated_rect(node.screen, node.trailer_x, node.trailer_y, node.trailer_theta,
                          TRAILER_WIDTH, TRAILER_LENGTH, (0, 150, 255))




    if node.x is not None:
        draw_rotated_rect(node.screen, node.x, node.y, node.theta,
                          ROBOT_WIDTH, ROBOT_LENGTH, (0, 0, 255))




    if node.hitch_x is not None and node.hitch_y is not None:
        pygame.draw.circle(node.screen, (0, 0, 0), (int(node.hitch_x), int(node.hitch_y)), 5)
        robot_rear_x = node.hitch_x + HITCH_ARM_LENGTH * math.cos(node.theta)
        robot_rear_y = node.hitch_y + HITCH_ARM_LENGTH * math.sin(node.theta)
        pygame.draw.line(node.screen, (0, 0, 0), (int(node.hitch_x), int(node.hitch_y)),
                         (int(robot_rear_x), int(robot_rear_y)), 2)
        trailer_front_x = node.hitch_x - HITCH_ARM_LENGTH * math.cos(node.trailer_theta)
        trailer_front_y = node.hitch_y - HITCH_ARM_LENGTH * math.sin(node.trailer_theta)
        pygame.draw.line(node.screen, (0, 0, 0), (int(node.hitch_x), int(node.hitch_y)),
                         (int(trailer_front_x), int(trailer_front_y)), 2)




    if node.goal_x is not None:
        pygame.draw.circle(node.screen, (255, 0, 0), (int(node.goal_x), int(node.goal_y)), 5)




    # Área dos controles
    pygame.draw.rect(node.screen, (220, 220, 220), (WIDTH - CONTROL_WIDTH, 0, CONTROL_WIDTH, HEIGHT))




    # Ajuste vertical para botões e labels com espaçamento reduzido
    btn_q_learning_rect = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 20, 160, 40)      # y=20 a 60
    btn_straight_line_rect = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 70, 160, 40)   # y=70 a 110
    btn_start_rect = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 120, 160, 40)          # y=120 a 160
    btn_stop_rect = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 170, 160, 40)           # y=170 a 210
    btn_clear_rect = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 220, 160, 40)          # y=220 a 260
    btn_train_rect = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 270, 160, 40)          # y=270 a 310
    btn_skip_rect = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 320, 160, 40)           # y=320 a 360
    label_obstacles_pos = (WIDTH - CONTROL_WIDTH + 20, 400)                         # y=400
    input_obstacles_pos_y = 420                                                     # y=420 a 460
    label_trainings_pos = (WIDTH - CONTROL_WIDTH + 20, 470)                         # y=470
    input_trainings_pos_y = 490                                                     # y=490 a 530
    train_label_pos = (WIDTH - CONTROL_WIDTH + 20, 540)                             # y=540
    train_progress_pos = (WIDTH - CONTROL_WIDTH + 20, 560)                          # y=560




    draw_button(node.screen, node.font, "Q-Learning", btn_q_learning_rect, (173, 216, 230) if node.planning_mode == "q_learning" else (200, 200, 200))
    draw_button(node.screen, node.font, "Straight Line", btn_straight_line_rect, (173, 216, 230) if node.planning_mode == "straight_line" else (200, 200, 200))
    draw_button(node.screen, node.font, "Iniciar", btn_start_rect)
    draw_button(node.screen, node.font, "Parar", btn_stop_rect)
    draw_button(node.screen, node.font, "Limpar Trajetória", btn_clear_rect)
    draw_button(node.screen, node.font, "Treinar", btn_train_rect)
    if node.training:
        draw_button(node.screen, node.font, "Pular Treino", btn_skip_rect)




    # Campo para número de objetos
    label_obstacles = node.font.render("Número de objetos:", True, (0, 0, 0))
    node.screen.blit(label_obstacles, label_obstacles_pos)
    pygame.draw.rect(node.screen, (255, 255, 255), pygame.Rect(node.input_box.x, input_obstacles_pos_y, node.input_box.width, node.input_box.height))
    pygame.draw.rect(node.screen, (0, 0, 0), pygame.Rect(node.input_box.x, input_obstacles_pos_y, node.input_box.width, node.input_box.height), 2 if node.input_active else 1)
    txt_surface_obstacles = node.font.render(node.input_text, True, (0, 0, 0))
    node.screen.blit(txt_surface_obstacles, (node.input_box.x + 5, input_obstacles_pos_y + 8))




    # Campo para número de treinamentos
    label_trainings = node.font.render("Número de treinos:", True, (0, 0, 0))
    node.screen.blit(label_trainings, label_trainings_pos)
    pygame.draw.rect(node.screen, (255, 255, 255), pygame.Rect(node.input_trainings_box.x, input_trainings_pos_y, node.input_trainings_box.width, node.input_trainings_box.height))
    pygame.draw.rect(node.screen, (0, 0, 0), pygame.Rect(node.input_trainings_box.x, input_trainings_pos_y, node.input_trainings_box.width, node.input_trainings_box.height), 2 if node.input_trainings_active else 1)
    txt_surface_trainings = node.font.render(node.input_trainings_text, True, (0, 0, 0))
    node.screen.blit(txt_surface_trainings, (node.input_trainings_box.x + 5, input_trainings_pos_y + 8))




    # Exibe "Treinos concluídos"
    train_label = node.font.render("Treinos concluídos", True, (0, 0, 0))
    node.screen.blit(train_label, train_label_pos)




    # Exibe o número de treinos em andamento
    train_progress = node.font.render(f"{node.train_count}/{node.total_trainings}", True, (0, 0, 0))
    node.screen.blit(train_progress, train_progress_pos)




    # Exibe mensagem temporária quando o treinamento termina
    if hasattr(node, 'training_finished') and node.training_finished:
        current_time = pygame.time.get_ticks()
        if current_time - node.training_finished_time < 5000:
            message = node.font.render("Treinamento Concluído!", True, (0, 128, 0))
            message_pos = (WIDTH // 2 - message.get_width() // 2, HEIGHT // 2)
            node.screen.blit(message, message_pos)




    pygame.display.flip()
    node.clock.tick(60)
