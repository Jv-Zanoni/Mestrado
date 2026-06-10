import math
import pygame
from .constants import (
    WIDTH, HEIGHT, CONTROL_WIDTH, ROBOT_WIDTH, ROBOT_LENGTH,
    TRAILER_WIDTH, TRAILER_LENGTH, HITCH_ARM_LENGTH,
    LIDAR_SAFE_DISTANCE, LIDAR_IMMINENT_DISTANCE
)

def draw_button(screen, font, text, rect, color=(200, 200, 200)):
    """Desenha um botão na interface gráfica."""
    # Desenha um retângulo do botão com a cor definida
    pygame.draw.rect(screen, color, rect)
    # Renderiza o texto do botão com a fonte definida, cor preta
    label = font.render(text, True, (0, 0, 0))
    # Centraliza o texto dentro do retângulo do botão
    label_rect = label.get_rect(center=rect.center)
    # Desenha o texto na tela
    screen.blit(label, label_rect)

def draw_rotated_rect(screen, cx, cy, angle, w, h, color):
    """Desenha um retângulo rotacionado em torno do centro (cx, cy)."""
    # Cria uma superfície
    rect = pygame.Surface((w, h), pygame.SRCALPHA)
    # Preenche a superfície com a cor desejada
    rect.fill(color)
    # Rotaciona a superfície. Inverte o sinal para manter a convenção de ângulo usada na simulação.
    rotated = pygame.transform.rotate(rect, -math.degrees(angle))
    # Ajusta a posição da superfície rotacionada para que o centro dela coincida com (cx, cy)
    rect_center = rotated.get_rect(center=(int(cx), int(cy)))
    # Desenha o retângulo rotacionado na tela
    screen.blit(rotated, rect_center)
    # Retorna o retângulo na tela (para possíveis colisões, etc.)
    return pygame.Rect(rect_center.x, rect_center.y, rect_center.width, rect_center.height)


def draw_lidar(node):
    """Desenha o LIDAR como uma varredura giratória sobre os dados processados."""
    if not getattr(node, "use_lidar", False) or not getattr(node, "lidar_render", False):
        return
    if node.hitch_x is None:
        return

    origin = (int(node.hitch_x), int(node.hitch_y))
    hits = getattr(node, "lidar_hits", [])
    if not hits:
        return

    # Desenha parte dos feixes processados em cinza/laranja para indicar o mapa sensoriado
    # sem poluir a tela. Todos os feixes continuam sendo calculados em _update_lidar().
    sample_step = max(1, len(hits) // 24)
    for idx, ((px, py), hit) in enumerate(hits):
        if idx % sample_step != 0:
            continue
        end = (int(px), int(py))
        color = (255, 170, 60) if hit else (190, 215, 215)
        pygame.draw.line(node.screen, color, origin, end, 1)
        if hit:
            pygame.draw.circle(node.screen, (255, 80, 0), end, 2)

    # Simula a cabeça giratória do sensor: um feixe destacado percorre os raios
    # usando o relógio do pygame, como um LIDAR 2D real em varredura contínua.
    sweep_hz = max(0.1, float(getattr(node, "lidar_sweep_hz", 1.0)))
    sweep_idx = int((pygame.time.get_ticks() / 1000.0) * sweep_hz * len(hits)) % len(hits)
    (sweep_px, sweep_py), sweep_hit = hits[sweep_idx]
    sweep_end = (int(sweep_px), int(sweep_py))
    sweep_color = (0, 210, 0) if not sweep_hit else (255, 50, 0)

    # Pequeno rastro para deixar claro visualmente que o sensor está rodando.
    for trail in range(1, 5):
        trail_idx = (sweep_idx - trail) % len(hits)
        (trail_px, trail_py), _ = hits[trail_idx]
        pygame.draw.line(
            node.screen,
            (90, max(80, 220 - trail * 35), 90),
            origin,
            (int(trail_px), int(trail_py)),
            1
        )

    pygame.draw.line(node.screen, sweep_color, origin, sweep_end, 3)
    pygame.draw.circle(node.screen, sweep_color, sweep_end, 4 if sweep_hit else 3)

    # Corpo do sensor no ponto de engate.
    pygame.draw.circle(node.screen, (0, 0, 0), origin, 7, 2)
    pygame.draw.circle(node.screen, (0, 210, 0), origin, 3)


def draw_lidar_status(node, top):
    """Mostra no overlay o estado e o processamento do LIDAR."""
    if not getattr(node, "use_lidar", False):
        status = "LIDAR: desligado"
        color = (80, 80, 80)
    else:
        readings = getattr(node, "lidar_readings", [])
        min_distance = getattr(node, "min_lidar_distance", None)
        if min_distance is None:
            min_text = "sem leitura"
            color = (80, 80, 80)
        elif min_distance < LIDAR_IMMINENT_DISTANCE:
            min_text = f"min: {min_distance:.1f} px (perigo)"
            color = (190, 0, 0)
        elif min_distance < LIDAR_SAFE_DISTANCE:
            min_text = f"min: {min_distance:.1f} px (atenção)"
            color = (200, 120, 0)
        else:
            min_text = f"min: {min_distance:.1f} px (livre)"
            color = (0, 120, 0)
        status = f"LIDAR: ativo | feixes: {len(readings)} | {min_text}"

    lidar_text = node.font.render(status, True, color)
    lidar_bg = pygame.Rect(10, top, lidar_text.get_width() + 16, lidar_text.get_height() + 12)
    pygame.draw.rect(node.screen, (255, 255, 255), lidar_bg)
    pygame.draw.rect(node.screen, color, lidar_bg, 1)
    node.screen.blit(lidar_text, (lidar_bg.x + 8, lidar_bg.y + 6))


def draw_scene(node):
    """Desenha todos os elementos da simulação na tela."""
    # Preenche a tela inteira com branco
    node.screen.fill((255, 255, 255))
    # Desenha o retângulo da área de atuação do robô
    pygame.draw.rect(node.screen, (240, 240, 240), (0, 0, WIDTH - CONTROL_WIDTH, HEIGHT))

    # Desenha os obstáculos
    for ob in node.obstacles:
        pygame.draw.rect(node.screen, (80, 80, 80), ob)

    # Trajetória do trator (lista de pontos x, y)
    if len(node.path) > 1:
        pygame.draw.lines(
            node.screen,
            (100, 100, 255),  # azul claro
            False,            # False = não fecha o polígono, apenas liga os pontos
            [(int(x), int(y)) for x, y in node.path],
            1                 # espessura da linha
        )

    # Trajetória do trailer (lista de pontos x, y)
    if len(node.trailer_path) > 1:
        pygame.draw.lines(
            node.screen,
            (150, 180, 255),  # azul ainda mais claro
            False,
            [(int(x), int(y)) for x, y in node.trailer_path],
            1
        )

    # Trajetória do ponto de engate (lista de pontos x, y)
    if len(node.hitch_path) > 1:
        pygame.draw.lines(
            node.screen,
            (50, 50, 50),  # cinza escuro
            False,
            [(int(x), int(y)) for x, y in node.hitch_path],
            1
        )

    # Desenha o trailer se já existe posição calculada
    if node.trailer_x is not None:
        draw_rotated_rect(node.screen, node.trailer_x, node.trailer_y, node.trailer_theta, TRAILER_WIDTH, TRAILER_LENGTH, (0, 150, 255))

    # Desenha o trator se já existe posição calculada
    if node.x is not None:
        draw_rotated_rect(node.screen, node.x, node.y, node.theta, ROBOT_WIDTH, ROBOT_LENGTH, (0, 0, 255))

    # Desenha o ponto de engate e barras de ligação
    if node.hitch_x is not None and node.hitch_y is not None:
        # Desenha o ponto de engate como um pequeno círculo preto
        pygame.draw.circle(node.screen, (0, 0, 0), (int(node.hitch_x), int(node.hitch_y)), 5)

        # Calcula a posição da parte traseira do robô (lado oposto ao engate)
        robot_rear_x = node.hitch_x + HITCH_ARM_LENGTH * math.cos(node.theta)
        robot_rear_y = node.hitch_y + HITCH_ARM_LENGTH * math.sin(node.theta)

        # Linha ligando o ponto de engate até a parte traseira do robô
        pygame.draw.line(node.screen, (0, 0, 0), (int(node.hitch_x), int(node.hitch_y)), (int(robot_rear_x), int(robot_rear_y)), 2)

        # Calcula a frente do trailer a partir do ponto de engate na direção contrária de trailer_theta
        trailer_front_x = node.hitch_x - HITCH_ARM_LENGTH * math.cos(node.trailer_theta)
        trailer_front_y = node.hitch_y - HITCH_ARM_LENGTH * math.sin(node.trailer_theta)

        # Linha ligando o ponto de engate até a parte frontal do trailer
        pygame.draw.line(node.screen, (0, 0, 0), (int(node.hitch_x), int(node.hitch_y)), (int(trailer_front_x), int(trailer_front_y)), 2)

    draw_lidar(node)

    # Desenho do ponto final da trajetória
    if node.goal_x is not None:
        # Desenha o ponto de destino como um pequeno círculo vermelho
        pygame.draw.circle(node.screen, (255, 0, 0), (int(node.goal_x), int(node.goal_y)), 5)

    # Métrica: distância percorrida acumulada pelo centro do trator
    distance_text = node.font.render(
        f"Distância percorrida: {getattr(node, 'distance_traveled', 0.0):.1f} px",
        True,
        (0, 0, 0)
    )
    distance_bg = pygame.Rect(10, 10, distance_text.get_width() + 16, distance_text.get_height() + 12)
    pygame.draw.rect(node.screen, (255, 255, 255), distance_bg)
    pygame.draw.rect(node.screen, (0, 0, 0), distance_bg, 1)
    node.screen.blit(distance_text, (distance_bg.x + 8, distance_bg.y + 6))
    draw_lidar_status(node, distance_bg.bottom + 8)

    # Área lateral dos controles (painel)
    pygame.draw.rect(node.screen, (220, 220, 220), (WIDTH - CONTROL_WIDTH, 0, CONTROL_WIDTH, HEIGHT))

    # Definição das posições dos botões e textos no painel
    btn_q_learning_rect       = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 20, 160, 40)   # Botão "Q-Learning"
    btn_q_learning_model_rect = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 70, 160, 40)   # Botão "Q-Learning Model"
    btn_straight_line_rect    = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 120, 160, 40)  # Botão "Straight Line"
    btn_start_rect            = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 170, 160, 40)  # Botão "Iniciar"
    btn_stop_rect             = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 220, 160, 40)  # Botão "Parar"
    btn_clear_rect            = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 270, 160, 40)  # Botão "Limpar Trajetória"
    btn_train_rect            = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 320, 160, 40)  # Botão "Treinar"
    btn_skip_rect             = pygame.Rect(WIDTH - CONTROL_WIDTH + 20, 370, 160, 40)  # Botão "Pular Treino"

    # Posições de labels e campos de entrada de texto
    label_obstacles_pos   = (WIDTH - CONTROL_WIDTH + 20, 430)   # Label "Número de objetos"
    input_obstacles_pos_y = 450                                 # Caixa de texto de obstáculos
    label_trainings_pos   = (WIDTH - CONTROL_WIDTH + 20, 500)   # Label "Número de treinos"
    input_trainings_pos_y = 520                                 # Caixa de texto de treinos
    # Posições de textos de progresso de treinamento
    train_label_pos    = (WIDTH - CONTROL_WIDTH + 20, 570)      # Texto "Treinos concluídos"
    train_progress_pos = (WIDTH - CONTROL_WIDTH + 20, 590)      # Texto "X/Y"

    # Desenho dos botões do painel lateral
    draw_button(
        node.screen, node.font, "Q-Learning", btn_q_learning_rect,
        (173, 216, 230) if node.planning_mode == "q_learning" else (200, 200, 200)
    )
    draw_button(
        node.screen, node.font, "Q-Learning Model", btn_q_learning_model_rect,
        (173, 216, 230) if node.planning_mode == "q_learning_model" else (200, 200, 200)
    )
    draw_button(
        node.screen, node.font, "Straight Line", btn_straight_line_rect,
        (173, 216, 230) if node.planning_mode == "straight_line" else (200, 200, 200)
    )
    draw_button(node.screen, node.font, "Iniciar", btn_start_rect)
    draw_button(node.screen, node.font, "Parar", btn_stop_rect)
    draw_button(node.screen, node.font, "Limpar Trajetória", btn_clear_rect)
    draw_button(node.screen, node.font, "Treinar", btn_train_rect)
    if node.training:
        draw_button(node.screen, node.font, "Pular Treino", btn_skip_rect)

    # Campo de texto: número de obstáculos
    label_obstacles = node.font.render("Número de objetos:", True, (0, 0, 0))
    node.screen.blit(label_obstacles, label_obstacles_pos)
    pygame.draw.rect(node.screen, (255, 255, 255),
                     pygame.Rect(node.input_box.x, input_obstacles_pos_y,
                                 node.input_box.width, node.input_box.height))
    pygame.draw.rect(node.screen, (0, 0, 0),
                     pygame.Rect(node.input_box.x, input_obstacles_pos_y,
                                 node.input_box.width, node.input_box.height),
                     2 if node.input_active else 1)
    txt_surface_obstacles = node.font.render(node.input_text, True, (0, 0, 0))
    node.screen.blit(txt_surface_obstacles, (node.input_box.x + 5, input_obstacles_pos_y + 8))

    # Campo de texto: número de treinamentos
    label_trainings = node.font.render("Número de treinos:", True, (0, 0, 0))
    node.screen.blit(label_trainings, label_trainings_pos)
    pygame.draw.rect(node.screen, (255, 255, 255),
                     pygame.Rect(node.input_trainings_box.x, input_trainings_pos_y,
                                 node.input_trainings_box.width, node.input_trainings_box.height))
    pygame.draw.rect(node.screen, (0, 0, 0),
                     pygame.Rect(node.input_trainings_box.x, input_trainings_pos_y,
                                 node.input_trainings_box.width, node.input_trainings_box.height),
                     2 if node.input_trainings_active else 1)
    txt_surface_trainings = node.font.render(node.input_trainings_text, True, (0, 0, 0))
    node.screen.blit(txt_surface_trainings, (node.input_trainings_box.x + 5, input_trainings_pos_y + 8))

    # Texto de progresso de treinamento
    train_label = node.font.render("Treinos concluídos", True, (0, 0, 0))
    node.screen.blit(train_label, train_label_pos)
    train_progress = node.font.render(f"{node.train_count}/{node.total_trainings}", True, (0, 0, 0))
    node.screen.blit(train_progress, train_progress_pos)

    # Mensagem temporária quando o treinamento termina
    if hasattr(node, 'training_finished') and node.training_finished:
        current_time = pygame.time.get_ticks()
        if current_time - node.training_finished_time < 5000:
            message = node.font.render("Treinamento Concluído!", True, (0, 128, 0))
            message_pos = (WIDTH // 2 - message.get_width() // 2, HEIGHT // 2)
            node.screen.blit(message, message_pos)

    # Atualiza a tela com tudo que foi desenhado acima
    pygame.display.flip()

    # Controla o FPS da simulação
    node.clock.tick(60)
