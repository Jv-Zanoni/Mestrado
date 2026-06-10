import math
import pygame
import random
import numpy as np
from .constants import (
    SPEED, ANGULAR_SPEED, GRID_WIDTH, GRID_HEIGHT, CELL_WIDTH, CELL_HEIGHT,
    NUM_ANGLES, ACTIONS, LEARNING_RATE, DISCOUNT_FACTOR, INITIAL_EPSILON,
    MIN_EPSILON, EPSILON_DECAY, ROBOT_WIDTH, ROBOT_LENGTH, HITCH_ARM_LENGTH,
    TRAILER_WIDTH, TRAILER_LENGTH, V_FWD, DGAMMA, ROLLOUT_STEPS, Lh1,
    LIDAR_SAFE_DISTANCE, LIDAR_IMMINENT_DISTANCE,
    REWARD_COLLISION_PENALTY, REWARD_TRAILER_COLLISION_PENALTY,
    REWARD_JACKKNIFE_PENALTY, REWARD_GOAL_REACHED, REWARD_STEP_PENALTY,
    REWARD_TURN_PENALTY, REWARD_PROGRESS_SCALE, REWARD_DISTANCE_TRAVELED_SCALE,
    REWARD_HEADING_ERROR_SCALE, REWARD_ARTICULATION_SCALE, MAX_SAFE_ARTICULATION,
    MAX_ARTICULATION, LIDAR_IMMINENT_PENALTY, LIDAR_PROXIMITY_SCALE,
    LIDAR_CLEARANCE_BONUS
)
from .model_kinematics import integrate_step, model_to_scene


# --------------------------------------------------------------
# Funções de discretização e escolha de ação (Q-Learning clássico)
# --------------------------------------------------------------

def get_state(x, y, theta):
    """Obtém o estado discretizado do robô."""
    # Transforma a posição contínua em estado discreto mapeável para o Q-Learning
    if x is None or y is None:
        return (0, 0, 0)
    # Converte x para um índice de coluna de 0 até GRID_WIDTH - 1
    grid_x = min(int(x / CELL_WIDTH), GRID_WIDTH - 1)
    # Converte y para um índice de linha de 0 até GRID_HEIGHT - 1
    grid_y = min(int(y / CELL_HEIGHT), GRID_HEIGHT - 1)
    # Normaliza o ângulo para [0, 2pi) e discretiza em NUM_ANGLES intervalos
    angle_idx = int((theta % (2 * math.pi)) / (2 * math.pi / NUM_ANGLES)) % NUM_ANGLES
    # Retorna (x, y, theta) discretizados
    return (grid_x, grid_y, angle_idx)

def choose_action(q_table, state, episode):
    """Escolhe uma ação usando a política epsilon-greedy."""
    # Define epsilon de forma decrescente ao longo dos episódios
    epsilon = max(MIN_EPSILON, INITIAL_EPSILON * (1 - episode / EPSILON_DECAY))
    # Com probabilidade epsilon escolhe uma ação aleatória
    if random.random() < epsilon:
        # Escolhe uma ação aleatória de 0 até len(ACTIONS)-1
        return random.choice(range(len(ACTIONS)))
    # Caso contrário, escolhe a melhor ação (maior valor Q) para o estado atual
    return int(np.argmax(q_table[state]))

def _update_lidar(node, obstacles):
    if not getattr(node, "use_lidar", False) or node.hitch_x is None:
        node.lidar_readings = []
        node.lidar_hits = []
        node.min_lidar_distance = None
        return []

    readings = node.lidar_sensor.scan((node.hitch_x, node.hitch_y), node.theta, obstacles)
    node.lidar_readings = readings
    if readings:
        min_read = min(readings)
        max_range = node.lidar_sensor.config.max_range
        node.min_lidar_distance = min_read * max_range if node.lidar_sensor.config.normalize else min_read
    else:
        node.min_lidar_distance = None
    node.lidar_hits = node.lidar_sensor.endpoints((node.hitch_x, node.hitch_y), node.theta, readings)
    return readings

def get_observation(node):
    base_obs = [float(node.x or 0.0), float(node.y or 0.0), float(node.theta or 0.0), float(node.goal_x or 0.0), float(node.goal_y or 0.0)]
    if getattr(node, "use_lidar", False):
        return base_obs + list(getattr(node, "lidar_readings", []))
    return base_obs

def normalize_angle(angle):
    """Normaliza um ângulo para o intervalo [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def articulation_angle(tractor_theta, trailer_theta):
    """Retorna o ângulo absoluto entre trator e reboque."""
    if tractor_theta is None or trailer_theta is None:
        return 0.0
    return abs(normalize_angle(tractor_theta - trailer_theta))


def is_jackknife(tractor_theta, trailer_theta):
    """Indica se a articulação excedeu o limite físico seguro."""
    return articulation_angle(tractor_theta, trailer_theta) >= MAX_ARTICULATION


def get_reward(
    next_x, next_y, collided, action, trailer_collided, goal_x, goal_y, x, y, theta,
    min_lidar_distance=None, trailer_theta=0.0, next_trailer_theta=0.0,
    step_distance=0.0, jackknife=False, next_theta=None
):
    """Calcula recompensa priorizando segurança, avanço direto e suavidade."""
    reward = 0.0

    # Colisões e jackknife são eventos críticos/terminais para o aprendizado.
    if collided:
        reward += REWARD_COLLISION_PENALTY
    if trailer_collided:
        reward += REWARD_TRAILER_COLLISION_PENALTY
    evaluated_theta = theta if next_theta is None else next_theta
    current_articulation = articulation_angle(theta, trailer_theta)
    next_articulation = articulation_angle(evaluated_theta, next_trailer_theta)
    if jackknife or next_articulation >= MAX_ARTICULATION:
        reward += REWARD_JACKKNIFE_PENALTY

    # Penaliza tempo, caminho longo e excesso de manobra para favorecer trajetórias diretas.
    reward += REWARD_STEP_PENALTY
    reward += REWARD_DISTANCE_TRAVELED_SCALE * max(0.0, step_distance)
    if action in ['turn_left', 'turn_right']:
        reward += REWARD_TURN_PENALTY

    # Penaliza articulação crescente mesmo antes do limite de jackknife.
    safe_ratio = min(next_articulation / MAX_SAFE_ARTICULATION, 2.0)
    reward += REWARD_ARTICULATION_SCALE * (safe_ratio ** 2)
    if next_articulation > current_articulation:
        reward += REWARD_ARTICULATION_SCALE * (next_articulation - current_articulation) / MAX_SAFE_ARTICULATION

    if goal_x is None or goal_y is None:
        return reward

    # Shaping por progresso ao objetivo: recompensa aproximar, pune afastar.
    front_x = x + (ROBOT_WIDTH / 2) * math.cos(theta)
    front_y = y + (ROBOT_WIDTH / 2) * math.sin(theta)
    old_distance = math.hypot(goal_x - front_x, goal_y - front_y)

    next_front_x = next_x + (ROBOT_WIDTH / 2) * math.cos(evaluated_theta)
    next_front_y = next_y + (ROBOT_WIDTH / 2) * math.sin(evaluated_theta)
    new_distance = math.hypot(goal_x - next_front_x, goal_y - next_front_y)

    progress = old_distance - new_distance
    reward += progress * REWARD_PROGRESS_SCALE
    if progress < 0:
        reward += progress * REWARD_PROGRESS_SCALE

    # Penaliza apontar para longe do objetivo, reduzindo trajetórias curvas/desnecessárias.
    desired_theta = math.atan2(goal_y - next_y, goal_x - next_x)
    heading_error = abs(normalize_angle(desired_theta - evaluated_theta))
    reward += REWARD_HEADING_ERROR_SCALE * (heading_error / math.pi)

    if new_distance < SPEED:
        reward += REWARD_GOAL_REACHED

    # LIDAR entra apenas como margem de segurança: perto demais é caro, longe é leve bônus.
    if min_lidar_distance is not None:
        if min_lidar_distance < LIDAR_IMMINENT_DISTANCE:
            reward += LIDAR_IMMINENT_PENALTY
        elif min_lidar_distance < LIDAR_SAFE_DISTANCE:
            reward += LIDAR_PROXIMITY_SCALE * (LIDAR_SAFE_DISTANCE - min_lidar_distance)
        else:
            reward += LIDAR_CLEARANCE_BONUS

    return reward


def add_distance_traveled(node, old_x, old_y, new_x, new_y):
    """Acumula a distância translacional percorrida pelo ponto de engate."""
    if None in (old_x, old_y, new_x, new_y):
        return
    step_distance = math.hypot(new_x - old_x, new_y - old_y)
    node.distance_traveled = getattr(node, "distance_traveled", 0.0) + step_distance

def has_reached_goal(x, y, theta, goal_x, goal_y):
    """Verifica se o objetivo está na área (retângulo) do robô."""
    # Se ainda não há objetivo definido, retorna falso
    if goal_x is None or goal_y is None:
        return False

    # Calcula as 4 pontas do retângulo do robô baseado no centro e ângulo
    half_width = ROBOT_WIDTH / 2
    half_length = ROBOT_LENGTH / 2

    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    corners = [
        (x + half_length * cos_t - half_width * sin_t, y + half_length * sin_t + half_width * cos_t),
        (x + half_length * cos_t + half_width * sin_t, y + half_length * sin_t - half_width * cos_t),
        (x - half_length * cos_t + half_width * sin_t, y - half_length * sin_t - half_width * cos_t),
        (x - half_length * cos_t - half_width * sin_t, y - half_length * sin_t + half_width * cos_t)
    ]

    # Bounding box do robô (AABB) que contém o retângulo rotacionado
    min_x = min(c[0] for c in corners)
    max_x = max(c[0] for c in corners)
    min_y = min(c[1] for c in corners)
    max_y = max(c[1] for c in corners)

    robot_rect = pygame.Rect(min_x, min_y, max_x - min_x, max_y - min_y)
    # Retorna true se o objetivo estiver dentro da bounding box do robô
    return robot_rect.collidepoint(goal_x, goal_y)

# --------------------------------------------------------------
# Movimento em linha reta (modo "straight_line" original)
# --------------------------------------------------------------

def move_robot_straight_line(node):
    """Move o robô em linha reta até o objetivo, ignorando colisões."""
    # Se não está em movimento, não tem objetivo ou posição do robô indefinida, não faz nada
    if node.state != "moving" or node.goal_x is None or node.x is None:
        return
    # Verifica se já atingiu o objetivo
    if has_reached_goal(node.x, node.y, node.theta, node.goal_x, node.goal_y):
        return

    # Calcula a distância para o objetivo
    dx = node.goal_x - node.x
    dy = node.goal_y - node.y
    distance = math.hypot(dx, dy)

    # Se está a menos de um passo de distância, "encaixa" no objetivo
    if distance < SPEED:
        old_hitch_x, old_hitch_y = node.hitch_x, node.hitch_y
        node.x, node.y = node.goal_x, node.goal_y
        node.hitch_x = node.x - (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.cos(node.theta)
        node.hitch_y = node.y - (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.sin(node.theta)
        add_distance_traveled(node, old_hitch_x, old_hitch_y, node.hitch_x, node.hitch_y)
        node.trailer_x = node.hitch_x - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.cos(node.trailer_theta)
        node.trailer_y = node.hitch_y - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.sin(node.trailer_theta)
        node.path.append((node.x, node.y))
        node.hitch_path.append((node.hitch_x, node.hitch_y))
        node.trailer_path.append((node.trailer_x, node.trailer_y))
        return

    # Ângulo desejado da linha até o objetivo
    desired_theta = math.atan2(dy, dx)
    angle_diff = (desired_theta - node.theta) % (2 * math.pi)
    if angle_diff > math.pi:
        angle_diff -= 2 * math.pi
    elif angle_diff < -math.pi:
        angle_diff += 2 * math.pi

    # Ajusta a orientação gradualmente
    max_angle_change = ANGULAR_SPEED
    if abs(angle_diff) > max_angle_change:
        node.theta += max_angle_change if angle_diff > 0 else -max_angle_change
    else:
        node.theta = desired_theta

    # Move o robô na direção do objetivo (engate + trator + trailer)
    old_hitch_x, old_hitch_y = node.hitch_x, node.hitch_y
    move_distance = min(SPEED, distance)
    node.hitch_x += move_distance * math.cos(node.theta)
    node.hitch_y += move_distance * math.sin(node.theta)
    node.x = node.hitch_x + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.cos(node.theta)
    node.y = node.hitch_y + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.sin(node.theta)
    add_distance_traveled(node, old_hitch_x, old_hitch_y, node.hitch_x, node.hitch_y)

    dx_trailer = node.hitch_x - node.trailer_x
    dy_trailer = node.hitch_y - node.trailer_y
    trailer_dist = math.hypot(dx_trailer, dy_trailer)
    if trailer_dist > 1e-5:
        node.trailer_theta = math.atan2(dy_trailer, dx_trailer)
        node.trailer_x = node.hitch_x - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.cos(node.trailer_theta)
        node.trailer_y = node.hitch_y - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.sin(node.trailer_theta)

    node.path.append((node.x, node.y))
    node.hitch_path.append((node.hitch_x, node.hitch_y))
    node.trailer_path.append((node.trailer_x, node.trailer_y))

# --------------------------------------------------------------
# Movimento usando Q-Learning original (sem modelo cinemático)
# --------------------------------------------------------------

def move_robot_q_learning(node, obstacles):
    """Move o robô e o reboque usando Q-Learning simples (original)."""
    # Verifica se está em movimento e se há objetivo
    if node.state != "moving" or node.goal_x is None:
        return
    # Verifica se já chegou ao objetivo
    if has_reached_goal(node.x, node.y, node.theta, node.goal_x, node.goal_y):
        return

    _update_lidar(node, obstacles)
    # Estado atual
    current_state = get_state(node.x, node.y, node.theta)
    # Escolhe ação via política epsilon-greedy
    action_idx = choose_action(node.q_table, current_state, node.episode)
    action = ACTIONS[action_idx]

    # Determina o novo ângulo (theta) em função da ação
    next_theta = node.theta
    if action == 'turn_left':
        next_theta += ANGULAR_SPEED
    elif action == 'turn_right':
        next_theta -= ANGULAR_SPEED

    # Determina a nova posição do ponto de engate
    next_hitch_x = node.hitch_x
    next_hitch_y = node.hitch_y
    if action == 'move_forward':
        next_hitch_x += SPEED * math.cos(next_theta)
        next_hitch_y += SPEED * math.sin(next_theta)

    # Calcula posição futura do trator
    next_x = next_hitch_x + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.cos(next_theta)
    next_y = next_hitch_y + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.sin(next_theta)

    # Verifica colisão do trator (bounding box simples)
    robot_rect = pygame.Rect(next_x - ROBOT_WIDTH / 2, next_y - ROBOT_LENGTH / 2, ROBOT_WIDTH, ROBOT_LENGTH)
    collided = any(robot_rect.colliderect(ob) for ob in obstacles)

    # Calcula posição futura do trailer
    next_trailer_x = node.trailer_x
    next_trailer_y = node.trailer_y
    next_trailer_theta = node.trailer_theta
    if not collided:
        dx_trailer = next_hitch_x - node.trailer_x
        dy_trailer = next_hitch_y - node.trailer_y
        trailer_dist = math.hypot(dx_trailer, dy_trailer)
        if trailer_dist > 1e-5:
            next_trailer_theta = math.atan2(dy_trailer, dx_trailer)
            next_trailer_x = next_hitch_x - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.cos(next_trailer_theta)
            next_trailer_y = next_hitch_y - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.sin(next_trailer_theta)

    trailer_rect = pygame.Rect(next_trailer_x - TRAILER_WIDTH / 2,
                               next_trailer_y - TRAILER_LENGTH / 2,
                               TRAILER_WIDTH, TRAILER_LENGTH)
    trailer_collided = any(trailer_rect.colliderect(ob) for ob in obstacles)
    jackknife = is_jackknife(next_theta, next_trailer_theta)
    step_distance = math.hypot(next_hitch_x - node.hitch_x, next_hitch_y - node.hitch_y)

    # Calcula recompensa
    reward = get_reward(
        next_x, next_y, collided, action, trailer_collided,
        node.goal_x, node.goal_y, node.x, node.y, node.theta,
        getattr(node, "min_lidar_distance", None),
        node.trailer_theta, next_trailer_theta, step_distance, jackknife, next_theta
    )


    # Se não houve colisão nem jackknife, atualiza o estado
    if not collided and not trailer_collided and not jackknife:
        old_hitch_x, old_hitch_y = node.hitch_x, node.hitch_y
        node.hitch_x, node.hitch_y = next_hitch_x, next_hitch_y
        node.x, node.y = next_x, next_y
        add_distance_traveled(node, old_hitch_x, old_hitch_y, node.hitch_x, node.hitch_y)
        node.theta = next_theta
        node.hitch_theta = node.theta
        node.path.append((node.x, node.y))
        node.hitch_path.append((node.hitch_x, node.hitch_y))

        dx_trailer = node.hitch_x - node.trailer_x
        dy_trailer = node.hitch_y - node.trailer_y
        trailer_dist = math.hypot(dx_trailer, dy_trailer)
        if trailer_dist > 1e-5:
            node.trailer_theta = math.atan2(dy_trailer, dx_trailer)
            node.trailer_x = node.hitch_x - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.cos(node.trailer_theta)
            node.trailer_y = node.hitch_y - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.sin(node.trailer_theta)
            node.trailer_path.append((node.trailer_x, node.trailer_y))

    # Atualiza a tabela Q
    next_state = get_state(node.x, node.y, node.theta)
    current_q = node.q_table[current_state][action_idx]
    next_max_q = np.max(node.q_table[next_state])
    new_q = current_q + LEARNING_RATE * (reward + DISCOUNT_FACTOR * next_max_q - current_q)
    node.q_table[current_state][action_idx] = new_q

# --------------------------------------------------------------
# Auxiliares de colisão para o modelo cinemático (Q-Learning Model)
# --------------------------------------------------------------

def rotated_rect_aabb(cx, cy, theta, w, h):
    """
    Retorna uma pygame.Rect (AABB) que contém o retângulo rotacionado
    de centro (cx, cy), ângulo theta e dimensões w x h.
    """
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    half_w = w / 2.0
    half_h = h / 2.0

    corners = [
        (cx + half_w * cos_t - half_h * sin_t, cy + half_w * sin_t + half_h * cos_t),
        (cx + half_w * cos_t + half_h * sin_t, cy + half_w * sin_t - half_h * cos_t),
        (cx - half_w * cos_t + half_h * sin_t, cy - half_w * sin_t - half_h * cos_t),
        (cx - half_w * cos_t - half_h * sin_t, cy - half_w * sin_t + half_h * cos_t),
    ]
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return pygame.Rect(min_x, min_y, max_x - min_x, max_y - min_y)

def predict_collision(node, first_action, obstacles):
    """
    Faz um rollout curto (ROLLOUT_STEPS) usando o modelo cinemático
    para prever se uma ação leva à colisão (trator ou reboque).
    """
    # Snapshot do estado do modelo
    state = {
        'x0': node.x0,
        'y0': node.y0,
        'theta0': node.theta0,
        'beta1': node.beta1,
        'gamma_F': node.gamma_F,
    }

    # Evita singularidades geométricas e satura incrementos por passo
    max_dgamma = 0.95 * DGAMMA

    def action_to_cmd(a):
        # Entradas do modelo: [zeta_F, v0].
        # Aqui mantemos v0 constante e mapeamos a ação discreta para zeta_F.
        if a == 'turn_left':
            return (V_FWD, +max_dgamma)
        if a == 'turn_right':
            return (V_FWD, -max_dgamma)
        return (V_FWD, 0.0)

    for k in range(ROLLOUT_STEPS):
        # Aplica a ação candidata apenas no 1º passo e depois "segue reto".
        step_action = first_action if k == 0 else 'move_forward'
        v0, dgam = action_to_cmd(step_action)
        state, (th1, x1, y1), (xh, yh) = integrate_step(state, v0, dgam)
        (rcx, rcy, rth), (tcx, tcy, tth) = model_to_scene(state, (th1, x1, y1))

        rbox = rotated_rect_aabb(rcx, rcy, rth, ROBOT_WIDTH, ROBOT_LENGTH)
        tbox = rotated_rect_aabb(tcx, tcy, tth, TRAILER_WIDTH, TRAILER_LENGTH)

        if any(rbox.colliderect(ob) for ob in obstacles):
            return True
        if any(tbox.colliderect(ob) for ob in obstacles):
            return True
        if is_jackknife(rth, tth):
            return True

    return False

# --------------------------------------------------------------
# Movimento usando Q-Learning + modelo cinemático (Q-Learning Model)
# --------------------------------------------------------------

def move_robot_q_learning_model(node, obstacles):
    """
    Usa Q-Learning "base" para planejar e executar o movimento (lógica original),
    mas faz um pré-check de segurança com o modelo cinemático antes de executar.
    """
    # Só anda se estiver em movimento e com objetivo definido
    if node.state != "moving" or node.goal_x is None:
        return

    # Se já atingiu o objetivo, não faz nada
    if has_reached_goal(node.x, node.y, node.theta, node.goal_x, node.goal_y):
        return

    # Estado discreto atual
    current_state = get_state(node.x, node.y, node.theta)

    # Escolha de ação via epsilon-greedy
    original_action_idx = choose_action(node.q_table, current_state, node.episode)
    action = ACTIONS[original_action_idx]

    # Shield: verifica se a ação leva à colisão
    chosen_action = action
    if predict_collision(node, action, obstacles):
        # Ordem de fallback: mantém segurança e reduz oscilação
        alternatives = ['move_forward', 'turn_left', 'turn_right']
        if action in alternatives:
            alternatives.remove(action)
        for a in alternatives:
            if not predict_collision(node, a, obstacles):
                chosen_action = a
                break
        else:
            # Se todas colidem, mantém a original para o RL aprender penalização.
            chosen_action = action

    # ------------------------------------------------------------------
    # Execução do passo: mantém a mesma base do Q-Learning original
    # (para evitar drift/círculos do modo puramente cinemático).
    # ------------------------------------------------------------------
    next_theta = node.theta
    if chosen_action == 'turn_left':
        next_theta += ANGULAR_SPEED
    elif chosen_action == 'turn_right':
        next_theta -= ANGULAR_SPEED

    next_hitch_x = node.hitch_x
    next_hitch_y = node.hitch_y
    if chosen_action == 'move_forward':
        next_hitch_x += SPEED * math.cos(next_theta)
        next_hitch_y += SPEED * math.sin(next_theta)

    next_x = next_hitch_x + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.cos(next_theta)
    next_y = next_hitch_y + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.sin(next_theta)

    robot_rect = pygame.Rect(next_x - ROBOT_WIDTH / 2, next_y - ROBOT_LENGTH / 2, ROBOT_WIDTH, ROBOT_LENGTH)
    collided = any(robot_rect.colliderect(ob) for ob in obstacles)

    next_trailer_x = node.trailer_x
    next_trailer_y = node.trailer_y
    next_trailer_theta = node.trailer_theta
    if not collided:
        dx_trailer = next_hitch_x - node.trailer_x
        dy_trailer = next_hitch_y - node.trailer_y
        trailer_dist = math.hypot(dx_trailer, dy_trailer)
        if trailer_dist > 1e-5:
            next_trailer_theta = math.atan2(dy_trailer, dx_trailer)
            next_trailer_x = next_hitch_x - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.cos(next_trailer_theta)
            next_trailer_y = next_hitch_y - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.sin(next_trailer_theta)

    trailer_rect = pygame.Rect(next_trailer_x - TRAILER_WIDTH / 2,
                               next_trailer_y - TRAILER_LENGTH / 2,
                               TRAILER_WIDTH, TRAILER_LENGTH)
    trailer_collided = any(trailer_rect.colliderect(ob) for ob in obstacles)
    jackknife = is_jackknife(next_theta, next_trailer_theta)
    step_distance = math.hypot(next_hitch_x - node.hitch_x, next_hitch_y - node.hitch_y)

    # Calcula recompensa compatível com o código original
    _update_lidar(node, obstacles)
    reward = get_reward(
        next_x, next_y, collided, chosen_action, trailer_collided,
        node.goal_x, node.goal_y, node.x, node.y, node.theta,
        getattr(node, "min_lidar_distance", None),
        node.trailer_theta, next_trailer_theta, step_distance, jackknife, next_theta
    )


    # Só atualiza estados se não houve colisão nem jackknife
    if not collided and not trailer_collided and not jackknife:
        old_hitch_x, old_hitch_y = node.hitch_x, node.hitch_y
        node.hitch_x, node.hitch_y = next_hitch_x, next_hitch_y
        node.x, node.y = next_x, next_y
        add_distance_traveled(node, old_hitch_x, old_hitch_y, node.hitch_x, node.hitch_y)
        node.theta = next_theta
        node.hitch_theta = node.theta

        dx_trailer = node.hitch_x - node.trailer_x
        dy_trailer = node.hitch_y - node.trailer_y
        trailer_dist = math.hypot(dx_trailer, dy_trailer)
        if trailer_dist > 1e-5:
            node.trailer_theta = math.atan2(dy_trailer, dx_trailer)
            node.trailer_x = node.hitch_x - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.cos(node.trailer_theta)
            node.trailer_y = node.hitch_y - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.sin(node.trailer_theta)

        # Salva trajetórias
        node.path.append((node.x, node.y))
        node.hitch_path.append((node.hitch_x, node.hitch_y))
        node.trailer_path.append((node.trailer_x, node.trailer_y))

        # Sincroniza o estado do modelo cinemático com a pose realmente executada.
        node.theta0 = node.theta
        node.x0 = node.hitch_x + Lh1 * math.cos(node.theta0)
        node.y0 = node.hitch_y + Lh1 * math.sin(node.theta0)
        node.beta1 = node.theta - node.trailer_theta
        # Evita acúmulo de esterçamento que induz órbitas no predictor.
        node.gamma_F = 0.0

    # Atualiza a Q-table (regra do Q-Learning)
    next_state = get_state(node.x, node.y, node.theta)
    # Importante: atualizar a ação realmente executada (após shield),
    # e não necessariamente a ação originalmente amostrada.
    executed_action_idx = ACTIONS.index(chosen_action)
    current_q = node.q_table[current_state][executed_action_idx]
    next_max_q = np.max(node.q_table[next_state])
    new_q = current_q + LEARNING_RATE * (reward + DISCOUNT_FACTOR * next_max_q - current_q)
    node.q_table[current_state][executed_action_idx] = new_q

# --------------------------------------------------------------
# Seleção do modo de movimento
# --------------------------------------------------------------

def move_robot_and_trailer(node, obstacles):
    """Move o robô e o reboque usando a estratégia selecionada."""
    # Durante o treinamento, usa o modo selecionado pelo usuário:
    # - "q_learning"         -> Q-Learning simples
    # - "q_learning_model"   -> Q-Learning com modelo cinemático
    # - "straight_line"      -> não faz muito sentido treinar, mas deixamos como está
    if getattr(node, 'training', False):
        if node.planning_mode == "q_learning_model":
            move_robot_q_learning_model(node, obstacles)
        elif node.planning_mode == "q_learning":
            move_robot_q_learning(node, obstacles)
        elif node.planning_mode == "straight_line":
            move_robot_straight_line(node)
        _update_lidar(node, obstacles)
        return

    # Fora do modo treinamento, usa o modo selecionado no painel
    if node.planning_mode == "q_learning":
        move_robot_q_learning(node, obstacles)
    elif node.planning_mode == "q_learning_model":
        move_robot_q_learning_model(node, obstacles)
    elif node.planning_mode == "straight_line":
        move_robot_straight_line(node)


    _update_lidar(node, obstacles)