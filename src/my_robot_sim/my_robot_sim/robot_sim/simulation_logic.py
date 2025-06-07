import math
import pygame
import random
import numpy as np
from .constants import (
    SPEED, ANGULAR_SPEED, GRID_WIDTH, GRID_HEIGHT, CELL_WIDTH, CELL_HEIGHT,
    NUM_ANGLES, ACTIONS, LEARNING_RATE, DISCOUNT_FACTOR, INITIAL_EPSILON,
    MIN_EPSILON, EPSILON_DECAY, ROBOT_WIDTH, ROBOT_LENGTH, HITCH_ARM_LENGTH, TRAILER_WIDTH, TRAILER_LENGTH
)




def get_state(x, y, theta):
    """Obtém o estado discretizado do robô."""
    if x is None or y is None:
        return (0, 0, 0)
    grid_x = min(int(x / CELL_WIDTH), GRID_WIDTH - 1)
    grid_y = min(int(y / CELL_HEIGHT), GRID_HEIGHT - 1)
    angle_idx = int((theta % (2 * math.pi)) / (2 * math.pi / NUM_ANGLES)) % NUM_ANGLES
    return (grid_x, grid_y, angle_idx)




def choose_action(q_table, state, episode):
    """Escolhe uma ação usando a política epsilon-greedy."""
    epsilon = max(MIN_EPSILON, INITIAL_EPSILON * (1 - episode / EPSILON_DECAY))
    if random.random() < epsilon:
        return random.choice(range(len(ACTIONS)))
    return np.argmax(q_table[state])




def get_reward(next_x, next_y, collided, action, trailer_collided, goal_x, goal_y, x, y, theta):
    """Calcula a recompensa com base na ação e estado."""
    reward = 0
    if collided:
        reward -= 200
    if trailer_collided:
        reward -= 50
    reward -= 1
    if action in ['turn_left', 'turn_right']:
        reward -= 2
    if goal_x is None or goal_y is None:
        return reward




    front_x = x + (ROBOT_WIDTH / 2) * math.cos(theta)
    front_y = y + (ROBOT_WIDTH / 2) * math.sin(theta)
    old_distance = math.hypot(goal_x - front_x, goal_y - front_y)
    next_front_x = next_x + (ROBOT_WIDTH / 2) * math.cos(theta)
    next_front_y = next_y + (ROBOT_WIDTH / 2) * math.sin(theta)
    new_distance = math.hypot(goal_x - next_front_x, goal_y - next_front_y)
    reward += (old_distance - new_distance) * 10
    if new_distance < SPEED:
        reward += 100
    return reward




def has_reached_goal(x, y, theta, goal_x, goal_y):
    if goal_x is None or goal_y is None:
        return False
   
    # Calcula as 4 pontas do retângulo do robô baseado no centro e ângulo
    half_width = ROBOT_WIDTH / 2
    half_length = ROBOT_LENGTH / 2




    # Cálculo dos vetores laterais e frontais
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)




    # Pontos dos 4 cantos do robô
    corners = [
        (x + half_length * cos_t - half_width * sin_t, y + half_length * sin_t + half_width * cos_t),
        (x + half_length * cos_t + half_width * sin_t, y + half_length * sin_t - half_width * cos_t),
        (x - half_length * cos_t + half_width * sin_t, y - half_length * sin_t - half_width * cos_t),
        (x - half_length * cos_t - half_width * sin_t, y - half_length * sin_t + half_width * cos_t)
    ]




    # Para simplificar, vou usar pygame.Rect baseado na bounding box do robô
    min_x = min(c[0] for c in corners)
    max_x = max(c[0] for c in corners)
    min_y = min(c[1] for c in corners)
    max_y = max(c[1] for c in corners)
    robot_rect = pygame.Rect(min_x, min_y, max_x - min_x, max_y - min_y)




    return robot_rect.collidepoint(goal_x, goal_y)




def move_robot_straight_line(node, robot_rect, trailer_rect):
    """Move o robô em linha reta até o objetivo, ignorando colisões."""
    if node.state != "moving" or node.goal_x is None or node.x is None:
        return




    if has_reached_goal(node.x, node.y, node.theta, node.goal_x, node.goal_y):
        return




    # Calcula a direção para o objetivo
    dx = node.goal_x - node.x
    dy = node.goal_y - node.y
    distance = math.hypot(dx, dy)




    if distance < SPEED:
        node.x, node.y = node.goal_x, node.goal_y
        node.hitch_x = node.x - (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.cos(node.theta)
        node.hitch_y = node.y - (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.sin(node.theta)
        node.trailer_x = node.hitch_x - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.cos(node.trailer_theta)
        node.trailer_y = node.hitch_y - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.sin(node.trailer_theta)
        node.path.append((node.x, node.y))
        node.hitch_path.append((node.hitch_x, node.hitch_y))
        node.trailer_path.append((node.trailer_x, node.trailer_y))
        return




    # Calcula o ângulo desejado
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




    # Move o robô na direção do objetivo
    move_distance = min(SPEED, distance)
    node.hitch_x += move_distance * math.cos(node.theta)
    node.hitch_y += move_distance * math.sin(node.theta)
    node.x = node.hitch_x + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.cos(node.theta)
    node.y = node.hitch_y + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.sin(node.theta)




    # Atualiza a posição do trailer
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




def move_robot_and_trailer(node, robot_rect, trailer_rect, obstacles):
    """Move o robô e o reboque usando a estratégia selecionada."""
    if node.training:
        move_robot_q_learning(node, robot_rect, trailer_rect, obstacles)
    elif node.planning_mode == "q_learning":
        move_robot_q_learning(node, robot_rect, trailer_rect, obstacles)
    elif node.planning_mode == "straight_line":
        move_robot_straight_line(node, robot_rect, trailer_rect)




def move_robot_q_learning(node, robot_rect, trailer_rect, obstacles):
    """Move o robô e o reboque usando Q-Learning."""
    if node.state != "moving" or node.goal_x is None:
        return




    if has_reached_goal(node.x, node.y, node.theta, node.goal_x, node.goal_y):
        return




    current_state = get_state(node.x, node.y, node.theta)
    action_idx = choose_action(node.q_table, current_state, node.episode)
    action = ACTIONS[action_idx]




    next_theta = node.theta
    if action == 'turn_left':
        next_theta += ANGULAR_SPEED
    elif action == 'turn_right':
        next_theta -= ANGULAR_SPEED




    next_hitch_x = node.hitch_x
    next_hitch_y = node.hitch_y
    if action == 'move_forward':
        next_hitch_x += SPEED * math.cos(next_theta)
        next_hitch_y += SPEED * math.sin(next_theta)




    next_x = next_hitch_x + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.cos(next_theta)
    next_y = next_hitch_y + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.sin(next_theta)




    robot_rect = pygame.Rect(next_x - ROBOT_WIDTH / 2, next_y - ROBOT_LENGTH / 2, ROBOT_WIDTH, ROBOT_LENGTH)
    collided = any(robot_rect.colliderect(ob) for ob in obstacles)




    next_trailer_x = node.trailer_x
    next_trailer_y = node.trailer_y
    if not collided:
        dx_trailer = next_hitch_x - node.trailer_x
        dy_trailer = next_hitch_y - node.trailer_y
        trailer_dist = math.hypot(dx_trailer, dy_trailer)
        if trailer_dist > 1e-5:
            next_trailer_theta = math.atan2(dy_trailer, dx_trailer)
            next_trailer_x = next_hitch_x - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.cos(next_trailer_theta)
            next_trailer_y = next_hitch_y - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.sin(next_trailer_theta)




    trailer_rect = pygame.Rect(next_trailer_x - TRAILER_WIDTH / 2, next_trailer_y - TRAILER_LENGTH / 2,
                              TRAILER_WIDTH, TRAILER_LENGTH)
    trailer_collided = any(trailer_rect.colliderect(ob) for ob in obstacles)




    reward = get_reward(next_x, next_y, collided, action, trailer_collided,
                        node.goal_x, node.goal_y, node.x, node.y, node.theta)




    if not collided:
        node.hitch_x, node.hitch_y = next_hitch_x, next_hitch_y
        node.x, node.y = next_x, next_y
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




    next_state = get_state(node.x, node.y, node.theta)
    current_q = node.q_table[current_state][action_idx]
    next_max_q = np.max(node.q_table[next_state])
    new_q = current_q + LEARNING_RATE * (reward + DISCOUNT_FACTOR * next_max_q - current_q)
    node.q_table[current_state][action_idx] = new_q