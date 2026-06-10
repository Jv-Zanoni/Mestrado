import math

# Dimensões gerais da janela de simulação
WIDTH = 1000                                            # Largura total da janela (área de simulação + painel lateral)
HEIGHT = 600                                            # Altura total da janela da simulação
CONTROL_WIDTH = 200                                     # Largura reservada para o painel lateral com botões e controles

# Dimensões físicas do trator e do reboque
ROBOT_LENGTH = 40                                       # Comprimento do trator (em pixels)
ROBOT_WIDTH = 40                                        # Largura do trator (em pixels)
TRAILER_LENGTH = 40                                     # Comprimento do reboque (em pixels)
TRAILER_WIDTH = 40                                      # Largura do reboque (em pixels)
HITCH_ARM_LENGTH = 10                                   # Distância entre o ponto de engate (hitch) e o centro do trator/trailer

# Parâmetros de movimento do robô
SPEED = 2.0                                             # Velocidade linear do trator (pixels por atualização)
ANGULAR_SPEED = 0.05                                    # Velocidade angular (radianos por atualização)

# Parâmetros do Q-Learning (discretização em grid)
GRID_WIDTH = 10                                         # Número de divisões do grid no eixo X para discretizar estados
GRID_HEIGHT = 10                                        # Número de divisões do grid no eixo Y para discretizar estados
CELL_WIDTH = (WIDTH - CONTROL_WIDTH) / GRID_WIDTH       # Largura de cada célula do grid (calculada automaticamente)
CELL_HEIGHT = HEIGHT / GRID_HEIGHT                      # Altura de cada célula do grid
NUM_ANGLES = 4                                          # Número de orientações discretas possíveis (theta) - 4 valores => 0°, 90°, 180°, 270°
ACTIONS = ['move_forward', 'turn_left', 'turn_right']   # Lista das ações possíveis que o robô pode executar
LEARNING_RATE = 0.1                                     # Taxa de aprendizado (alpha)
DISCOUNT_FACTOR = 0.9                                   # Fator de desconto (gamma)
INITIAL_EPSILON = 0.5                                   # Epsilon inicial (probabilidade inicial de explorar ações aleatórias)
MIN_EPSILON = 0.05                                      # Menor epsilon permitido (mínimo de exploração)
EPSILON_DECAY = 1500                                    # Taxa de decaimento do epsilon

# -------------------------------------------------------------------
# Parâmetros do modelo cinemático trator–reboque (Q-Learning Model)
# -------------------------------------------------------------------
L0 = 30.0        # Entre-eixos do trator (unidades compatíveis com a simulação)
L1 = 30.0        # Entre-eixos do reboque
Lh1 = 20.0       # Offset do engate medido a partir do eixo traseiro do trator

DT = 0.03        # Passo de integração do modelo (deve casar com o timer da simulação)
GAMMA_MAX = 0.6  # Limite de esterçamento (rad) ~ 34.4°
DGAMMA = 0.10    # Incremento por ação turn_left/right (rad por ciclo)
V_FWD = SPEED / DT   # Velocidade para frente padrão quando a ação é move_forward

ROLLOUT_STEPS = 8  # Horizonte de predição de colisão (nº de passos simulados à frente)

# Parâmetros do LIDAR (integração opcional)
USE_LIDAR = True
LIDAR_NUM_BEAMS = 72
LIDAR_FOV_DEGREES = 360.0
LIDAR_MAX_RANGE = 180.0
LIDAR_NOISE_STD = 0.0
LIDAR_NORMALIZE = True
LIDAR_RENDER = True
LIDAR_SWEEP_HZ = 1.5
LIDAR_SAFE_DISTANCE = 35.0
LIDAR_IMMINENT_DISTANCE = 15.0

# Pesos da recompensa (calibrados para priorizar segurança e trajetórias diretas)
REWARD_COLLISION_PENALTY = -1000.0
REWARD_TRAILER_COLLISION_PENALTY = -1200.0
REWARD_JACKKNIFE_PENALTY = -1500.0
REWARD_GOAL_REACHED = 500.0
REWARD_STEP_PENALTY = -3.0
REWARD_TURN_PENALTY = -8.0
REWARD_PROGRESS_SCALE = 25.0
REWARD_DISTANCE_TRAVELED_SCALE = -0.4
REWARD_HEADING_ERROR_SCALE = -4.0
REWARD_ARTICULATION_SCALE = -12.0
MAX_SAFE_ARTICULATION = math.radians(35.0)
MAX_ARTICULATION = math.radians(65.0)
LIDAR_IMMINENT_PENALTY = -300.0
LIDAR_PROXIMITY_SCALE = -3.0
LIDAR_CLEARANCE_BONUS = 1.0