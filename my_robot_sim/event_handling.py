import math
import rclpy
import pygame
from .constants import WIDTH, CONTROL_WIDTH, HITCH_ARM_LENGTH, ROBOT_WIDTH, TRAILER_WIDTH, Lh1

def handle_events(node):
    """Lida com todos os eventos do usuário (mouse, teclado, fechar janela)."""

    # Percorre todos os eventos pendentes na fila do pygame
    for event in pygame.event.get():
        # Evento: fechar a janela da simulação
        if event.type == pygame.QUIT:
            # Encerra o ROS2
            rclpy.shutdown()
            # Encerra o pygame
            pygame.quit()

        # Evento: clique do mouse
        elif event.type == pygame.MOUSEBUTTONDOWN:
            # Pega as coordenadas do clique do mouse
            mx, my = event.pos

            # Seleção dos campos de entrada de texto
            # Verifica se o clique foi dentro do campo "número de obstáculos"
            if node.input_box.collidepoint(mx, my):
                # Ativa edição do campo de obstáculos
                node.input_active = True
                # Desativa o campo de número de treinos
                node.input_trainings_active = False

            # Verifica se o clique foi dentro do campo "número de treinos"
            elif node.input_trainings_box.collidepoint(mx, my):
                # Ativa edição do campo de treinos
                node.input_trainings_active = True
                # Desativa o campo de número de obstáculos
                node.input_active = False
            else:
                # Clique fora dos campos: desativa ambos
                node.input_active = False
                node.input_trainings_active = False

            # Clique na área do painel de controles
            # Se o clique estiver no painel lateral (x >= limite do campo de simulação)
            if mx >= WIDTH - CONTROL_WIDTH:

                # Botão "Q-Learning" (seleciona modo de planejamento Q-Learning simples)
                if 20 <= my <= 60:
                    node.planning_mode = "q_learning"

                # Botão "Q-Learning Model" (Q-Learning com modelo cinemático)
                elif 70 <= my <= 110:
                    node.planning_mode = "q_learning_model"

                # Botão "Straight Line"
                elif 120 <= my <= 160:
                    node.planning_mode = "straight_line"

                # Botão "Iniciar" — inicia uma nova simulação manual
                elif 170 <= my <= 210:
                    # Lê o número de obstáculos inserido pelo usuário
                    try:
                        # Garante valor mínimo 0; se o texto não for número, cai no except
                        node.num_obstaculos = max(0, int(node.input_text))
                    except ValueError:
                        # Entrada inválida => usa 0 obstáculos
                        node.num_obstaculos = 0
                    # Reseta variáveis da simulação (posição, trajetórias, etc.)
                    node.reset()
                    # Se ainda não houve treinamento, gera obstáculos aleatórios
                    if not node.has_trained:
                        node.gerar_obstaculos()
                    # Zera o contador de treinos manuais
                    node.train_count = 0
                    # Muda o estado para "waiting_origin" (aguardando o usuário clicar no ponto de origem)
                    node.state = "waiting_origin"

                # Botão "Parar" — interrompe a simulação e volta ao estado inicial
                elif 220 <= my <= 260:
                    # Reseta variáveis
                    node.reset()
                    # Volta para o estado de "esperando partida"
                    node.state = "waiting_start"

                # Botão "Limpar Trajetória" — apenas limpa as listas de pontos desenhados
                elif 270 <= my <= 310:
                    node.path.clear()
                    node.trailer_path.clear()
                    node.hitch_path.clear()
                    node.distance_traveled = 0.0

                # Botão "Treinar" — inicia processo de treinamento com Q-Learning
                elif 320 <= my <= 360:
                    # Só inicia se não estiver em treinamento no momento
                    if not hasattr(node, 'training') or not node.training:
                        node.start_training()

                # Botão "Pular Treino" — somente aparece quando está em treinamento
                elif 370 <= my <= 410 and node.training:
                    node.skip_current_training()

                # Após tratar um clique em qualquer botão do painel, não precisa
                # continuar processando o resto deste evento
                return

            # Clique na área do cenário - definição de origem e objetivo
            # Se o estado atual aguarda a definição da origem do movimento
            if node.state == "waiting_origin":
                # Define o ponto de engate (hitch) como a posição clicada
                node.hitch_x, node.hitch_y = mx, my
                # Define a orientação inicial do robô e do trailer como 0 rad (apontando para a direita)
                node.theta = 0.0
                node.hitch_theta = node.theta
                node.trailer_theta = node.theta

                # Calcula a posição do trator
                node.x = node.hitch_x + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.cos(node.theta)
                node.y = node.hitch_y + (HITCH_ARM_LENGTH + ROBOT_WIDTH / 2) * math.sin(node.theta)
                # Calcula a posição do trailer
                node.trailer_x = node.hitch_x - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.cos(node.trailer_theta)
                node.trailer_y = node.hitch_y - (HITCH_ARM_LENGTH + TRAILER_WIDTH / 2) * math.sin(node.trailer_theta)

                # Inicializa as trajetórias com o ponto inicial do trator, trailer e hitch
                node.path = [(node.x, node.y)]
                node.trailer_path = [(node.trailer_x, node.trailer_y)]
                node.hitch_path = [(node.hitch_x, node.hitch_y)]
                node.distance_traveled = 0.0

                # Inicializa também o estado do modelo cinemático a partir do ponto de engate
                node.theta0 = node.theta
                node.x0 = node.hitch_x + Lh1 * math.cos(node.theta0)
                node.y0 = node.hitch_y + Lh1 * math.sin(node.theta0)
                node.beta1 = 0.0
                node.gamma_F = 0.0

                # Muda o estado para "moving": a simulação agora vai começar a se mover
                node.state = "moving"

            # Se já está em movimento, o clique agora define o objetivo (goal)
            elif node.state == "moving":
                # Define o ponto de destino como o local clicado
                node.goal_x, node.goal_y = mx, my
                # Incrementa o número de episódios (útil para o Q-Learning)
                node.episode += 1
        
        # Evento: tecla pressionada - usado para editar os campos numéricos
        elif event.type == pygame.KEYDOWN:
            # Se o campo de número de obstáculos está ativo
            if node.input_active:
                if event.key == pygame.K_RETURN:
                    # Enter: finaliza edição do campo
                    node.input_active = False
                elif event.key == pygame.K_BACKSPACE:
                    # Backspace: apaga o último caractere
                    node.input_text = node.input_text[:-1]
                elif event.unicode.isdigit():
                    # Apenas dígitos são aceitos para esse campo
                    node.input_text += event.unicode

            # Se o campo de número de treinamentos está ativo
            elif node.input_trainings_active:
                if event.key == pygame.K_RETURN:
                    # Enter: finaliza edição do campo de treinos
                    node.input_trainings_active = False
                elif event.key == pygame.K_BACKSPACE:
                    # Apaga o último caractere
                    node.input_trainings_text = node.input_trainings_text[:-1]
                elif event.unicode.isdigit():
                    # Apenas números são aceitos
                    node.input_trainings_text += event.unicode
