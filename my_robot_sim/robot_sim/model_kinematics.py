# model_kinematics.py
# --------------------------------------------------------------
# Cinemática do sistema trator–reboque (Caso A: entrada = angulo de direcao γ_F)
# Estados do modelo: {x0, y0, theta0, beta1, gamma_F}
# Saídas auxiliares: (theta1, x1, y1) e (xh, yh)  [reboque e engate]
# --------------------------------------------------------------

import math
from .constants import L0, L1, Lh1, DT, GAMMA_MAX

def clamp(v, lo, hi):
    """Limita o valor v no intervalo [lo, hi]."""
    return max(lo, min(hi, v))

def kappa0(gamma_F: float) -> float:
    """Curvatura do trator: kappa0 = tan(gamma_F) / L0."""
    return math.tan(gamma_F) / L0

def integrate_step(state: dict, v0: float, dgamma_cmd: float = 0.0):
    """
    Integra 1 passo de tempo DT da cinemática trator–reboque (Caso A).

    Parâmetros:
        state: dict com chaves {'x0','y0','theta0','beta1','gamma_F'}
        v0: velocidade longitudinal do eixo traseiro do trator (unidades da simulação)
        dgamma_cmd: incremento aplicado a gamma_F (atuador ideal com saturação no ângulo)

    Retorna:
        new_state: dict atualizado
        trailer_pose: (theta1, x1, y1)  # eixo do reboque
        hitch_pose:   (xh, yh)          # posição do engate
    """
    x0   = float(state.get('x0', 0.0))
    y0   = float(state.get('y0', 0.0))
    th0  = float(state.get('theta0', 0.0))
    b1   = float(state.get('beta1', 0.0))
    gF   = float(state.get('gamma_F', 0.0))

    # Atualiza esterçamento (limite no ângulo)
    gF = clamp(gF + float(dgamma_cmd), -GAMMA_MAX, GAMMA_MAX)

    # Derivadas do modelo (Caso A)
    kap = kappa0(gF)
    db1  = (1.0 + (Lh1 / L1) * math.cos(b1)) * kap * v0 - (math.sin(b1) / L1) * v0
    dth0 = kap * v0
    dx0  = v0 * math.cos(th0)
    dy0  = v0 * math.sin(th0)

    # Integração (Euler explícito)
    b1  += db1 * DT
    th0 += dth0 * DT
    x0  += dx0  * DT
    y0  += dy0  * DT

    # Reconstrução das poses dependentes
    th1 = th0 - b1
    xh  = x0 - Lh1 * math.cos(th0)
    yh  = y0 - Lh1 * math.sin(th0)
    x1  = xh - L1  * math.cos(th1)
    y1  = yh - L1  * math.sin(th1)

    new_state = {
        'x0': x0, 'y0': y0, 'theta0': th0,
        'beta1': b1, 'gamma_F': gF
    }
    return new_state, (th1, x1, y1), (xh, yh)

def model_to_scene(new_state: dict, trailer_pose: tuple,
                   Lc_tr: float = None, Lc_trl: float = None):
    """
    Converte do sistema de referência do modelo (eixos) para o centro geométrico
    dos retângulos desenhados na cena (trator e reboque).

    Ajuste fino: Lc_tr e Lc_trl (deslocamento eixo->centro para trator e reboque).
    Por padrão, usa-se L1/2 como aproximação.
    """
    th0 = new_state['theta0']
    x0  = new_state['x0']
    y0  = new_state['y0']
    th1, x1_axle, y1_axle = trailer_pose

    if Lc_tr  is None:
        Lc_tr  = 0.5 * L1
    if Lc_trl is None:
        Lc_trl = 0.5 * L1

    robot_cx   = x0      + Lc_tr  * math.cos(th0)
    robot_cy   = y0      + Lc_tr  * math.sin(th0)
    trailer_cx = x1_axle + Lc_trl * math.cos(th1)
    trailer_cy = y1_axle + Lc_trl * math.sin(th1)

    return (robot_cx, robot_cy, th0), (trailer_cx, trailer_cy, th1)
