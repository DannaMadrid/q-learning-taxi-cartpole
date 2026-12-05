"""Q-learning tabular para CartPole-v1 con discretización 3×3×6×12.

Código tomado de Qlearning_CartPole.ipynb (mismas semillas, hiperparámetros y checkpoint
de validación) para que las tablas Q guardadas reproduzcan los resultados del notebook.
"""
import numpy as np
import pandas as pd
import gymnasium as gym

NOMBRE_ENTORNO = "CartPole-v1"
SEMILLA = 1
SEMILLAS_VALID = range(5_000_000, 5_000_020)
SEMILLAS_EVAL = range(10_000, 10_100)
SEMILLAS_DEMO = [7, 21, 2026]
ACCIONES = ["← Empujar izquierda", "→ Empujar derecha"]
VARIABLES = ["Posición del carro x (m)", "Velocidad del carro ẋ (m/s)",
             "Ángulo de la barra θ (rad)", "Velocidad angular θ̇ (rad/s)"]
CORTAS = ["x", "ẋ", "θ", "θ̇"]
DIVISIONES = (3, 3, 6, 12)
LIMITES = (2.4, 2.0, 0.2095, 3.0)
BASE = dict(episodios=6000, alpha=0.10, gamma=0.99, epsilon_inicial=1.0, epsilon_minimo=0.0, decaimiento=0.999)
MAX_PASOS = 500


class Discretizador:
    """Convierte una observación continua de 4 variables en un índice entero de fila de la tabla Q."""
    def __init__(self, divisiones, limites):
        self.divisiones = tuple(divisiones)
        self.limites = tuple(limites)
        self.bordes = [np.linspace(-L, L, k + 1)[1:-1] for k, L in zip(divisiones, limites)]
        self.n_estados = int(np.prod(divisiones))

    def indices(self, obs):
        return tuple(int(np.digitize(obs[i], self.bordes[i])) for i in range(4))

    def __call__(self, obs):
        return int(np.ravel_multi_index(self.indices(obs), self.divisiones))


disc = Discretizador(DIVISIONES, LIMITES)


def politica_greedy(env, Q, disc, semillas, max_pasos=MAX_PASOS):
    pasos = []
    for sd in semillas:
        o, _ = env.reset(seed=int(sd)); s = disc(o)
        for t in range(1, max_pasos + 1):
            o, r, term, trunc, _ = env.step(int(np.argmax(Q[s]))); s = disc(o)
            if term or trunc:
                break
        pasos.append(t)
    return np.array(pasos)


def entrenar_qlearning(entorno, disc, episodios=6000, alpha=0.10, gamma=0.99,
                       epsilon_inicial=1.0, epsilon_minimo=0.0, decaimiento=0.999,
                       semilla=SEMILLA, registrar_hasta=300, validar_cada=100, epsilon_validar=0.2):
    rng = np.random.default_rng(semilla)
    Q = np.zeros((disc.n_estados, entorno.action_space.n))
    visitas = np.zeros(disc.n_estados, dtype=int)
    historial, registro, validacion = [], [], []
    mejor = {"valid": -1, "episodio": 0, "Q": Q.copy()}
    for ep in range(1, episodios + 1):
        o, _ = entorno.reset(seed=semilla * 100_000 + ep)
        s = disc(o)
        epsilon = max(epsilon_minimo, epsilon_inicial * decaimiento ** (ep - 1))
        total, pasos = 0.0, 0
        registrar_todo = ep <= registrar_hasta
        while True:
            explorar = rng.random() < epsilon
            a = int(rng.integers(2)) if explorar else int(np.argmax(Q[s]))
            o2, r, terminado, truncado, _ = entorno.step(a)
            s2 = disc(o2); pasos += 1; visitas[s] += 1
            q_ant = Q[s, a]
            max_q_sig = 0.0 if terminado else float(np.max(Q[s2]))
            objetivo = r if terminado else r + gamma * max_q_sig
            error_td = objetivo - q_ant
            Q[s, a] = q_ant + alpha * error_td                     # ← actualización de Q-learning
            if registrar_todo or terminado or truncado:
                registro.append((ep, pasos, s, a, s2, r, q_ant, max_q_sig, objetivo, error_td, Q[s, a],
                                 terminado, truncado, explorar, epsilon, *np.round(o2, 4)))
            total += r; s = s2
            if terminado or truncado:
                break
        historial.append((ep, total, pasos, epsilon, pasos >= 500))
        if validar_cada and ep % validar_cada == 0 and epsilon < epsilon_validar:
            v = politica_greedy(entorno, Q, disc, SEMILLAS_VALID).mean()
            validacion.append((ep, v))
            if v > mejor["valid"]:
                mejor = {"valid": v, "episodio": ep, "Q": Q.copy()}
    historial = pd.DataFrame(historial, columns=["episodio", "recompensa", "pasos", "epsilon", "exito"])
    columnas = ["episodio", "paso", "s", "a", "s_sig", "r", "Q_anterior", "max_Q_sig", "objetivo", "error_td",
                "Q_nuevo", "terminal", "truncado", "exploró", "epsilon", "x", "ẋ", "θ", "θ̇"]
    return dict(Q=Q, Q_mejor=mejor["Q"], ep_mejor=mejor["episodio"], valid_mejor=mejor["valid"],
                historial=historial, registro=pd.DataFrame(registro, columns=columnas),
                validacion=pd.DataFrame(validacion, columns=["episodio", "pasos_validacion"]), visitas=visitas)


def evaluar(entorno, Q=None, disc=disc, semillas=SEMILLAS_EVAL, max_pasos=MAX_PASOS):
    filas = []
    for sd in semillas:
        o, _ = entorno.reset(seed=int(sd))
        rng = np.random.default_rng(int(sd) + 1)
        total = 0.0
        for t in range(1, max_pasos + 1):
            a = int(np.argmax(Q[disc(o)])) if Q is not None else int(rng.integers(2))
            o, r, term, trunc, _ = entorno.step(a); total += r
            if term or trunc:
                break
        filas.append({"semilla": int(sd), "recompensa": total, "pasos": t, "exito": t >= 500,
                      "causa": "tiempo (500)" if t >= 500 else ("ángulo" if abs(o[2]) > 0.2095 else "posición")})
    return pd.DataFrame(filas)


def resumen_eval(df):
    return {"recompensa media": df.recompensa.mean(), "desv. estándar": df.recompensa.std(),
            "tasa de éxito (500 pasos)": df.exito.mean(), "pasos medios": df.pasos.mean(),
            "mín. pasos": df.pasos.min()}


def jugar_episodio(Q, semilla, max_pasos=MAX_PASOS, aleatorio=False):
    """Juega un episodio consultando Q (argmax). Q NO se modifica."""
    env = gym.make(NOMBRE_ENTORNO, render_mode="rgb_array")
    o, _ = env.reset(seed=int(semilla))
    rng = np.random.default_rng(int(semilla) + 1)
    pasos = []
    imagen = env.render()
    term = trunc = False
    for paso in range(1, max_pasos + 1):
        s = disc(o); q = Q[s].copy()
        a = int(rng.integers(2)) if aleatorio else int(np.argmax(q))
        o2, r, term, trunc, _ = env.step(a)
        pasos.append(dict(paso=paso, imagen=imagen, obs=o.copy(), s=s, indices=disc.indices(o), q=q,
                          accion=a, r=float(r), terminado=bool(term), truncado=bool(trunc)))
        imagen = env.render(); o = o2
        if term or trunc:
            break
    s = disc(o)
    pasos.append(dict(paso=len(pasos) + 1, imagen=imagen, obs=o.copy(), s=s, indices=disc.indices(o),
                      q=Q[s].copy(), accion=None, r=0.0, terminado=bool(term), truncado=bool(trunc), final=True))
    env.close()
    return pasos
