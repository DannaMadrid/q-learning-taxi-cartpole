"""Q-learning tabular para Taxi-v4.

Código tomado de Qlearning_Taxi.ipynb (mismas semillas e hiperparámetros) para que
las tablas Q guardadas reproduzcan exactamente los resultados del notebook.
"""
import numpy as np
import pandas as pd
import gymnasium as gym

NOMBRE_ENTORNO = "Taxi-v4"
SEMILLA = 42
SEMILLAS_EVAL = range(10_000, 10_100)
SEMILLAS_DEMO = [7, 21, 2026]
ACCIONES = ["Sur ↓", "Norte ↑", "Este →", "Oeste ←", "Recoger", "Dejar"]
LUGARES = ["R", "G", "Y", "B", "en taxi"]
BASE = dict(episodios=5000, alpha=0.10, gamma=0.99, epsilon_inicial=1.0,
            epsilon_minimo=0.01, decaimiento=0.999)
MAX_PASOS = 200

_u = gym.make(NOMBRE_ENTORNO).unwrapped


def describir(s):
    f, c, p, d = _u.decode(int(s))
    return f"taxi=({f},{c}), pasajero={LUGARES[p]}, destino={LUGARES[d]}"


def entrenar_qlearning(entorno, episodios=5000, alpha=0.10, gamma=0.99,
                       epsilon_inicial=1.0, epsilon_minimo=0.01, decaimiento=0.999,
                       semilla=SEMILLA, registrar=True):
    """Q-learning tabular con ε-greedy. Devuelve Q, historial por episodio y registro de actualizaciones."""
    rng = np.random.default_rng(semilla)
    n_s, n_a = entorno.observation_space.n, entorno.action_space.n
    Q = np.zeros((n_s, n_a))
    historial, registro = [], []
    for ep in range(1, episodios + 1):
        estado, _ = entorno.reset(seed=semilla * 100_000 + ep)
        epsilon = max(epsilon_minimo, epsilon_inicial * decaimiento ** (ep - 1))
        total, pasos, penalizaciones, exito = 0.0, 0, 0, False
        while True:
            explorar = rng.random() < epsilon
            accion = int(rng.integers(n_a)) if explorar else int(np.argmax(Q[estado]))
            sig, r, terminado, truncado, _ = entorno.step(accion)
            pasos += 1
            q_ant = Q[estado, accion]
            max_q_sig = 0.0 if terminado else float(np.max(Q[sig]))
            objetivo = r if terminado else r + gamma * max_q_sig
            error_td = objetivo - q_ant
            Q[estado, accion] = q_ant + alpha * error_td            # ← actualización de Q-learning
            if registrar:
                registro.append((ep, pasos, estado, accion, sig, r, q_ant, max_q_sig,
                                 objetivo, error_td, Q[estado, accion], terminado, truncado, explorar, epsilon))
            total += r
            penalizaciones += int(r == -10)
            estado = sig
            if terminado or truncado:
                exito = bool(terminado)
                break
        historial.append((ep, total, pasos, epsilon, exito, penalizaciones))
    historial = pd.DataFrame(historial, columns=["episodio", "recompensa", "pasos", "epsilon", "exito", "penalizaciones"])
    columnas = ["episodio", "paso", "s", "a", "s_sig", "r", "Q_anterior", "max_Q_sig",
                "objetivo", "error_td", "Q_nuevo", "terminal", "truncado", "exploró", "epsilon"]
    registro = pd.DataFrame(registro, columns=columnas) if registrar else None
    return Q, historial, registro


def evaluar(entorno, Q=None, semillas=SEMILLAS_EVAL, max_pasos=MAX_PASOS):
    """Política greedy de Q (sin exploración ni actualizaciones) o agente aleatorio si Q es None."""
    filas = []
    for sd in semillas:
        estado, _ = entorno.reset(seed=int(sd))
        rng = np.random.default_rng(int(sd) + 1)
        total, pasos, ilegales, exito = 0.0, 0, 0, False
        for pasos in range(1, max_pasos + 1):
            accion = int(np.argmax(Q[estado])) if Q is not None else int(rng.integers(entorno.action_space.n))
            estado, r, term, trunc, _ = entorno.step(accion)
            total += r; ilegales += int(r == -10)
            if term or trunc:
                exito = bool(term); break
        filas.append({"semilla": int(sd), "recompensa": total, "pasos": pasos, "exito": exito, "ilegales": ilegales})
    return pd.DataFrame(filas)


def resumen_eval(df):
    ex = df[df.exito]
    return {"recompensa media": df.recompensa.mean(), "desv. estándar": df.recompensa.std(),
            "tasa de éxito": df.exito.mean(), "pasos medios": df.pasos.mean(),
            "recogidas/entregas penalizadas (media)": df.ilegales.mean(),
            "pasos medios en episodios exitosos": ex.pasos.mean() if len(ex) else np.nan}


def jugar_episodio(Q, semilla, max_pasos=MAX_PASOS, aleatorio=False):
    """Juega un episodio consultando Q (argmax). Q NO se modifica.
    Devuelve una lista de pasos con la imagen, el estado, la fila de Q y la acción."""
    env = gym.make(NOMBRE_ENTORNO, render_mode="rgb_array")
    estado, _ = env.reset(seed=int(semilla))
    rng = np.random.default_rng(int(semilla) + 1)
    pasos = []
    imagen = env.render()
    for paso in range(1, max_pasos + 1):
        q = Q[estado].copy()
        accion = int(rng.integers(6)) if aleatorio else int(np.argmax(q))
        sig, r, term, trunc, _ = env.step(accion)
        pasos.append(dict(paso=paso, imagen=imagen, s=int(estado), descripcion=describir(estado),
                          q=q, accion=accion, r=float(r), s_sig=int(sig), terminado=bool(term),
                          truncado=bool(trunc)))
        imagen = env.render()
        estado = sig
        if term or trunc:
            break
    pasos.append(dict(paso=len(pasos) + 1, imagen=imagen, s=int(estado), descripcion=describir(estado),
                      q=Q[estado].copy(), accion=None, r=0.0, s_sig=None, terminado=True, truncado=False, final=True))
    env.close()
    return pasos
