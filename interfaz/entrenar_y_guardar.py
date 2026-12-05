"""Entrena los dos agentes con las mismas semillas e hiperparámetros de los notebooks
y guarda en modelos/ todo lo que usa la interfaz (tablas Q, curvas, registros, evaluación).

Uso:  python entrenar_y_guardar.py            (Taxi ≈ 10 s, CartPole ≈ 1–3 min)
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import gymnasium as gym
from nucleo import taxi, cartpole

CARPETA = Path(__file__).parent / "modelos"
CARPETA.mkdir(exist_ok=True)


def guardar_taxi():
    t0 = time.time()
    env = gym.make(taxi.NOMBRE_ENTORNO)
    Q, hist, reg = taxi.entrenar_qlearning(env, **taxi.BASE, semilla=taxi.SEMILLA)
    np.save(CARPETA / "taxi_Q.npy", Q)
    hist.to_csv(CARPETA / "taxi_historial.csv", index=False)
    # registro completo (~100 mil filas): se guardan los 30 primeros episodios + todas las
    # transiciones terminales + una muestra de los últimos episodios
    sel = reg[(reg.episodio <= 30) | reg.terminal | (reg.episodio >= 4990) | (reg.r == -10) & (reg.episodio <= 200)]
    sel.to_csv(CARPETA / "taxi_registro.csv", index=False)
    # los cinco casos de la sección 4.1 del notebook, con el mismo criterio de selección
    ult = reg[reg.episodio == 4990]
    casos = {
        "1. Primera actualización": reg.iloc[[0]],
        "2. Primera penalización (−10)": reg[reg.r == -10].iloc[[0]],
        "3. Primera entrega exitosa (+20, terminal)": reg[reg.terminal].iloc[[0]],
        "4. El futuro ya tiene valor (propagación)": reg[(reg.max_Q_sig > 10) & (reg.r == -1)].iloc[[0]],
        "5. Actualización tardía (casi convergida)": ult[ult.s == ult.s.iloc[0]].iloc[[0]],
    }
    pd.concat(casos.values()).assign(caso=list(casos.keys())).to_csv(CARPETA / "taxi_casos.csv", index=False)
    env_eval = gym.make(taxi.NOMBRE_ENTORNO)
    ev_q, ev_r = taxi.evaluar(env_eval, Q), taxi.evaluar(env_eval, None)
    ev_q.to_csv(CARPETA / "taxi_eval_q.csv", index=False)
    ev_r.to_csv(CARPETA / "taxi_eval_aleatorio.csv", index=False)
    meta = dict(entorno=taxi.NOMBRE_ENTORNO, gymnasium=gym.__version__, semilla=taxi.SEMILLA,
                hiperparametros=taxi.BASE, forma_Q=list(Q.shape),
                eval_q=taxi.resumen_eval(ev_q), eval_aleatorio=taxi.resumen_eval(ev_r))
    (CARPETA / "taxi_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"Taxi listo en {time.time() - t0:.0f} s | eval Q: {meta['eval_q']['recompensa media']:.2f} "
          f"({meta['eval_q']['tasa de éxito']:.0%} éxito) | aleatorio: {meta['eval_aleatorio']['recompensa media']:.2f}")


def guardar_cartpole():
    t0 = time.time()
    env = gym.make(cartpole.NOMBRE_ENTORNO)
    res = cartpole.entrenar_qlearning(env, cartpole.disc, **cartpole.BASE, semilla=cartpole.SEMILLA)
    np.save(CARPETA / "cartpole_Q_checkpoint.npy", res["Q_mejor"])
    np.save(CARPETA / "cartpole_Q_final.npy", res["Q"])
    np.save(CARPETA / "cartpole_visitas.npy", res["visitas"])
    res["historial"].to_csv(CARPETA / "cartpole_historial.csv", index=False)
    res["validacion"].to_csv(CARPETA / "cartpole_validacion.csv", index=False)
    reg = res["registro"]
    reg[(reg.episodio <= 30) | reg.terminal | reg.truncado].to_csv(CARPETA / "cartpole_registro.csv", index=False)
    tardias = reg[reg.terminal & (reg.episodio > 2000)]
    casos = {
        "1. Primera actualización": reg.iloc[[0]],
        "2. Primera caída (terminal)": reg[reg.terminal].iloc[[0]],
        "3. El futuro ya tiene valor (propagación)": reg[(~reg.terminal) & (~reg.truncado) & (reg.max_Q_sig > 20)].iloc[[0]],
        "4. Caída tardía con Q alto (penalización implícita)": tardias.loc[[tardias.Q_anterior.idxmax()]],
        "5. Truncamiento a 500 pasos (no terminal)": reg[reg.truncado].iloc[[0]],
    }
    pd.concat(casos.values()).assign(caso=list(casos.keys())).to_csv(CARPETA / "cartpole_casos.csv", index=False)
    env_eval = gym.make(cartpole.NOMBRE_ENTORNO)
    ev_q = cartpole.evaluar(env_eval, res["Q_mejor"])
    ev_f = cartpole.evaluar(env_eval, res["Q"])
    ev_r = cartpole.evaluar(env_eval, None)
    ev_q.to_csv(CARPETA / "cartpole_eval_q.csv", index=False)
    ev_f.to_csv(CARPETA / "cartpole_eval_final.csv", index=False)
    ev_r.to_csv(CARPETA / "cartpole_eval_aleatorio.csv", index=False)
    meta = dict(entorno=cartpole.NOMBRE_ENTORNO, gymnasium=gym.__version__, semilla=cartpole.SEMILLA,
                hiperparametros=cartpole.BASE, divisiones=cartpole.DIVISIONES, limites=cartpole.LIMITES,
                forma_Q=list(res["Q"].shape), episodio_checkpoint=res["ep_mejor"], validacion_checkpoint=res["valid_mejor"],
                eval_q=cartpole.resumen_eval(ev_q), eval_final=cartpole.resumen_eval(ev_f),
                eval_aleatorio=cartpole.resumen_eval(ev_r))
    (CARPETA / "cartpole_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"CartPole listo en {time.time() - t0:.0f} s | checkpoint ep. {res['ep_mejor']} | eval Q: "
          f"{meta['eval_q']['recompensa media']:.1f} | Q final: {meta['eval_final']['recompensa media']:.1f} | "
          f"aleatorio: {meta['eval_aleatorio']['recompensa media']:.1f}")


if __name__ == "__main__":
    guardar_taxi()
    guardar_cartpole()
