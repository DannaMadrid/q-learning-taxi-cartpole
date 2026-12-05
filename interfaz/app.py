"""Interfaz gráfica del proyecto final de Q-learning tabular (Taxi-v4 y CartPole-v1).

Ejecutar desde esta carpeta:
    streamlit run app.py

La interfaz NO entrena: carga las tablas Q guardadas en modelos/ (generadas por
entrenar_y_guardar.py con las mismas semillas que los notebooks) y solo las consulta.
"""
import json
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from nucleo import taxi, cartpole

CARPETA = Path(__file__).parent / "modelos"
AZUL, NARANJA, VERDE, ROJO, GRIS = "#257de0", "#f47230", "#008a17", "#ec4647", "#9c9c9c"

st.set_page_config(page_title="Q-learning tabular · Taxi y CartPole", page_icon="🤖", layout="wide")


# ---------------------------------------------------------------- carga de datos
@st.cache_resource
def cargar_tablas():
    faltan = [f for f in ["taxi_Q.npy", "cartpole_Q_checkpoint.npy", "cartpole_Q_final.npy"]
              if not (CARPETA / f).exists()]
    if faltan:
        return None
    return {
        "taxi": np.load(CARPETA / "taxi_Q.npy"),
        "cartpole_checkpoint": np.load(CARPETA / "cartpole_Q_checkpoint.npy"),
        "cartpole_final": np.load(CARPETA / "cartpole_Q_final.npy"),
    }


@st.cache_data
def cargar_csv(nombre):
    return pd.read_csv(CARPETA / nombre)


@st.cache_data
def cargar_meta(nombre):
    return json.loads((CARPETA / nombre).read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Jugando el episodio…")
def episodio(entorno, semilla, aleatorio, clave_tabla):
    Q = cargar_tablas()[clave_tabla]
    huella_antes = hash(Q.tobytes())
    modulo = taxi if entorno == "Taxi" else cartpole
    pasos = modulo.jugar_episodio(Q, semilla, aleatorio=aleatorio)
    sin_cambios = hash(Q.tobytes()) == huella_antes
    return pasos, sin_cambios


TABLAS = cargar_tablas()
if TABLAS is None:
    st.error("No se encontraron las tablas Q en la carpeta `modelos/`. "
             "Ejecuta primero `python entrenar_y_guardar.py` (tarda menos de un minuto).")
    st.stop()

# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    st.title("🤖 Q-learning tabular")
    entorno = st.radio("Entorno", ["Taxi", "CartPole"], horizontal=True,
                       help="Taxi-v4: 500 estados discretos, 6 acciones. CartPole-v1: 4 variables continuas discretizadas en 648 estados.")
    semilla = int(st.number_input("Semilla del episodio", min_value=0, max_value=10_000_000, value=7, step=1,
                                  help="Fija el estado inicial del episodio. Las semillas de la demo del notebook son 7, 21 y 2026."))
    agente = st.radio("Agente", ["Q-learning (greedy)", "Aleatorio"],
                      help="Greedy: en cada estado elige la acción con mayor Q. Aleatorio: acción al azar (línea base).")
    if entorno == "CartPole":
        tabla_cp = st.radio("Tabla Q de CartPole", ["Checkpoint (mejor validación)", "Último episodio"],
                            help="El checkpoint es la tabla con mejor desempeño en validación durante el entrenamiento (episodio 3200).")
        clave_tabla = "cartpole_checkpoint" if tabla_cp.startswith("Checkpoint") else "cartpole_final"
    else:
        clave_tabla = "taxi"
    st.divider()
    st.caption("La interfaz solo **consulta** las tablas Q. Para reentrenarlas usa `python entrenar_y_guardar.py`.")

modulo = taxi if entorno == "Taxi" else cartpole
Q = TABLAS[clave_tabla]
ACC = modulo.ACCIONES
pref = "taxi" if entorno == "Taxi" else "cartpole"

st.header(f"{'🚕 Taxi-v4' if entorno == 'Taxi' else '🛒 CartPole-v1'} · Q-learning tabular")

pest = st.tabs(["▶️ Episodio paso a paso", "📈 Entrenamiento", "📊 Evaluación", "🧮 Actualización de Q", "🗺️ Política aprendida"])


# ================================================================ 1. EPISODIO
with pest[0]:
    st.info("**Modo evaluación.** El agente solo **consulta** la tabla Q: en cada estado toma la acción con mayor valor "
            "(argmax de la fila, resaltada en verde). Aquí la tabla **no se modifica**.", icon="🔎")
    pasos, sin_cambios = episodio(entorno, semilla, agente == "Aleatorio", clave_tabla)
    n = len(pasos)
    clave_paso = f"paso_{entorno}_{semilla}_{agente}_{clave_tabla}"
    if clave_paso not in st.session_state:
        st.session_state[clave_paso] = 0

    def mover(delta=None, a=None):
        st.session_state[clave_paso] = a if a is not None else int(np.clip(st.session_state[clave_paso] + delta, 0, n - 1))

    controles = st.columns([1, 1, 1, 1, 2, 4])
    controles[0].button("⏮", on_click=mover, kwargs=dict(a=0), help="Ir al inicio", width="stretch")
    controles[1].button("◀", on_click=mover, kwargs=dict(delta=-1), help="Paso anterior", width="stretch")
    controles[2].button("▶", on_click=mover, kwargs=dict(delta=1), help="Paso siguiente", width="stretch")
    controles[3].button("⏭", on_click=mover, kwargs=dict(a=n - 1), help="Ir al final", width="stretch")
    reproducir = controles[4].button("🎬 Reproducir", width="stretch", help="Anima el episodio desde el paso actual")
    velocidad = controles[5].select_slider("Velocidad", ["lenta", "normal", "rápida"], value="normal", label_visibility="collapsed")
    st.slider("Paso del episodio", 0, n - 1, key=clave_paso)

    zona = st.empty()

    def dibujar(i):
        p = pasos[i]
        with zona.container():
            izq, der = st.columns([1, 1.15])
            with izq:
                st.image(p["imagen"], width="stretch",
                         caption=(f"Paso {i} de {n - 1} · estado final" if p.get("final")
                                  else f"Paso {i} de {n - 1} · estado antes de actuar"))
            with der:
                st.markdown(f"**Estado s = {p['s']}**")
                if entorno == "Taxi":
                    st.caption(p["descripcion"])
                else:
                    o = p["obs"]
                    st.caption(f"x = {o[0]:.3f} m · ẋ = {o[1]:.3f} m/s · θ = {np.degrees(o[2]):.2f}° · θ̇ = {o[3]:.3f} rad/s "
                               f"→ índices (i_x, i_ẋ, i_θ, i_θ̇) = {p['indices']}")
                q = p["q"]
                mejor = int(np.argmax(q))
                fila = pd.DataFrame({"Acción": ACC, "Q(s, a)": q,
                                     "": ["✅ elegida" if (p["accion"] == k) else "" for k in range(len(ACC))]})
                if agente == "Aleatorio" and p["accion"] is not None and p["accion"] != mejor:
                    fila.loc[mejor, ""] = "(argmax)"

                def resaltar(r):
                    return ["background-color: #d4edda; font-weight: 600" if r.name == p["accion"] else "" for _ in r]
                st.dataframe(fila.style.apply(resaltar, axis=1).format({"Q(s, a)": "{:.4f}"}),
                             hide_index=True, width="stretch")
                datos = fila.assign(color=["elegida" if k == p["accion"] else "otra" for k in range(len(ACC))])
                graf = alt.Chart(datos).mark_bar(cornerRadiusEnd=4).encode(
                    x=alt.X("Q(s, a):Q", title="Q(s, a)"),
                    y=alt.Y("Acción:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
                    color=alt.Color("color:N", scale=alt.Scale(domain=["elegida", "otra"], range=[VERDE, GRIS]), legend=None),
                    tooltip=["Acción", alt.Tooltip("Q(s, a):Q", format=".4f")])
                st.altair_chart(graf, width="stretch", height=max(38 * len(ACC), 120))
                if p.get("final"):
                    if entorno == "Taxi":
                        st.success(f"Episodio terminado en {n - 1} pasos. Recompensa total: "
                                   f"{sum(x['r'] for x in pasos):.0f}.")
                    else:
                        msg = "llegó al límite de 500 pasos (truncado)" if p["truncado"] else "terminó (la barra cayó o el carro salió)"
                        st.success(f"El episodio {msg} tras {n - 1} pasos. Recompensa total: {sum(x['r'] for x in pasos):.0f}.")
                else:
                    st.markdown(f"Acción tomada: **{ACC[p['accion']]}** → recompensa r = **{p['r']:.0f}**")

    if reproducir:
        demora = {"lenta": 0.5, "normal": 0.2, "rápida": 0.05}[velocidad]
        salto = 1 if entorno == "Taxi" else {"lenta": 1, "normal": 3, "rápida": 8}[velocidad]
        inicio = st.session_state[clave_paso] if st.session_state[clave_paso] < n - 1 else 0
        for i in list(range(inicio, n, salto)) + [n - 1]:
            dibujar(i)
            time.sleep(demora)
    else:
        dibujar(st.session_state[clave_paso])

    total = sum(x["r"] for x in pasos)
    m = st.columns(4)
    m[0].metric("Pasos del episodio", n - 1)
    m[1].metric("Recompensa total", f"{total:.0f}")
    if entorno == "Taxi":
        m[2].metric("Acciones ilegales (−10)", sum(1 for x in pasos if x["r"] == -10))
        m[3].metric("¿Entregó al pasajero?", "Sí" if pasos[-2]["terminado"] else "No")
    else:
        m[2].metric("¿Llegó a 500 pasos?", "Sí" if n - 1 >= 500 else "No")
        m[3].metric("Tabla usada", "Checkpoint" if clave_tabla == "cartpole_checkpoint" else "Último episodio")
    st.caption(("✔ Se verificó que la tabla Q es idéntica antes y después del episodio."
                if sin_cambios else "⚠ La tabla Q cambió durante el episodio."))

    with st.expander("Ver la traza completa del episodio"):
        filas = []
        for p in pasos[:-1]:
            f = {"paso": p["paso"], "s": p["s"]}
            if entorno == "Taxi":
                f["estado"] = p["descripcion"]
            else:
                f.update({"x": p["obs"][0], "ẋ": p["obs"][1], "θ (°)": np.degrees(p["obs"][2]), "θ̇": p["obs"][3],
                          "índices": str(p["indices"])})
            f.update({f"Q[{a}]": p["q"][k] for k, a in enumerate(ACC)})
            f.update({"acción": ACC[p["accion"]], "r": p["r"]})
            filas.append(f)
        st.dataframe(pd.DataFrame(filas).round(4), hide_index=True, width="stretch")


# ================================================================ 2. ENTRENAMIENTO
with pest[1]:
    hist = cargar_csv(f"{pref}_historial.csv")
    meta = cargar_meta(f"{pref}_meta.json")
    hp = meta["hiperparametros"]
    st.markdown(f"Entrenamiento con semilla **{meta['semilla']}**: {hp['episodios']} episodios, α = {hp['alpha']}, "
                f"γ = {hp['gamma']}, ε de {hp['epsilon_inicial']} a {hp['epsilon_minimo']} con decaimiento {hp['decaimiento']} por episodio.")
    ventana = st.slider("Ventana de la media móvil (episodios)", 10, 500, 100, 10)
    h = hist.copy()
    h["media móvil"] = h.recompensa.rolling(ventana, min_periods=1).mean()
    h["éxito (media móvil)"] = h.exito.astype(float).rolling(ventana, min_periods=1).mean()
    base = alt.Chart(h).encode(x=alt.X("episodio:Q", title="Episodio"))
    regla = alt.selection_point(fields=["episodio"], nearest=True, on="pointerover", empty=False)

    def curva(campo, titulo, color, dominio=None, formato=".2f"):
        y = alt.Y(f"{campo}:Q", title=titulo, scale=alt.Scale(domain=dominio) if dominio else alt.Undefined)
        linea = base.mark_line(strokeWidth=2, color=color).encode(y=y)
        puntos = base.mark_point(size=60, color=color, filled=True).encode(
            y=y, opacity=alt.condition(regla, alt.value(1), alt.value(0)),
            tooltip=[alt.Tooltip("episodio:Q"), alt.Tooltip(f"{campo}:Q", format=formato)]).add_params(regla)
        return (linea + puntos).properties(height=260)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Recompensa por episodio** (media móvil)")
        if entorno == "Taxi":
            raw = base.mark_line(strokeWidth=1, color=AZUL, opacity=.15).encode(y=alt.Y("recompensa:Q", scale=alt.Scale(domain=[-500, 25], clamp=True)))
            st.altair_chart(raw + curva("media móvil", "Recompensa (puntos)", AZUL, [-500, 25]), width="stretch")
        else:
            raw = base.mark_line(strokeWidth=1, color=AZUL, opacity=.15).encode(y="recompensa:Q")
            st.altair_chart(raw + curva("media móvil", "Recompensa (= pasos)", AZUL, formato=".1f"), width="stretch")
    with c2:
        st.markdown("**Exploración ε** por episodio")
        st.altair_chart(curva("epsilon", "ε", NARANJA, [0, 1], ".3f"), width="stretch")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Tasa de éxito** (media móvil)" + (" · éxito = entregar al pasajero" if entorno == "Taxi" else " · éxito = 500 pasos"))
        st.altair_chart(curva("éxito (media móvil)", "Tasa de éxito", VERDE, [0, 1]), width="stretch")
    with c4:
        if entorno == "Taxi":
            h["pasos (media móvil)"] = h.pasos.rolling(ventana, min_periods=1).mean()
            st.markdown("**Pasos por episodio** (media móvil) · menos pasos = ruta más eficiente")
            base = alt.Chart(h).encode(x=alt.X("episodio:Q", title="Episodio"))
            st.altair_chart(curva("pasos (media móvil)", "Pasos", AZUL, formato=".1f"), width="stretch")
        else:
            val = cargar_csv("cartpole_validacion.csv")
            st.markdown(f"**Validación greedy** (20 episodios cada 100) · checkpoint en el episodio **{meta['episodio_checkpoint']}**")
            lv = alt.Chart(val).mark_line(strokeWidth=2, color=AZUL, point=alt.OverlayMarkDef(size=40, filled=True)).encode(
                x=alt.X("episodio:Q", title="Episodio"), y=alt.Y("pasos_validacion:Q", title="Pasos medios en validación"),
                tooltip=["episodio", alt.Tooltip("pasos_validacion:Q", format=".1f")])
            marca = alt.Chart(pd.DataFrame({"episodio": [meta["episodio_checkpoint"]]})).mark_rule(color=VERDE, strokeDash=[4, 3], strokeWidth=2).encode(x="episodio:Q")
            st.altair_chart((lv + marca).properties(height=260), width="stretch")
            st.caption("Seguir entrenando empeoró la política (498.5 → 152.6 pasos en evaluación); por eso se guarda la tabla del mejor punto de validación.")
    ult = hist.tail(500)
    k = st.columns(3)
    k[0].metric("Recompensa media, primeros 500", f"{hist.head(500).recompensa.mean():.2f}")
    k[1].metric("Recompensa media, últimos 500", f"{ult.recompensa.mean():.2f}")
    k[2].metric("Éxito en los últimos 500", f"{ult.exito.mean():.0%}")


# ================================================================ 3. EVALUACIÓN
with pest[2]:
    meta = cargar_meta(f"{pref}_meta.json")
    st.markdown("Evaluación sobre **100 episodios** con semillas 10 000 a 10 099 (nunca usadas en el entrenamiento). "
                "Ambos agentes parten de las mismas condiciones iniciales y la tabla Q **no se actualiza**.")
    if entorno == "Taxi":
        resumen = pd.DataFrame({"Q-learning": meta["eval_q"], "Agente aleatorio": meta["eval_aleatorio"]})
        evs = {"Q-learning": cargar_csv("taxi_eval_q.csv"), "Agente aleatorio": cargar_csv("taxi_eval_aleatorio.csv")}
    else:
        resumen = pd.DataFrame({"Q-learning (checkpoint)": meta["eval_q"], "Q-learning (último episodio)": meta["eval_final"],
                                "Agente aleatorio": meta["eval_aleatorio"]})
        evs = {"Q-learning (checkpoint)": cargar_csv("cartpole_eval_q.csv"),
               "Q-learning (último episodio)": cargar_csv("cartpole_eval_final.csv"),
               "Agente aleatorio": cargar_csv("cartpole_eval_aleatorio.csv")}
    principal = resumen.columns[0]
    k = st.columns(3)
    k[0].metric(f"Recompensa media · {principal}", f"{resumen.loc['recompensa media', principal]:.2f}")
    k[1].metric("Recompensa media · aleatorio", f"{resumen.loc['recompensa media', 'Agente aleatorio']:.2f}")
    clave_exito = "tasa de éxito" if entorno == "Taxi" else "tasa de éxito (500 pasos)"
    k[2].metric(f"Tasa de éxito · {principal}", f"{resumen.loc[clave_exito, principal]:.0%}")
    tabla_res = resumen.astype(object)
    for fila_r in tabla_res.index:
        es_tasa = fila_r.startswith("tasa")
        tabla_res.loc[fila_r] = [f"{v:.0%}" if es_tasa else f"{v:.2f}" for v in resumen.loc[fila_r]]
    st.dataframe(tabla_res, width="stretch")
    if entorno == "CartPole":
        st.caption(f"Criterio de referencia de CartPole: recompensa media ≥ 475 en 100 episodios → "
                   f"{'CUMPLIDO ✔' if meta['eval_q']['recompensa media'] >= 475 else 'no cumplido'}.")

    todo = pd.concat([d.assign(agente=nom) for nom, d in evs.items()])
    colores = [AZUL, NARANJA, ROJO] if entorno == "CartPole" else [AZUL, ROJO]
    st.markdown("**Distribución de la recompensa por episodio**")
    hist_ev = alt.Chart(todo).mark_bar(opacity=.75, cornerRadiusEnd=2).encode(
        x=alt.X("recompensa:Q", bin=alt.Bin(maxbins=40), title="Recompensa del episodio"),
        y=alt.Y("count():Q", title="Nº de episodios", stack=None),
        color=alt.Color("agente:N", scale=alt.Scale(domain=list(evs), range=colores), title="Agente"),
        tooltip=["agente", alt.Tooltip("count():Q", title="episodios")]).properties(height=280)
    st.altair_chart(hist_ev, width="stretch")
    if entorno == "CartPole":
        causas = todo.groupby(["agente", "causa"]).size().unstack(fill_value=0)
        st.markdown("**Causa de fin de cada episodio**")
        st.dataframe(causas, width="stretch")
    with st.expander("Ver los 100 episodios uno por uno"):
        sel = st.selectbox("Agente", list(evs))
        st.dataframe(evs[sel], hide_index=True, width="stretch")


# ================================================================ 4. ACTUALIZACIÓN DE Q
with pest[3]:
    hp = cargar_meta(f"{pref}_meta.json")["hiperparametros"]
    alpha, gamma = hp["alpha"], hp["gamma"]
    a, b = st.columns(2)
    with a:
        st.success("**Entrenamiento → Q se modifica.**  \nEn cada paso se aplica la regla de Q-learning a la celda Q(s, a) "
                   "que se acaba de usar. Las acciones se eligen con ε-greedy (a veces al azar para explorar).", icon="✏️")
    with b:
        st.info("**Evaluación / demo → Q solo se lee.**  \nSe toma argmax de la fila Q(s, ·), sin exploración y sin "
                "aplicar la fórmula. Es lo que hace la pestaña *Episodio paso a paso*.", icon="🔎")
    st.markdown("#### Regla de actualización")
    st.latex(r"Q(s,a) \leftarrow Q(s,a) + \alpha\,\big[\,\underbrace{r + \gamma\,\max_{a'} Q(s',a')}_{\text{objetivo}} - Q(s,a)\,\big]")
    st.markdown(f"Con α = **{alpha}** y γ = **{gamma}**. Si s′ es **terminal**, el objetivo es solo r (no hay valor futuro)."
                + ("" if entorno == "Taxi" else " En CartPole, el corte a los 500 pasos (**truncado**) no es terminal: sí se usa max Q(s′, a′)."))

    casos = cargar_csv(f"{pref}_casos.csv")
    registro = cargar_csv(f"{pref}_registro.csv")
    fuente = st.radio("¿Qué actualización quieres ver?", ["Casos destacados del notebook", "Cualquier paso del registro de entrenamiento"], horizontal=True)
    if fuente.startswith("Casos"):
        caso = st.selectbox("Caso", casos.caso.tolist())
        fila = casos[casos.caso == caso].iloc[0]
    else:
        eps = sorted(registro.episodio.unique())
        c1, c2 = st.columns(2)
        ep = c1.selectbox("Episodio de entrenamiento", eps, help="Se guardaron completos los primeros 30 episodios; de los demás, las transiciones finales.")
        sub = registro[registro.episodio == ep]
        paso = c2.selectbox("Paso", sub.paso.tolist())
        fila = sub[sub.paso == paso].iloc[0]

    s, acc, s2 = int(fila.s), int(fila.a), int(fila.s_sig)
    term = bool(fila.terminal)
    trunc = bool(fila.get("truncado", False))
    desc = (lambda x: taxi.describir(x)) if entorno == "Taxi" else (lambda x: f"índices {tuple(int(i) for i in np.unravel_index(x, cartpole.DIVISIONES))}")
    st.markdown(f"Episodio **{int(fila.episodio)}**, paso **{int(fila.paso)}** · "
                f"{'exploración (acción al azar)' if fila['exploró'] else 'explotación (argmax)'} con ε = {fila.epsilon:.3f}"
                + (" · **truncado a 500 pasos (no terminal)**" if trunc else ""))
    tabla = pd.DataFrame({"Elemento": ["Estado s", "Acción a", "Estado siguiente s′", "Recompensa r", "Q(s, a) anterior",
                                       "max Q(s′, a′)", "Objetivo", "Error temporal", "Q(s, a) nuevo"],
                          "Valor": [f"{s} → {desc(s)}", f"{acc} ({ACC[acc]})", f"{s2} → {desc(s2)}", f"{fila.r:.0f}",
                                    f"{fila.Q_anterior:.4f}", "— (terminal)" if term else f"{fila.max_Q_sig:.4f}",
                                    f"{fila.objetivo:.4f}", f"{fila.error_td:.4f}", f"{fila.Q_nuevo:.4f}"]})
    st.dataframe(tabla, hide_index=True, width="stretch")
    if term:
        st.latex(rf"\text{{objetivo}} = r = {fila.r:.0f}\quad(\text{{s′ terminal}})")
    else:
        st.latex(rf"\text{{objetivo}} = {fila.r:.0f} + {gamma}\times{fila.max_Q_sig:.4f} = {fila.objetivo:.4f}")
    st.latex(rf"Q_{{nuevo}} = {fila.Q_anterior:.4f} + {alpha}\,[\,{fila.objetivo:.4f} - ({fila.Q_anterior:.4f})\,] = \mathbf{{{fila.Q_nuevo:.4f}}}")
    cambio = fila.Q_nuevo - fila.Q_anterior
    st.markdown(f"El valor de la acción **{'sube' if cambio > 0 else 'baja' if cambio < 0 else 'no cambia'}** en {abs(cambio):.4f}.")

    with st.expander("🧪 Calculadora: prueba la fórmula con tus propios valores"):
        c = st.columns(6)
        q0 = c[0].number_input("Q(s,a)", value=float(round(fila.Q_anterior, 4)), format="%.4f")
        r_ = c[1].number_input("r", value=float(fila.r))
        mq = c[2].number_input("max Q(s′,a′)", value=float(round(fila.max_Q_sig, 4)), format="%.4f")
        al = c[3].number_input("α", value=float(alpha), min_value=0.0, max_value=1.0, step=0.05)
        ga = c[4].number_input("γ", value=float(gamma), min_value=0.0, max_value=1.0, step=0.01)
        te = c[5].checkbox("s′ terminal", value=term)
        obj = r_ if te else r_ + ga * mq
        nuevo = q0 + al * (obj - q0)
        st.latex(rf"Q_{{nuevo}} = {q0:.4f} + {al:g}\,[\,{obj:.4f} - ({q0:.4f})\,] = \mathbf{{{nuevo:.4f}}}")


# ================================================================ 5. POLÍTICA
with pest[4]:
    st.markdown("Qué haría el agente en cada estado según la tabla Q actual (argmax de cada fila).")
    if entorno == "Taxi":
        c1, c2 = st.columns(2)
        pas = c1.selectbox("Pasajero", taxi.LUGARES, index=0)
        dest = c2.selectbox("Destino", taxi.LUGARES[:4], index=3)
        u = __import__("gymnasium").make(taxi.NOMBRE_ENTORNO).unwrapped
        flechas = np.array(["↓", "↑", "→", "←", "P", "D"])
        celdas = []
        for f in range(5):
            for col in range(5):
                st_ = u.encode(f, col, taxi.LUGARES.index(pas), taxi.LUGARES.index(dest))
                celdas.append({"fila": f, "columna": col, "V = max Q": Q[st_].max(), "acción": flechas[int(Q[st_].argmax())],
                               "nombre": taxi.ACCIONES[int(Q[st_].argmax())], "s": st_})
        df = pd.DataFrame(celdas)
        base = alt.Chart(df).encode(x=alt.X("columna:O", title="Columna"), y=alt.Y("fila:O", title="Fila"))
        mapa = base.mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.Color("V = max Q:Q", scale=alt.Scale(scheme="blues"), title="max Q"),
            tooltip=["s", "fila", "columna", "nombre", alt.Tooltip("V = max Q:Q", format=".3f")])
        txt = base.mark_text(fontSize=26, fontWeight="bold").encode(text="acción:N", color=alt.value("#191919"))
        st.altair_chart((mapa + txt).properties(width=420, height=420), width="content")
        st.caption("Paradas: R (0,0), G (0,4), Y (4,0), B (4,3). P = recoger, D = dejar. Un color más oscuro = estado más valioso (más cerca de la entrega).")
    else:
        c1, c2 = st.columns(2)
        ix = c1.select_slider("Franja de posición x (i_x)", [0, 1, 2], value=1, format_func=lambda i: ["izquierda", "centro", "derecha"][i])
        iv = c2.select_slider("Franja de velocidad ẋ (i_ẋ)", [0, 1, 2], value=1, format_func=lambda i: ["hacia la izq.", "casi quieto", "hacia la der."][i])
        b_t, b_w = cartpole.disc.bordes[2], cartpole.disc.bordes[3]
        celdas = []
        for it in range(6):
            for iw in range(12):
                s = int(np.ravel_multi_index((ix, iv, it, iw), cartpole.DIVISIONES))
                celdas.append({"i_θ": it, "i_θ̇": iw, "acción": "→" if Q[s].argmax() == 1 else "←",
                               "max Q": Q[s].max(), "visitado": bool(Q[s].any()), "s": s,
                               "Q[izq]": Q[s, 0], "Q[der]": Q[s, 1]})
        df = pd.DataFrame(celdas)
        base = alt.Chart(df).encode(x=alt.X("i_θ̇:O", title="Índice de velocidad angular θ̇ (0 = cae a la izq. … 11 = cae a la der.)"),
                                    y=alt.Y("i_θ:O", title="Índice de ángulo θ", sort="descending"))
        mapa = base.mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.Color("max Q:Q", scale=alt.Scale(scheme="blues"), title="max Q"),
            tooltip=["s", "i_θ", "i_θ̇", alt.Tooltip("Q[izq]:Q", format=".2f"), alt.Tooltip("Q[der]:Q", format=".2f")])
        txt = base.mark_text(fontSize=18, fontWeight="bold").encode(text="acción:N", color=alt.value("#191919"),
                                                                     opacity=alt.condition("datum.visitado", alt.value(1), alt.value(.25)))
        st.altair_chart((mapa + txt).properties(height=360), width="stretch")
        st.caption("Discretización 3 × 3 × 6 × 12 = 648 estados. Cortes de θ (rad): " + ", ".join(f"{v:.3f}" for v in b_t)
                   + ". Cortes de θ̇ (rad/s): " + ", ".join(f"{v:.2f}" for v in b_w)
                   + ". Las flechas tenues son estados nunca visitados (Q = 0).")
