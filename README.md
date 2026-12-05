# Q-learning tabular: Taxi-v4 y CartPole-v1

Agentes de **Q-learning tabular** entrenados desde cero en dos entornos de [Gymnasium](https://gymnasium.farama.org/), con una **interfaz en Streamlit** para ver cada episodio paso a paso, la tabla Q que consulta el agente y cómo la regla de actualización construye esos valores.

Proyecto final de *Sistemas Inteligentes I*.

![Demo de la interfaz: episodio de Taxi paso a paso](docs/img/demo_taxi.gif)

## Resultados

Evaluación sobre 100 episodios con semillas que el agente nunca vio durante el entrenamiento (10 000 a 10 099), frente a un agente aleatorio con las mismas condiciones iniciales:

| Entorno | Agente Q-learning | Agente aleatorio | Detalle |
|---|---|---|---|
| **Taxi-v4** | **8.05** de recompensa media · **100 %** de éxito | −768.37 · 7 % de éxito | 12.95 pasos medios, 0 acciones ilegales |
| **CartPole-v1** | **498.5** de recompensa media (máx. 500) | 22.3 | Cumple el criterio de referencia (≥ 475) |

- **Taxi**: 500 estados discretos × 6 acciones; 5 000 episodios, α = 0.1, γ = 0.99, ε de 1.0 a 0.01.
- **CartPole**: 4 variables continuas discretizadas en 3 × 3 × 6 × 12 = **648 estados**; 6 000 episodios y *checkpoint* por validación (episodio 3 200). Seguir entrenando bajaba el desempeño a 152.6, por eso se guarda la mejor tabla.

## Interfaz

| Episodio paso a paso | Actualización de Q con números reales |
|---|---|
| ![](docs/img/06_cartpole_episodio.png) | ![](docs/img/04_taxi_actualizacion.png) |

Cinco pestañas:

1. **Episodio paso a paso**: render del entorno junto a la fila Q(s, ·) del estado actual, con la acción elegida resaltada. Se verifica que la tabla Q no cambia durante la demo.
2. **Entrenamiento**: curvas de recompensa, ε, tasa de éxito y validación.
3. **Evaluación**: tabla y distribución de recompensas frente al agente aleatorio.
4. **Actualización de Q**: la fórmula con los valores sustituidos para casos reales del entrenamiento, más una calculadora.
5. **Política aprendida**: mapa de la acción greedy por estado.

## Cómo ejecutarlo

Requiere Python 3.10 o superior (probado con 3.13 y Gymnasium 1.4).

```bash
git clone https://github.com/DannaMadrid/q-learning-taxi-cartpole.git
cd q-learning-taxi-cartpole
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**Interfaz**

```bash
cd interfaz
streamlit run app.py            # abre http://localhost:8501
```

**Notebooks**

```bash
jupyter notebook Qlearning_Taxi.ipynb
jupyter notebook Qlearning_CartPole.ipynb
```

**Reentrenar las tablas Q** de la interfaz (≈ 30 s, mismas semillas que los notebooks):

```bash
cd interfaz
python entrenar_y_guardar.py
# Taxi listo ... | eval Q: 8.05 (100% éxito) | aleatorio: -768.37
# CartPole listo ... | checkpoint ep. 3200 | eval Q: 498.5 | Q final: 152.6 | aleatorio: 22.3
```

## Estructura

```
├── Qlearning_Taxi.ipynb        Notebook de Taxi-v4 (exploración, entrenamiento, análisis de Q, experimentos)
├── Qlearning_CartPole.ipynb    Notebook de CartPole-v1 (discretización, checkpoint, experimentos)
├── Guion_video.md              Guion de la sustentación
├── interfaz/
│   ├── app.py                  Interfaz Streamlit
│   ├── entrenar_y_guardar.py   Entrena y guarda las tablas Q y resultados en modelos/
│   ├── nucleo/                 Código de Q-learning reutilizado de los notebooks
│   └── modelos/                Tablas Q (.npy), historiales, registros y evaluaciones
├── manuales/                   Manual de usuario y manual técnico (.docx y .pdf)
├── docs/img/                   Capturas y GIF de la demo
└── Documentacion/              Enunciado y material de referencia
```

## Documentación

- [Manual de usuario (PDF)](manuales/Manual_de_usuario.pdf): instalación, cómo abrir la interfaz y qué muestra cada pantalla.
- [Manual técnico (PDF)](manuales/Manual_tecnico.pdf): versiones, arquitectura, discretización, hiperparámetros, cómo reentrenar y formato de las tablas Q.

## Tecnologías

Python · Gymnasium · NumPy · pandas · Streamlit · Altair · Matplotlib · Jupyter
