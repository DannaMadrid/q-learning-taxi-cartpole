# Guion del video de sustentación (12–18 min)

Todas las cifras salen de los notebooks ejecutados. Repartir los bloques entre los integrantes: todos deben hablar.

| Tiempo | Bloque | Qué mostrar en pantalla | Ideas clave |
|---|---|---|---|
| 0:00–2:00 | Caracterización de los entornos | Taxi §1–2 (render, tabla de recompensas, codificación del estado). CartPole §1 (render, 8 empujes a la derecha, episodios aleatorios ≈ 23 pasos) | Taxi: 500 estados discretos, 6 acciones, −1/−10/+20. CartPole: 4 variables continuas, +1 por paso. Diferencia entre `terminated` y `truncated` |
| 2:00–5:00 | Q-learning y discretización | CartPole §2 (percentiles, histogramas con cortes, tabla observación → índices → s). Función `entrenar_qlearning` (la línea de la actualización y ε-greedy) | 3×3×6×12 = 648 estados. Por qué θ̇ tiene más divisiones. Por qué en el truncamiento sí se usa max Q(s′) |
| 5:00–9:00 | **Actualizaciones reales de Q (obligatorio)** | Taxi §4.1: casos 1 (−0.1), 3 (+20 terminal → 2.0) y 4 (propagación: 2.2084 + 0.1·[−1 + 0.99·10.4341 − 2.2084] = 2.9205). CartPole §4.1: caso 4 (caída: 69.5462 + 0.1·[1 − 69.5462] = 62.6916) y caso 5 (truncamiento) | **Hacer la sustitución numérica en voz alta**, término por término. Mostrar el mapa de propagación de Taxi §4.4 |
| 9:00–12:00 | Gráficas y experimentos | Taxi §5–6 (γ = 0.6 → 72 % de éxito). CartPole §5 (causas de fin: ángulo vs. posición) y §6 (variantes, semillas) | Taxi: menos pasos = eficiencia. CartPole: más pasos = mejor. Más episodios empeoraron CartPole (498.5 → 152.6): por eso se usa checkpoint |
| 12:00–15:00 | Demostración y decisiones | GIF de los 3 episodios por entorno. Tablas paso a paso (Taxi semilla 7, CartPole semilla 7) | **Distinguir los dos momentos**: en entrenamiento Q se modifica (fórmula); en evaluación/demo Q solo se consulta: argmax de la fila (celda verde) |
| 15:00–17:00 | Conclusiones | Tablas de evaluación (§7) y preguntas de análisis | Taxi: 8.05 vs −768, 100 % de éxito, ruta óptima. CartPole: 498.5 vs 22.3. Limitaciones del enfoque tabular → DQN |
