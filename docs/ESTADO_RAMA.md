# Estado de la rama `feature/implementacion-fuerzas`

Rama derivada de `develop`. Acá se resume qué se agregó en cada fase y cómo verificarlo.

> No se hizo push ni merge. La integración a otra rama queda a decisión del grupo.

---

## Resumen por fase

| Fase | Commit | Funcionalidad |
| :--- | :--- | :--- |
| 1 | `7f285c8` | Módulo `src/dynamics.py`: resultante desde aceleración, peso, modelos de contacto, unidades N/kg e incertezas. |
| 2 | `cc6d55c`, `c388170` | Integración al pipeline: `force_metrics`, `force_limitations`, `force_diagram_vectors` y `df_forces`. Corrección de tipado en `_row_at`. |
| 3 | `017eb35` | Generación del diagrama de cuerpo libre en PNG y capa dinámica en el video anotado. |
| 4 | `e891166` | Análisis de fuerzas en el informe determinista y en el chat local. |
| 5 | `89bff11` | Frontend con selector de movimiento, masa opcional, contacto, `μ`, `g_ref`, `vector_scale_f`, caída libre y dos demos. |
| 6 | `c272d3f` | Tests nuevos y documentación actualizada. |
| Ajustes | `263e635`, `1f67f66` | Corrección de advertencias de Streamlit/Matplotlib y de anotaciones `Figure`/`Axes`. |

---

## Funcionalidades disponibles

- Tres tipos de movimiento: `circular_horizontal`, `circular_vertical`, `caida_libre`.
- Modelos de contacto:
  - circulares: `hilo`, `superficie`, `generico`;
  - caída libre: `aire`, `generico`.
- Masa opcional: sin masa se reporta en **N/kg**; nunca se inventa un valor en newtons.
- Resultante + peso + restricción, más fuerzas individuales inferidas según modelo y `μ` opcional.
- Artefactos:
  - dashboard PNG;
  - DCL PNG separado;
  - video MP4 anotado;
  - informe Markdown y chat con Ollama local.
- Demos sintéticas validadas analíticamente para circular y caída libre.

---

## Verificación

```bash
python -m unittest discover -s tests -q
streamlit run frontend/app.py
```

Tests incluidos:

- `test_dynamics.py`
- `test_visualizer.py`
- `test_pipeline_forces.py`
- `test_report_contract.py`
- `test_report_generator.py`

Chequeo en frontend:

1. Demo circular: `ω ≈ 3.50 rad/s`, fuerzas en N o N/kg, DCL y video anotado.
2. Demo caída libre: `g ≈ 9.77–9.81 m/s²`, z-score, arrastre inferido con `aire`.
3. Informe con sección **Análisis de fuerzas**.
4. Descarga del PNG del DCL y del MP4 anotado.

---

## Mapa de documentación

| Documento | Para qué sirve |
| :--- | :--- |
| `README.md` | Arranque rápido y estructura general. |
| `docs/FUNCIONALIDADES_FISICAS.md` | Modelo físico, fórmulas, productos visuales y limitaciones. |
| `docs/GUIA_FUERZAS_Y_DCL.md` | Guía práctica de controles, modelos, unidades y métricas. |
| `docs/API_PIPELINE.md` | Parámetros y resultados de `run_pipeline()` y `run_free_fall_pipeline()`. |
| `docs/ESTADO_RAMA.md` | Este resumen de fases y verificación. |
| `DEUDA_TECNICA.md` | Deuda técnica restante; DT-04 marcado como parcialmente resuelto. |
