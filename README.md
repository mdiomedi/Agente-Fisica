# 🌀 Agente de Cinemática y Visión por Computadora (Línea III - Grupo 6)

Automatización de la medición de trayectorias físicas con Computer Vision (OpenCV / YOLO), filtrado Savitzky-Golay, cinemática vectorial con incertezas y validación automática contra mediciones manuales de **Tracker** (Grupo 12).

---

## 👥 Equipo del Proyecto
- **Línea III (Agente Automatizado)**: **Grupo 6** (Gregorio Plunkett, Valentino Ilari, Matias Diomedi, Jeremias Guttmann, Agustin Condori, Leon Alvarez).
- **Línea II (Laboratorio y Filmación)**: **Grupo 12** (Esteban Bevacqua, Boulenaz Garcia Martin, Agostino Laurella Crippa, Ana Martina Andres, Chiara Monardez Di Notolo, Nicolás Julián).
- **Ayudante Docente**: **Cris**.

---

## 🚀 Progresión de Familiarización y Ejecución Rápida

Para familiarizarse con las tecnologías de visión y cinemática sin sobrecargas, el proyecto inicia con un movimiento 1D/2D simple (**pelota cayendo en caída libre**) y escala hacia el **movimiento circular**:

### 1. Pruebas Locales Inmediatas (1 línea de comando)

```bash
# Entorno virtual y dependencias
source .venv/bin/activate

# Demo 1: Movimiento Simple (Pelota cayendo - Caída Libre 1D/2D)
python scripts/demo_caida_libre.py

# Demo 2: Movimiento Circular (MCU / MCUV 2D)
python scripts/demo_movimiento_circular.py
```

### 2. Cuadernos Interactivos en Google Colab

| Cuaderno | Descripción | Enlace |
| :--- | :--- | :--- |
| **`notebooks/01_familiarizacion_y_caida_libre.ipynb`** | Taller guiado: OpenCV HSV, calibración, derivación numérica, filtro Savitzky-Golay, cálculo de $g$ y video con overlay vectorial. | [Abrir Cuaderno](file:///home/md/Agente-Fisica/notebooks/01_familiarizacion_y_caida_libre.ipynb) |
| **`notebooks/02_agente_movimiento_circular.ipynb`** | Pipeline central: ajuste del centro (Kåsa), chequeo de perspectiva, coordenadas polares e intrínsecas ($\hat{u}_t, \hat{u}_n$), contraste $a_n$ vs $\omega^2 R$ y validación vs Tracker. | [Abrir Cuaderno](file:///home/md/Agente-Fisica/notebooks/02_agente_movimiento_circular.ipynb) |

---

## 📁 Estructura del Proyecto

- `src/`:
  - `tracking.py`: Seguimiento offline por color HSV (momentos subpíxel) y tracking con YOLO.
  - `calibration.py`: Calibración de escala (px/m con incerteza), ajuste de centro de Kåsa y control de perspectiva.
  - `kinematics.py`: Motor cinemático cartesiano y circular, filtrado Savitzky-Golay y ajuste por mínimos cuadrados.
  - `visualizer.py`: Renderizado de dashboards de alta resolución y videos anotados con vectores en tiempo real.
  - `tracker_comparison.py`: Ingesta de archivos exportados de Tracker y cálculo de discrepancias ($RMSE$, $MAE$, test $z$).
- `scripts/`:
  - `generate_synthetic_falling_ball.py`: Genera video sintético y ground truth de pelota cayendo.
  - `generate_synthetic_video.py`: Genera video sintético y ground truth de movimiento circular.
  - `demo_caida_libre.py`: Script de ejecución completa para caída libre.
  - `demo_movimiento_circular.py`: Script de ejecución completa para movimiento circular.
  - `procesar_video_real.py`: Script CLI parametrizado para procesar videos filmados reales.
- `GUIA_PROCESAR_VIDEO_REAL.md`: Manual paso a paso para filmar, calibrar y procesar videos reales de laboratorio.
- `GUIA_FAMILIARIZACION_TECNOLOGIAS.md`: Manual pedagógico detallado con explicaciones conceptuales y guía para la defensa oral.
- `DOCUMENTACION_10-10.md`: Registro oficial de avances y estado del proyecto con fecha 10-10.
- `DEUDA_TECNICA.md`: Diagnóstico de limitaciones actuales, brecha hacia agente cognitivo y roadmap de evolución técnica.
- `PLAN_PROYECTO.md`: Cronograma y fases de entrega del proyecto.
- `INSTRUCCIONES_AGENTE.md`: Directivas metodológicas y reglas inquebrantables de la cátedra.