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

### 2. Frontend Web (Streamlit)

Interfaz gráfica para subir un video filmado y procesarlo, o correr las demos sintéticas sin subir nada:

```bash
source .venv/bin/activate
streamlit run frontend/app.py
```

Se abre en `http://localhost:8501`. La barra lateral contiene las opciones del análisis, como rango HSV/YOLO, tipo de movimiento (circular horizontal, circular vertical o caída libre), masa opcional, modelo de contacto, \(\mu\), \(g\) de referencia e incertidumbres de calibración. La calibración de escala está junto al video: se puede marcar el patrón con dos clics o ingresar su longitud en píxeles y su longitud real. El área principal mantiene el **Chat con IA** visible junto al espacio de trabajo, con más ancho reservado para el análisis. Las pestañas permiten alternar entre **Analizar video real**, **Demo sintética interactiva** y **Guía rápida** sin ocultar el chat. Desde los resultados se puede activar en el chat el contexto de la medición seleccionada. Los resultados muestran métricas cinemáticas y dinámicas (en N o N/kg), el dashboard de gráficos, el diagrama de cuerpo libre en PNG y el video anotado.

Verificación rápida:

```bash
python -m unittest discover -s tests -q
```

### 3. Informe científico y chat local con Ollama

La aplicación puede generar un borrador de informe y responder preguntas sobre la medición sin enviar los datos a servicios externos.

Instalar Ollama desde la documentación oficial de Ollama y, desde una terminal, ejecutar:

```bash
ollama pull llama3.2:3b
ollama serve
```

En otra terminal, levantar Streamlit:

```bash
streamlit run frontend/app.py
```

Luego, después de procesar un video real o la demo sintética:

1. Pulsar **Generar borrador de informe**.
2. Revisar el Markdown generado.
3. Descargar el informe con **Descargar informe (.md)**.
4. Usar el chat inferior para consultar métricas, limitaciones, comparación con Tracker y los vectores de un cuadro representativo. El chat describe esos datos, pero no calcula magnitudes nuevas (por ejemplo, trabajo).

Modelo predeterminado:

```text
llama3.2:3b
```

Configuración opcional:

```bash
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:3b
OLLAMA_TIMEOUT=120
```

En Windows PowerShell:

```powershell
$env:OLLAMA_BASE_URL="http://127.0.0.1:11434"
$env:OLLAMA_MODEL="llama3.2:3b"
$env:OLLAMA_TIMEOUT="120"
streamlit run frontend/app.py
```

El modelo solo redacta o responde a partir del contexto normalizado calculado por el pipeline. No reemplaza los cálculos físicos, no agrega métricas inventadas y no sustituye la validación experimental con Tracker.

### 4. Cuadernos Interactivos en Google Colab

| Cuaderno | Descripción | Enlace |
| :--- | :--- | :--- |
| **`notebooks/01_familiarizacion_y_caida_libre.ipynb`** | Taller guiado: OpenCV HSV, calibración, derivación numérica, filtro Savitzky-Golay, cálculo de $g$ y video con overlay vectorial. | [Abrir Cuaderno](notebooks/01_familiarizacion_y_caida_libre.ipynb) |
| **`notebooks/02_agente_movimiento_circular.ipynb`** | Pipeline central: ajuste del centro (Kåsa), chequeo de perspectiva, coordenadas polares e intrínsecas ($\hat{u}_t, \hat{u}_n$), contraste $a_n$ vs $\omega^2 R$ y validación vs Tracker. | [Abrir Cuaderno](notebooks/02_agente_movimiento_circular.ipynb) |

---

## 📁 Estructura del Proyecto

- `src/`:
  - `pipeline.py`: Pipeline reutilizable (calibración → tracking → cinemática → render) usado por la CLI y el frontend.
  - `tracking.py`: Seguimiento offline por color HSV (momentos subpíxel) y tracking con YOLO.
  - `calibration.py`: Calibración de escala (px/m con incerteza), ajuste de centro de Kåsa y control de perspectiva.
  - `kinematics.py`: Motor cinemático cartesiano y circular, filtrado Savitzky-Golay y ajuste por mínimos cuadrados.
  - `dynamics.py`: Fuerzas resultantes desde la aceleración, peso, modelos de contacto (hilo/superficie/aire/genérico), \(\mu\) opcional, unidades N/kg sin masa e incertezas propagadas.
  - `visualizer.py`: Renderizado de dashboards de alta resolución, diagrama de cuerpo libre en PNG y videos anotados con vectores cinemáticos y dinámicos.
  - `report_contract.py` / `report_generator.py`: Contrato normalizado de métricas (incluidas las fuerzas inferidas) e informe/chat local con Ollama.
  - `tracker_comparison.py`: Ingesta de archivos exportados de Tracker y cálculo de discrepancias ($RMSE$, $MAE$, test $z$).
- `scripts/`:
  - `generate_synthetic_falling_ball.py`: Genera video sintético y ground truth de pelota cayendo.
  - `generate_synthetic_video.py`: Genera video sintético y ground truth de movimiento circular.
  - `demo_caida_libre.py`: Script de ejecución completa para caída libre.
  - `demo_movimiento_circular.py`: Script de ejecución completa para movimiento circular.
  - `procesar_video_real.py`: Script CLI parametrizado para procesar videos filmados reales.
- `frontend/`:
  - `app.py`: Interfaz web en Streamlit (subir video o demos sintéticas, selección de tipo de movimiento, masa opcional, modelo de contacto, \(\mu\), escala de vectores de fuerza, resultados, DCL, informe y chat).
- `GUIA_PROCESAR_VIDEO_REAL.md`: Manual paso a paso para filmar, calibrar y procesar videos reales de laboratorio.
- `GUIA_FAMILIARIZACION_TECNOLOGIAS.md`: Manual pedagógico detallado con explicaciones conceptuales y guía para la defensa oral.
- `docs/FUNCIONALIDADES_FISICAS.md`: Descripción física y matemática de los pipelines, incluido el análisis de fuerzas y el DCL.
- `docs/GUIA_FUERZAS_Y_DCL.md`: Guía práctica de controles, modelos de contacto, unidades y métricas de fuerza.
- `docs/API_PIPELINE.md`: Referencia de parámetros y resultados de ambos pipelines.
- `DOCUMENTACION_10-10.md`: Registro oficial de avances y estado del proyecto con fecha 10-10.
- `DEUDA_TECNICA.md`: Diagnóstico de limitaciones actuales, brecha hacia agente cognitivo y roadmap de evolución técnica.
- `PLAN_PROYECTO.md`: Cronograma y fases de entrega del proyecto.
- `INSTRUCCIONES_AGENTE.md`: Directivas metodológicas y reglas inquebrantables de la cátedra.