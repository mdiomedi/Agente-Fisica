# API de pipelines: parámetros y resultados

Referencia rápida para llamar a los pipelines desde Python o desde scripts. La interfaz gráfica usa exactamente estas funciones.

---

## 1. `run_pipeline()` — movimiento circular

```python
from src.pipeline import run_pipeline

resultado = run_pipeline(
    video_path="data/videos/movimiento_circular_sintetico.mp4",
    output_dir="data/output",
    pixel_dist=240.0,
    real_dist=0.20,
    motion_type="circular_horizontal",
    mass_kg=0.5,
    sigma_mass_kg=0.01,
    contact_model="hilo",
    mu=None,
    g_ref_m_s2=9.80665,
    vector_scale_f=3.0,
    tracker_file="data/tracker/sintetico_ground_truth.csv",
)
```

### Parámetros propios del análisis de fuerzas

| Parámetro | Tipo | Default | Descripción |
| :--- | :--- | :--- | :--- |
| `motion_type` | `str` | `"circular_horizontal"` | `"circular_horizontal"` o `"circular_vertical"`. Para caída libre, usar `run_free_fall_pipeline()`. |
| `mass_kg` | `float \| None` | `None` | Masa conocida. Si es `None`, las fuerzas se reportan en `N/kg`. |
| `sigma_mass_kg` | `float \| None` | `None` | Incerteza de la masa. |
| `contact_model` | `str \| None` | `None` | `"hilo"`, `"superficie"` o `"generico"`. Si es `None` se usa `"generico"`. |
| `mu` | `float \| None` | `None` | Coeficiente de fricción. Solo se usa con `contact_model="superficie"`. |
| `g_ref_m_s2` | `float` | `9.80665` | Gravedad de referencia para el peso. |
| `vector_scale_f` | `float` | `3.0` | Escala de las flechas de fuerza en el video anotado. `0` las desactiva. |

### Parámetros compartidos

| Parámetro | Descripción |
| :--- | :--- |
| `video_path` | Ruta al video de entrada. |
| `output_dir` | Directorio de artefactos. |
| `pixel_dist`, `real_dist` | Calibración espacial: píxeles medidos y metros reales. |
| `pixel_uncert`, `real_uncert` | Incertezas de la calibración. |
| `mode` | `"hsv"` o `"yolo"`. |
| `color_preset`, `hsv_lower`, `hsv_upper` | Configuración de tracking por color. |
| `tracker_file` | CSV/TXT de Tracker para validación opcional. |
| `savgol_window`, `savgol_polyorder` | Parámetros del filtro Savitzky-Golay. |
| `progress_cb` | Callback `(mensaje, fracción)` para avanzar una barra de progreso. |

---

## 2. `run_free_fall_pipeline()` — caída libre

```python
from src.pipeline import run_free_fall_pipeline

resultado = run_free_fall_pipeline(
    video_path="data/videos/pelota_cayendo_sintetica.mp4",
    output_dir="data/output",
    pixel_dist=325.0,
    real_dist=0.50,
    mass_kg=0.2,
    contact_model="aire",
    g_ref_m_s2=9.80665,
    vector_scale_f=3.0,
    min_height_m=0.20,
)
```

### Parámetros propios

| Parámetro | Tipo | Default | Descripción |
| :--- | :--- | :--- | :--- |
| `min_height_m` | `float` | `0.20` | Excluye cuadros en que la pelota ya reposa en el suelo. |
| `mass_kg` | `float \| None` | `None` | Masa conocida; sin ella, fuerzas en `N/kg`. |
| `sigma_mass_kg` | `float \| None` | `None` | Incerteza de la masa. |
| `contact_model` | `str \| None` | `None` | `"aire"` o `"generico"`. |
| `g_ref_m_s2` | `float` | `9.80665` | Gravedad de referencia, distinta de la `g` ajustada. |
| `vector_scale_f` | `float` | `3.0` | Escala de las flechas de fuerza en el video anotado. |

Esta función **no acepta** `motion_type`, `mu` ni `tracker_file`. El frontend filtra esos valores antes de llamarla.

---

## 3. Estructura del resultado

### Circular

```python
{
    "motion_type": "circular_horizontal",
    "contact_model": "hilo",
    "mass_kg": 0.5,
    "sigma_mass_kg": 0.01,
    "mu": None,
    "g_ref_m_s2": 9.80665,
    "force_metrics": {...},
    "force_limitations": [...],
    "force_diagram_path": "data/output/dlf_fuerzas_...png",
    "force_diagram_vectors": {...},
    "kinematic_vectors": {...},
    "df_forces": <DataFrame>,
    "dashboard_path": "data/output/dashboard_...png",
    "annotated_video_path": "data/output/video_anotado_...mp4",
    "tracker_comparison": None | {...},
    # ... métricas cinemáticas: omega, r_mean, a_n_derivada, etc.
}
```

### Caída libre

```python
{
    "motion_type": "caida_libre",
    "contact_model": "aire",
    "mass_kg": 0.2,
    "g_ref_m_s2": 9.80665,
    "y_0": 1.60,
    "v_0": 0.001,
    "g": 9.8099,
    "sigma_g": 0.0226,
    "g_theoretical": 9.80665,
    "discrepancy_g": 0.00325,
    "z_score_g": 0.14,
    "rmse_residuals": 0.0007,
    "min_height_m": 0.20,
    "force_metrics": {...},
    "force_limitations": [...],
    "force_diagram_path": "data/output/dlf_fuerzas_...png",
    "force_diagram_vectors": {...},
    "kinematic_vectors": {...},
    "df_forces": <DataFrame>,
    "dashboard_path": "data/output/dashboard_...png",
    "annotated_video_path": "data/output/video_anotado_...mp4",
    "tracker_comparison": None,
}
```

### Formato de `force_metrics`

```python
"f_neta": {
    "value": 1.5309,
    "uncertainty": 0.0309,
    "unit": "N"   # o "N/kg" si no se cargó masa
}
```

La lista completa de claves está en [`GUIA_FUERZAS_Y_DCL.md`](GUIA_FUERZAS_Y_DCL.md), sección 4.

---

## 4. Informe y chat

`build_report_context()` infiere el tipo de experimento desde `motion_type` cuando no se pasa `experiment_type`:

```python
from src.report_contract import build_report_context

contexto = build_report_context(resultado)
print(contexto.experiment_type)  # "movimiento_circular" o "caida_libre"
```

El contexto incluye:

- todas las métricas de `force_metrics`;
- `force_limitations`;
- las rutas de `dashboard_path`, `annotated_video_path` y `force_diagram_path`;
- validación contra Tracker cuando existe;
- `context.vectors`, con los vectores cinemáticos (`kinematics`) y de fuerza
  (`force`) de un cuadro representativo. Las componentes se copian tal como
  las calcula el pipeline: no se recalculan ángulos, productos escalares ni
  trabajo.

El chat en modo medición recibe esos vectores en el prompt y puede describir
su dirección leyendo las componentes `x` e `y`. La restricción de no hacer
cálculos nuevos sigue vigente: si la pregunta pide un dato derivado (por
ejemplo, trabajo) o la dirección en otro instante, el chat debe indicar que no
está disponible y recomendar el video anotado o el diagrama de fuerzas.

---

## 5. Reglas de uso

1. **No mezclar pipelines.** `run_pipeline()` rechaza `caida_libre`; `run_free_fall_pipeline()` no admite circulares.
2. **Masa opcional.** Si `mass_kg is None`, no se inventan newtons: las unidades son `N/kg`.
3. **Modelos válidos.** Los modelos se validan contra `src.dynamics.MOTION_TYPES`.
4. **Fuerzas inferidas.** Tensión, normal, fricción y arrastre son deducciones del modelo, no mediciones.
5. **Artefactos.** El DCL siempre se genera como PNG independiente; el dashboard y el video también incluyen capa de fuerzas.
