# 📹 GUÍA DE PROCESAMIENTO DE VIDEOS REALES
## Pipeline para Videos Filmados en Laboratorio (Línea III - Grupo 6)

Esta guía explica paso a paso cómo tomar un video filmado con celular o cámara de laboratorio (por el **Grupo 12** o cualquier integrante) y extraer automáticamente la trayectoria, calibrar, filtrar y calcular todas las magnitudes físicas.

---

### 1. PROTOCOLO OBLIGATORIO DE FILMACIÓN (CHECKLIST PARA GRUPO 12)

Antes de procesar, asegurar que la filmación cumpla estos 5 requisitos experimentales:

1. **Cámara fija en trípode**: Prohibido filmar a mano alzada. La más mínima vibración de la mano introduce aceleraciones espurias que arruinan la derivación numérica.
2. **Perpendicularidad estricta (Normal al plano)**: El eje óptico de la lente debe apuntar a $90^\circ$ del plano de giro. Si la cámara está inclinada, la circunferencia se proyecta como una elipse (error de perspectiva).
3. **Patrón métrico coplanar**: Colocar una regla, cinta métrica o barra de longitud conocida ($L_{\text{real}}$) **en el mismo plano del movimiento**, no contra la pared del fondo.
4. **Iluminación continua y difusa**: Evitar reflejos especulares sobre el disco o la pelota y sombras duras de personas alrededor.
5. **Tasa de cuadros (FPS)**: Filmar preferentemente a **60 FPS** o **120 FPS** (cámara lenta) para reducir el *motion blur* (desenfoque por velocidad tangencial alta).

---

### 2. PASO A PASO: DE LA FILMACIÓN A LOS RESULTADOS FÍSICOS

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│ 1. Guardar video │ ──> │ 2. Calibración   │ ──> │ 3. Tracking      │
│    en data/videos│     │    px/m con error│     │    (HSV o YOLO)  │
└──────────────────┘     └──────────────────┘     └──────────────────┘
                                                            │
                                                            ▼
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│ 6. Video anotado │ <── │ 5. Cinemática y  │ <── │ 4. Centro (Kåsa) │
│    + Dashboard   │     │    Savitzky-Golay│     │    + Perspectiva │
└──────────────────┘     └──────────────────┘     └──────────────────┘
```

#### Paso 1: Ubicar el archivo de video
Copiar el video grabado dentro de la carpeta del proyecto:
```bash
data/videos/video_laboratorio_grupo12.mp4
```

---

#### Paso 2: Calibración Espacial (Píxeles a Metros con Incerteza)
Abrir el primer frame del video para medir la longitud en píxeles del patrón conocido (ej: una regla de $0.30$ m):

##### Modo Recomendado: Calibración Semi-Automática (2 clicks con mouse)
El agente abre el primer cuadro del video. Solo hacés click en los dos extremos del papel/patrón (ej. 10 cm = 0.10 m) y presionar ENTER:

```python
from src.calibration import calibrate_scale_interactive

# Abre la ventana, hacés 2 clicks y calcula píxeles y escala automáticamente
scale, sigma_scale, pixel_dist = calibrate_scale_interactive(
    video_path="data/videos/video_laboratorio_grupo12.mp4",
    real_distance_meters=0.10  # 10 cm en metros
)
```

##### Modo Manual Alternativo:
Si ya conocés la cantidad de píxeles:
```python
from src.calibration import calculate_scale

scale, sigma_scale = calculate_scale(
    pixel_distance=150.0,
    real_distance_meters=0.10
)
```

---

#### Paso 3: Seguimiento del Objeto (Tracking Offline)
Inicializar el procesador `VideoTracker`:

```python
from src.tracking import VideoTracker

tracker = VideoTracker(
    video_path="data/videos/video_laboratorio_grupo12.mp4",
    scale_px_per_m=scale,
    sigma_scale=sigma_scale,
    fps_override=None  # Dejar en None para leer FPS del archivo (o forzar si se conoce exacto)
)
```

Elegir entre los dos modos disponibles:

##### Modo A: Detección por Color HSV y Momentos Sub-píxel (Recomendado)
*Ideal cuando el objeto tiene un sticker, cinta o color contrastante (naranja, verde, amarillo).*
```python
# Definir rango HSV para el color de la marca
# H: [0-179], S: [0-255], V: [0-255]
# Naranja típico: lower=(10, 100, 100), upper=(30, 255, 255)
# Verde fluorescente: lower=(35, 80, 80), upper=(85, 255, 255)
df_pos = tracker.process_with_hsv(
    hsv_lower=(10, 100, 100),
    hsv_upper=(30, 255, 255)
)
```
*Salida*: Tabla con $(t, x_{\text{px}}, y_{\text{px}}, x, y, \sigma_x, \sigma_y)$ con coordenadas sub-píxel.

##### Modo B: Red Neuronal con Ultralytics YOLO (Alternativa para objetos complejos)
*Ideal si no hay sticker reflectivo (disco metálico, pelota de tenis, masa oscura con sombras).*
```python
# Requiere: pip install ultralytics (corre con GPU en Google Colab o local)
df_pos = tracker.process_with_yolo(
    model_name="yolov8n.pt",
    conf_threshold=0.30
)
```

---

#### Paso 4: Ajuste del Centro de Giro y Chequeo de Perspectiva
No es necesario marcar físicamente el eje de rotación en el video; el algoritmo algebraico de Kåsa lo calcula por mínimos cuadrados sobre la trayectoria:

```python
from src.calibration import fit_circle_kasa, check_perspective_distortion

# Ajustar centro y radio medio
xc, yc, r_mean, sigma_r = fit_circle_kasa(df_pos["x"].values, df_pos["y"].values)
print(f"Centro hallado: ({xc:.4f}, {yc:.4f}) m | Radio medio: ({r_mean:.4f} +- {sigma_r:.4f}) m")

# Chequeo obligatorio de perspectiva
persp = check_perspective_distortion(df_pos["x"].values, df_pos["y"].values, xc, yc)
print(persp["warning_message"])
print(f"Relación r_min / r_max: {persp['ellipticity_ratio']:.3f}")
```

---

#### Paso 5: Cálculo Cinemático Vectorial y Filtrado Savitzky-Golay
Calcular coordenadas polares, versores intrínsecos $\hat{u}_t, \hat{u}_n$, $\omega(t)$, aceleración centrípeta $a_n(t)$ y contraste con $\omega^2 R$:

```python
from src.kinematics import compute_circular_kinematics, fit_mcu, fit_mcuv

# Calcular cinemática con filtro Savitzky-Golay (ventana de 15 cuadros, polinomio orden 3)
df_kin = compute_circular_kinematics(
    df=df_pos,
    xc=xc,
    yc=yc,
    savgol_window=15,
    savgol_polyorder=3
)

# Ajuste MCU (theta vs t lineal)
mcu_res = fit_mcu(df_kin["t"].values, df_kin["theta"].values)
print(f"Velocidad angular ajustada: w = ({mcu_res['omega']:.4f} +- {mcu_res['sigma_omega']:.4f}) rad/s")
print(f"Coeficiente R²: {mcu_res['r_squared']:.6f}")

# Contraste físico de aceleración centrípeta
an_deriv = df_kin["a_centripeta_derivada"].mean()
an_cin = df_kin["a_centripeta_cinematica"].mean()
disc = abs(an_deriv - an_cin)
print(f"a_n derivada: {an_deriv:.3f} m/s² | a_n = w²·R: {an_cin:.3f} m/s² | Error: {disc:.3f} m/s² ({disc/an_cin*100:.2f}%)")
```

---

#### Paso 6: Validación vs. Mediciones de Tracker (Línea II - Grupo 12)
Cuando los compañeros del Grupo 12 exporten su tabla de Tracker (`.txt` o `.csv`):

```python
from src.tracker_comparison import load_tracker_file, compare_trajectories

# Cargar archivo de Tracker de los alumnos
df_tracker = load_tracker_file("data/tracker/medicion_grupo12.txt")

# Comparar variables físicas
comp_r = compare_trajectories(df_kin, df_tracker, col_agent="r", col_tracker="r")
comp_w = compare_trajectories(df_kin, df_tracker, col_agent="omega_filt", col_tracker="omega")

print(f"Puntos comparados: N = {comp_r['n_points_compared']}")
print(f"Discrepancia en Radio:     RMSE = {comp_r['rmse']:.4f} m (Relativo: {comp_r['mean_relative_error_pct']:.2f}%)")
print(f"Discrepancia en Velocidad: RMSE = {comp_w['rmse']:.4f} rad/s (Relativo: {comp_w['mean_relative_error_pct']:.2f}%)")
```

---

#### Paso 7: Generar Reportes Gráficos y Video Anotado

```python
from src.visualizer import plot_kinematics_dashboard, render_annotated_video

# 1. Guardar panel de 8 gráficos de alta resolución
plot_kinematics_dashboard(
    df=df_kin,
    xc=xc,
    yc=yc,
    fit_result=mcu_res,
    save_path="data/output/dashboard_video_real.png"
)

# 2. Renderizar video con vectores de velocidad y aceleración sobre la filmación real
render_annotated_video(
    video_input_path="data/videos/video_laboratorio_grupo12.mp4",
    video_output_path="data/output/video_anotado_laboratorio.mp4",
    df_kinematics=df_kin,
    scale_px_per_m=scale,
    xc_px=xc * scale,
    yc_px=tracker.height - (yc * scale)
)
```

#### Paso 8: Análisis de fuerzas y diagrama de cuerpo libre

Desde el frontend, después de cargar el video real:

1. En **Movimiento a analizar**, elegir circular horizontal, circular vertical o caída libre.
2. Si se conoce la masa del objeto, activar **Proporcionar masa conocida** y cargar masa e incerteza. Si no se carga, las fuerzas se reportan en **N/kg**.
3. Elegir el **Modelo de contacto**:
   - `hilo` si el objeto está atado a una cuerda;
   - `superficie` si apoya sobre una superficie y puede haber fricción (en ese caso cargar `μ`);
   - `generico` si no se conoce el mecanismo;
   - `aire` solo para caída libre.
4. Ajustar **g de referencia** si se mide gravedad local propia; por defecto es `9.80665 m/s²`.
5. En caída libre, revisar **Altura mínima del vuelo** para excluir cuadros posteriores al impacto.
6. Usar **Escala de vectores de fuerza en el video** para hacer visibles las flechas. Si se pone en `0`, desaparecen del video anotado.

Al procesar se generan tres artefactos nuevos:

- **Análisis de fuerzas**: tabla con valor, incerteza y unidad de cada magnitud.
- **Descargar diagrama de fuerzas (.png)**: DCL separado.
- **Video anotado**: capa dinámica con resultante, peso y contacto/arrastre inferidos.

Las fuerzas individuales son **inferidas del modelo elegido**, no medidas directamente. La resultante proviene de la aceleración observada. Para la interpretación completa de cada magnitud, ver [`docs/GUIA_FUERZAS_Y_DCL.md`](docs/GUIA_FUERZAS_Y_DCL.md).

---

### 3. SCRIPT LLAVE EN MANO: `scripts/procesar_video_real.py`

Para no tener que escribir código cada vez, creamos el script ejecutable parametrizado:

```bash
# Ejemplo de uso desde la terminal:
python scripts/procesar_video_real.py \
  --video data/videos/mi_video.mp4 \
  --pixel-dist 384.0 \
  --real-dist 0.30 \
  --hsv-lower 15 120 120 \
  --hsv-upper 35 255 255
```

---

### 4. RESOLUCIÓN DE PROBLEMAS COMUNES EN VIDEOS REALES

| Problema observado | Causa física / óptica | Solución recomendada |
| :--- | :--- | :--- |
| **La marca se pierde en ciertos cuadros** | Variación de luz o reflejo blanco sobre la marca. | Ampliar rango `V` (brillo) en HSV, por ejemplo bajando el valor mínimo a 60-80, o cambiar al modo YOLO. |
| **El radio oscila periódicamente ($R(\theta)$ no es constante)** | La cámara estaba inclinada respecto a la normal del plano. | Ajustar el trípode con nivel de burbuja; documentar la excentricidad en la sección de limitaciones obligatoria. |
| **El video procesado tiene saltos bruscos de posición** | Un reflejo en el fondo fue confundido con el objeto. | Ajustar `min_area` y `max_area` en `detect_marker_hsv` para descartar manchas espurias. |
| **La aceleración calculada es muy ruidosa** | Ventana de Savitzky-Golay demasiado chica para el FPS del video. | Aumentar `savgol_window` a 21 o 25 cuadros (siempre número impar). |
