# 📝 DOCUMENTACIÓN DE AVANCES Y EJECUCIÓN (10-10)
## Proyecto de Física: Línea III (Grupo 6) - Agente Automatizado de Cinemática

- **Fecha de Registro**: 10 de Octubre
- **Grupo de Desarrollo**: **Grupo 6 (Línea III - Agente Automatizado)**
- **Integrantes**: Gregorio Plunkett, Valentino Ilari, Matias Diomedi, Jeremias Guttmann, Agustin Condori, Leon Alvarez.
- **Grupo de Referencia**: **Grupo 12 (Línea II - Laboratorio y Tracker)**  
  *(Esteban Bevacqua, Boulenaz Garcia Martin, Agostino Laurella Crippa, Ana Martina Andres, Chiara Monardez Di Notolo, Nicolás Julián)*
- **Docente / Ayudante a cargo**: **Cris**
- **Plataforma de Ejecución**: Python 3.10+ / Entorno virtual `uv` / Google Colab con aceleración GPU (CUDA).

> **Nota**: Este documento es un registro histórico al 10-10. Para el estado actual de la rama con análisis de fuerzas, DCL, frontend y tests, ver [`docs/ESTADO_RAMA.md`](docs/ESTADO_RAMA.md).

---

### 1. ALCANCE Y PRINCIPIOS METODOLÓGICOS DEL PROYECTO

#### 1.1. Enfoque Progresivo: De lo Simple a lo Curvilíneo
Para evitar la sobrecarga cognitiva y técnica advertida por la cátedra, el alcance del agente se estructuró de manera incremental:
1. **Movimiento Simple 1D/2D (Pelota Cayendo / Caída Libre y Tiro Vertical)**:
   - Sirve como banco de pruebas y taller de familiarización para los integrantes del grupo.
   - Valida la visión por computadora (OpenCV HSV, centroides subpíxel), la calibración espacial ($\text{px/m}$) y temporal ($\text{FPS}$), el comportamiento del ruido al derivar y el filtrado Savitzky-Golay, junto con el ajuste por mínimos cuadrados de la aceleración de la gravedad $g \pm \sigma_g$.
2. **Movimiento Circular (MCU / MCUV 2D con Rotación)**:
   - Extensión natural del pipeline incorporando la geometría del centro de rotación $(x_0, y_0)$, control de perspectiva ($R(t) = \text{cte}$), coordenadas polares $(\theta(t), \omega(t), \alpha(t))$, proyección en versores intrínsecos $(\hat{u}_t, \hat{u}_n)$ y contraste físico obligatorio de $a_n = \vec{a} \cdot \hat{u}_n$ vs $\omega^2 R$.

#### 1.2. Reglas Inquebrantables de la Cátedra
- **Transparencia pedagógica ("Anti-Choclo")**: Cada paso matemático refleja las fórmulas directas de la cursada de Física. Cero cajas negras; cualquier cálculo es defendible en el pizarrón por cualquier integrante del grupo.
- **Incertezas y unidades obligatorias**: Ninguna magnitud se presenta como un número aislado; todas llevan unidades SI e incerteza formal propagada ($X \pm \sigma_X$).
- **Criterio riguroso de validación**: Se cuantifican discrepancias contra datos de referencia (Tracker de Línea II) mediante métricas estadísticas ($RMSE$, $MAE$, residuos y test de compatibilidad $z \le 2$).

---

### 2. ARQUITECTURA MODULAR IMPLEMENTADA

La estructura del repositorio se consolidó con módulos desacoplados y reutilizables en `src/`:

```
Agente-Fisica/
├── src/
│   ├── tracking.py            # Detección HSV sub-píxel y YOLOv8/v11 + ByteTrack
│   ├── calibration.py         # Calibración de escala (px/m con error) y centro (Kåsa)
│   ├── kinematics.py          # Cinemática cartesiana y circular, Savitzky-Golay y ajustes
│   ├── visualizer.py          # Generación de dashboards y renderizado con overlay vectorial
│   └── tracker_comparison.py  # Ingesta de datos de Tracker y métricas de discrepancia
├── scripts/
│   ├── generate_synthetic_falling_ball.py # Simulador físico de pelota cayendo (1D/2D)
│   ├── generate_synthetic_video.py        # Simulador físico de movimiento circular
│   ├── demo_caida_libre.py                # Ejecución completa 1D/2D con telemetría
│   └── demo_movimiento_circular.py        # Ejecución completa circular con reporte
├── notebooks/
│   ├── 01_familiarizacion_y_caida_libre.ipynb  # Taller interactivo de visión y caída
│   └── 02_agente_movimiento_circular.ipynb     # Pipeline central de movimiento circular
├── GUIA_FAMILIARIZACION_TECNOLOGIAS.md         # Explicación conceptual y guía de defensa
├── DOCUMENTACION_10-10.md                      # Esta bitácora oficial de avances
└── README.md                                  # Guía rápida de ejecución
```

---

### 3. DETALLE DE MÓDULOS Y DESARROLLOS REALIZADOS (AL 10-10)

#### 3.1. Visión por Computadora y Tracking (`src/tracking.py`)
- **Modo Principal (OpenCV HSV con precisión sub-píxel)**:
  - Convierte imágenes de BGR a HSV para desacoplar el color (**Hue**) de las fluctuaciones de luminosidad y sombras (**Value**).
  - Umbralización por color y limpieza morfológica (apertura y cierre elíptico) para eliminar ruido ambiental.
  - Cálculo de centroides mediante momentos de imagen de Hu/Green:
    $$c_x = \frac{M_{10}}{M_{00}}, \quad c_y = \frac{M_{01}}{M_{00}}$$
    obteniendo coordenadas continuas (decimales) que reducen el error de cuantización de píxeles enteros.
  - Estimación de incerteza instrumental $\sigma_{\text{px}}$ basada en el radio equivalente del objeto.
- **Modo Alternativo con Redes Neuronales (YOLO Ultralytics + ByteTrack)**:
  - Integrado para entornos con objetos complejos (sin color puro o con oclusiones temporales) aprovechando aceleración por GPU.

#### 3.2. Calibración Espacial y Geométrica (`src/calibration.py`)
- **Factor de Escala con Incerteza Propagada**:
  - A partir de un patrón físico conocido $L_{\text{real}} \pm \sigma_{\text{real}}$ y su longitud en píxeles $L_{\text{px}} \pm \sigma_{\text{px}}$:
    $$S = \frac{L_{\text{px}}}{L_{\text{real}}} \quad [\text{px/m}]$$
    $$\sigma_S = S \cdot \sqrt{\left(\frac{\sigma_{\text{px}}}{L_{\text{px}}}\right)^2 + \left(\frac{\sigma_{\text{real}}}{L_{\text{real}}}\right)^2}$$
- **Ajuste del Centro de Rotación (Algoritmo Algebraico de Kåsa)**:
  - Ajusta la circunferencia por mínimos cuadrados lineales sobre la ecuación $x^2 + y^2 + Dx + Ey + F = 0$, obteniendo $(x_c, y_c)$ y el radio medio $R \pm \sigma_R$ sin requerir marcar físicamente el eje.
- **Chequeo Obligatorio de Perspectiva**:
  - Evalúa la elipticidad $r_{\text{min}} / r_{\text{max}}$ y la excentricidad de $R(t)$ en función de $\theta$. Si la cámara no estaba perpendicular al plano de giro, emite una advertencia de distorsión de perspectiva.

#### 3.3. Motor Cinemático Vectorial y Filtrado (`src/kinematics.py`)
- **Cinemática Cartesiana Base (`compute_cartesian_kinematics`)**:
  - Aplica filtro **Savitzky-Golay** (`scipy.signal.savgol_filter`) con ventana $W$ y orden polinomial $p$ sobre posiciones medidas.
  - Deriva numéricamente mediante diferencias finitas centradas de orden 2 (`np.gradient`).
  - Conserva y compara ambas señales: magnitudes **CRUDAS** vs. magnitudes **FILTRADAS**, ilustrando el impacto del ruido instrumental:
    $$\Delta a \approx \frac{2\sigma_x}{\Delta t^2}$$
    *(a 30 FPS, el ruido en la posición se amplifica por un factor de ~1800 en la aceleración).*
- **Ajuste de Caída Libre (`fit_free_fall`)**:
  - Ajusta por mínimos cuadrados no lineales:
    $$y(t) = y_0 + v_0 t - \frac{1}{2} g t^2$$
  - Determina $y_0 \pm \sigma_{y0}$, $v_0 \pm \sigma_{v0}$ y $g \pm \sigma_g$, contrastando con $g_{\text{teórico}} = 9.807\,\text{m/s}^2$ y evaluando el test $z$.
- **Cinemática Circular e Intrínseca (`compute_circular_kinematics`)**:
  - Conversión a coordenadas polares con desenrollado continuo de ángulo ($\theta = \text{unwrap}(\text{atan2}(y-y_c, x-x_c))$) para evitar discontinuidades de $2\pi$.
  - Versores intrínsecos:
    $$\hat{u}_t = (-\sin\theta)\hat{i} + (\cos\theta)\hat{j}, \quad \hat{u}_n = (-\cos\theta)\hat{i} - (\sin\theta)\hat{j}$$
  - Descomposición:
    $$v_t = \vec{v} \cdot \hat{u}_t, \quad v_n = \vec{v} \cdot \hat{u}_n \approx 0$$
    $$a_t = \vec{a} \cdot \hat{u}_t, \quad a_n^{\text{derivada}} = \vec{a} \cdot \hat{u}_n$$
  - **Contraste Físico Central**:
    $$a_n^{\text{cinemática}} = \omega^2 R = \frac{v_t^2}{R}$$
    $$\Delta a_n = |a_n^{\text{derivada}} - a_n^{\text{cinemática}}|$$
  - Ajustes de $\theta(t)$ para MCU ($\theta(t) = \theta_0 + \omega t$) y MCUV ($\theta(t) = \theta_0 + \omega_0 t + \frac{1}{2}\alpha t^2$).

#### 3.4. Renderizado Visual y Telemetría (`src/visualizer.py`)
- Dashboards de alta resolución guardados en PNG (4 paneles para 1D/2D; 8 paneles para circular).
- Renderizadores de video con overlay cinemático:
  - Estela continua de la trayectoria.
  - Marcado del centro de rotación y circunferencia teórica.
  - Vector velocidad $\vec{v}$ (verde) y vector aceleración $\vec{a}$ / $\vec{a}_n$ (rojo) superpuestos en tiempo real.
  - HUD superior con telemetría en vivo ($t$, $\theta$, $\omega$, $v_t$, $a_n$).

#### 3.5. Comparación y Validación vs. Tracker (`src/tracker_comparison.py`)
- Parser robusto de archivos exportados por Tracker de OSP (con detección automática de delimitadores y separadores decimales punto/coma).
- Métricas estadísticas de discrepancia: $RMSE$, $MAE$, error porcentual relativo y test de compatibilidad física ($z$-score con incertezas combinadas):
  $$z = \frac{|q_{\text{agente}} - q_{\text{tracker}}|}{\sqrt{\sigma_{\text{agente}}^2 + \sigma_{\text{tracker}}^2}} \le 2 \quad (\text{compatible al } 95\%)$$

---

### 4. RESULTADOS EXPERIMENTALES DE LAS PRUEBAS SINTÉTICAS

Ambos pipelines fueron probados y validados de punta a punta con datos sintéticos físicamente calibrados:

#### Caso 1: Prueba de Familiarización (Pelota Cayendo - Caída Libre 1D/2D)
- **Script ejecutado**: `scripts/demo_caida_libre.py`
- **Condiciones**: $y_0 = 1.60$ m, $v_0 = 0.00$ m/s, escala $S = (650.00 \pm 4.77)$ px/m, simulación de desenfoque por velocidad (*motion blur*).
- **Resultados del Ajuste**:
  - $y_0 = (1.600 \pm 0.000)\,\text{m}$
  - $v_0 = (0.001 \pm 0.004)\,\text{m/s}$
  - **Aceleración de la gravedad experimental**: $g = (9.813 \pm 0.015)\,\text{m/s}^2$
  - Discrepancia con $g_{\text{teórico}} (9.807\,\text{m/s}^2)$: $\Delta g = 0.006\,\text{m/s}^2$
  - Coeficiente de determinación: $R^2 = 1.00000$
  - Error residual: $RMSE = 0.0007\,\text{m}$
  - **Test de compatibilidad**: $z = 0.40 \le 2 \rightarrow$ **Físicamente compatible al 95% de confianza**.
- **Productos generados**:
  - `data/output/dashboard_caida_libre.png`
  - `data/output/video_anotado_caida_libre.mp4`

#### Caso 2: Movimiento Circular Uniforme (MCU)
- **Script ejecutado**: `scripts/demo_movimiento_circular.py`
- **Condiciones**: $R = 0.25$ m, $\omega = 3.50$ rad/s, escala $S = (1200.00 \pm 15.62)$ px/m, 180 cuadros procesados.
- **Resultados del Ajuste y Contraste**:
  - Centro estimado por Kåsa: $x_c = 0.5335\,\text{m}$, $y_c = 0.2999\,\text{m}$
  - Radio ajustado: $R = (0.2501 \pm 0.0007)\,\text{m}$
  - Relación $r_{\text{min}} / r_{\text{max}} = 0.987 \rightarrow$ **Perspectiva válida (círculo plano)**.
  - Velocidad angular: $\omega = (3.4998 \pm 0.0001)\,\text{rad/s}$ ($R^2 = 1.000000$).
  - $a_n$ de la derivada cartesiana proyectada: $3.031\,\text{m/s}^2$.
  - $a_n$ cinemática ($\omega^2 R$): $3.062\,\text{m/s}^2$.
  - Discrepancia media $\Delta a_n$: $0.040\,\text{m/s}^2$ ($1.29\%$).
- **Validación vs. Ground Truth (Tracker)**:
  - $RMSE$ en Radio $R$: $0.0007\,\text{m}$ ($0.23\%$).
  - $RMSE$ en Velocidad $\omega$: $0.0116\,\text{rad/s}$ ($0.20\%$).
- **Productos generados**:
  - `data/output/dashboard_cinematico.png`
  - `data/output/video_anotado_movimiento_circular.mp4`

---

### 5. GUÍAS Y RECURSOS DIDÁCTICOS ENTREGADOS

1. **`GUIA_FAMILIARIZACION_TECNOLOGIAS.md`**:
   - Detalle conceptual de OpenCV, espacio HSV, momentos sub-píxel, propagación de incertezas, Savitzky-Golay, YOLO y Tracker.
   - Instrucciones para ejecución local y en Google Colab con GPU T4.
   - Banco de preguntas frecuentes de la cátedra para la defensa ante Cris y la profesora.
2. **`notebooks/01_familiarizacion_y_caida_libre.ipynb`**:
   - Cuaderno interactivo celda por celda para que los integrantes del grupo experimenten visualmente con la máscara HSV, la derivación cruda vs. filtrada y el cálculo de $g$.
3. **`notebooks/02_agente_movimiento_circular.ipynb`**:
   - Cuaderno principal de movimiento circular con todas las etapas de la Línea III.
4. **`README.md`**:
   - Actualizado con comandos rápidos de 1 línea de ejecución y referencias cruzadas.

---

### 6. ESTADO DE HITOS Y PRÓXIMOS PASOS

| Hito | Estado | Observación |
| :--- | :---: | :--- |
| **H1: Setup y Simulación Sintética** | **COMPLETO ✓** | Entorno configurado, generadores sintéticos 1D/2D y circular operativos. |
| **H2: Calibración y Tracking** | **COMPLETO ✓** | Módulos `calibration.py` y `tracking.py` (HSV + YOLO) validados. |
| **H3: Motor Cinemático y Filtrado** | **COMPLETO ✓** | Savitzky-Golay, polares, versores intrínsecos y contraste $a_n$ vs $\omega^2 R$ validados. |
| **H4: Validación vs Tracker (Línea II)** | **EN ESPERA** | El módulo `tracker_comparison.py` está listo; a la espera de los archivos `.txt` / `.csv` filmados por el Grupo 12. |
| **H5: Visualización y Dashboard** | **COMPLETO ✓** | Módulo `visualizer.py` genera paneles de 4 y 8 gráficos y videos anotados con vectores. |
| **H6: Informe y Defensa Final** | **EN PROGRESO** | Documentación de avances al 10-10 completada; pendiente incorporar videos reales del laboratorio. |

---

*Documento consolidado y guardado en el repositorio como `DOCUMENTACION_10-10.md`.*
