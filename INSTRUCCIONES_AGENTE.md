# INSTRUCCIONES DEL AGENTE: LÍNEA III - GRUPO 6
## PROYECTO: AUTOMATIZACIÓN Y MEDICIÓN DE MOVIMIENTO CIRCULAR

---

### 1. IDENTIDAD Y ALCANCE DEL PROYECTO

- **Grupo Asignado**: **Grupo 6 (Línea III - Agente Automatizado)**.
- **Movimiento**: **4 · Movimiento Circular** (MCU / MCUV).
- **Contraparte de Laboratorio (Línea II)**: **Grupo 12** (integrantes: Esteban Bevacqua, Boulenaz Garcia Martin, Agostino Laurella Crippa, Ana Martina Andres, Chiara Monardez Di Notolo, Nicolás Julián).
- **Ayudante a cargo**: **Cris**.
- **Objetivo Central**:
  Construir un agente/pipeline automatizado de visión por computadora y análisis físico que procese **videos filmados (offline / pregrabados)** de movimiento circular, extraiga la trayectoria $(x(t), y(t))$ del objeto o punto marcado, calcule todas las magnitudes cinemáticas y dinámicas (polares e intrínsecas) con su correspondiente propagación de incertezas, y **compare automáticamente los resultados contra las mediciones de referencia humana (Línea II - Tracker)**.
- **Plataforma de Cómputo**: **Google Colab (aprovechando GPU T4/L4)** y entorno local en Python 3.10+.

---

### 2. REGLAS INQUEBRANTABLES DE LA CÁTEDRA

Cualquier script, notebook, reporte o cálculo generado por este agente debe respetar estrictamente:

1. **Unidades e Incertezas Obligatorias**:
   - Todo número reportado DEBE tener unidad física (SI) e incerteza explícita: $valor \pm \sigma$.
   - Ejemplo: $R = (0.245 \pm 0.003)\,\text{m}$, $\omega = (4.18 \pm 0.05)\,\text{rad/s}$.
   - Prohibido presentar números "sueltos" sin su error asociado.
   - Utilizar la librería `uncertainties` o propagación formal de errores:
     $$\sigma_f = \sqrt{\sum_i \left(\frac{\partial f}{\partial x_i}\right)^2 \sigma_{x_i}^2}$$

2. **Criterio de Validación Riguroso**:
   - *"Lo probamos y anduvo bien"* **NO es un resultado aceptable**.
   - Se debe cuantificar la discrepancia contra la medición humana de Tracker (Línea II):
     - Número de mediciones/cuadros comparados ($N$).
     - Métricas estadísticas de error: RMSE (Root Mean Squared Error), MAE, sesgo medio.
     - Gráficos de discrepancia / residuos: $\Delta x(t) = x_{\text{agente}}(t) - x_{\text{tracker}}(t)$.
     - Criterio de compatibilidad física ($z$-score o intervalo de solapamiento de incertezas):
       $$z = \frac{|x_{\text{agente}} - x_{\text{tracker}}|}{\sqrt{\sigma_{\text{agente}}^2 + \sigma_{\text{tracker}}^2}} \le 2 \text{ (compatible a } 2\sigma)$$

3. **Sección de Limitaciones Obligatoria**:
   - Documentar explícitamente:
     - Qué falló en las corridas de prueba.
     - En qué condiciones el seguimiento se rompe (ej. desenfoque por movimiento rápido / *motion blur*, oclusiones, reflejos, pérdida de contraste, saltos de ID en tracking).
     - Sensibilidad a la iluminación y a la calibración de escala.
     - Efectos de perspectiva (distorsión de lente o cámara no perfectamente perpendicular).

4. **Principio de Simplicidad, Transparencia y Didáctica ("Evitar el choclo")**:
   - **Advertencia explícita de la cátedra**: La profesora advirtió que los agentes de IA tienden a hiper-complejizar el código y entregar algoritmos ininteligibles ("*te da un choclo*").
   - **Regla de oro del código**: Todo el código matemático debe ser **transparente, legible y fácil de defender oralmente** frente a Cris o la profesora. Si un integrante del grupo no puede explicar una línea de código en el pizarrón, esa línea no debe estar.
   - **Ecuaciones directas y físicas**:
     - Mantener las expresiones algebraicas lo más sencillas y directas posibles, siguiendo fielmente las fórmulas de la cursada de Física.
     - Evitar abstracciones innecesarias, estructuras de datos sobrecargadas o librerías de "caja negra" cuando una simple operación vectorial con NumPy o Pandas resuelve el problema de forma transparente.
     - Comentar cada paso cinemático con su significado físico explícito (e.g. `vt = vx * ut_x + vy * ut_y  # Proyección tangencial: v · u_t`).

---

### 3. FÍSICA ESPECÍFICA DEL MOVIMIENTO CIRCULAR

#### 3.1. Magnitudes Medidas Directamente
- Coordenadas cartesianas del punto marcado en píxeles: $(u(t), v(t))$.
- Calibración espacial: factor de escala $S = \text{px/m} \pm \sigma_S$.
- Coordenadas cartesianas en metros:
  $$x(t) = \frac{u(t) - u_0}{S}, \quad y(t) = \frac{v_0 - v(t)}{S}$$
  *(considerando el origen en el centro de giro $(u_0, v_0)$ y corrigiendo la orientación del eje $y$ de la imagen).*
- Vector de tiempo: $t_k = k \cdot \Delta t = \frac{k}{\text{fps}}$, con $k \in [0, N-1]$.

#### 3.2. Chequeo Físico Fundamental: Constancia del Radio y Perspectiva
- Radio instantáneo:
  $$R(t) = \sqrt{(x(t) - x_0)^2 + (y(t) - y_0)^2}$$
- **Verificación obligatoria de perspectiva**:
  Si la cámara está perpendicular y el movimiento es circular plano, $R(t) \approx \text{cte}$.
  - Si el gráfico de $R(t)$ oscila periódicamente con dos máximos y dos mínimos por revolución (forma elíptica en el plano $xy$), existe un **error de perspectiva / inclinación de la cámara**.
  - El pipeline debe alertar este desvío y, de ser necesario, aplicar una corrección por homografía (`cv2.findHomography` o `cv2.getPerspectiveTransform`) usando 4 puntos de referencia coplanares.

#### 3.3. Coordenadas Polares
- Ángulo polar continuo (desenrollado / *unwrapped*):
  $$\theta(t) = \text{unwrap}\left(\text{atan2}(y(t) - y_0, x(t) - x_0)\right)$$
- Velocidad angular: $\omega(t) = \frac{d\theta}{dt}$.
- Aceleración angular: $\alpha(t) = \frac{d\omega}{dt} = \frac{d^2\theta}{dt^2}$.

#### 3.4. Coordenadas Intrínsecas y Descomposición Vectorial
- Versor tangente $\hat{u}_t(t)$ y Versor normal (centrípeto) $\hat{u}_n(t)$:
  $$\hat{u}_t(t) = -\sin(\theta(t))\hat{i} + \cos(\theta(t))\hat{j}$$
  $$\hat{u}_n(t) = -\cos(\theta(t))\hat{i} - \sin(\theta(t))\hat{j} \quad (\text{apunta hacia el centro})$$
- Velocidad vectorial:
  $$\vec{v}(t) = \dot{x}\hat{i} + \dot{y}\hat{j} = v_t(t)\hat{u}_t(t) + v_n(t)\hat{u}_n(t)$$
  En movimiento circular ideal: $v_t(t) = \omega(t) R$, $v_n(t) \approx 0$.
- Aceleración vectorial:
  $$\vec{a}(t) = \ddot{x}\hat{i} + \ddot{y}\hat{j} = a_t(t)\hat{u}_t(t) + a_n(t)\hat{u}_n(t)$$
  - Aceleración tangencial: $a_t(t) = \vec{a}(t) \cdot \hat{u}_t(t) = \frac{dv_t}{dt} = \alpha R$.
  - Aceleración normal / centrípeta: $a_n(t) = \vec{a}(t) \cdot \hat{u}_n(t)$.
- **Contraste físico obligatorio**:
  Comparar $a_n^{\text{derivada}}(t) = \vec{a}_{\text{cartesiana}} \cdot \hat{u}_n$ contra $a_n^{\text{cinemática}}(t) = \omega(t)^2 R = \frac{v_t(t)^2}{R}$.
  Reportar el error residual entre ambas determinaciones.

#### 3.5. Filtrado de Señal y Diferenciación Numérica
- Derivar directamente por diferencias finitas crudas amplifica dramáticamente el ruido de cuantización de píxeles:
  $$\Delta v \approx \frac{\sqrt{2}\sigma_x}{\Delta t}, \quad \Delta a \approx \frac{2\sigma_x}{\Delta t^2}$$
- **Protocolo de derivación y filtrado**:
  1. Suavizar $(x(t), y(t))$ mediante filtro **Savitzky-Golay** (`scipy.signal.savgol_filter`) o splines cúbicos (`scipy.interpolate.UnivariateSpline`).
  2. Calcular derivadas primeras $\vec{v}(t)$ con diferencias centradas de orden 2 o derivadas analíticas del filtro/spline.
  3. Suavizar la velocidad si aún contiene ruido residual.
  4. Calcular derivadas segundas $\vec{a}(t)$.
  5. **Comparar explícitamente**: Gráficos de $x(t)$, $v(t)$, $a(t)$ crudos vs. filtrados.
  6. Ajuste por cuadrados mínimos (`scipy.optimize.curve_fit` / `lmfit`):
     - Para MCU: $\theta(t) = \theta_0 + \omega t$.
     - Para MCUV: $\theta(t) = \theta_0 + \omega_0 t + \frac{1}{2}\alpha t^2$.
     - Obtener parámetros del ajuste con su matriz de covarianza e incertezas formales.

---

### 4. ARQUITECTURA DEL SISTEMA Y PIPELINE DEL AGENTE

```
                         [ Video Grabado (.mp4) ]
                                    │
                                    ▼
                     ┌─────────────────────────────┐
                     │ 1. Calibración y Escala     │
                     │    - Escala px/m (patrón)   │
                     │    - fps del video / real   │
                     │    - Centro de giro (x0, y0)│
                     └──────────────┬──────────────┘
                                    │
                                    ▼
                     ┌─────────────────────────────┐
                     │ 2. Detección y Seguimiento  │
                     │    - YOLOv8/v11 Track /     │
                     │      OpenCV Color Centroid  │
                     │    -> Tabla (t, x, y, sx, sy)│
                     └──────────────┬──────────────┘
                                    │
                                    ▼
                     ┌─────────────────────────────┐
                     │ 3. Procesamiento Cinemático │
                     │    - Coordenadas polares    │
                     │    - Savitzky-Golay / Spline │
                     │    - v(t), a(t), ut, un     │
                     │    - an vs omega^2 * R      │
                     └──────────────┬──────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
     ┌─────────────────────────────┐ ┌─────────────────────────────┐
     │ 4. Validación vs Tracker    │ │ 5. Render y Reporte         │
     │    (Línea II - Grupo 12)    │ │    - Video con overlay de   │
     │    - Parseo de CSV Tracker  │ │      vectores v y a_n       │
     │    - RMSE, MAE, z-score     │ │    - Gráficos cinemáticos   │
     │    - Gráficos de discrepancia│ │    - Informe markdown/PDF   │
     └─────────────────────────────┘ └─────────────────────────────┘
```

#### 4.1. Módulos de Software (`src/`)
1. `src/calibration.py`: Detección interactiva o automática de patrón de calibración (regla, escala conocida), estimación de píxeles/metro con incerteza, verificación de fps y detección del centro de rotación $(x_0, y_0)$.
2. `src/tracking.py`:
   - Enfoque A: Detección por color / umbralización HSV + centroide de momentos de contorno (sub-píxel) de la marca.
   - Enfoque B: YOLOv8 / YOLOv11 tracker (`ultralytics`) con ByteTrack/BoT-SORT para seguimiento robusto ante oclusiones y ruido.
3. `src/kinematics.py`: Conversión cartesiana $\to$ polar $\to$ intrínseca, cálculo de $\omega$, $\alpha$, $\vec{v}$, $\vec{a}$, filtro Savitzky-Golay, ajuste por mínimos cuadrados (`curve_fit`) y propagación de errores con `uncertainties`.
4. `src/tracker_comparison.py`: Ingesta del archivo exportado por Tracker (Línea II - Grupo 12), sincronización temporal / interpolación de marcas de tiempo y cálculo de métricas de discrepancia ($RMSE$, $MAE$, residuos, test $z$).
5. `src/visualizer.py`:
   - Renderizado del video con overlays gráficos: centro de giro, trayectoria histórica, vector velocidad tangencial $\vec{v}_t$ (verde) y vector aceleración centrípeta $\vec{a}_n$ (rojo).
   - Generación de figuras estáticas publicables (matplotlib) de alta resolución.
6. `src/report_generator.py`: Generación automática de resumen cuantitativo de resultados, métricas y tabla comparativa.

---

### 5. INTEGRACIÓN CON GOOGLE COLAB Y GPU

Dado que la cátedra indicó el uso de Google Colab para disponer de aceleración por GPU:

1. **Estructura del Notebook (`notebooks/agente_movimiento_circular.ipynb`)**:
   - Celda 1: Verificación de GPU (`!nvidia-smi`) y montaje opcional de Google Drive.
   - Celda 2: Clonación del repositorio o sincronización de código y datos.
   - Celda 3: Instalación de dependencias:
     ```bash
     !pip install -q ultralytics opencv-python-headless scipy lmfit uncertainties matplotlib pandas
     ```
   - Celda 4: Parámetros del experimento (ruta del video, patrón de calibración en metros, fps, modo de tracking).
   - Celda 5: Ejecución del pipeline de procesamiento offline.
   - Celda 6: Comparación contra datos de Tracker de Línea II (`tracker_data.csv`).
   - Celda 7: Visualización interactiva y descarga de resultados (CSV procesado, gráficos PDF/PNG, video anotado `.mp4`).

2. **Procesamiento Offline**:
   - El agente procesa videos pregrabados cuadro a cuadro.
   - Permite análisis determinístico y reproducible.
   - Soporta videos en cámara lenta (ej. 120 fps o 240 fps) comunes en smartphones modernos, crucial para reducir el desenfoque por movimiento (*motion blur*).

---

### 6. CHECKLIST DE ENTREGA PARA EL AGENTE

Antes de dar por concluida cualquier etapa o análisis, el agente debe verificar:

- [ ] ¿Los datos extraídos contienen $(t, x, y, \sigma_x, \sigma_y)$ para cada cuadro?
- [ ] ¿Se reportó la escala en px/m con su incerteza $\sigma_S$?
- [ ] ¿Se contrastó el radio $R(t)$ en el tiempo para descartar error de perspectiva?
- [ ] ¿Se calculó $\omega(t)$ y $\alpha(t)$ con métodos filtrados y se comparó con crudos?
- [ ] ¿Se proyectó la aceleración en los versores intrínsecos $\hat{u}_t$ y $\hat{u}_n$?
- [ ] ¿Se contrastó $a_n$ de la derivada con $\omega^2 R$ indicando la discrepancia porcentual?
- [ ] ¿Se realizó la comparación cuantitativa (RMSE, MAE) contra los datos de Tracker del Grupo 12?
- [ ] ¿Se redactó la sección obligatoria de limitaciones y condiciones de falla?
- [ ] ¿El código y las ecuaciones son simples, transparentes y comprensibles (sin "choclos" ni complejidades innecesarias que impidan defenderlo oralmente)?
- [ ] ¿El notebook de Colab corre de punta a punta de forma reproducible?
