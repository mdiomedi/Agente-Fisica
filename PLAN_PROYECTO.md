# PLAN DE PROYECTO: LÍNEA III (GRUPO 6)
## AUTOMATIZACIÓN DE LA MEDICIÓN DE MOVIMIENTO CIRCULAR

---

### RESUMEN EJECUTIVO
- **Proyecto**: Medición del Movimiento Circular mediante un Agente Automatizado de Visión por Computadora y Cinemática Vectorial.
- **Grupo**: Grupo 6 (Línea III - Agente).
- **Integrantes**: Gregorio Plunkett, Valentino Ilari, Matias Diomedi, Jeremias Guttmann, Agustin Condori, Leon Alvarez.
- **Grupo de Referencia**: Grupo 12 (Línea II - Laboratorio: filmación y medición manual con Tracker).
- **Ayudante Docente**: Cris.
- **Plataforma de Ejecución**: Google Colab con GPU (CUDA) y scripts locales en Python.

> **Estado actual (rama `feature/implementacion-fuerzas`)**: además del pipeline cinemático original, la rama incorpora análisis de fuerzas para movimiento circular y caída libre, diagrama de cuerpo libre en PNG, capa dinámica en el video anotado, integración en frontend/informe/chat, demos sintéticas y tests. El detalle por fase está en [`docs/ESTADO_RAMA.md`](docs/ESTADO_RAMA.md) y la física en [`docs/FUNCIONALIDADES_FISICAS.md`](docs/FUNCIONALIDADES_FISICAS.md).

---

### PRINCIPIO METODOLÓGICO: SIMPLICIDAD Y TRANSPARENCIA ("ANTI-CHOCLO")
> **Advertencia de la Cátedra**: La profesora advirtió específicamente que los agentes de IA tienden a generar bloques de código sobrecargados, intrincados e innecesariamente complejos (*"te da un choclo"*).
> 
> **Directivas Obligatorias de Implementación**:
> 1. **Ecuaciones directas y limpias**: El motor cinemático debe reflejar las ecuaciones básicas de la física del movimiento circular tal como se enseñan en clase:
>    - $r = \sqrt{x^2 + y^2}$, $\theta = \text{atan2}(y, x)$.
>    - $\hat{u}_t = (-\sin\theta, \cos\theta)$, $\hat{u}_n = (-\cos\theta, -\sin\theta)$.
>    - $v_t = \vec{v} \cdot \hat{u}_t$, $a_n = \vec{a} \cdot \hat{u}_n$.
>    - $a_n = \omega^2 R$.
> 2. **Transparencia pedagógica (Cero "Cajas Negras")**: Cada línea de cálculo matemático debe tener un comentario explícito de su significado físico. Cualquier integrante del grupo debe ser capaz de defender en el pizarrón ante Cris o la profesora exactamente cómo se calculó cada magnitud.
> 3. **Sin sobre-ingeniería**: No emplear clases complejas, envoltorios esotéricos ni meta-programación. Si una ecuación se puede escribir en 2 líneas de NumPy claras, no usar un bloque de 50 líneas.

---

### ESTRUCTURA DE ETAPAS Y ENTREGABLES

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ FASE 1: ARQUITECTURA BASE Y ENTORNO GOOGLE COLAB                            │
│ Configurar repositorio, entorno Colab GPU, generador de datos sintéticos.   │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ FASE 2: INGESTA, CALIBRACIÓN Y TRACKING OFFLINE                             │
│ Pipeline de video pregrabado: OpenCV HSV/Contornos + YOLOv8/v11 Tracking.  │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ FASE 3: MOTOR CINEMÁTICO VECTORIAL Y FILTRADO                               │
│ Polares, intrínsecas, Savitzky-Golay, a_n vs omega^2*R, incertezas.        │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ FASE 4: MÓDULO DE VALIDACIÓN VS LÍNEA II (TRACKER)                          │
│ Comparación rigurosa contra Grupo 12: RMSE, MAE, z-score, gráficos residuo. │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ FASE 5: RENDERIZADO VISUAL CON OVERLAY Y DASHBOARD                          │
│ Video exportado con vectores v y a_n + telemetría y suite de gráficos.     │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ FASE 6: INFORME FINAL, LIMITACIONES Y DEFENSA                               │
│ Análisis de rotura de tracking, perspectiva, reporte cuantitativo final.    │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### DETALLE DE FASES

#### FASE 1: ARQUITECTURA BASE Y ENTORNO GOOGLE COLAB
**Objetivo**: Establecer la estructura de software y validar el entorno de cómputo en Google Colab con aceleración por GPU.
- **Tareas**:
  1. Diseñar el árbol de directorios modular:
     - `notebooks/`: Cuaderno principal de Google Colab (`agente_movimiento_circular.ipynb`).
     - `src/`: Código fuente modular (`calibration.py`, `tracking.py`, `kinematics.py`, `tracker_comparison.py`, `visualizer.py`).
     - `data/`: Carpetas para videos crudos (`data/videos/`), ground truth de Tracker (`data/tracker/`) y resultados generados (`data/output/`).
     - `tests/`: Pruebas automatizadas y generador de datos sintéticos.
  2. Implementar un **generador de video sintético de movimiento circular**:
     - Crea videos artificiales con radio $R$, velocidad angular $\omega$, aceleración angular $\alpha$, ruido gaussiano y desenfoque simulado.
     - **Utilidad clave**: Permite probar, calibrar y verificar matemáticamente todo el pipeline sin depender de que el Grupo 12 termine sus filmaciones.
  3. Crear el notebook de Colab con verificación de GPU (`nvidia-smi`), clonación automática del repositorio e instalación de librerías.
- **Entregable**: Estructura de código funcional y notebook de Colab operativo ejecutando la prueba sintética.

---

#### FASE 2: INGESTA, CALIBRACIÓN Y SEGUIMIENTO OFFLINE (TRACKING)
**Objetivo**: Procesar videos filmados pregrabados y obtener la serie temporal de posiciones $(t, x, y, \sigma_x, \sigma_y)$.
- **Tareas**:
  1. **Submódulo de Calibración Espacial y Temporal**:
     - Detección de escala (regla o puntos conocidos en metros). Permite marcar 2 puntos de referencia y calcular la escala $S = \text{px/m} \pm \sigma_S$.
     - Lectura de metadatos de video: FPS nominal, resolución, duración total.
     - Detección del centro de giro $(x_0, y_0)$ mediante ajuste circular (algoritmo de Kåsa o Taubin) sobre las primeras oscilaciones o selección supervisada.
  2. **Submódulo de Detección y Seguimiento (Dual-Mode)**:
     - **Modo A (Color / Contorno Sub-píxel con OpenCV)**: Ideal para marcas circulares de alto contraste (stickers fluorescentes, leds, puntos contrastantes). Calcula centroides con momentos de imagen (`cv2.moments`) a nivel sub-píxel. Extremadamente rápido y preciso.
     - **Modo B (YOLOv8 / YOLOv11 + ByteTrack con GPU en Colab)**: Ideal para objetos complejos (disco completo, masa en rotación, entornos con sombras). Ejecuta inferencia en GPU mediante `ultralytics` para detectar la clase del objeto y mantener el identificador de trayectoria consistente.
  3. **Exportación de Datos Crudos**:
     - Generar archivo `posiciones_crudas.csv` con columnas: `frame`, `t [s]`, `x_px`, `y_px`, `x [m]`, `y [m]`, `sigma_x [m]`, `sigma_y [m]`.
- **Entregable**: `src/tracking.py` y `src/calibration.py` probados sobre video sintético y video de muestra.

---

#### FASE 3: MOTOR CINEMÁTICO VECTORIAL Y FILTRADO
**Objetivo**: Calcular las magnitudes físicas requeridas en coordenadas polares e intrínsecas, aplicando filtros para mitigar el ruido de la derivación numérica.
- **Tareas**:
  1. **Conversión a Coordenadas Polares**:
     - Radio instantáneo $R(t) = \sqrt{(x(t) - x_0)^2 + (y(t) - y_0)^2}$.
     - Ángulo polar $\theta(t) = \text{unwrap}(\text{atan2}(y(t)-y_0, x(t)-x_0))$.
     - **Chequeo de perspectiva obligatorio**: Evaluar la constancia de $R(t)$ en función de $\theta$. Si presenta comportamiento elíptico, calcular la excentricidad e informar si la cámara no estaba normal al plano.
  2. **Filtrado de Señal**:
     - Implementar filtro **Savitzky-Golay** (`scipy.signal.savgol_filter`) con ventana y grado de polinomio optimizados.
     - Implementar alternativa por **splines cúbicos** (`scipy.interpolate.UnivariateSpline`).
     - Derivar numéricamente por diferencias finitas centradas de orden 2.
     - Guardar y comparar las series temporales: crudas vs. filtradas para posición, velocidad y aceleración.
  3. **Cálculo en Versores Intrínsecos**:
     - Versor tangente $\hat{u}_t(t)$ y versor normal $\hat{u}_n(t)$.
     - Velocidad tangencial $v_t(t)$ y componente residual normal $v_n(t)$ (chequeo de que $v_n \approx 0$).
     - Aceleración tangencial $a_t(t)$ y aceleración normal / centrípeta $a_n(t)$.
  4. **Contraste Físico Obligatorio**:
     - Comparar $a_n(t)$ obtenida de proyectar la derivada cartesiana $(\ddot{x}, \ddot{y}) \cdot \hat{u}_n$ vs. la fórmula cinemática directa $a_n = \omega^2 R = \frac{v_t^2}{R}$.
     - Cuantificar discrepancia puntual y promedio con sus incertezas propagadas.
  5. **Ajuste por Cuadrados Mínimos**:
     - Ajuste de $\theta(t)$ vs. $t$: lineal para MCU ($\theta(t) = \theta_0 + \omega t$) o cuadrático para MCUV ($\theta(t) = \theta_0 + \omega_0 t + \frac{1}{2}\alpha t^2$).
     - Estimación de parámetros $\omega$ y $\alpha$ con matriz de covarianza y error formal del ajuste (`scipy.optimize.curve_fit` / `lmfit`).
- **Entregable**: `src/kinematics.py` completo con funciones de cálculo vectorial e incertezas.

---

#### FASE 4: VALIDACIÓN Y COMPARACIÓN VS LÍNEA II (TRACKER)
**Objetivo**: Contrastar de manera estadística e incuestionable la medición del agente contra la medición humana manual del Grupo 12.
- **Tareas**:
  1. **Módulo de Ingesta de Tracker (`src/tracker_comparison.py`)**:
     - Parsear archivos `.txt` o `.csv` exportados por Tracker de OSP (con columnas de tiempo, posición y derivadas humanas).
     - Manejo de separadores decimales (coma/punto) y encabezados variables de Tracker.
  2. **Alineación Temporal**:
     - Sincronizar el origen temporal $t=0$ de Tracker con el del agente mediante correlación cruzada de las señales de posición o fase angular.
     - Interpolar señales para que compartan la misma grilla temporal si hubo cuadros descartados en el marcado manual.
  3. **Cálculo de Métricas de Discrepancia**:
     - $RMSE$ en $x(t)$, $y(t)$, $R(t)$, $\theta(t)$, $\omega(t)$ y $a_n(t)$:
       $$RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^N (q_{\text{agente}}(t_i) - q_{\text{tracker}}(t_i))^2}$$
     - $MAE$ (Error Absoluto Medio) y error porcentual relativo medio.
     - Gráficos de residuos: $\Delta q(t) = q_{\text{agente}}(t) - q_{\text{tracker}}(t)$ en función del tiempo.
     - Criterio de compatibilidad física ($z$-score con incertezas):
       $$z_i = \frac{|q_{\text{agente}}(t_i) - q_{\text{tracker}}(t_i)|}{\sqrt{\sigma_{\text{agente}}^2 + \sigma_{\text{tracker}}^2}}$$
       Reportar el porcentaje de puntos con $z_i \le 2$ (compatibles al 95%).
- **Entregable**: Reporte comparativo automático y gráficos de discrepancia Agente vs. Humano.

---

#### FASE 5: RENDERIZADO VISUAL CON OVERLAY Y DASHBOARD
**Objetivo**: Generar los productos visuales que demuestren el funcionamiento del agente sobre el video y resuman el comportamiento físico.
- **Tareas**:
  1. **Generación de Video Anotado (`.mp4`)**:
     - Trazado del centro de giro $(x_0, y_0)$ y la circunferencia teórica.
     - Estela histórica de la trayectoria del punto marcado.
     - Vector velocidad tangencial $\vec{v}(t)$ dibujado en verde desde el objeto.
     - Vector aceleración centrípeta $\vec{a}_n(t)$ dibujado en rojo apuntando al centro.
     - HUD / Telemetría en pantalla con valores instantáneos: $t$, $\omega$, $v_t$, $a_n$.
  2. **Dashboard de Gráficos de Alta Resolución**:
     - Panel 1: Trayectoria en el plano $(x, y)$ con ajuste circular y centro.
     - Panel 2: Radio $R(t)$ vs tiempo (verificación de perspectiva).
     - Panel 3: Ángulo $\theta(t)$ vs tiempo con curva de ajuste por mínimos cuadrados.
     - Panel 4: Velocidad angular $\omega(t)$ vs tiempo (crudo vs filtrado vs Tracker).
     - Panel 5: Aceleraciones $a_t(t)$ y $a_n(t)$ vs tiempo (comparando derivada vs $\omega^2 R$).
     - Panel 6: Residuos del contraste Agente vs Tracker.
- **Entregable**: `src/visualizer.py` y función de exportación de video y figuras a `data/output/`.

---

#### FASE 6: INFORME FINAL, SECCIÓN DE LIMITACIONES Y DEFENSA
**Objetivo**: Consolidar la documentación del proyecto cumpliendo todas las directivas de la cátedra.
- **Tareas**:
  1. Redacción de la **Sección Obligatoria de Limitaciones**:
     - Comportamiento ante desenfoque por movimiento (*motion blur*) a altas velocidades angulares.
     - Error por distorsión de perspectiva / inclinación no nula de la cámara.
     - Discrepancia por variabilidad del frame rate real del smartphone vs. fps nominal.
     - Pérdida de tracking por sombras, reflejos o bajas condiciones lumínicas.
  2. Consolidación de tablas de resultados finales con unidades e incertezas propagadas.
  3. Preparación de la presentación conjunta o reporte técnico para el ayudante Cris.
- **Entregable**: `docs/INFORME_FINAL.md` y notebook ejecutable en Google Colab.

---

### CRONOGRAMA DE TRABAJO (ROADMAP)

| Hito | Semana / Etapa | Responsables sugeridos | Entregable Clave |
| :--- | :--- | :--- | :--- |
| **H1: Setup y Simulación** | Semana 1 | Todo el grupo | Repo estructurado, Colab GPU funcionando, generador sintético. |
| **H2: Calibración y Tracking** | Semana 2 | Gregorio P., Valentino I. | Ingesta de video offline, OpenCV HSV + YOLOv8/v11 tracking. |
| **H3: Motor Cinemático** | Semana 3 | Matias D., Jeremias G. | Polares, intrínsecas, Savitzky-Golay, $a_n$ vs $\omega^2 R$, incertezas. |
| **H4: Validación vs Tracker** | Semana 4 | Agustin C., Leon A. | Ingesta de datos Grupo 12, métricas RMSE, MAE, test $z$. |
| **H5: Visualización y Video** | Semana 5 | Todo el grupo | Video exportado con vectores de velocidad y aceleración, plots. |
| **H6: Cierre y Limitaciones** | Semana 6 | Todo el grupo | Informe final, reporte de limitaciones, presentación con Cris. |

---

### PROTOCOLO DE INTERACCIÓN CON EL GRUPO 12 (LABORATORIO)
1. **Pactar el formato del video**:
   - Resolución mínima: 1080p (1920x1080) o 720p a 60 fps o 120/240 fps (cámara lenta preferible para rotaciones rápidas).
   - Fondo liso y uniforme, iluminación difusa sin sombras proyectadas.
   - Marca visible de color contrastante (ej. naranja o verde flúor) en el borde del objeto.
   - Objeto de escala conocida (regla o marca métrica) grabado en el mismo plano de rotación.
   - Foto y medidas del setup documentadas (distancia cámara-objeto, altura de trípode, masa del cuerpo).
2. **Pactar el formato del archivo Tracker**:
   - Exportar archivo `.txt` o `.csv` desde Tracker con columnas: `frame`, `t`, `x`, `y`, `vx`, `vy`, `ax`, `ay`.
   - Especificar el factor de calibración utilizado en Tracker para contrastar contra el del Agente.
