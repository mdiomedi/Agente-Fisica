# 📋 DEUDA TÉCNICA Y ROADMAP DE EVOLUCIÓN DEL AGENTE
## Proyecto de Física: Línea III (Grupo 6) - Agente Automatizado de Cinemática

- **Fecha de registro**: 12 de Octubre
- **Grupo**: Grupo 6 (Línea III)
- **Docente / Ayudante**: Cris
- **Estado Actual**: **Pipeline Automatizado de Percepción y Cinemática** (Aprobado y funcional para los requerimientos de la cátedra de Física).

---

### 1. DIAGNÓSTICO: ¿POR QUÉ ESTO ES UNA DEUDA TÉCNICA?

En el marco de la cursada de Física (*Línea III*), el sistema construido ya cumple el objetivo formal: reemplaza al operador humano de Tracker realizando la ingesta, calibración, seguimiento sub-píxel, derivación filtrada y contraste físico de forma desatendida.

Sin embargo, desde la perspectiva formal de las **Ciencias de la Computación e Inteligencia Artificial** (*Russell & Norvig, AI Agents*), el sistema actual opera como un **pipeline algorítmico reactivo con heurísticas de decisión**, situándose a mitad de camino hacia un **Agente Autónomo Inteligente (Cognitive / Self-Tuning Agent)**:

| Dimensión | Estado Actual del Sistema (Baseline) | Meta de Agente Autónomo (Roadmap) |
| :--- | :--- | :--- |
| **Percepción** | Detecta marcas por rangos HSV fijados por el usuario o por YOLO preentrenado. | Identifica automáticamente el objeto de interés sin intervención humana (*Zero-Touch Tracking*). |
| **Control de Filtros** | Ventana fija de Savitzky-Golay ($W=15, p=3$). | Auto-tuning dinámico de parámetros que minimiza el ruido sin deformar la curvatura física. |
| **Diagnóstico de Perspectiva** | Alerta si el radio oscila (elipticidad), pero deja la corrección al operador. | Auto-corrección activa por homografía proyectiva ortogonal. |
| **Razonamiento Físico** | Computa métricas numéricas ($RMSE, \Delta a_n, z$-score). | Redacta diagnósticos físicos, conclusiones y limitaciones en lenguaje natural. |

---

### 2. ÍTEMS DE DEUDA TÉCNICA REGISTRADOS

#### 📌 DT-01: Auto-Detección y Selección No Supervisada del Objeto (Zero-Touch)
- **Problema actual**: El usuario debe especificar o ajustar los límites `hsv_lower` y `hsv_upper` según el color del marcador (ej. naranja, verde fluorescente).
- **Deuda**: Si cambia la iluminación o el color del objeto entre distintas filmaciones del Grupo 12, el tracking puede fallar si no se recalibra el rango a mano.
- **Solución propuesta**:
  1. Implementar sustracción de fondo por mezcla de gaussianas (`cv2.createBackgroundSubtractorMOG2`) sobre los primeros 10 cuadros para detectar automáticamente la región de mayor dinamismo (el objeto en movimiento).
  2. Aplicar clustering de color (K-Means en espacio HSV) dentro de la región móvil para auto-derivar los umbrales óptimos `(lower, upper)` sin intervención del usuario.

---

#### 📌 DT-02: Auto-Tuning Adaptativo del Filtro Savitzky-Golay
- **Problema actual**: El tamaño de la ventana (`savgol_window=15`) se define de forma estática. En videos grabados a 30 FPS una ventana de 15 cuadros abarca 0.5 segundos (adecuado), pero en videos a 120 FPS esa misma ventana solo abarca 0.125 segundos (insuficiente para mitigar el ruido).
- **Deuda**: El filtrado depende de la elección manual de la ventana según el frame rate.
- **Solución propuesta**:
  1. Implementar un algoritmo de optimización de hiperparámetros (barrido de ventanas impares $W \in [5, 41]$).
  2. Evaluar una función de costo combinada:
     $$\mathcal{L}(W) = \text{Var}(\Delta a_{\text{residual}}) + \lambda \cdot |\text{pico}_{\text{crudo}} - \text{pico}_{\text{filtrado}}|$$
     donde se minimiza el ruido de alta frecuencia en la aceleración penalizando la atenuación de amplitudes físicas reales.

---

#### 📌 DT-03: Auto-Corrección Activa de Perspectiva mediante Homografía
- **Problema actual**: La función `check_perspective_distortion()` detecta si $R(t)$ oscila en función de $\theta$ (forma elíptica) y emite un mensaje de advertencia si la cámara no estaba perpendicular al plano.
- **Deuda**: El agente diagnostica el error pero no lo soluciona matemáticamente de forma autónoma.
- **Solución propuesta**:
  1. Si la excentricidad de la elipse supera el umbral crítico ($e > 0.15$), estimar los semiejes $a$ y $b$ y el ángulo de inclinación de la cámara $\phi = \arccos(b/a)$.
  2. Calcular una matriz de homografía $H_{3\times 3}$ de rectificación ortogonal (`cv2.warpPerspective` o transformación afín inversa en coordenadas métricas).
  3. Proyectar la trayectoria medida $(x, y)$ al plano ortogonal corregido, recuperando una circunferencia perfecta antes de calcular $\omega$ y $a_n$.

---

#### 📌 DT-04: Módulo de Razonamiento Físico y Redacción Automatizada con LLM (parcialmente resuelto)
- **Estado actual**: Ya está implementado el informe y el chat local con **Ollama**. `src/report_contract.py` normaliza métricas, validaciones y limitaciones; `src/report_generator.py` genera un borrador en Markdown y responde preguntas usando ese contexto. Hay un informe determinista de respaldo si Ollama no está disponible.
- **Deuda restante**: El borrador todavía no fue validado con videos reales del laboratorio, los prompts no se ajustaron para cada tipo de experiencia y la configuración depende de variables de entorno (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT`).
- **Mejoras propuestas**:
  1. Revisar el tono y la precisión del informe con datos reales de la Línea II.
  2. Incorporar explícitamente las fuerzas inferidas y sus limitaciones en el prompt de caída libre.
  3. Permitir seleccionar modelo/baseURL desde la interfaz sin editar variables de entorno.
  4. Evaluar proveedores externos solo si la cátedra autoriza enviar datos fuera de la máquina local.

---

#### 📌 DT-05: Soporte para Tasa de Cuadros Variable (VFR) y Jitter Temporal
- **Problema actual**: El cálculo del tiempo asume cuadros a intervalos regulares constantes: $\Delta t = 1/\text{FPS}$.
- **Deuda**: La mayoría de los smartphones modernos graban en modo VFR (*Variable Frame Rate*) para ahorrar batería o adaptarse a la luz, generando micro-variaciones en $\Delta t_k$ que inducen jitter en las derivadas numéricas.
- **Solución propuesta**:
  1. Extraer timestamps exactos de presentación de cuadros (*PTS - Presentation Time Stamps*) usando `PyAV` o `ffmpeg`.
  2. Construir la grilla temporal real $t_k$ a partir de los metadatos del contenedor de video.

---

### 3. VALOR METODOLÓGICO PARA LA DEFENSA ANTE CRIS

En ingeniería y ciencia, **reconocer explícitamente la deuda técnica y las limitaciones de un sistema es una virtud académica, no una debilidad**. 

Presentar este documento ante Cris o la profesora demuestra:
1. **Comprensión profunda de la arquitectura**: El grupo sabe exactamente dónde termina el determinismo clásico de visión por computadora y dónde comienza la inteligencia artificial agentic.
2. **Cumplimiento estricto de las reglas de la cátedra**: La regla 3 del proyecto exige explícitamente una *"Sección de Limitaciones Obligatoria: qué falló, en qué condición se rompe y qué quedó sin resolver"*.
3. **Visión de futuro**: Establece un roadmap claro para evoluciones posteriores del trabajo práctico o proyectos integradores.
