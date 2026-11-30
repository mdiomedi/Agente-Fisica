# Funcionalidades Físicas del Sistema — Agente de Cinemática y Visión por Computadora

**Proyecto:** Línea III — Grupo 6 (Agente Automatizado)  
**Referencia experimental:** Línea II — Grupo 12 (Laboratorio y filmación con Tracker)  
**Ayudante docente:** Cris  
**Objetivo de este documento:** describir, desde el punto de vista de la **física**, todas las funcionalidades que el sistema implementa, junto con las fórmulas centrales. Se omite deliberadamente el detalle de implementación (código, librerías, estructura de archivos).

---

## 1. ¿Qué hace el sistema?

El sistema es un **agente automatizado de medición cinemática**. A partir de un video filmado de un experimento físico (o de un video sintético generado para pruebas), extrae automáticamente la trayectoria del objeto en movimiento, la convierte a unidades físicas (metros, segundos), la filtra para mitigar el ruido de medición, calcula las magnitudes cinemáticas (posición, velocidad, aceleración) en coordenadas cartesianas y polares, contrasta resultados con la teoría y valida contra mediciones humanas realizadas con **Tracker** (Línea II).

El sistema cubre dos escenarios físicos de familiarización y análisis:

1. **Movimiento 1D/2D simple — Caída libre** (pelota cayendo verticalmente).
2. **Movimiento circular — MCU y MCUV** (objeto girando en torno a un centro fijo).

Ambos comparten un mismo pipeline físico: **calibración espacial → detección/seguimiento (tracking) → conversión a unidades físicas → filtrado → derivación numérica → análisis cinemático → contraste teórico → validación → visualización.**

---

## 2. Pipeline físico general

### 2.1. Calibración espacial (escala píxeles ↔ metros)

Para convertir posiciones medidas en píxeles a metros se necesita un **factor de escala** \(S\) (px/m), obtenido a partir de un patrón de longitud conocida (regla, papel de 10 cm, etc.) visible en el video:

\[
S = \frac{L_{\text{px}}}{L_{\text{real}}}
\]

donde \(L_{\text{px}}\) es la distancia en píxeles entre dos puntos del patrón y \(L_{\text{real}}\) su longitud física real en metros.

**Propagación de incerteza** (asumiendo independencia entre las mediciones de píxeles y de la regla):

\[
\left(\frac{\sigma_S}{S}\right)^2 = \left(\frac{\sigma_{\text{px}}}{L_{\text{px}}}\right)^2 + \left(\frac{\sigma_{\text{real}}}{L_{\text{real}}}\right)^2
\qquad\Longrightarrow\qquad
\sigma_S = S\,\sqrt{\left(\frac{\sigma_{\text{px}}}{L_{\text{px}}}\right)^2 + \left(\frac{\sigma_{\text{real}}}{L_{\text{real}}}\right)^2}
\]

- \(\sigma_{\text{px}}\): incerteza en la marcación de píxeles (típicamente \(\pm 2\) px).
- \(\sigma_{\text{real}}\): incerteza del patrón físico (típicamente \(\pm 2\) mm).

### 2.2. Calibración temporal (frecuencia de muestreo)

El tiempo asociado a cada cuadro se obtiene del **FPS** (cuadros por segundo) del video:

\[
\Delta t = \frac{1}{\text{FPS}}, \qquad t_i = i\,\Delta t
\]

### 2.3. Tracking (seguimiento del objeto)

El sistema detecta la posición del marcador (punto de alto contraste, sticker, LED, etc.) cuadro a cuadro y reporta su centroide \((x_{\text{px}}, y_{\text{px}})\) con una incerteza espacial estimada \(\sigma_{\text{px}}\). Se soportan dos modos físicos de detección:

- **Por color (HSV):** segmentación por rango de color y cálculo del centroide con momentos de imagen (precisión sub-píxel).
- **Por detección neuronal (YOLO):** detección del objeto completo y seguimiento con identificador consistente.

La conversión a metros invierte el eje vertical (convención de imagen vs. convención física):

\[
x\,[\text{m}] = \frac{x_{\text{px}}}{S}, \qquad
y\,[\text{m}] = \frac{H - y_{\text{px}}}{S}
\]

donde \(H\) es la altura del video en píxeles.

### 2.4. Filtrado de señal — Savitzky-Golay

Las posiciones medidas contienen ruido (cuantización, desenfoque, tracking). Derivar numéricamente amplifica ese ruido. Se aplica un **filtro Savitzky-Golay** que ajusta polinomios locales de grado \(p\) en una ventana de \(w\) puntos, suavizando la señal sin distorsionar picos ni retardar la fase:

\[
\tilde{x}(t_i) = \sum_{k=-m}^{m} c_k\, x(t_{i+k}), \qquad w = 2m+1
\]

Se filtran la posición y, tras derivar, la velocidad y la aceleración. Se guardan y comparan las series **crudas** vs. **filtradas** para visualizar el efecto del ruido.

### 2.5. Derivación numérica

Las velocidades y aceleraciones se obtienen por **diferencias finitas centradas** (implementadas como gradiente numérico):

\[
v_x(t_i) \approx \frac{x(t_{i+1}) - x(t_{i-1})}{t_{i+1}-t_{i-1}}, \qquad
a_x(t_i) \approx \frac{v_x(t_{i+1}) - v_x(t_{i-1})}{t_{i+1}-t_{i-1}}
\]

y análogamente para \(y\). La magnitud de la velocidad y de la aceleración:

\[
v = \sqrt{v_x^2 + v_y^2}, \qquad a = \sqrt{a_x^2 + a_y^2}
\]

---

## 3. Escenario A — Caída libre (movimiento 1D/2D)

### 3.1. Modelo físico

Pelota lanzada/cae bajo gravedad (MRUV vertical). La ecuación de la posición vertical es:

\[
y(t) = y_0 + v_0\,t - \frac{1}{2}\,g\,t^2
\]

con \(y_0\) altura inicial, \(v_0\) velocidad inicial vertical y \(g\) la aceleración de la gravedad (local). La velocidad y aceleración teóricas:

\[
v_y(t) = v_0 - g\,t, \qquad a_y(t) = -g
\]

El movimiento horizontal se asume nulo (\(x \approx \text{cte}\)), lo que permite verificar que la trayectoria es vertical pura.

### 3.2. Funcionalidades físicas implementadas

- **Conversión a unidades físicas** de \(x, y\) y propagación de incertezas \(\sigma_x, \sigma_y\).
- **Filtrado Savitzky-Golay** de la posición y derivación filtrada de velocidad y aceleración.
- **Comparación visual crudo vs. filtrado** para evidenciar el ruido de cuantización en la aceleración.
- **Ajuste por cuadrados mínimos** de \(y(t)\) al modelo MRUV, obteniendo \(y_0, v_0, g\) con sus incertezas (\(\sigma_{y_0}, \sigma_{v_0}, \sigma_g\)) y la matriz de covarianza.
- **Contraste con el valor teórico** \(g_{\text{teo}} = 9.80665\ \text{m/s}^2\): discrepancia \(\Delta g = |g_{\text{exp}} - g_{\text{teo}}|\).
- **Coeficiente de determinación** \(R^2\) y RMSE de los residuos del ajuste.
- **Test de compatibilidad** (z-score): \(z = \Delta g / \sigma_g\); se considera compatible si \(z \le 2\) (95 % de confianza).
- **Filtrado de la etapa de vuelo:** se descartan los cuadros posteriores al impacto con el suelo (\(y \le 0.20\ \text{m}\)) para que el ajuste solo use la fase de caída libre.

### 3.3. Fórmulas clave (caída libre)

\[
\boxed{y(t)=y_0+v_0 t-\frac{1}{2}g t^2}
\qquad
\boxed{v_y(t)=v_0-g t}
\qquad
\boxed{a_y=-g}
\]

### 3.4. Análisis de fuerzas en caída libre

> Guía práctica de controles, unidades y métricas: [`GUIA_FUERZAS_Y_DCL.md`](GUIA_FUERZAS_Y_DCL.md).

El módulo `src/dynamics.py` deriva las magnitudes dinámicas de la cinemática medida:

- **Resultante:** \(\vec F_{\text{neta}} = m\,\vec a_{\text{exp}}\), donde \(a_{\text{exp}} = g_{\text{exp}}\) proviene del ajuste MRUV. Si no se carga la masa, se reporta la aceleración en **N/kg**; nunca se inventa un valor en newtons.
- **Peso:** \(\vec F_p = -m\,g_{\text{ref}}\,\hat y\), con \(g_{\text{ref}} = 9.80665\ \text{m/s}^2\) por defecto (o el valor cargado en el frontend).
- **Restricción:** cero, porque no hay contacto durante el vuelo.
- **Arrastre (inferido):** con el modelo de contacto `aire`, \(\vec F_d = m\,(g_{\text{ref}}-g_{\text{exp}})\,\hat y\). Es una inferencia del modelo, no una medición directa. El modelo `generico` no reporta arrastre.
- **Incertezas:** se propagan las de la masa, \(g_{\text{ref}}\) y \(g_{\text{exp}}\).

La gravedad ajustada también se contrasta con \(g_{\text{ref}}\) mediante z-score y discrepancia porcentual, igual que en la cinemática pura.

---

## 4. Escenario B — Movimiento circular (MCU / MCUV)

### 4.1. Modelo físico

Un punto material describe una circunferencia de radio \(R\) alrededor de un centro fijo \(O=(x_0,y_0)\). Se distinguen dos casos:

- **MCU (Movimiento Circular Uniforme):** velocidad angular \(\omega\) constante.
  \[
  \theta(t) = \theta_0 + \omega\,t
  \]
- **MCUV (Movimiento Circular Uniformemente Variado):** aceleración angular \(\alpha\) constante.
  \[
  \theta(t) = \theta_0 + \omega_0\,t + \frac{1}{2}\,\alpha\,t^2
  \]

### 4.2. Calibración del centro de giro (ajuste circular de Kåsa)

A partir de las posiciones medidas \((x_i,y_i)\) se ajusta una circunferencia minimizando el error cuadrático, obteniendo el centro \((x_c,y_c)\) y el radio medio \(R\):

\[
(x_i-x_c)^2 + (y_i-y_c)^2 = R^2
\]

El método de Kåsa resuelve por mínimos cuadrados lineales la ecuación \(x^2+y^2+Dx+Ey+F=0\), de donde:

\[
x_c = -\frac{D}{2}, \quad y_c = -\frac{E}{2}, \quad
R = \sqrt{x_c^2 + y_c^2 - F}
\]

Se reporta el radio medio y su incerteza (desviación estándar de los radios residuales).

### 4.3. Chequeo de perspectiva (obligatorio)

Si la cámara no está perpendicular al plano de giro, la trayectoria aparente es una elipse y el radio medido deja de ser constante. Se evalúa:

\[
R_i = \sqrt{(x_i-x_c)^2+(y_i-y_c)^2}
\]

\[
\text{ratio} = \frac{R_{\min}}{R_{\max}}, \qquad
e = \sqrt{1-\text{ratio}^2}
\]

Criterio de validez: \(\text{ratio} \ge 0.95\) y dispersión relativa \(\sigma_R/\bar R \le 0.05\). Si no se cumple, se alerta de **error de perspectiva** (inclinación de la cámara o distorsión óptica).

### 4.4. Conversión a coordenadas polares

Respecto al centro de giro \((x_c,y_c)\):

\[
\Delta x_i = x_i - x_c,\quad \Delta y_i = y_i - y_c
\]

\[
R_i = \sqrt{\Delta x_i^2 + \Delta y_i^2}, \qquad
\theta_i = \text{atan2}(\Delta y_i,\ \Delta x_i)
\]

El ángulo se **desenrolla** (unwrap) para eliminar los saltos de \(2\pi\) y obtener una función continua \(\theta(t)\). Luego se filtra con Savitzky-Golay.

### 4.5. Versores intrínsecos (base móvil)

En cada instante se definen los versores tangente y normal (centrípeto) para el sentido antihorario:

\[
\hat u_t = (-\sin\theta,\ \cos\theta), \qquad
\hat u_n = (-\cos\theta,\ -\sin\theta)
\]

- \(\hat u_t\): dirección de la velocidad tangencial.
- \(\hat u_n\): dirección hacia el centro (aceleración centrípeta).

### 4.6. Magnitudes cinemáticas en la base intrínseca

Velocidad y aceleración cartesianas filtradas se proyectan sobre la base móvil:

\[
v_t = \vec v \cdot \hat u_t,\qquad v_n = \vec v \cdot \hat u_n
\]

\[
a_t = \vec a \cdot \hat u_t,\qquad a_n = \vec a \cdot \hat u_n
\]

En un MCU ideal: \(v_n \approx 0\) (la velocidad es puramente tangencial) y \(a_t \approx 0\) (no hay aceleración tangencial).

**Velocidad angular y aceleración angular:**

\[
\omega = \frac{d\theta}{dt}, \qquad \alpha = \frac{d\omega}{dt}
\]

obtenidas por derivación numérica (crudas y filtradas).

### 4.7. Contraste físico obligatorio: \(a_n\) derivada vs. cinemática

Se comparan dos formas independientes de obtener la aceleración centrípeta:

1. **Por proyección de la derivada cartesiana:**
   \[
   a_n^{(\text{deriv})} = \vec a \cdot \hat u_n
   \]
2. **Por cinemática circular:**
   \[
   a_n^{(\text{cin})} = \omega^2 R = \frac{v_t^2}{R}
   \]

Se cuantifica la discrepancia puntual y promedio:

\[
\Delta a_n = a_n^{(\text{deriv})} - a_n^{(\text{cin})}, \qquad
\overline{\Delta a_n} = \frac{1}{N}\sum_i |\Delta a_{n,i}|
\]

y el error relativo porcentual respecto a \(a_n^{(\text{cin})}\). Esta comparación valida la consistencia interna del pipeline (derivación numérica vs. relación cinemática).

### 4.8. Ajuste por cuadrados mínimos del movimiento angular

Se ajusta \(\theta(t)\) a los modelos MCU o MCUV con `curve_fit`, obteniendo:

- **MCU:** \(\theta_0,\ \omega\) con incertezas \(\sigma_{\theta_0},\ \sigma_\omega\).
- **MCUV:** \(\theta_0,\ \omega_0,\ \alpha\) con incertezas.

Se reporta \(R^2\), RMSE de residuos y la matriz de covarianza, que permite evaluar la calidad del ajuste y la correlación entre parámetros.

### 4.9. Fórmulas clave (movimiento circular)

\[
\boxed{R=\sqrt{(x-x_c)^2+(y-y_c)^2}},\quad
\boxed{\theta=\text{atan2}(y-y_c,\ x-x_c)}
\]

\[
\boxed{\hat u_t=(-\sin\theta,\ \cos\theta)},\quad
\boxed{\hat u_n=(-\cos\theta,\ -\sin\theta)}
\]

\[
\boxed{v_t=\vec v\cdot\hat u_t},\quad
\boxed{a_t=\vec a\cdot\hat u_t},\quad
\boxed{a_n=\vec a\cdot\hat u_n}
\]

\[
\boxed{\omega=\dot\theta},\quad
\boxed{\alpha=\dot\omega},\quad
\boxed{a_n=\omega^2 R=\frac{v_t^2}{R}}
\]

\[
\boxed{\theta(t)=\theta_0+\omega t\ \text{(MCU)}},\quad
\boxed{\theta(t)=\theta_0+\omega_0 t+\frac{1}{2}\alpha t^2\ \text{(MCUV)}}
\]

### 4.10. Análisis dinámico y diagrama de cuerpo libre

> La referencia de parámetros de los pipelines está en [`API_PIPELINE.md`](API_PIPELINE.md).

Se soportan dos variantes: `circular_horizontal` y `circular_vertical`.

**Resultante y peso**

\[
\boxed{\vec F_{\text{neta}} = m(a_n\hat u_n + a_t\hat u_t)}
\qquad
\boxed{\vec F_p = -m g_{\text{ref}}\hat y}
\]

- \(a_n\) y \(a_t\) son las aceleraciones medidas/filtradas; con masa se reportan en N, sin masa en **N/kg**.
- En plano horizontal el peso se balancea con la normal de la superficie y no aporta componentes radiales/tangenciales.
- En plano vertical el peso se descompone en la base móvil: \(F_{p,n}=m g\sin\theta\), \(F_{p,t}=-m g\cos\theta\).

**Modelos de contacto (fuerzas individuales inferidas)**

| Modelo | Magnitudes inferidas |
| :--- | :--- |
| `hilo` | Tensión requerida \(T = |\vec F_{\text{neta}}-\vec F_p|\). |
| `superficie` | Normal de contacto y fricción requerida; si se carga \(\mu\), también \(F_{\max}=\mu N\) y el margen \(F_{\max}-F_{\text{req}}\). |
| `generico` | Solo restricción requerida, sin interpretación física adicional. |

Todas las fuerzas individuales se rotulan como **inferidas**: se deducen del modelo de contacto y de la aceleración medida, no son mediciones directas. La resultante, en cambio, proviene directamente de la cinemática observada.

El generador `plot_force_diagram()` produce un **PNG separado** del diagrama de cuerpo libre con resultante (violeta), peso (negro), restricción/contacto (naranja) y, si corresponde, fricción/arrastre inferidos.

---

## 5. Validación contra mediciones humanas (Tracker — Línea II)

El sistema contrasta sus resultados con los archivos exportados por **Tracker** (Open Source Physics), que contienen las mediciones manuales del Grupo 12.

### 5.1. Ingesta robusta

Se parsean archivos `.txt`/`.csv` de Tracker manejando distintos delimitadores (coma, punto y coma, tabulación, espacios) y separadores decimales (punto o coma), normalizando nombres de columnas (`t`, `x`, `y`, `vx`, `vy`, `ax`, `ay`).

### 5.2. Alineación temporal

- Se sincroniza el origen temporal \(t=0\) del Agente con el de Tracker (resta del primer instante).
- Se define un rango temporal común \([t_{\min}, t_{\max}]\) por solapamiento.
- Se interpola ambas señales sobre una grilla temporal común para comparar punto a punto.

### 5.3. Métricas de discrepancia

Para una magnitud \(q(t)\) (radio, ángulo, \(\omega\), \(a_n\), etc.):

\[
\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(q_{\text{agente}}(t_i)-q_{\text{tracker}}(t_i))^2}
\]

\[
\text{MAE} = \frac{1}{N}\sum_{i=1}^{N}|q_{\text{agente}}(t_i)-q_{\text{tracker}}(t_i)|
\]

\[
\text{Sesgo (bias)} = \frac{1}{N}\sum_{i=1}^{N}(q_{\text{agente}}(t_i)-q_{\text{tracker}}(t_i))
\]

\[
\text{Error relativo medio (\%)} = \frac{\text{MAE}}{\overline{|q_{\text{tracker}}|}}\times 100
\]

**Compatibilidad física (z-score)** cuando existen incertezas reportadas:

\[
z_i = \frac{|q_{\text{agente}}(t_i)-q_{\text{tracker}}(t_i)|}{\sqrt{\sigma_{\text{agente}}^2+\sigma_{\text{tracker}}^2}}
\]

Se reporta el porcentaje de puntos con \(z_i \le 2\) (compatibles al 95 %).

### 5.4. Residuos

Se grafican \(\Delta q(t)=q_{\text{agente}}(t)-q_{\text{tracker}}(t)\) en función del tiempo para detectar desvíos sistemáticos o dependencias temporales.

---

## 6. Productos visuales (evidencia física)

- **Video anotado (.mp4):** estela histórica de la trayectoria, centro de giro marcado, vector velocidad (verde) y vector aceleración centrípeta (rojo) en tiempo real, más HUD con telemetría instantánea (\(t,\ \omega,\ v_t,\ a_n,\ R\)).
- **Dashboard de gráficos (alta resolución):**
  1. Trayectoria en el plano \((x,y)\) con círculo y centro ajustados.
  2. Radio \(R(t)\) vs. tiempo (verificación de perspectiva).
  3. Ángulo \(\theta(t)\) vs. tiempo con curva de ajuste por mínimos cuadrados.
  4. Velocidad angular \(\omega(t)\) cruda vs. filtrada.
  5. Aceleraciones \(a_n\) (derivada vs. \(\omega^2 R\)).
  6. Residuos del contraste Agente vs. Tracker.
- **Para caída libre:** dashboard de 4 paneles (altura \(y(t)\), velocidad \(v_y(t)\), aceleración \(a_y(t)\) cruda/filtrada vs. \(-g\), trayectoria espacial).
- **Diagrama de cuerpo libre (PNG independiente):** generado por `src/visualizer.py` con las fuerzas resultante, peso y las inferidas según el modelo de contacto; se descarga desde el frontend y se incluye como artefacto `force_diagram_path`.
- **Video anotado con capa dinámica:** además de velocidad y aceleración, muestra resultante (violeta), peso (negro) y contacto/arrastre inferidos (naranja/turquesa). La escala de estas flechas se controla con `vector_scale_f`; `0` las desactiva.

---

## 7. Limitaciones físicas y experimentales conocidas

- **Motion blur** a altas velocidades angulares: el marcador se desenfoca y el centroide se desplaza.
- **Error de perspectiva:** si la cámara no es perpendicular al plano de giro, el radio aparente varía (elipse) y las magnitudes derivadas se sesgan.
- **Variabilidad del FPS real** del smartphone respecto al nominal: afecta la derivación temporal.
- **Pérdida de tracking** por sombras, reflejos o baja iluminación.
- **Ruido amplificado por derivación:** mitigado con Savitzky-Golay, pero residual en la aceleración.
- **Aproximación puntual:** el objeto se trata como punto material; la rotación propia del cuerpo no se considera.
- **Fuerzas individuales inferidas:** tensión, normal, fricción y arrastre se deducen del modelo de contacto elegido; no se miden con sensor. Un modelo incorrecto produce una inferencia incorrecta aunque la resultante sea correcta.
- **Masa opcional:** sin masa las fuerzas se informan en N/kg. No se inventa un valor de masa para expresarlas en newtons.
- **Fricción:** el modelo Coulomb \(F_{\max}=\mu N\) es estático y no distingue entre fricción estática y cinética; el margen reportado es una predicción del modelo.
- **Arrastre en caída libre:** se calcula como diferencia entre \(g_{\text{ref}}\) y \(g_{\text{exp}}\); no identifica un modelo de rezamiento (lineal/cuadrático) ni propiedades del fluido.

---

## 8. Estado de avances y pendientes (resumen)

**Logrado hasta el momento:**
- Pipeline completo funcional para caída libre y movimiento circular (calibración, tracking HSV/YOLO, cinemática, filtrado, ajuste, visualización).
- Frontend web (Streamlit) y scripts CLI operativos; demos sintéticas con validación analítica.
- Contraste físico \(a_n\) derivada vs. \(\omega^2 R\) y validación vs. Tracker (RMSE, MAE, z-score).
- Chequeo de perspectiva y propagación de incertezas.
- Análisis de fuerzas para circular y caída libre: resultante desde la aceleración, peso, modelos de contacto, \(\mu\) opcional, unidades N/kg sin masa e incertezas propagadas.
- Diagrama de cuerpo libre en PNG y video anotado con capa dinámica; integración en frontend, informe y chat.
- Demos sintéticas de circular y caída libre con validación analítica; tests unitarios de dinámica, visualización, contrato de informe y pipelines.

**Pendiente para completar el cuatrimestre:**
- Procesamiento de videos reales filmados por Línea II (Grupo 12) y ajuste fino de parámetros HSV por iluminación.
- Validación cuantitativa final contra archivos Tracker reales (métricas y residuos definitivos).
- Sección formal de limitaciones con datos experimentales reales.
- Preparación de la presentación conjunta y defensa.

---

*Documento generado para la puesta en común de proyectos — Línea III, Grupo 6.*