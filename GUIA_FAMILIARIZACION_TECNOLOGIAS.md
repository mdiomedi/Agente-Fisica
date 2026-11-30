# 📘 GUÍA DE FAMILIARIZACIÓN Y VISUALIZACIÓN TECNOLÓGICA
## Proyecto Física Línea III (Grupo 6) - Agente Automatizado de Cinemática

**Integrantes**: Gregorio Plunkett, Valentino Ilari, Matias Diomedi, Jeremias Guttmann, Agustin Condori, Leon Alvarez.  
**Ayudante Docente**: Cris.  
**Grupo de Referencia (Línea II - Laboratorio)**: Grupo 12.  

---

### 1. ESTRATEGIA PEDAGÓGICA: DE LO SIMPLE A LO COMPLEJO

La cátedra de Física y la profesora advirtieron especialmente sobre dos aspectos fundamentales:
1. **No generar "cajas negras" ni código sobrecargado (*"un choclo"*)**: cada ecuación debe responder directamente a la física de la cursada y ser defendible en el pizarrón.
2. **"Lo probamos y anduvo bien" no es un resultado**: todo cálculo debe tener incertezas formales ($X \pm \sigma$), unidades explícitas del Sistema Internacional y contrastes cuantitativos.

Para dominar las herramientas y verificar el código, construimos una progresión en dos etapas:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ NIVEL 1: MOVIMIENTO SIMPLE (Pelota Cayendo / Caída Libre 1D-2D)             │
│ • Familiarización con OpenCV (HSV y momentos sub-píxel).                   │
│ • Calibración espacial (px/m) y temporal (FPS).                             │
│ • Demostración del ruido de derivación y filtro Savitzky-Golay.             │
│ • Ajuste por mínimos cuadrados de g = (9.81 ± σ_g) m/s² y test de z.       │
│ • Superposición de vectores de velocidad y aceleración en video.           │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ NIVEL 2: MOVIMIENTO CIRCULAR (MCU / MCUV 2D con Rotación)                   │
│ • Ajuste geométrico del centro de giro (xc, yc) por algoritmo de Kåsa.      │
│ • Chequeo obligatorio de perspectiva (constancia de R(t) vs elipticidad).   │
│ • Coordenadas polares (r, θ desenrollado / unwrapped).                      │
│ • Versores intrínsecos: tangente u_t y normal centrípeto u_n.               │
│ • Contraste físico obligatorio: a_n(derivada) vs ω²·R.                      │
│ • Validación estadística automática contra mediciones humanas de Tracker.   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### 2. CÓMO EJECUTAR Y VISUALIZAR EN 1 MINUTO

Tienen dos formas inmediatas de interactuar con el pipeline:

#### Opción A: Ejecución Local en Terminal (Rápida e instantánea)
En la terminal del proyecto pueden ejecutar los scripts autónomos con el entorno virtual:

1. **Probar el Movimiento Simple (Pelota cayendo)**:
   ```bash
   .venv/bin/python scripts/demo_caida_libre.py
   ```
   *Qué hace*: Genera el video sintético de la pelota cayendo, lo trackea con OpenCV, filtra el ruido, calcula $g = (9.81 \pm 0.02)\,\text{m/s}^2$, guarda los gráficos en `data/output/dashboard_caida_libre.png` y exporta el video anotado en `data/output/video_anotado_caida_libre.mp4`.

2. **Probar el Movimiento Circular**:
   ```bash
   .venv/bin/python scripts/demo_movimiento_circular.py
   ```
   *Qué hace*: Genera video circular sintético, detecta el centro $(x_c, y_c)$, verifica que no haya error de perspectiva, calcula $\omega$, $a_t$, $a_n$, contrasta $a_n$ vs $\omega^2 R$, compara contra Tracker y genera el video anotado con vectores $\vec{v}$ (verde) y $\vec{a}_n$ (rojo).

---

#### Opción B: Google Colab con GPU (Didáctico celda por celda)
Para trabajar en equipo, compartir con Cris o correr inferencia acelerada por GPU:

1. Abrir **Google Colab** ([colab.research.google.com](https://colab.research.google.com)).
2. Conectar entorno con aceleración: **Entorno de ejecución > Cambiar tipo de entorno de ejecución > GPU T4**.
3. Subir y ejecutar en orden:
   - `notebooks/01_familiarizacion_y_caida_libre.ipynb` (Familiarización paso a paso).
   - `notebooks/02_agente_movimiento_circular.ipynb` (Proyecto principal de Movimiento Circular).

---

### 3. EXPLICACIÓN PROFUNDA DE LAS TECNOLOGÍAS

#### 🔍 Tecnología 1: OpenCV y Detección por Color (Espacio HSV)
- **¿Por qué no usamos imágenes RGB tradicionales?**  
  En el espacio RGB, un píxel naranja iluminado tiene valores altos en R y G. Si sobre la pelota cae una sombra tenue, los tres canales (R, G, B) caen drásticamente y el algoritmo "cree" que cambió de color.
- **La ventaja de HSV**:
  - **H (Hue / Tono)**: Define la longitud de onda del color ($0^\circ$ a $360^\circ$, mapeado en OpenCV de $0$ a $179$). El color de la marca sigue siendo el mismo independientemente de la luz.
  - **S (Saturation / Pureza)**: Qué tan vivo o desteñido es el color ($0$ a $255$).
  - **V (Value / Brillo)**: Intensidad lumínica ($0$ a $255$).
- **Centroide Sub-píxel con Momentos**:  
  No tomamos el punto medio de la caja (*bounding box*), sino los momentos espaciales de la máscara binaria:
  $$c_x = \frac{M_{10}}{M_{00}}, \quad c_y = \frac{M_{01}}{M_{00}}$$
  donde $M_{00}$ es el área (masa total) y $M_{10}, M_{01}$ son los momentos de primer orden. Esto nos da coordenadas decimales continuas (ej. $x = 342.38$ px), minimizando el error de cuantización.

---

#### 📏 Tecnología 2: Calibración y Propagación de Incertezas
- Todo píxel debe transformarse a unidades físicas:
  $$x\,[\text{m}] = \frac{x\,[\text{px}] - x_0}{S}$$
  donde $S$ es el factor de escala en píxeles por metro ($\text{px/m}$).
- **Propagación formal del error de escala**:  
  Si medimos un patrón físico de longitud $L_{\text{real}} \pm \sigma_{\text{real}}$ y en la imagen mide $L_{\text{px}} \pm \sigma_{\text{px}}$:
  $$S = \frac{L_{\text{px}}}{L_{\text{real}}}$$
  $$\sigma_S = S \cdot \sqrt{\left(\frac{\sigma_{\text{px}}}{L_{\text{px}}}\right)^2 + \left(\frac{\sigma_{\text{real}}}{L_{\text{real}}}\right)^2}$$
- **Incerteza en la posición $x(t)$**:
  $$\sigma_x = \sqrt{\left(\frac{\sigma_{\text{px}}}{S}\right)^2 + \left(\frac{x_{\text{px}} \cdot \sigma_S}{S^2}\right)^2}$$

---

#### 📈 Tecnología 3: Diferenciación Numérica y Filtro Savitzky-Golay
- **El drama del ruido al derivar**:  
  Al filmar a 30 FPS, el intervalo entre cuadros es $\Delta t \approx 0.0333$ s. Si una posición tiene un error de apenas $1$ píxel ($\sim 0.8$ mm):
  $$\Delta v \approx \frac{\sqrt{2}\sigma_x}{\Delta t} \approx \frac{1.41 \times 0.0008}{0.0333} \approx 0.034\,\text{m/s}$$
  $$\Delta a \approx \frac{2\sigma_x}{\Delta t^2} \approx \frac{2 \times 0.0008}{(0.0333)^2} \approx 1.44\,\text{m/s}^2$$
  ¡La derivación directa multiplica el error por casi $1800$ veces! La aceleración cruda parece un electrocardiograma ruidoso.
- **¿Por qué NO usar una Media Móvil clásica?**  
  La media móvil aplasta los picos, desfasa temporalmente las señales y deforma curvaturas físicas reales.
- **Por qué usamos Savitzky-Golay (`scipy.signal.savgol_filter`)**:  
  Toma una ventana local deslizante de $W$ puntos (ej. 15 cuadros) y ajusta por mínimos cuadrados un polinomio local de grado $p$ (ej. grado 3). Permite:
  1. Suavizar sin desplazar los máximos ni deformar la física.
  2. Calcular derivadas numéricas consistentes y estables.

---

#### 🔄 Tecnología 4: De Cartesiano a Intrínseco en Movimiento Circular
Para el movimiento circular agregamos la física vectorial:
1. **Centro $(x_0, y_0)$ por Algoritmo de Kåsa**:  
   Resuelve el sistema lineal de mínimos cuadrados para la ecuación general de la circunferencia $x^2 + y^2 + Dx + Ey + F = 0$.
2. **Chequeo obligatorio de Perspectiva**:  
   $$R(t) = \sqrt{(x(t) - x_0)^2 + (y(t) - y_0)^2}$$
   Si $R(t)$ oscila en función de $\theta$ con dos máximos y dos mínimos, la cámara estaba inclinada (trayectoria elíptica). Calculamos la excentricidad $e = \sqrt{1 - (b/a)^2}$.
3. **Versores Intrínsecos**:
   - Tangente: $\hat{u}_t = (-\sin\theta, \cos\theta)$.
   - Normal centrípeto: $\hat{u}_n = (-\cos\theta, -\sin\theta)$ (hacia el centro).
4. **Contraste Físico Central**:
   - Aceleración centrípeta proyectada desde la derivada: $a_n^{\text{derivada}} = \vec{a} \cdot \hat{u}_n$.
   - Aceleración centrípeta por fórmula cinemática: $a_n^{\text{cinemática}} = \omega^2 R = \frac{v_t^2}{R}$.
   - Se cuantifica y reporta la discrepancia $\Delta a_n = |a_n^{\text{derivada}} - a_n^{\text{cinemática}}|$.

---

#### 🤖 Tecnología 5: YOLOv8 / YOLOv11 + ByteTrack (`ultralytics`)
- **¿Cuándo se usa?**  
  Si el Grupo 12 filma una masa metálica, un disco opaco sin sticker reflectivo, o si en el laboratorio hay sombras de personas caminando, el filtro HSV puede fallar.
- **Cómo opera**:  
  YOLO utiliza una red neuronal convolucional/transformer entrenada en millones de imágenes que localiza la masa por su forma geométrica y apariencia general, manteniendo su identificador mediante *ByteTrack* cuadro a cuadro.

---

#### ⚖️ Tecnología 6: Validación Estadística vs Tracker (Línea II)
- Los datos medidos manualmente por el Grupo 12 en el software Tracker son cargados con `src/tracker_comparison.py`.
- Se evalúan:
  - **RMSE (Root Mean Square Error)**:
    $$RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^N (q_{\text{agente}}(t_i) - q_{\text{tracker}}(t_i))^2}$$
  - **Criterio de Compatibilidad Física ($z$-score)**:
    $$z = \frac{|q_{\text{agente}} - q_{\text{tracker}}|}{\sqrt{\sigma_{\text{agente}}^2 + \sigma_{\text{tracker}}^2}}$$
    Si $z \le 2$, ambas mediciones son compatibles dentro del 95% de confianza estadística.

---

### 4. GUÍA DE DEFENSA ANTE CRIS Y LA PROFESORA

Preguntas típicas y cómo defenderlas:

| Pregunta de la Cátedra | Respuesta Técnica y Conceptual |
| :--- | :--- |
| **¿Por qué el código calcula la aceleración de dos maneras distintas?** | Para contrastar el principio cinemático: derivamos numéricamente $(\ddot{x}, \ddot{y})$ con Savitzky-Golay y la proyectamos sobre $\hat{u}_n$, comparándola contra la relación teórica $a_n = \omega^2 R$. La coincidencia demuestra la validez del modelo sin caer en razonamientos circulares. |
| **¿Cómo aseguran que la cámara estaba perpendicular?** | Graficamos $R(t)$ vs tiempo y evaluamos la elipticidad $r_{\text{min}}/r_{\text{max}}$. Si la cámara estuviera inclinada, el radio aparente oscilaría elípticamente con la fase angular. |
| **¿Por qué no derivaron directamente $\Delta x / \Delta t$?** | Porque la derivación por diferencias finitas crudas amplifica el ruido instrumental con factor $2/\Delta t^2$ ($\sim 1800$ veces a 30 FPS). Usamos Savitzky-Golay porque aproxima un polinomio local analítico conservando los momentos de la curva sin introducir desfases. |
| **¿Cómo determinaron el centro si el eje físico no estaba marcado?** | Ajustamos la circunferencia por mínimos cuadrados lineales mediante el algoritmo algebraico de Kåsa sobre la nube de posiciones $(x, y)$, obteniendo $(x_0, y_0)$ con su incerteza asociada. |

---

### 5. RESUMEN DE ARCHIVOS CLAVE DEL REPOSITORIO

```
Agente-Fisica/
├── notebooks/
│   ├── 01_familiarizacion_y_caida_libre.ipynb    <-- Taller didáctico: Pelota cayendo
│   └── 02_agente_movimiento_circular.ipynb       <-- Pipeline central: Movimiento circular
├── src/
│   ├── pipeline.py            <-- Orquesta calibración → tracking → cinemática → fuerzas → render
│   ├── tracking.py            <-- OpenCV HSV sub-píxel y YOLO Ultralytics
│   ├── calibration.py         <-- Escala px/m, Kåsa (círculo) y chequeo perspectiva
│   ├── kinematics.py          <-- Cinemática cartesiana, Savitzky-Golay, polares y versores
│   ├── dynamics.py            <-- Resultante, peso, modelos de contacto, μ y unidades N/kg
│   ├── visualizer.py          <-- Dashboards, DCL en PNG y videos con overlay cinemático/dinámico
│   ├── report_contract.py     <-- Contexto normalizado para informe y chat
│   ├── report_generator.py    <-- Borrador Markdown y chat con Ollama local
│   └── tracker_comparison.py  <-- Ingesta de archivos Tracker y métricas RMSE / z-score
├── scripts/
│   ├── generate_synthetic_falling_ball.py  <-- Generador de video sintético de caída
│   ├── generate_synthetic_video.py         <-- Generador de video sintético circular
│   ├── demo_caida_libre.py                 <-- Demo rápida ejecutable de caída libre
│   └── demo_movimiento_circular.py         <-- Demo rápida ejecutable circular
├── docs/
│   ├── FUNCIONALIDADES_FISICAS.md          <-- Modelo físico y matemático completo
│   ├── GUIA_FUERZAS_Y_DCL.md               <-- Guía práctica de fuerzas y DCL
│   └── API_PIPELINE.md                     <-- Parámetros y resultados de los pipelines
├── GUIA_FAMILIARIZACION_TECNOLOGIAS.md     <-- Este documento
├── PLAN_PROYECTO.md                        <-- Cronograma y fases de entrega
└── INSTRUCCIONES_AGENTE.md                 <-- Directivas pedagógicas y de la cátedra
```
