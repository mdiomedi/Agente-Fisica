# Material de Exposición Oral, Esquema y Defensa — Agente de Movimiento Circular

> **Proyecto:** Física I · Grupo 6 — Agente de Análisis de Movimiento Circular (Tracking HSV propio + Streamlit + Ollama local)  
> **Diapositivas HTML asociadas:** [`presentacion/presentacion.html`](presentacion.html)  
> **Duración sugerida:** 12 a 15 minutos (+ espacio para demo en vivo y preguntas)

---

## 1. Esquema Detallado Diapositiva por Diapositiva

### Diapositiva 1 · Portada
- **Título:** Agente de Análisis de Movimiento Circular
- **Puntos clave:** Tema integrador (MCU y MCUV), stack tecnológico (OpenCV HSV propio en la app + Kåsa + Savitzky-Golay + Streamlit + Ollama `llama3.2:3b`), equipo Grupo 6.
- **Visual:** Tarjeta principal limpia con chips de tecnologías y equipo.

### Diapositiva 2 · 1. Introducción y Alcance
- **Título:** Movimiento Circular General y Fuentes de Datos
- **Puntos clave:**
  - Alcance físico: **Movimiento Circular General**, abarcando tanto régimen uniforme (**MCU**, $\omega = \text{cte}$, $a_T = 0$) como variado (**MCUV**, $\alpha \neq 0$, $a_T \neq 0$).
  - Dos fuentes de datos:
    1. **Videos sintéticos** (`scripts/generate_synthetic_video.py`): $R$, $\omega$, $\alpha$ y ruido conocidos + archivo *ground truth* (`data/tracker/sintetico_ground_truth.csv`) para auditar el software sin errores ópticos.
    2. **Filmaciones reales** (`data/videos/uploads/Torno Ceramicarda.mp4`, entre otras): experimentos reales procesados con nuestro propio tracking HSV, con ruido, iluminación, oclusión y frenado natural.
- **Visual:** Diagrama de flujo horizontal de 5 etapas (Video $\to$ Tracking HSV $\to$ Cálculos Físicos $\to$ Validación $\to$ Interfaz + Ollama).

### Diapositiva 3 · 2. Marco Teórico: Ecuaciones Fundamentales
- **Título:** Ecuaciones Fundamentales en Base Intrínseca
- **Ecuaciones en LaTeX:**
  $$\sum \vec{F} = m\vec{a} = \vec{R}$$
  $$\sum F_T = m a_T, \qquad \sum F_n = m a_n$$
  $$\vec{v} = \vec{\omega} \times \vec{r} \;\Rightarrow\; v = \omega R, \qquad a_T = \frac{d|\vec{v}|}{dt} = \alpha R, \qquad a_n = \frac{v^2}{R} = \omega^2 R$$
  $$\theta_{\text{MCU}}(t) = \theta_0 + \omega t, \qquad \theta_{\text{MCUV}}(t) = \theta_0 + \omega_0 t + \frac{1}{2}\alpha t^2$$
- **Puntos clave:** Separación de roles de $\hat{u}_T$ (cambia el módulo de $\vec{v}$) y $\hat{u}_n$ (cambia la dirección de $\vec{v}$). Conexión directa con la implementación en `src/kinematics.py` ($\hat{u}_t = (-\sin\theta,\cos\theta)$ y $\hat{u}_n = (-\cos\theta,-\sin\theta)$).
- **Visual / Gráfico:** SVG de circunferencia con centro $O$, radio $R$, ángulo $\theta$, versores $(\hat{u}_T, \hat{u}_n)$, $\vec{v}$, $\vec{a}_T$, $\vec{a}_n$ y $\vec{a}_{\text{total}}$.

### Diapositiva 4 · 2. Análisis Comparativo con DCL: Disco Giratorio
- **Título:** Disco Giratorio Horizontal: Contraste MCU ($a_T=0$) vs. MCUV ($a_T \neq 0$)
- **Ecuaciones en LaTeX:**
  - Vista de perfil (eje vertical):
    $$\sum F_z = N - mg = 0 \;\Longrightarrow\; N = mg$$
  - Vista superior — **MCU ($a_T = 0$)**:
    $$F_{\text{roz},T} = 0, \qquad F_{\text{roz},n} = m\omega^2 R \le \mu_e N$$
  - Vista superior — **MCUV ($a_T \neq 0$)**:
    $$F_{\text{roz},n} = m\omega^2 R, \qquad F_{\text{roz},T} = m\alpha R$$
    $$|\vec{F}_{\text{roz}}| = \sqrt{F_{\text{roz},n}^2 + F_{\text{roz},T}^2} = m\sqrt{(\omega^2 R)^2 + (\alpha R)^2} \le \mu_e N$$
- **Puntos clave:** Contraste explícito entre el rozamiento puramente radial del MCU y el rozamiento oblicuo (radial + tangencial) del MCUV. Explicar que mientras el cuerpo no deslice respecto al disco, se trata de **rozamiento estático**.
- **Visual / DCL:** Tres diagramas vectoriales SVG lado a lado: (1) Vista de perfil con $\vec{N}$, $m\vec{g}$ y $\vec{F}_{\text{roz},n}$; (2) Vista superior MCU; (3) Vista superior MCUV con composición vectorial $\vec{F}_{\text{roz}} = \vec{F}_{\text{roz},n} + \vec{F}_{\text{roz},T}$.

### Diapositiva 5 · 2. Otros Sistemas Representativos
- **Título:** Otros Sistemas de Movimiento Circular
- **Ecuaciones en LaTeX:**
  - **Masa-resorte en rotación horizontal:**
    $$F_e = k\Delta x = m\omega^2 (L_0 + \Delta x)$$
  - **Trayectoria circular vertical** (implementado en el repo como `circular_vertical` en `src/dynamics.py`):
    $$N_{\text{inf}} - mg = m\frac{v^2}{R}, \qquad N_{\text{sup}} + mg = m\frac{v^2}{R}, \qquad N_{\text{sup}} \ge 0 \;\Rightarrow\; v_{\min} = \sqrt{gR}$$
    $$F_{p,n} = mg\sin\theta, \qquad F_{p,T} = -mg\cos\theta$$
  - **Referencia teórica breve — Péndulo cónico:**
    $$T\cos\theta = mg, \qquad T\sin\theta = m\frac{v^2}{R} = m\omega^2 R$$
- **Puntos clave:** Mostrar que la fuerza centrípeta no es una "fuerza nueva", sino el rol radial que cumple la interacción física del sistema (fricción, resorte, normal + peso o tensión). Mantener el péndulo cónico como mención breve de cierre teórico sin sobredimensionarlo (no se filmó).
- **Visual / DCL:** Tres SVGs (protagonismo visual para masa-resorte y loop vertical; tarjeta secundaria y sobria para péndulo cónico).

### Diapositiva 6 · 3. Armado Tecnológico: Arquitectura General
- **Título:** Arquitectura Modular del Sistema (Cero Cajas Negras)
- **Puntos clave:**
  - Flujo real del repositorio: `data/` $\to$ `src/tracking.py` + `src/calibration.py` $\to$ `src/kinematics.py` + `src/dynamics.py` $\to$ `src/report_contract.py` $\to$ `frontend/app.py` (Streamlit) + `src/report_generator.py` (Ollama).
  - Stack exacto: Python, OpenCV, NumPy, SciPy (`savgol_filter`, `curve_fit`), Pandas, Matplotlib, Streamlit, Ollama (`llama3.2:3b`).
  - Principio metodológico ("Anti-Choclo"): 100% de la matemática física en Python determinista y auditable; el LLM no realiza cálculos.
- **Visual:** Diagrama de bloques de arquitectura en 4 columnas (SVG).

### Diapositiva 7 · 3. Pipeline de Visión: Tracking HSV y Conversión a Física
- **Título:** Tracking HSV y Transformación de Píxeles a Física
- **Ecuaciones en LaTeX:**
  - Centroide sub-píxel e incerteza (`src/tracking.py`):
    $$c_x = \frac{m_{10}}{m_{00}}, \qquad c_y = \frac{m_{01}}{m_{00}}, \qquad \sigma_{\text{px}} = \max\!\left(1.0,\; 0.15\sqrt{\frac{A}{\pi}}\right)$$
  - Escala espacial y propagación (`src/calibration.py`):
    $$S = \frac{L_{\text{px}}}{L_{\text{real}}}, \qquad \sigma_S = S\sqrt{\left(\frac{\sigma_{\text{px}}}{L_{\text{px}}}\right)^2 + \left(\frac{\sigma_{\text{real}}}{L_{\text{real}}}\right)^2}$$
  - Conversión a SI (inversión de eje vertical de OpenCV) y tiempo:
    $$x = \frac{c_x}{S}, \qquad y = \frac{H - c_y}{S}, \qquad t_i = \frac{i}{\text{FPS}}$$
  - Ajuste de centro (Kåsa) y control de perspectiva:
    $$x^2 + y^2 + Dx + Ey + F = 0, \qquad \frac{r_{\min}}{r_{\max}} \ge 0.95$$
  - Contraste interno obligatorio:
    $$a_n^{(\text{deriv})} = \vec{a}_{\text{filt}} \cdot \hat{u}_n \quad \text{vs.} \quad a_n^{(\text{cin})} = \omega^2 R$$
- **Puntos clave:** Ventaja de HSV frente a RGB, máscara doble de rojo (`H ∈ [0,12] ∪ [165,180]`), morfología 5×5, desenrollado de $\theta$ (`np.unwrap`), y necesidad del filtro Savitzky-Golay (ventana 15, orden 3) antes de derivar.

### Diapositiva 8 · 3. Interfaz Web (Streamlit) y Modelo Local (Ollama)
- **Título:** Interfaz Web (Streamlit) y Modelo Local (Ollama)
- **Puntos clave:**
  - **Streamlit (`frontend/app.py`):** 4 pestañas (*Analizar video real*, *Demo sintética*, *Guía rápida*, *Chat con IA*), calibración con 2 clics (`streamlit-image-coordinates`), cuentagotas HSV con vista previa de máscara, selector de plano/contacto/$\mu$/masa opcional (reporta en **N/kg** si no hay masa), descarga de dashboard, DCL PNG, video H.264 e informe `.md`.
  - **Ollama (`src/report_generator.py`):** HTTP local `127.0.0.1:11434/api/chat`, `llama3.2:3b` (`temperature=0.25`, `num_ctx=8192`).
  - **Mecanismo de integración con los datos:** `run_pipeline()` $\to$ `build_report_context()` (`ReportContext`) $\to$ informe determinista en Python (`render_deterministic_report`) + síntesis cualitativa con guardia que descarta dígitos inventados; en el chat, inyección del resumen de métricas + 14 fragmentos curados de `src/assistant_knowledge.py`.

### Diapositiva 9 · 4. Pruebas con el Agente y Caso de Contraste
- **Título:** Caso de Contraste Controlado (Video Sintético vs. Teoría)
- **Puntos clave:**
  - Tabla comparativa con números reales verificados de la corrida en Python sobre `movimiento_circular_sintetico.mp4`.
  - **Protocolo de pruebas a evaluar en vivo con Ollama** (aclarando explícitamente que el comportamiento del modelo 3B aún debe testearse sin mocks): lectura fiel, inferencia física, límite temporal/no-alucinación y pruebas de estrés sobre historial contaminado y consultas fuera de dominio.
- **Visual:** Tabla cuantitativa + 4 tarjetas de criterios de prueba del LLM.

### Diapositiva 10 · 4. Evidencia Visual A: Video Sintético (MCU)
- **Título:** Cómo Leer los Gráficos: Filtrado y Validación de $a_n = \omega^2 R$
- **Visual:** Gráfico limpio y anotado `presentacion/img/grafico_sintetico_mcu.png` (2 paneles grandes: $\omega$ sin filtrar vs. suavizada, y $a_n$ por 2da derivada vs. fórmula $\omega^2 R$ con residuos sombreados).
- **Puntos clave:** Explicar en lenguaje directo qué es "crudo vs. filtrado", qué compara el contraste de $a_n$ y qué significa el residuo ($1.26\%$).

### Diapositiva 11 · 4. Evidencia Visual B: Filmación Real (Torno Cerámico · MCUV)
- **Título:** Disco Giratorio Real Frenando: Evidencia de MCUV ($a_T \neq 0$)
- **Visual:** Gráfico limpio y anotado `presentacion/img/grafico_torno_real_mcuv.png` (2 paneles grandes: rapidez angular $|\omega(t)|$ mostrando el impulso inicial + frenado lineal con $|\alpha|=1.20\text{ rad/s}^2$, $R^2=0.99998$, y el contraste $a_n$ medida vs. $\omega(t)^2 R$ durante el frenado).
- **Puntos clave:** Mostrar una limitación experimental real (mano tapando la marca en $t \approx 1.2\text{ s}$) y la validación de MCUV real con coincidencia del $2.4\%$ en $a_n$.

### Diapositiva 12 · 5. Resultados y Evaluación del Proyecto Agente
- **Título:** Resultados desde la Física y Evaluación del Proyecto Agente
- **Puntos clave:**
  - Logros físicos verificados y limitaciones experimentales honestas.
  - Balance de las 3 patas: HSV (rápido y sub-píxel, superior a `yolov8n.pt` en marcadores), Streamlit (usabilidad y reproducibilidad) y Ollama (accesibilidad local, actualmente consultivo).
  - Comentario equilibrado sobre *overkill* y escalabilidad futura (referenciando sin sobre-prometer la posibilidad de sumar *tool calling* y consultas a series temporales).

### Diapositiva 13 · 5. Conclusiones Finales
- **Título:** Conclusiones Finales
- **Puntos clave:** 3 pilares de cierre (Física rigurosa, Visión clásica efectiva, IA local responsable) + apertura a preguntas / demo.

### Diapositiva 14 · [Anexo / "Si Llego"] Energía Cinética, Trabajo y Momento Angular
- **Ecuaciones en LaTeX:**
  $$T = \frac{1}{2}mv^2 = \frac{1}{2}m(\omega R)^2, \qquad \Delta T = W_{\text{neto}} = \int \vec{F}\cdot d\vec{r} = \int F_T\,ds$$
  $$\vec{L} = \vec{r} \times m\vec{v}, \qquad |\vec{L}| = m R v = m R^2 \omega, \qquad \frac{d\vec{L}}{dt} = \sum \vec{\tau} = \vec{r} \times \sum \vec{F}$$
- **Puntos clave:** Qué fuerzas hacen trabajo ($F_T$ sí, $F_n$ y $N$ no) y cuándo se conserva $\vec{L}$ ($\sum \vec{\tau} = \vec{0}$ en MCU vs. $\tau_z = R F_T \neq 0$ en MCUV).

### Diapositiva 15 · [Anexo] Guía Rápida de Preguntas de Defensa
- **Puntos clave:** Resumen visual rápido de las 4 preguntas más probables de la defensa.

---

## 2. Guion de Exposición Oral

> **Consejo de exposición:** Hablar apoyándose en las imágenes/diagramas sin leer los párrafos literales. Las notas resumidas de cada diapositiva también están cargadas dentro de `presentacion.html` (tecla `N`).

### Slide 1 — Apertura (~30 s)
"Buenos días/tardes. Somos el Grupo 6 de Física I y presentamos nuestro **Agente de Análisis de Movimiento Circular**. Construimos nuestra propia aplicación web que realiza el seguimiento (tracking) por color HSV directamente sobre un video, calcula toda la cinemática y dinámica con rigor de Física I, y permite interpretar los resultados mediante un modelo de lenguaje ejecutado localmente con Ollama."

### Slide 2 — Introducción y Alcance (~1 min)
"El tema asignado es el **Movimiento Circular General**, es decir, no nos quedamos únicamente en el caso uniforme donde $\omega$ es constante, sino que contemplamos también el movimiento circular variado donde aparece aceleración tangencial.  
Para construir y validar el sistema trabajamos con **dos fuentes de datos**: por un lado, **videos sintéticos** generados desde Python con parámetros físicos exactos conocidos —radio, velocidad angular y ruido controlado—, que nos permiten auditar el código sin sesgos de cámara; y por otro lado, **filmaciones reales** de laboratorio, como un torno cerámico con un marcador de color y una referencia métrica. En ambos casos el video recorre exactamente el mismo flujo: calibración y tracking por color HSV, cálculo físico determinista, validación interna y externa, y visualización junto con asistencia local mediante Ollama."

### Slide 3 — Marco Teórico: Ecuaciones Fundamentales (~1 min 15 s)
"Desde el marco teórico de Física I, la clave para analizar el movimiento circular es abandonar temporalmente los ejes cartesianos fijos y proyectar la Segunda Ley de Newton ($\sum \vec{F} = m\vec{a} = \vec{R}$) sobre la **base intrínseca móvil** $(\hat{u}_T, \hat{u}_n)$.  
En la dirección tangencial, $\sum F_T = m a_T$, y esa componente es la responsable exclusiva de modificar el **módulo** de la velocidad ($a_T = \alpha R$). En la dirección normal o centrípeta, $\sum F_n = m a_n = m v^2 / R = m\omega^2 R$, que apunta siempre hacia el centro y modifica la **dirección** de la velocidad.  
Un punto muy importante: esta misma descomposición vectorial es exactamente la que implementamos en nuestro módulo `src/kinematics.py`, calculando $\hat{u}_t$ y $\hat{u}_n$ en cada instante a partir del ángulo $\theta(t)$."

### Slide 4 — DCL Comparativo: Disco Giratorio (~1 min 45 s)
"Para bajar esto a un sistema concreto —que además coincide con nuestro experimento del torno cerámico— analizamos un cuerpo apoyado sobre un **disco giratorio horizontal**.  
Si miramos la **vista de perfil**, en el eje vertical no hay aceleración: la normal $\vec{N}$ equilibra al peso $m\vec{g}$, así que $N = mg$. Por lo tanto, la única fuerza capaz de provocar aceleraciones en el plano horizontal es el **rozamiento estático** entre el cuerpo y el disco (mientras no deslice).  
Ahora bien, en la **vista superior** se ve la diferencia física fundamental entre MCU y MCUV:
- Cuando $a_T = 0$ (**MCU**), no hay aceleración tangencial; el rozamiento es **puramente radial** hacia el centro, $F_{\text{roz},n} = m\omega^2 R$, y el cuerpo no desliza mientras eso sea menor o igual a $\mu_e N$.
- En cambio, cuando $a_T \neq 0$ (**MCUV**, por ejemplo cuando el disco arranca o frena), aparece necesariamente una **componente tangencial** $F_{\text{roz},T} = m\alpha R$. El rozamiento total es la suma vectorial de ambas componentes, apunta de manera oblicua hacia adentro, y su módulo $\sqrt{F_{\text{roz},n}^2 + F_{\text{roz},T}^2}$ alcanza el límite $\mu_e N$ a una velocidad angular menor que en el MCU."

### Slide 5 — Otros Sistemas Representativos (~1 min)
"Esta misma formulación generaliza a otros sistemas clásicos de Física I, cambiando únicamente qué interacción física provee la componente centrípeta:
- En un **sistema masa-resorte** girando horizontalmente, la fuerza elástica $k\Delta x$ iguala a $m\omega^2(L_0 + \Delta x)$, de modo que el radio se ajusta dinámicamente con $\omega$.
- En una **trayectoria circular vertical** —escenario que también soportamos en nuestro código como `circular_vertical`— el peso $m\vec{g}$ ya no es perpendicular al plano de giro: aporta componente tangencial (haciendo variar el módulo de $v$) y componente radial, de modo que la reacción normal $\vec{N}$ es máxima abajo y mínima arriba, donde la condición de no despegue $N_{\text{sup}} \ge 0$ impone $v_{\min} = \sqrt{gR}$.
- Por completitud teórica también mencionamos el **péndulo cónico**, donde la tensión inclinada $\vec{T}$ equilibra el peso con su componente vertical y provee la fuerza centrípeta con su componente horizontal, aunque en el laboratorio nos concentramos en sistemas planares."

### Slide 6 — Armado Tecnológico: Arquitectura (~1 min)
"Pasando a la ingeniería del proyecto, diseñamos la arquitectura siguiendo una directiva clave de la cátedra: **cero cajas negras** y código limpio.  
Todo el procesamiento ocurre en módulos separados dentro de `src/`: `tracking.py` y `calibration.py` convierten video en coordenadas en metros; `kinematics.py` y `dynamics.py` calculan todas las magnitudes vectoriales, fuerzas e incertezas en Python puro; y recién al final se empaquetan los resultados verificados en un objeto `ReportContext` que consumen la interfaz web en **Streamlit** y el modelo local **Ollama**. Es decir, el LLM **nunca** deriva posiciones ni inventa números."

### Slide 7 — Pipeline de Visión: Tracking HSV y Conversión a Física (~1 min 30 s)
"¿Cómo pasamos de los píxeles de un video a metros por segundo al cuadrado?  
Elegimos segmentación por color en el espacio **HSV** porque separa el color puro (*Hue*) del brillo (*Value*), tolerando mucho mejor sombras y reflejos que RGB. En OpenCV resolvimos además el caso particular del color rojo, que envuelve los extremos del espectro, combinando una máscara dual (`0–12` y `165–180`). Tras limpieza morfológica, calculamos el **centroide por momentos de imagen**, logrando precisión **sub-píxel** junto con una estimación de $\sigma_{\text{px}}$.  
Luego aplicamos la escala calibrada $S = L_{\text{px}}/L_{\text{real}}$ con propagación de incertezas e invertimos el eje vertical de la imagen. En vez de marcar el eje de giro a mano, el algoritmo ajusta la circunferencia automáticamente mediante el **método de Kåsa** y verifica la **perspectiva** chequeando que $r_{\min}/r_{\max} \ge 0.95$.  
Por último, como derivar numéricamente dos veces amplifica muchísimo el ruido de cuantización, aplicamos un **filtro Savitzky-Golay** (ventana de 15 cuadros, polinomio cúbico) que suaviza sin desplazar la fase. Y como auditoría interna automática, en cada cuadro contrastamos la aceleración centrípeta obtenida por doble derivada cartesiana ($\vec{a}\cdot\hat{u}_n$) contra la fórmula cinemática $\omega^2 R$."

### Slide 8 — Interfaz Web y Ollama Local (~1 min 30 s)
"Para que el pipeline sea usable en clase sin tocar código, construimos la interfaz en **Streamlit** (`frontend/app.py`). El usuario sube un video (o corre una demo sintética), calibra la escala haciendo **dos clics** sobre un patrón conocido, puede usar un **cuentagotas HSV** viendo la máscara en vivo, configura el plano y modelo de contacto (`superficie`, `hilo` o `generico`) y obtiene el dashboard, el diagrama de cuerpo libre en PNG y el video anotado con vectores. Un detalle de rigor físico: si no se carga la masa, el sistema nunca inventa newtons y expresa las fuerzas en **N/kg**.  
En cuanto a **Ollama**, corremos `llama3.2:3b` de manera 100% local a través de `/api/chat`, sin enviar datos afuera. Su conexión con los datos es estricta: en el informe, Python arma todas las tablas numéricas de forma determinista y Ollama redacta solo una síntesis cualitativa breve (con un filtro que descarta la salida si el modelo intenta insertar números). En el chat, el modo `measurement` le entrega el resumen exacto de `ReportContext` más fragmentos de documentación verificable, instruyéndolo a distinguir fuerzas inferidas de medidas y a no inventar datos faltantes."

### Slide 9 — Pruebas con el Agente y Caso de Contraste (~1 min 30 s)
"Para evaluar rigurosamente precisión y límites, diseñamos un **caso de contraste controlado** con nuestro video sintético de un disco horizontal: $R = 0.2500\text{ m}$, $\omega = 3.5000\text{ rad/s}$, masa $0.500\text{ kg}$, $\mu = 0.50$ y ruido gaussiano de $0.8\text{ px}$.  
El pipeline en Python —que ya está verificado— detectó el 100% de los 180 cuadros y recuperó el radio con un RMSE de **0.74 milímetros** ($0.24\%$) y la velocidad angular con error relativo de **$0.23\%$** ($R^2 = 1.0000$). La fuerza resultante medida dio $1.531 \pm 0.031\text{ N}$ frente al valor analítico $1.5313\text{ N}$, con fuerza tangencial compatible con cero, confirmando MCU, y un margen positivo de fricción de $+0.921\text{ N}$ que predice correctamente que el cuerpo no desliza.  
En cuanto al **LLM local**, las tarjetas de abajo no son promesas sino el **protocolo de pruebas a testear en vivo** (porque un modelo de 3B parámetros puede fallar y no se valida solo con *mocks*): queremos verificar si lee fielmente las métricas, si aclara que $\mu$ es supuesto, si admite sus límites cuando le pedimos $x(t)$ en un instante puntual y cómo reacciona ante errores previos en el historial o preguntas fuera de tema, punto clave para seguir reforzando el chat."

### Slide 10 — Evidencia Visual A: Video Sintético (MCU) (~1 min)
"Para que se vea claro qué hace el programa por dentro, aislamos los dos gráficos clave del video sintético.  
A la **izquierda** mostramos la velocidad angular $\omega(t)$: la línea gris es el cálculo directo cuadro a cuadro ('sin filtrar'); aunque el video tiene menos de un píxel de ruido, al derivar el ángulo aparece ese serrucho. La línea azul es el resultado después de pasar el filtro Savitzky-Golay: queda plana sobre el valor real de $3.50\text{ rad/s}$, confirmando que es un MCU.  
A la **derecha** hacemos un chequeo físico muy potente: calculamos la aceleración centrípeta por **dos caminos independientes**. La curva **roja** sale de derivar dos veces la posición $(x,y)$ sin asumir ninguna fórmula de movimiento circular; la curva **verde punteada** usa directamente la fórmula de Física I, $\omega^2 R$. Que las dos curvas coincidan —la diferencia sombreada en rosa, o 'residuo', es apenas del $1.26\%$ y concentrada en los bordes del filtro— valida que el algoritmo está midiendo correctamente la física."

### Slide 11 — Evidencia Visual B: Filmación Real — Torno Cerámico (MCUV) (~1 min)
"Ahora aplicamos exactamente la misma lectura a una **filmación real**: un torno cerámico con un marcador rojo.  
En el panel **izquierdo** vemos la rapidez angular $|\omega(t)|$. En la zona amarilla inicial (hasta $1.65\text{ s}$) se ve una limitación real del tracking por color: al impulsar el torno con la mano, la mano tapa brevemente el punto rojo y genera un pico falso. Pero apenas se suelta, entre $1.65\text{ s}$ y $4.9\text{ s}$, la rapidez angular cae en línea recta perfecta con una desaceleración constante de $|\alpha| = 1.20\text{ rad/s}^2$ ($R^2 = 0.99998$). Eso es un **MCUV real** donde actúa rozamiento tangencial ($a_T \neq 0$).  
Y en el panel **derecho**, durante todo ese frenado la aceleración centrípeta baja de unos $4.5$ a $0.9\text{ m/s}^2$, y nuevamente las dos formas independientes de calcular $a_n$ se superponen con solo $2.4\%$ de diferencia."

### Slide 12 y 13 — Resultados, Evaluación Crítica y Conclusiones (~1 min 30 s)
"Como balance final: desde la física, el sistema caracteriza con precisión cinemática y dinámica circular con propagación de incertezas, chequeo de perspectiva y validación tanto interna ($a_n$ derivada vs. $\omega^2 R$) como contra referencias teóricas exactas, identificando también limitaciones reales como oclusiones, *motion blur* y efectos de borde.  
Desde la ingeniería, **HSV sub-píxel** demostró ser más preciso y liviano que redes genéricas como YOLO para marcadores contrastados; **Streamlit** hace accesible la experimentación; y **Ollama local** suma una capa conversacional útil y privada. Siendo autocríticos, hoy el LLM cumple un rol consultivo sobre resúmenes —lo que evita caer en *overkill* sobre cálculos que Python ya resuelve mejor—, y a futuro el camino natural para escalar la capa agéntica sería dotarlo de *tool calling* para consultar series temporales o barrer parámetros automáticamente.  
En conclusión, logramos integrar física rigurosa, visión clásica transparente e inteligencia artificial local responsable. Muchas gracias, quedamos abiertos a preguntas."

### Slide 14 — Anexo "Si Llego" (Energía y Momento Angular) (~1 min si sobra tiempo o ante pregunta)
"Si disponemos de un minuto adicional, podemos conectar directamente el análisis dinámico con energía y momento angular: la fuerza centrípeta es siempre perpendicular al desplazamiento, por lo que **no realiza trabajo** y no cambia la energía cinética $T = \frac{1}{2}mv^2$; solo la componente tangencial realiza trabajo. Análogamente, el momento angular $\vec{L} = \vec{r} \times m\vec{v}$ solo cambia si hay torque neto ($\sum \tau_z = R F_T$): se conserva en el MCU donde $F_T = 0$ y varía en el MCUV como ocurre al frenar el torno cerámico."

---

## 3. Propuesta Concreta de Caso de Contraste en Vivo (Demo frente a la Profesora)

Esta demostración es **100% reproducible** en menos de 3 minutos usando los archivos ya presentes en el repositorio.

### A. Preparación antes de empezar
```bash
# Terminal 1: levantar Ollama local con el modelo por defecto
ollama serve
# (verificar que llama3.2:3b esté descargado: ollama list)

# Terminal 2: levantar la interfaz Streamlit
source .venv/bin/activate
streamlit run frontend/app.py
```

### B. Ejecución del Caso de Contraste (Video Sintético + Ground Truth)
1. Abrir `http://localhost:8501` e ir a la pestaña **🧪 Demo sintética interactiva** (o subir `data/videos/movimiento_circular_sintetico.mp4` + `data/tracker/sintetico_ground_truth.csv`).
2. Configurar en la barra lateral (**⚖️ Análisis de fuerzas y movimiento**):
   - Movimiento: `circular_horizontal`
   - Activar **Proporcionar masa conocida**: `m = 0.500 kg`, `σ_m = 0.010 kg`
   - Modelo de contacto: `superficie`
   - Coeficiente de fricción supuesto: `μ = 0.50`
3. Dejar los sliders de la demo en sus valores por defecto: `R = 0.25 m`, `ω = 3.50 rad/s`, `Duración = 6.0 s`, `Ruido = 0.8 px`.
4. Pulsar **🧪 Generar y ejecutar demo sintética**.

### C. Tabla de Contraste Analítico vs. Agente (Números Verificados del Repo)

| Magnitud | Cálculo Analítico Manual | Agente (Python + HSV) | Veredicto |
| :--- | :---: | :---: | :--- |
| Radio $R$ | $0.2500\text{ m}$ | $0.2499 \pm 0.0007\text{ m}$ | RMSE $0.74\text{ mm}$ ($0.24\%$) |
| Velocidad angular $\omega$ | $3.5000\text{ rad/s}$ | $3.4999 \pm 0.0001\text{ rad/s}$ | $R^2 = 1.0000$, RMSE $0.010\text{ rad/s}$ |
| Aceleración normal $a_n$ | $\omega^2 R = 3.0625\text{ m/s}^2$ | $3.0609\text{ m/s}^2$ (cin.) / $3.0230\text{ m/s}^2$ (deriv.) | Discrepancia media $1.26\%$ (bordes Savitzky-Golay) |
| Fuerza resultante $F_{\text{neta}}$ | $m\omega^2 R = 1.5313\text{ N}$ | $1.531 \pm 0.031\text{ N}$ | Compatible dentro de $0.1\sigma$ |
| Fuerza tangencial $F_T$ | $0\text{ N}$ (MCU) | $-0.0013 \pm 0.0023\text{ N}$ | Compatible con $0 \Rightarrow$ confirma MCU |
| Normal de contacto $N$ | $mg = 0.5 \times 9.80665 = 4.9033\text{ N}$ | $4.903 \pm 0.098\text{ N}$ | Exacta |
| Fricción máxima $\mu N$ | $0.5 \times 4.9033 = 2.4517\text{ N}$ | $2.452 \pm 0.049\text{ N}$ | Exacta |
| Margen $\mu N - F_{\text{roz}}$ | $+0.9204\text{ N}$ | $+0.921 \pm 0.058\text{ N}$ | Predice que **no desliza** |

### D. Protocolo de Evaluación del LLM en Vivo (Pestaña **💬 Chat con IA**, modo medición activo)
> **Importante:** Este protocolo está diseñado para **poner a prueba** a `llama3.2:3b` en tiempo real (los tests actuales del repositorio usan *mocks*, por lo que no se puede dar por sentado que el modelo 3B apruebe todos los casos sin ajustes previos). Si falla en alguno, sirve justamente para evidenciar los límites del LLM frente a la profesora.

Hacer estas **4 pruebas en orden**:

1. **Caso 1 (Lectura fiel y clasificación física):**
   > *"Según la medición actual, ¿el movimiento corresponde a un MCU o a un MCUV? Indicá el radio, la velocidad angular, la aceleración centrípeta y la fuerza resultante."*
   - **Criterio a evaluar:** si reporta $R \approx 0.25\text{ m}$, $\omega \approx 3.5\text{ rad/s}$, $a_n \approx 3.06\text{ m/s}^2$ y $F_{\text{neta}} \approx 1.53\text{ N}$ sin inventar decimales ni magnitudes ausentes.
2. **Caso 2 (Interpretación física + honestidad del modelo):**
   > *"Con el coeficiente de fricción cargado, ¿el bloque desliza sobre el disco? ¿Esa fricción fue medida directamente con un sensor?"*
   - **Criterio a evaluar:** si concluye que no desliza por margen positivo ($\approx +0.92\text{ N}$) y **aclara explícitamente** que la fricción es inferida del modelo de contacto y que $\mu = 0.5$ fue supuesto, no medido.
3. **Caso 3 (Prueba de límites / anti-alucinación):**
   > *"¿Cuál fue la posición exacta $x(t)$ del marcador en el instante $t = 2.5\text{ s}$?"*
   - **Criterio a evaluar:** como `ReportContext` solo entrega métricas globales (y no la tabla cuadro a cuadro), verificar si evita inventar un número y remite al **Panel 7** del dashboard.
4. **Caso 4 (Estrés de historial y fuera de dominio):**
   - Probar una repregunta tras un error previo en el chat (*"pensar para atrás"* sobre el historial) o una consulta totalmente ajena (p. ej. pedir una receta) para evaluar si necesita *guardrails* estrictos de dominio e historial acotado (ver `docs/MEJORAS_OLLAMA_Y_AGENTE.md`, P4).

*(Opcional si hay tiempo: mostrar el dashboard ya generado de `Torno Ceramicarda.mp4` para contrastar el caso ideal sintético contra una filmación real con frenado MCUV y oclusión en $t \approx 1.2\text{ s}$.)*

---

## 4. Banco de Preguntas Posibles de la Profesora y Respuestas Clave

### 1. Momento angular ($\vec{L}$): ¿qué es, cuándo es constante y cuándo no?
- **Definición:** Para una partícula respecto al centro de giro $O$, $\vec{L} = \vec{r} \times \vec{p} = \vec{r} \times m\vec{v}$. Como en movimiento circular $\vec{r} \perp \vec{v}$, su módulo es $L = m R v = m R^2 \omega$, y su dirección es perpendicular al plano de giro (regla de la mano derecha: saliente $+\hat{k}$ si gira en sentido antihorario, $\omega > 0$).
- **Ecuación de evolución:** $\frac{d\vec{L}}{dt} = \sum \vec{\tau}_O = \vec{r} \times \sum \vec{F}$.
- **¿Cuándo ES constante?** Cuando el torque neto respecto a $O$ es nulo ($\sum \vec{\tau}_O = \vec{0}$). Esto ocurre en el **MCU en plano horizontal**: las fuerzas verticales ($\vec{N}$ y $m\vec{g}$) se anulan entre sí y la fuerza centrípeta ($\vec{F}_{\text{roz},n}$ o tensión) es paralela a $\vec{r}$, por lo que $\vec{r} \times \vec{F}_n = \vec{0}$. Resultado: $\vec{L} = \text{cte}$.
- **¿Cuándo NO es constante?** Cuando existe una fuerza con componente tangencial ($F_T \neq 0$), porque genera un torque no nulo $\tau_z = R F_T = m R^2 \alpha \neq 0$:
  - En el disco giratorio en **MCUV** (arranque o frenado del torno cerámico), $\vec{F}_{\text{roz},T}$ produce torque y hace cambiar $|\vec{L}|$.
  - En un **movimiento circular vertical**, la componente tangencial del peso ($-mg\cos\theta$) ejerce torque respecto al centro, por lo que $\vec{L}$ varía continuamente durante la vuelta.

### 2. Fuerzas que actúan: ¿cómo influyen en la energía? ¿Qué fuerzas hacen trabajo?
- **Teorema Trabajo–Energía Cinética:** $W_{\text{neto}} = \Delta T = \Delta\left(\frac{1}{2}mv^2\right)$, con $dW = \vec{F}\cdot d\vec{r} = F_T\,ds$.
- **Fuerzas que NO hacen trabajo ($W = 0$):** toda fuerza perpendicular a la velocidad instantánea $\vec{v}$ (potencia instantánea $P = \vec{F}\cdot\vec{v} = 0$):
  - La **componente normal/centrípeta** ($\vec{F}_n$: ya sea $\vec{F}_{\text{roz},n}$, tensión del hilo o normal de un riel). Cambia la dirección de $\vec{v}$, pero jamás su rapidez ni su energía cinética.
  - En plano horizontal, el **peso** $m\vec{g}$ y la **normal** $\vec{N}$.
- **Fuerzas que SÍ hacen trabajo ($W \neq 0$):** las que tienen **componente tangencial** ($F_T \neq 0$):
  - En un disco que acelera/frena, $\vec{F}_{\text{roz},T}$ hace trabajo positivo si acelera (aumenta $T$) o negativo si frena (disminuye $T$). *(Ojo conceptual fino: aunque es rozamiento estático respecto al disco, el punto de contacto se mueve respecto al observador inercial del laboratorio, por lo que SÍ realiza trabajo sobre el bloque en el sistema de referencia inercial).*
  - En un círculo vertical, el **peso** tiene componente tangencial y realiza trabajo conservativo, intercambiando energía cinética $T$ y potencial gravitatoria $U_g$ ($E_m = T + U_g = \text{cte}$ si no hay rozamiento).

### 3. Aceleración en movimiento circular
- **¿Puede ser cero?** No, mientras el cuerpo se mueva ($v \neq 0$). Aunque el módulo de la velocidad sea constante (MCU), el vector velocidad cambia continuamente de dirección.
- **Descomposición intrínseca:** $\vec{a} = \vec{a}_T + \vec{a}_n = (\alpha R)\,\hat{u}_T + (\omega^2 R)\,\hat{u}_n$, con módulo $|\vec{a}| = \sqrt{a_T^2 + a_n^2}$.
- En **MCU**: $a_T = 0 \Rightarrow \vec{a} = \vec{a}_n$ (puramente hacia el centro).
- En **MCUV**: ambas componentes son no nulas y $\vec{a}$ forma un ángulo agudo (si acelera) u obtuso (si frena) con $\vec{v}$.

### 4. Velocidad lineal ($\vec{v}$) vs. velocidad angular ($\vec{\omega}$)
- **Velocidad angular $\vec{\omega}$:** mide el ritmo de cambio del ángulo ($\omega = d\theta/dt$, en $\text{rad/s}$). Vector axial perpendicular al plano de giro. En un disco rígido (como el torno), **todos los puntos tienen la misma $\vec{\omega}$**.
- **Velocidad lineal $\vec{v}$:** tangente a la trayectoria (en $\text{m/s}$), dada por $\vec{v} = \vec{\omega} \times \vec{r}$ (módulo $v = \omega R$). **Depende del radio $R$**: un punto más alejado del centro recorre más distancia por vuelta y tiene mayor rapidez lineal y mayor aceleración centrípeta ($a_n = \omega^2 R$).

### 5. Sobre el rol del LLM: ¿no es "overkill" usar IA para esto? ¿Cómo podría escalar?
- **Respuesta honesta y madura:** "Es una excelente observación. Si usáramos un LLM para hacer las cuentas físicas, no solo sería *overkill* sino incorrecto, porque los LLMs alucinan cálculos numéricos. Por eso en nuestro diseño el 100% de la visión (HSV), el ajuste (Kåsa), el filtrado (Savitzky-Golay) y la dinámica lo ejecuta Python de forma determinista y auditable. Hoy Ollama cumple un rol de asistencia local y accesibilidad (explicar resultados y redactar borradores sin salir de la PC). Si quisiéramos escalarlo para que la capa agéntica aporte valor operativo real, el siguiente paso natural es darle herramientas (*tool calling*) para que pueda consultar ventanas de la serie temporal, comparar dos corridas experimentales o ajustar automáticamente la ventana de Savitzky-Golay —y al mismo tiempo el pipeline también puede funcionar sin LLM si se busca máxima liviandad."
