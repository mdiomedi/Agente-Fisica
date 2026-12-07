"""Conocimiento curado y recuperación local para el chat del agente."""

from dataclasses import dataclass
import re
import unicodedata
from typing import FrozenSet, Iterable, List, Tuple


@dataclass(frozen=True)
class KnowledgeChunk:
    """Fragmento verificable del proyecto con su fuente documental."""

    id: str
    title: str
    source: str
    tags: Tuple[str, ...]
    content: str


KNOWLEDGE_CHUNKS: Tuple[KnowledgeChunk, ...] = (
    KnowledgeChunk(
        id="overview",
        title="Qué hace el agente",
        source="README.md · docs/FUNCIONALIDADES_FISICAS.md",
        tags=(
            "agente",
            "objetivo",
            "proyecto",
            "cinemática",
            "visión",
            "video",
        ),
        content=(
            "El Agente de Cinemática y Visión por Computadora convierte un video "
            "de un experimento en magnitudes físicas con unidades e incertezas. "
            "Extrae la trayectoria, la calibra en metros, la filtra, calcula "
            "posición, velocidad y aceleración, ajusta modelos físicos y valida "
            "contra mediciones humanas de Tracker. Cubre caída libre y movimiento "
            "circular MCU/MCUV. No reemplaza la medición experimental ni la "
            "validación con Tracker."
        ),
    ),
    KnowledgeChunk(
        id="pipeline",
        title="Pipeline de procesamiento",
        source="docs/FUNCIONALIDADES_FISICAS.md",
        tags=(
            "pipeline",
            "flujo",
            "etapas",
            "procesamiento",
            "calibración",
            "tracking",
            "cinemática",
        ),
        content=(
            "El pipeline común es: calibración espacial px/m → calibración "
            "temporal desde FPS → tracking del marcador → conversión a metros → "
            "filtrado Savitzky-Golay → derivación numérica → análisis cinemático "
            "cartesiano y polar → ajuste del modelo → análisis de fuerzas y DCL "
            "→ validación contra Tracker → dashboard, video anotado e informe. "
            "La interfaz Streamlit permite subir un video real o ejecutar demos "
            "sintéticas de movimiento circular y caída libre."
        ),
    ),
    KnowledgeChunk(
        id="calibration",
        title="Calibración espacial y temporal",
        source="docs/FUNCIONALIDADES_FISICAS.md · GUIA_PROCESAR_VIDEO_REAL.md",
        tags=(
            "calibración",
            "calibrar",
            "escala",
            "px/m",
            "pixeles",
            "metros",
            "incerteza",
            "fps",
            "tiempo",
        ),
        content=(
            "La escala espacial se obtiene con un patrón de longitud conocida: "
            "S = L_px / L_real, en px/m. La incerteza se propaga como "
            "sigma_S = S * sqrt((sigma_px/L_px)^2 + (sigma_real/L_real)^2). "
            "En el frontend se marcan dos puntos del patrón sobre un cuadro y se "
            "ingresa su longitud real; en la CLI puede indicarse con "
            "--pixel-dist y --real-dist. El tiempo se obtiene del FPS: "
            "dt = 1/FPS, t_i = i*dt. Si no se conoce el FPS, el tracking usa "
            "30 Hz como respaldo."
        ),
    ),
    KnowledgeChunk(
        id="tracking",
        title="Tracking HSV y YOLO",
        source="docs/FUNCIONALIDADES_FISICAS.md · GUIA_PROCESAR_VIDEO_REAL.md",
        tags=(
            "tracking",
            "seguimiento",
            "hsv",
            "color",
            "yolo",
            "detección",
            "marcador",
            "centroide",
        ),
        content=(
            "El tracking puede ser por color HSV o por YOLO. HSV segmenta un "
            "rango de color y calcula el centroide con momentos de imagen, con "
            "precisión subpíxel; es la opción recomendada para una marca roja de "
            "alto contraste. YOLO usa Ultralytics y un modelo preentrenado "
            "yolov8n.pt para detectar el objeto completo y mantener un "
            "identificador; sirve para objetos complejos u oclusiones, aunque "
            "para el punto rojo de la rueda HSV suele ser más preciso. La "
            "conversión a metros invierte el eje vertical: y = (H - y_px)/S."
        ),
    ),
    KnowledgeChunk(
        id="kasa_perspective",
        title="Centro de giro y perspectiva",
        source="docs/FUNCIONALIDADES_FISICAS.md",
        tags=(
            "kasa",
            "kåsa",
            "centro",
            "giro",
            "círculo",
            "circunferencia",
            "perspectiva",
            "elipse",
        ),
        content=(
            "El centro de giro se obtiene con el ajuste circular de Kåsa por "
            "mínimos cuadrados sobre la trayectoria, sin necesidad de marcar el "
            "eje. Se obtienen el centro (x_c, y_c) y el radio medio R con su "
            "incerteza. La perspectiva se valida con la relación R_min/R_max: "
            "se considera aceptable si es al menos 0.95 y si la dispersión "
            "relativa del radio no supera 0.05. Si la cámara está inclinada, la "
            "circunferencia se proyecta como elipse y las magnitudes derivadas "
            "quedan sesgadas."
        ),
    ),
    KnowledgeChunk(
        id="savgol",
        title="Filtrado Savitzky-Golay y derivación",
        source="docs/FUNCIONALIDADES_FISICAS.md",
        tags=(
            "savitzky",
            "golay",
            "filtro",
            "suavizado",
            "derivada",
            "derivación",
            "ruido",
        ),
        content=(
            "El filtro Savitzky-Golay ajusta polinomios locales en una ventana "
            "de w puntos y grado p, suavizando la señal sin desplazar la fase. "
            "La ventana debe ser impar; por ejemplo, 15 cuadros con polinomio de "
            "orden 3 en movimiento circular, o 9/2 en las demos de caída libre. "
            "Se filtra la posición y luego la velocidad y la aceleración. Las "
            "velocidades y aceleraciones se obtienen por diferencias finitas "
            "centradas. El filtro reduce el ruido, pero no elimina todos los "
            "errores de tracking, desenfoque o FPS."
        ),
    ),
    KnowledgeChunk(
        id="free_fall",
        title="Caída libre",
        source="docs/FUNCIONALIDADES_FISICAS.md",
        tags=(
            "caída",
            "libre",
            "gravedad",
            "g",
            "mruv",
            "z-score",
            "y0",
            "v0",
        ),
        content=(
            "En caída libre se ajusta el modelo y(t) = y_0 + v_0*t - (1/2)*g*t^2 "
            "por mínimos cuadrados, obteniendo y_0, v_0 y g con incertezas, "
            "además de R² y RMSE de residuos. La discrepancia es "
            "Delta g = |g_exp - g_teo| con g_teo = 9.80665 m/s². El test de "
            "compatibilidad usa z = Delta g / sigma_g; se considera compatible "
            "si z <= 2. Para ajustar solo la etapa de vuelo se descartan los "
            "cuadros con y <= 0.20 m."
        ),
    ),
    KnowledgeChunk(
        id="circular_motion",
        title="Movimiento circular y base intrínseca",
        source="docs/FUNCIONALIDADES_FISICAS.md",
        tags=(
            "circular",
            "mcu",
            "mcuv",
            "omega",
            "theta",
            "aceleración",
            "centrípeta",
            "tangencial",
            "radio",
            "angular",
            "signo",
            "convención",
            "horario",
            "antihorario",
            "sentido",
        ),
        content=(
            "En movimiento circular se calculan coordenadas polares "
            "r = sqrt((x-x_c)^2 + (y-y_c)^2) y theta = atan2(y-y_c, x-x_c), con "
            "desenrollado del ángulo. El proyecto usa X hacia la derecha e Y "
            "hacia arriba: las filas de píxeles se invierten al convertir a "
            "metros. Por eso omega > 0 corresponde a sentido antihorario y "
            "omega < 0 a sentido horario. La base intrínseca es "
            "u_t = (-sin theta, cos theta) y u_n = (-cos theta, -sin theta); "
            "u_n apunta hacia el centro. Se proyectan velocidad y aceleración: "
            "v_t, v_n, a_t y a_n. En un MCU ideal v_n y a_t son cercanos a cero. "
            "Se contrasta a_n derivada de la aceleración cartesiana contra "
            "a_n = omega² * R = v_t²/R. Los modelos son theta = theta_0 + omega*t "
            "para MCU y theta = theta_0 + omega_0*t + (1/2)*alpha*t² para MCUV."
        ),
    ),
    KnowledgeChunk(
        id="forces",
        title="Fuerzas, unidades y diagrama de cuerpo libre",
        source="docs/FUNCIONALIDADES_FISICAS.md · docs/GUIA_FUERZAS_Y_DCL.md",
        tags=(
            "fuerza",
            "fuerzas",
            "dcl",
            "dinámica",
            "masa",
            "peso",
            "tensión",
            "normal",
            "fricción",
            "arrastre",
            "n/kg",
            "vector",
            "vectores",
            "dirección",
            "componentes",
            "resultante",
        ),
        content=(
            "La fuerza resultante se obtiene de la aceleración medida: "
            "F_neta = m*(a_n*u_n + a_t*u_t). El peso usa g_ref. Si se provee "
            "masa, las fuerzas se informan en N; si no, en N/kg y nunca se "
            "inventan newtons. Los modelos de contacto son hilo (tensión "
            "requerida), superficie (normal y fricción requerida; con mu también "
            "fricción máxima y margen) y genérico (restricción requerida). En "
            "caída libre se usa aire para arrastre inferido o genérico. Las "
            "fuerzas individuales son inferidas del modelo, no medidas "
            "directamente. El DCL se genera como PNG independiente. En modo "
            "medición el chat recibe también los vectores cinemáticos y de "
            "fuerza de un cuadro representativo, con sus componentes x e y, "
            "para describir direcciones sin recalcular."
        ),
    ),
    KnowledgeChunk(
        id="tracker_validation",
        title="Validación contra Tracker",
        source="docs/FUNCIONALIDADES_FISICAS.md",
        tags=(
            "tracker",
            "validación",
            "rmse",
            "mae",
            "sesgo",
            "bias",
            "comparación",
            "residuos",
        ),
        content=(
            "La validación compara al agente con archivos exportados por Tracker "
            "del Grupo 12. Se alinean los orígenes temporales, se interpola en "
            "una grilla común y se calculan RMSE, MAE, sesgo, error relativo "
            "medio y máximo error absoluto. Cuando hay incertezas se usa un "
            "z-score para estimar compatibilidad al 95 %. Los residuos se "
            "grafican para detectar desvíos sistemáticos. Sin archivo de Tracker "
            "no hay validación externa y el informe debe declararlo."
        ),
    ),
    KnowledgeChunk(
        id="artifacts",
        title="Artefactos, informe y chat local",
        source="README.md · docs/ESTADO_RAMA.md",
        tags=(
            "artefactos",
            "dashboard",
            "video",
            "anotado",
            "informe",
            "chat",
            "ollama",
            "descargar",
        ),
        content=(
            "El sistema produce un dashboard PNG con gráficos cinemáticos, un "
            "video MP4 anotado con vectores y telemetría, un diagrama de cuerpo "
            "libre PNG y un informe Markdown. El frontend permite descargarlos. "
            "El informe combina secciones deterministas con una síntesis "
            "cualitativa de Ollama local. El chat también usa Ollama local y, en "
            "modo medición, responde solo con el contexto normalizado de la "
            "medición. El modelo por defecto es llama3.2:3b y no requiere "
            "servicios externos."
        ),
    ),
    KnowledgeChunk(
        id="limitations",
        title="Limitaciones conocidas",
        source="docs/FUNCIONALIDADES_FISICAS.md",
        tags=(
            "limitaciones",
            "errores",
            "motion",
            "blur",
            "perspectiva",
            "fps",
            "ruido",
            "masa",
            "modelo",
        ),
        content=(
            "Limitaciones: motion blur a alta velocidad angular; error de "
            "perspectiva si la cámara no es perpendicular; FPS real distinto del "
            "nominal; pérdida de tracking por sombras, reflejos o baja "
            "iluminación; ruido amplificado al derivar; aproximación de punto "
            "material; fuerzas individuales inferidas y dependientes del modelo "
            "de contacto; masa opcional; fricción de Coulomb sin distinguir "
            "estática y cinética; arrastre en caída libre calculado como "
            "diferencia con g_ref, sin modelo de fluido."
        ),
    ),
    KnowledgeChunk(
        id="commands",
        title="Ejecución y comandos",
        source="README.md · GUIA_PROCESAR_VIDEO_REAL.md",
        tags=(
            "ejecutar",
            "comando",
            "terminal",
            "streamlit",
            "instalar",
            "demos",
            "cli",
        ),
        content=(
            "Para ejecutar: activar el entorno virtual, instalar "
            "requirements.txt y correr streamlit run frontend/app.py. Las demos "
            "se ejecutan con python scripts/demo_caida_libre.py y "
            "python scripts/demo_movimiento_circular.py. Un video real se "
            "procesa con python scripts/procesar_video_real.py --video RUTA "
            "--real-dist METROS --mode hsv|yolo. Si se omite --pixel-dist, la "
            "calibración se hace con dos clics. Para el chat local se necesita "
            "Ollama con llama3.2:3b y el comando ollama serve."
        ),
    ),
    KnowledgeChunk(
        id="glossary",
        title="Glosario físico breve",
        source="docs/PREGUNTAS_FISICA_DEFENSA.md",
        tags=(
            "glosario",
            "definiciones",
            "posición",
            "velocidad",
            "aceleración",
            "incerteza",
            "r2",
        ),
        content=(
            "Posición: coordenada del objeto en metros. Velocidad: derivada "
            "temporal de la posición. Aceleración: derivada temporal de la "
            "velocidad. Incertidumbre: estimación del error de una magnitud, "
            "reportada como X ± sigma_X. R²: proporción de la variación explicada "
            "por el ajuste. RMSE: raíz del error cuadrático medio. MCU: "
            "movimiento circular uniforme, con omega constante. MCUV: movimiento "
            "circular uniformemente variado, con alpha constante. z-score: "
            "diferencia normalizada por la incerteza, usada para compatibilidad."
        ),
    ),
)

_STOPWORDS: FrozenSet[str] = frozenset(
    {
        "a",
        "al",
        "algo",
        "como",
        "con",
        "cual",
        "cuales",
        "de",
        "del",
        "donde",
        "el",
        "ella",
        "en",
        "es",
        "esa",
        "ese",
        "eso",
        "esta",
        "este",
        "esto",
        "fue",
        "ha",
        "hace",
        "hay",
        "la",
        "las",
        "le",
        "lo",
        "los",
        "me",
        "mi",
        "mis",
        "mucho",
        "muy",
        "no",
        "o",
        "para",
        "pero",
        "por",
        "que",
        "qué",
        "se",
        "si",
        "sin",
        "sobre",
        "son",
        "su",
        "sus",
        "te",
        "tu",
        "un",
        "una",
        "uno",
        "y",
        "ya",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(text))
    without_accents = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    return without_accents.lower()


def _tokens(text: str) -> Tuple[str, ...]:
    candidates = _TOKEN_RE.findall(_normalize_text(text))
    return tuple(
        token
        for token in candidates
        if len(token) > 1 and token not in _STOPWORDS
    )


def _chunk_tokens(chunk: KnowledgeChunk) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    return (
        _tokens(chunk.title),
        _tokens(" ".join(chunk.tags)),
        _tokens(chunk.content),
    )


def _has_match(token: str, candidates: Iterable[str]) -> bool:
    candidate_set = set(candidates)
    if token in candidate_set:
        return True
    if len(token) < 4:
        return False
    return any(
        len(candidate) >= 4
        and (candidate.startswith(token) or token.startswith(candidate))
        for candidate in candidate_set
    )


def _score_chunk(
    query_tokens: Iterable[str],
    title_tokens: Iterable[str],
    tag_tokens: Iterable[str],
    content_tokens: Iterable[str],
) -> int:
    title_set = set(title_tokens)
    tag_set = set(tag_tokens)
    content_set = set(content_tokens)
    score = 0
    for token in query_tokens:
        if _has_match(token, title_set):
            score += 5
        if _has_match(token, tag_set):
            score += 3
        if _has_match(token, content_set):
            score += 1
    return score


def retrieve_knowledge(question: str, top_k: int = 4) -> List[KnowledgeChunk]:
    """Recupera los fragmentos más relacionados con la pregunta."""
    if top_k <= 0:
        return []

    query_tokens = _tokens(question)
    if not query_tokens:
        return [KNOWLEDGE_CHUNKS[0]]

    scored = []
    for index, chunk in enumerate(KNOWLEDGE_CHUNKS):
        title_tokens, tag_tokens, content_tokens = _chunk_tokens(chunk)
        score = _score_chunk(
            query_tokens,
            title_tokens,
            tag_tokens,
            content_tokens,
        )
        if score > 0:
            scored.append((score, index, chunk))

    if not scored:
        return [KNOWLEDGE_CHUNKS[0]]

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [chunk for _, _, chunk in scored[:top_k]]


def format_knowledge_for_prompt(chunks: Iterable[KnowledgeChunk]) -> str:
    """Formatea los fragmentos con una referencia explícita a su fuente."""
    sections = []
    for chunk in chunks:
        sections.append(
            f"[{chunk.title}]\n"
            f"Fuente: {chunk.source}\n"
            f"{chunk.content}"
        )
    return "\n\n".join(sections)


def knowledge_sources(chunks: Iterable[KnowledgeChunk]) -> Tuple[str, ...]:
    """Devuelve los títulos de las fuentes consultadas, sin duplicados."""
    return tuple(dict.fromkeys(chunk.title for chunk in chunks))
