"""Contrato normalizado de datos para informes y chat local."""

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any, Dict, Optional


# Etiquetas de las magnitudes de fuerza que puede aportar el pipeline.
# Las fuerzas individuales se rotulan como inferidas para no confundirlas
# con magnitudes medidas directamente.
FORCE_METRIC_LABELS = {
    "f_neta": "Fuerza resultante",
    "f_normal": "Fuerza normal (centrípeta)",
    "f_tangencial": "Fuerza tangencial",
    "f_peso": "Peso",
    "f_restriccion": "Fuerza de restricción requerida",
    "f_tension": "Tensión requerida (inferida)",
    "f_normal_contacto": "Normal de contacto (inferida)",
    "f_friccion_requerida": "Fricción requerida (inferida)",
    "f_friccion_max": "Fricción máxima μN (inferida)",
    "margen_friccion": "Margen μN − fricción requerida",
    "f_arrastre": "Arrastre (inferido)",
    "g_referencia": "Gravedad de referencia",
}


# Etiquetas compartidas por el informe determinista y el chat local.
REPORT_METRIC_LABELS = {
    "fps": "FPS",
    "n_detected": "Cuadros detectados",
    "n_frames": "Cuadros totales",
    "scale": "Escala espacial",
    "xc": "Centro X",
    "yc": "Centro Y",
    "radius": "Radio medio",
    "omega": "Velocidad angular",
    "r_squared": "Coeficiente R²",
    "a_n_derivada": "Aceleración normal derivada",
    "a_n_cinematica": "Aceleración normal cinemática",
    "disc_an": "Discrepancia media de aceleración normal",
    "disc_an_pct": "Discrepancia relativa de aceleración normal",
    "ellipticity_ratio": "Relación r_min/r_max",
    "y_0": "Posición inicial",
    "v_0": "Velocidad inicial",
    "g": "Gravedad experimental",
    "rmse_residuals": "RMSE de residuos",
    "x_min_filt": "Mínimo x filtrado",
    "x_max_filt": "Máximo x filtrado",
    "y_min_filt": "Mínimo y filtrado",
    "y_max_filt": "Máximo y filtrado",
}

CIRCULAR_DASHBOARD_BASE_PANELS = (
    "1. Trayectoria en el Plano (x, y)",
    "2. Constancia del Radio R(t) (Chequeo de Perspectiva)",
    "3. Posición Angular theta(t) vs. Tiempo",
    "4. Velocidad Angular omega(t)",
    "5. Contraste Físico: a_n(derivada) vs. omega²·R",
    "6. Residuos del Contraste Físico de Aceleración",
    "7. Posición Horizontal x(t) vs. Tiempo",
    "8. Posición Vertical y(t) vs. Tiempo",
)
CIRCULAR_DASHBOARD_FORCE_PANELS = (
    "9. Componentes de la fuerza resultante (intrínsecas)",
    "10. Diagrama de cuerpo libre",
)
FREE_FALL_DASHBOARD_BASE_PANELS = (
    "1. Altura y(t) vs. Tiempo (Pelota Cayendo)",
    "2. Velocidad Vertical vy(t) vs. Tiempo",
    "3. Aceleración ay(t) y Demostración de Ruido",
    "4. Trayectoria Espacial en el Plano (x, y)",
)
FREE_FALL_DASHBOARD_FORCE_PANELS = (
    "5. Fuerza vertical: peso vs. resultante",
    "6. Diagrama de cuerpo libre",
)
DASHBOARD_PANELS_BY_EXPERIMENT = {
    "movimiento_circular": (
        CIRCULAR_DASHBOARD_BASE_PANELS,
        CIRCULAR_DASHBOARD_FORCE_PANELS,
    ),
    "caida_libre": (
        FREE_FALL_DASHBOARD_BASE_PANELS,
        FREE_FALL_DASHBOARD_FORCE_PANELS,
    ),
}


@dataclass(frozen=True)
class ReportMetric:
    value: float
    uncertainty: Optional[float]
    unit: str

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportContext:
    experiment_type: str
    video_path: str
    metrics: Dict[str, ReportMetric]
    validation: Dict[str, Dict[str, float]]
    limitations: tuple[str, ...]
    artifacts: Dict[str, str]
    vectors: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "experiment_type": self.experiment_type,
            "video_path": self.video_path,
            "metrics": {
                name: metric.as_dict()
                for name, metric in self.metrics.items()
            },
            "validation": self.validation,
            "limitations": list(self.limitations),
            "artifacts": self.artifacts,
            "vectors": self.vectors,
        }


def _metric(
    value: Any,
    unit: str,
    uncertainty: Any = None,
) -> ReportMetric:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Métrica numérica inválida: {value!r}") from exc

    if not isfinite(numeric_value):
        raise ValueError(f"Métrica no finita: {numeric_value}")

    numeric_uncertainty: Optional[float] = None
    if uncertainty is not None:
        try:
            numeric_uncertainty = float(uncertainty)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Incerteza numérica inválida: {uncertainty!r}"
            ) from exc
        if not isfinite(numeric_uncertainty) or numeric_uncertainty < 0:
            raise ValueError("La incerteza debe ser finita y no negativa.")

    return ReportMetric(
        value=numeric_value,
        uncertainty=numeric_uncertainty,
        unit=unit,
    )


def _finite_number(value: Any) -> Optional[float]:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if isfinite(numeric) else None


def _normalize_force_vectors(raw: Any) -> Dict[str, Any]:
    """Normaliza los vectores del DCL sin recalcular sus componentes."""
    if not isinstance(raw, dict):
        return {}

    normalized: Dict[str, Any] = {}
    frame_index = _finite_number(raw.get("frame_index"))
    if frame_index is not None:
        normalized["frame_index"] = int(frame_index)

    point = raw.get("point")
    if isinstance(point, (list, tuple)) and len(point) == 2:
        px = _finite_number(point[0])
        py = _finite_number(point[1])
        if px is not None and py is not None:
            normalized["point"] = [px, py]

    for key in ("motion_type", "contact_model"):
        value = raw.get(key)
        if value is not None:
            normalized[key] = str(value)

    arrows = []
    raw_arrows = raw.get("arrows")
    if isinstance(raw_arrows, (list, tuple)):
        for arrow in raw_arrows:
            if not isinstance(arrow, dict):
                continue
            fx = _finite_number(arrow.get("fx"))
            fy = _finite_number(arrow.get("fy"))
            if fx is None or fy is None:
                continue
            arrows.append({
                "label": str(arrow.get("label", "Fuerza")),
                "fx": fx,
                "fy": fy,
                "unit": str(arrow.get("unit", "")),
                "kind": str(arrow.get("kind", "")),
            })
    if arrows:
        normalized["arrows"] = arrows

    return normalized


def _normalize_kinematic_vectors(raw: Any) -> Dict[str, Any]:
    """Normaliza los vectores cinemáticos ya calculados por el pipeline."""
    if not isinstance(raw, dict):
        return {}

    normalized: Dict[str, Any] = {}
    frame_index = _finite_number(raw.get("frame_index"))
    if frame_index is not None:
        normalized["frame_index"] = int(frame_index)
    frame = _finite_number(raw.get("frame"))
    if frame is not None:
        normalized["frame"] = int(frame)

    if raw.get("motion_type") is not None:
        normalized["motion_type"] = str(raw["motion_type"])

    for key in ("t", "theta", "omega", "alpha", "radius"):
        value = _finite_number(raw.get(key))
        if value is not None:
            normalized[key] = value

    for key in ("position", "velocity", "acceleration"):
        value = raw.get(key)
        if not isinstance(value, dict):
            continue
        item: Dict[str, Any] = {}
        for component in ("x", "y", "vx", "vy", "ax", "ay", "magnitude"):
            number = _finite_number(value.get(component))
            if number is not None:
                item[component] = number
        if value.get("unit") is not None:
            item["unit"] = str(value["unit"])
        if item:
            normalized[key] = item

    basis = raw.get("basis")
    if isinstance(basis, dict):
        clean_basis: Dict[str, Dict[str, float]] = {}
        for key in ("tangent", "normal"):
            vector = basis.get(key)
            if not isinstance(vector, dict):
                continue
            bx = _finite_number(vector.get("x"))
            by = _finite_number(vector.get("y"))
            if bx is not None and by is not None:
                clean_basis[key] = {"x": bx, "y": by}
        if clean_basis:
            normalized["basis"] = clean_basis

    intrinsic = raw.get("intrinsic")
    if isinstance(intrinsic, dict):
        clean_intrinsic: Dict[str, float] = {}
        for key, value in intrinsic.items():
            number = _finite_number(value)
            if number is not None:
                clean_intrinsic[str(key)] = number
        if clean_intrinsic:
            normalized["intrinsic"] = clean_intrinsic

    return normalized


def build_report_context(
    pipeline_result: Dict[str, Any],
    experiment_type: Optional[str] = None,
) -> ReportContext:
    """Normaliza el diccionario de run_pipeline para reportes y chat."""
    if not isinstance(pipeline_result, dict):
        raise TypeError("pipeline_result debe ser un diccionario.")

    if experiment_type is None:
        # El pipeline ya informa el tipo de movimiento; usarlo evita que el
        # informe de caída libre se rotule como movimiento circular.
        experiment_type = (
            "caida_libre"
            if pipeline_result.get("motion_type") == "caida_libre"
            else "movimiento_circular"
        )

    required = (
        "video_path",
        "fps",
        "n_detected",
        "n_frames",
        "scale",
        "sigma_scale",
    )
    missing = [name for name in required if name not in pipeline_result]
    if missing:
        raise ValueError(
            "Faltan métricas obligatorias: " + ", ".join(missing)
        )

    metrics: Dict[str, ReportMetric] = {
        "fps": _metric(pipeline_result["fps"], "Hz"),
        "n_detected": ReportMetric(
            value=float(pipeline_result["n_detected"]),
            uncertainty=None,
            unit="cuadros",
        ),
        "n_frames": ReportMetric(
            value=float(pipeline_result["n_frames"]),
            uncertainty=None,
            unit="cuadros",
        ),
        "scale": _metric(
            pipeline_result["scale"],
            "px/m",
            pipeline_result["sigma_scale"],
        ),
    }

    if experiment_type == "movimiento_circular":
        circular_required = (
            "xc",
            "yc",
            "r_mean",
            "sigma_r",
            "omega",
            "sigma_omega",
            "r_squared",
            "a_n_derivada",
            "a_n_cinematica",
            "disc_an",
            "disc_an_pct",
            "ellipticity_ratio",
            "perspective_valid",
        )
        circular_missing = [
            name
            for name in circular_required
            if name not in pipeline_result
        ]
        if circular_missing:
            raise ValueError(
                "Faltan métricas circulares obligatorias: "
                + ", ".join(circular_missing)
            )

        metrics.update({
            "xc": _metric(pipeline_result["xc"], "m"),
            "yc": _metric(pipeline_result["yc"], "m"),
            "radius": _metric(
                pipeline_result["r_mean"],
                "m",
                pipeline_result["sigma_r"],
            ),
            "omega": _metric(
                pipeline_result["omega"],
                "rad/s",
                pipeline_result["sigma_omega"],
            ),
            "r_squared": _metric(pipeline_result["r_squared"], ""),
            "a_n_derivada": _metric(
                pipeline_result["a_n_derivada"],
                "m/s²",
            ),
            "a_n_cinematica": _metric(
                pipeline_result["a_n_cinematica"],
                "m/s²",
            ),
            "disc_an": _metric(pipeline_result["disc_an"], "m/s²"),
            "disc_an_pct": _metric(
                pipeline_result["disc_an_pct"],
                "%",
            ),
            "ellipticity_ratio": _metric(
                pipeline_result["ellipticity_ratio"],
                "",
            ),
        })
        for name in (
            "x_min_filt",
            "x_max_filt",
            "y_min_filt",
            "y_max_filt",
        ):
            if name in pipeline_result:
                metrics[name] = _metric(pipeline_result[name], "m")
    elif experiment_type == "caida_libre":
        free_fall_required = (
            "y_0",
            "sigma_y_0",
            "v_0",
            "sigma_v_0",
            "g",
            "sigma_g",
            "r_squared",
            "rmse_residuals",
        )
        free_fall_missing = [
            name
            for name in free_fall_required
            if name not in pipeline_result
        ]
        if free_fall_missing:
            raise ValueError(
                "Faltan métricas de caída libre obligatorias: "
                + ", ".join(free_fall_missing)
            )

        metrics.update({
            "y_0": _metric(
                pipeline_result["y_0"],
                "m",
                pipeline_result["sigma_y_0"],
            ),
            "v_0": _metric(
                pipeline_result["v_0"],
                "m/s",
                pipeline_result["sigma_v_0"],
            ),
            "g": _metric(
                pipeline_result["g"],
                "m/s²",
                pipeline_result["sigma_g"],
            ),
            "r_squared": _metric(pipeline_result["r_squared"], ""),
            "rmse_residuals": _metric(
                pipeline_result["rmse_residuals"],
                "m",
            ),
        })
    else:
        raise ValueError(
            "Tipo de experimento no soportado: "
            f"{experiment_type!r}"
        )

    force_metrics = pipeline_result.get("force_metrics")
    if isinstance(force_metrics, dict):
        for name, force_metric in force_metrics.items():
            if not isinstance(force_metric, dict) or "value" not in force_metric:
                continue
            metrics[name] = _metric(
                force_metric["value"],
                str(force_metric.get("unit", "")),
                force_metric.get("uncertainty"),
            )

    validation: Dict[str, Dict[str, float]] = {}
    tracker_comparison = pipeline_result.get("tracker_comparison")
    if isinstance(tracker_comparison, dict):
        for variable, comparison in tracker_comparison.items():
            if not isinstance(comparison, dict):
                continue
            row: Dict[str, float] = {}
            for key in (
                "n_points_compared",
                "t_span_seconds",
                "rmse",
                "mae",
                "bias",
                "max_abs_error",
                "mean_relative_error_pct",
            ):
                if key in comparison:
                    row[key] = float(comparison[key])
            if row:
                validation[variable] = row

    limitations = []
    perspective_valid = pipeline_result.get("perspective_valid")
    if perspective_valid is False:
        message = pipeline_result.get("perspective_message")
        if message:
            limitations.append(str(message))

    n_detected = int(pipeline_result["n_detected"])
    n_frames = int(pipeline_result["n_frames"])
    if n_frames > 0:
        detected_pct = 100.0 * n_detected / n_frames
        if detected_pct < 90.0:
            limitations.append(
                f"Tracking válido en {detected_pct:.1f}% de los cuadros."
            )

    if not tracker_comparison:
        limitations.append(
            "No se proporcionó un archivo de Tracker para validación externa."
        )

    force_notes = pipeline_result.get("force_limitations")
    if isinstance(force_notes, (list, tuple)):
        limitations.extend(str(note) for note in force_notes if note)

    artifacts = {}
    for key in ("dashboard_path", "annotated_video_path", "force_diagram_path"):
        value = pipeline_result.get(key)
        if value:
            artifacts[key] = str(value)

    vectors: Dict[str, Any] = {}
    force_vectors = _normalize_force_vectors(
        pipeline_result.get("force_diagram_vectors")
    )
    if force_vectors:
        vectors["force"] = force_vectors
    kinematic_vectors = _normalize_kinematic_vectors(
        pipeline_result.get("kinematic_vectors")
    )
    if kinematic_vectors:
        vectors["kinematics"] = kinematic_vectors

    return ReportContext(
        experiment_type=experiment_type,
        video_path=str(pipeline_result["video_path"]),
        metrics=metrics,
        validation=validation,
        limitations=tuple(dict.fromkeys(limitations)),
        artifacts=artifacts,
        vectors=vectors,
    )


def format_metric(metric: ReportMetric) -> str:
    """Formatea una métrica para texto científico; no realiza cálculos."""
    unit = f" {metric.unit}" if metric.unit else ""
    if metric.uncertainty is not None:
        return f"({metric.value:.6g} ± {metric.uncertainty:.6g}){unit}"
    return f"{metric.value:.6g}{unit}"
