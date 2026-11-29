"""Cálculo de fuerzas a partir de la cinemática medida.

El módulo informa la fuerza resultante que exige la aceleración medida y,
según el tipo de movimiento y el modelo de contacto elegido, fuerzas
individuales **inferidas** (tensión, normal, fricción requerida, arrastre).
Ninguna de ellas se mide directamente: se despeñan del modelo de contacto.

Convenciones:
- ``x`` hacia la derecha, ``y`` hacia arriba, en metros.
- En movimiento circular, ``u_n`` apunta hacia el centro y ``u_t`` es la
  tangente en sentido antihorario, según ``src.kinematics``.
- Si no se proporciona masa, los resultados se expresan en N/kg.

Las magnitudes siempre se devuelven con su incerteza estimada.
"""
from __future__ import annotations

from math import isfinite, sqrt
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

G_LOCAL = 9.80665  # m/s², coherente con src.kinematics.fit_free_fall


MOTION_TYPES: Dict[str, Dict[str, Any]] = {
    "circular_horizontal": {
        "label": "Circular en plano horizontal",
        "family": "circular",
        "plane": "horizontal",
        "experiment_type": "movimiento_circular",
        "contact_models": ("hilo", "superficie", "generico"),
        "default_contact_model": "generico",
    },
    "circular_vertical": {
        "label": "Circular en plano vertical",
        "family": "circular",
        "plane": "vertical",
        "experiment_type": "movimiento_circular",
        "contact_models": ("hilo", "superficie", "generico"),
        "default_contact_model": "generico",
    },
    "caida_libre": {
        "label": "Caída libre",
        "family": "free_fall",
        "plane": None,
        "experiment_type": "caida_libre",
        "contact_models": ("aire", "generico"),
        "default_contact_model": "generico",
    },
}


def available_motion_types() -> Tuple[str, ...]:
    """Devuelve los tipos de movimiento soportados."""
    return tuple(MOTION_TYPES)


def get_motion_spec(motion_type: str) -> Dict[str, Any]:
    """Devuelve la especificación de un tipo de movimiento conocido."""
    if motion_type not in MOTION_TYPES:
        raise ValueError(
            f"Tipo de movimiento desconocido: {motion_type!r}. "
            f"Disponibles: {', '.join(available_motion_types())}."
        )
    return MOTION_TYPES[motion_type]


def available_contact_models(motion_type: str) -> Tuple[str, ...]:
    """Devuelve los modelos de contacto válidos para un tipo de movimiento."""
    return tuple(get_motion_spec(motion_type)["contact_models"])


def normalize_contact_model(
    motion_type: str,
    contact_model: Optional[str] = None,
) -> str:
    """Valida y normaliza el modelo de contacto (o devuelve el default)."""
    spec = get_motion_spec(motion_type)
    allowed = spec["contact_models"]
    if contact_model is None:
        return str(spec["default_contact_model"])
    model = str(contact_model).strip().lower()
    if model not in allowed:
        raise ValueError(
            f"Modelo de contacto {contact_model!r} no válido para "
            f"{motion_type!r}. Disponibles: {', '.join(allowed)}."
        )
    return model


def _finite_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} debe ser numérico: {value!r}") from exc
    if not isfinite(result):
        raise ValueError(f"{name} debe ser finito: {value!r}")
    return result


def _sigma(value: Any, name: str) -> float:
    result = _finite_float(0.0 if value is None else value, name)
    if result < 0.0:
        raise ValueError(f"{name} no puede ser negativa: {value!r}")
    return result


def _mass_factor(mass_kg: Any) -> float:
    if mass_kg is None:
        return 1.0
    mass = _finite_float(mass_kg, "mass_kg")
    if mass <= 0.0:
        raise ValueError("mass_kg debe ser mayor que cero.")
    return mass


def _standard_error(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    return float(np.std(values, ddof=1) / sqrt(values.size))


def _metric(value: float, uncertainty: float, unit: str) -> Dict[str, Any]:
    return {
        "value": float(value),
        "uncertainty": float(uncertainty),
        "unit": unit,
    }


def _row_at(
    df: pd.DataFrame,
    frame_index: Optional[int],
) -> Tuple[pd.Series, int]:
    index = len(df) // 2 if frame_index is None else int(frame_index)
    index = max(0, min(index, len(df) - 1))
    return df.iloc[index], index


# Columnas calculadas: siempre en N/kg; las de N solo si hay masa.
_SPECIFIC_TO_NEWTONS = {
    "f_especifica_n_N_por_kg": "f_n_N",
    "f_especifica_t_N_por_kg": "f_t_N",
    "f_especifica_x_N_por_kg": "f_neta_x_N",
    "f_especifica_y_N_por_kg": "f_neta_y_N",
    "f_peso_n_N_por_kg": "f_peso_n_N",
    "f_peso_t_N_por_kg": "f_peso_t_N",
    "f_restriccion_n_N_por_kg": "f_restriccion_n_N",
    "f_restriccion_t_N_por_kg": "f_restriccion_t_N",
}


def compute_force_columns(
    df_kinematics: pd.DataFrame,
    motion_type: str,
    mass_kg: Optional[float] = None,
    sigma_mass_kg: Optional[float] = None,
    g_m_s2: float = G_LOCAL,
    contact_model: Optional[str] = None,
    g_exp_m_s2: Optional[float] = None,
) -> pd.DataFrame:
    """Agrega columnas de fuerza por cuadro al DataFrame cinemático.

    Requiere las columnas que ``src.kinematics.compute_circular_kinematics``
    (o ``compute_cartesian_kinematics``) ya produce. No modifica la entrada.
    En caída libre ``g_m_s2`` es la gravedad de referencia, no la experimental.
    """
    spec = get_motion_spec(motion_type)
    normalize_contact_model(motion_type, contact_model)
    g = _finite_float(g_m_s2, "g_m_s2")
    if g <= 0.0:
        raise ValueError("g_m_s2 debe ser mayor que cero.")
    mass = _mass_factor(mass_kg)
    _sigma(sigma_mass_kg, "sigma_mass_kg")
    g_exp = g if g_exp_m_s2 is None else _finite_float(g_exp_m_s2, "g_exp_m_s2")

    out = df_kinematics.copy()

    if spec["family"] == "circular":
        required = [
            "a_centripeta_cinematica",
            "a_tangencial",
            "un_x",
            "un_y",
            "ut_x",
            "ut_y",
        ]
        if spec["plane"] == "vertical":
            required.append("theta")
        missing = [name for name in required if name not in out.columns]
        if missing:
            raise ValueError(
                "Faltan columnas cinemáticas para calcular fuerzas: "
                + ", ".join(missing)
            )

        an = out["a_centripeta_cinematica"].to_numpy(dtype=float)
        at = out["a_tangencial"].to_numpy(dtype=float)
        un_x = out["un_x"].to_numpy(dtype=float)
        un_y = out["un_y"].to_numpy(dtype=float)
        ut_x = out["ut_x"].to_numpy(dtype=float)
        ut_y = out["ut_y"].to_numpy(dtype=float)

        # Resultante requerida por la aceleración medida (N/kg).
        fn_esp = an
        ft_esp = at
        out["f_especifica_n_N_por_kg"] = fn_esp
        out["f_especifica_t_N_por_kg"] = ft_esp
        out["f_especifica_x_N_por_kg"] = fn_esp * un_x + ft_esp * ut_x
        out["f_especifica_y_N_por_kg"] = fn_esp * un_y + ft_esp * ut_y

        if spec["plane"] == "vertical":
            # peso · u_n = g·sin(theta); peso · u_t = -g·cos(theta)
            theta = out["theta"].to_numpy(dtype=float)
            peso_n = g * np.sin(theta)
            peso_t = -g * np.cos(theta)
        else:
            # En plano horizontal el peso se balancea con la normal.
            peso_n = np.zeros_like(fn_esp)
            peso_t = np.zeros_like(ft_esp)

        out["f_peso_n_N_por_kg"] = peso_n
        out["f_peso_t_N_por_kg"] = peso_t
        out["f_restriccion_n_N_por_kg"] = fn_esp - peso_n
        out["f_restriccion_t_N_por_kg"] = ft_esp - peso_t

    elif spec["family"] == "free_fall":
        # Peso con g de referencia; la aceleración medida se guarda aparte.
        out["f_peso_y_N_por_kg"] = -g
        out["f_neta_y_N_por_kg"] = -g
        out["f_restriccion_y_N_por_kg"] = 0.0
        out["f_arrastre_y_N_por_kg"] = g - g_exp  # positivo = hacia arriba
        if "ay_filt" in out.columns:
            out["f_medida_y_N_por_kg"] = out["ay_filt"].to_numpy(dtype=float)

    if mass_kg is not None:
        if spec["family"] == "circular":
            for specific_name, newton_name in _SPECIFIC_TO_NEWTONS.items():
                out[newton_name] = out[specific_name].to_numpy(dtype=float) * mass
        else:
            out["f_peso_y_N"] = -mass * g
            out["f_neta_y_N"] = -mass * g
            out["f_restriccion_y_N"] = 0.0
            out["f_arrastre_y_N"] = mass * (g - g_exp)
            if "f_medida_y_N_por_kg" in out.columns:
                out["f_medida_y_N"] = out["f_medida_y_N_por_kg"].to_numpy(dtype=float) * mass

    return out


def summarize_forces(
    df_forces: pd.DataFrame,
    motion_type: str,
    mass_kg: Optional[float] = None,
    sigma_mass_kg: Optional[float] = None,
    metrics: Optional[Dict[str, Any]] = None,
    g_m_s2: float = G_LOCAL,
    sigma_g_m_s2: Optional[float] = 0.0,
    frame_index: Optional[int] = None,
    contact_model: Optional[str] = None,
    mu: Optional[float] = None,
) -> Dict[str, Dict[str, Any]]:
    """Resume las fuerzas con valor, incerteza y unidad.

    ``metrics`` puede contener ``omega``, ``sigma_omega``, ``r_mean``,
    ``sigma_r``, ``a_tangencial_medio`` y ``sigma_a_tangencial`` para usar la
    propagación analítica en lugar de la dispersión muestral. En caída libre
    acepta además ``g`` y ``sigma_g`` como valor experimental del ajuste;
    ``g_m_s2`` se interpreta entonces como gravedad de referencia.

    Las claves ``f_tension``, ``f_normal_contacto``, ``f_friccion_requerida``,
    ``f_friccion_max``, ``margen_friccion`` y ``f_arrastre`` son **inferidas**
    del modelo de contacto indicado.
    """
    spec = get_motion_spec(motion_type)
    model = normalize_contact_model(motion_type, contact_model)
    g = _finite_float(g_m_s2, "g_m_s2")
    if g <= 0.0:
        raise ValueError("g_m_s2 debe ser mayor que cero.")
    sigma_g_ref = _sigma(sigma_g_m_s2, "sigma_g_m_s2")
    mass = _mass_factor(mass_kg)
    sigma_mass = _sigma(sigma_mass_kg, "sigma_mass_kg")
    unit = "N" if mass_kg is not None else "N/kg"
    metrics = metrics or {}

    if spec["family"] == "circular":
        required = [
            "f_especifica_n_N_por_kg",
            "f_especifica_t_N_por_kg",
            "f_restriccion_n_N_por_kg",
            "f_restriccion_t_N_por_kg",
        ]
        missing = [name for name in required if name not in df_forces.columns]
        if missing:
            raise ValueError(
                "Faltan columnas de fuerza; ejecutá compute_force_columns primero: "
                + ", ".join(missing)
            )

        an_series = df_forces["f_especifica_n_N_por_kg"].to_numpy(dtype=float)
        at_series = df_forces["f_especifica_t_N_por_kg"].to_numpy(dtype=float)
        an_mean = float(np.mean(an_series))
        sigma_an = _standard_error(an_series)
        at_mean = float(np.mean(at_series))
        sigma_at = _standard_error(at_series)

        if metrics:
            omega = _finite_float(metrics["omega"], "omega")
            sigma_omega = _sigma(metrics.get("sigma_omega"), "sigma_omega")
            radius = _finite_float(metrics["r_mean"], "r_mean")
            sigma_radius = _sigma(metrics.get("sigma_r"), "sigma_r")
            an_mean = omega ** 2 * radius
            sigma_an = an_mean * sqrt(
                (2.0 * sigma_omega / max(abs(omega), 1e-12)) ** 2
                + (sigma_radius / max(abs(radius), 1e-12)) ** 2
            )
            if "a_tangencial_medio" in metrics:
                at_mean = _finite_float(
                    metrics["a_tangencial_medio"], "a_tangencial_medio"
                )
            if metrics.get("sigma_a_tangencial") is not None:
                sigma_at = _sigma(
                    metrics["sigma_a_tangencial"], "sigma_a_tangencial"
                )

        f_n = mass * an_mean
        f_t = mass * at_mean
        sigma_f_n = sqrt((an_mean * sigma_mass) ** 2 + (mass * sigma_an) ** 2)
        sigma_f_t = sqrt((at_mean * sigma_mass) ** 2 + (mass * sigma_at) ** 2)
        f_neta = sqrt(f_n ** 2 + f_t ** 2)
        if f_neta > 1e-12:
            sigma_f_neta = sqrt((f_n * sigma_f_n) ** 2 + (f_t * sigma_f_t) ** 2) / f_neta
        else:
            sigma_f_neta = sqrt(sigma_f_n ** 2 + sigma_f_t ** 2)

        f_peso = mass * g
        sigma_f_peso = sqrt((g * sigma_mass) ** 2 + (mass * sigma_g_ref) ** 2)

        if spec["plane"] == "horizontal":
            f_restriccion = f_neta
            sigma_f_restriccion = sigma_f_neta
        else:
            row, _ = _row_at(df_forces, frame_index)
            rn = mass * float(row["f_restriccion_n_N_por_kg"])
            rt = mass * float(row["f_restriccion_t_N_por_kg"])
            f_restriccion = sqrt(rn ** 2 + rt ** 2)
            sigma_f_restriccion = sqrt(
                sigma_f_n ** 2 + sigma_f_t ** 2 + sigma_f_peso ** 2
            )

        summary = {
            "f_neta": _metric(f_neta, sigma_f_neta, unit),
            "f_normal": _metric(f_n, sigma_f_n, unit),
            "f_tangencial": _metric(f_t, sigma_f_t, unit),
            "f_peso": _metric(f_peso, sigma_f_peso, unit),
            "f_restriccion": _metric(
                f_restriccion, sigma_f_restriccion, unit
            ),
        }

        if model == "hilo":
            if spec["plane"] == "horizontal":
                tension = f_n
                sigma_tension = sigma_f_n
            else:
                tension = f_restriccion
                sigma_tension = sigma_f_restriccion
            summary["f_tension"] = _metric(tension, sigma_tension, unit)

        elif model == "superficie":
            row, _ = _row_at(df_forces, frame_index)
            if spec["plane"] == "horizontal":
                # El peso se balancea con la normal de la superficie;
                # la fricción provee la resultante en el plano.
                normal_contacto = f_peso
                sigma_normal = sigma_f_peso
                friccion_req = f_neta
                sigma_friccion = sigma_f_neta
            else:
                # Plano vertical: la normal es radial y la fricción tangencial.
                rn = mass * float(row["f_restriccion_n_N_por_kg"])
                rt = mass * float(row["f_restriccion_t_N_por_kg"])
                normal_contacto = abs(rn)
                friccion_req = abs(rt)
                sigma_normal = sqrt(sigma_f_n ** 2 + sigma_f_peso ** 2)
                sigma_friccion = sqrt(sigma_f_t ** 2 + sigma_f_peso ** 2)

            summary["f_normal_contacto"] = _metric(
                normal_contacto, sigma_normal, unit
            )
            summary["f_friccion_requerida"] = _metric(
                friccion_req, sigma_friccion, unit
            )
            if mu is not None:
                mu_val = _sigma(mu, "mu")
                f_max = mu_val * normal_contacto
                sigma_f_max = mu_val * sigma_normal
                summary["f_friccion_max"] = _metric(
                    f_max, sigma_f_max, unit
                )
                summary["margen_friccion"] = _metric(
                    f_max - friccion_req,
                    sqrt(sigma_f_max ** 2 + sigma_friccion ** 2),
                    unit,
                )

        return summary

    # Caída libre: peso con g de referencia, resultante con g experimental.
    g_exp = _finite_float(metrics.get("g", g), "g")
    sigma_g_exp = _sigma(metrics.get("sigma_g"), "sigma_g")
    f_peso = mass * g
    sigma_f_peso = sqrt((g * sigma_mass) ** 2 + (mass * sigma_g_ref) ** 2)
    f_neta = mass * g_exp
    sigma_f_neta = sqrt(
        (g_exp * sigma_mass) ** 2 + (mass * sigma_g_exp) ** 2
    )
    summary = {
        "f_neta": _metric(f_neta, sigma_f_neta, unit),
        "f_peso": _metric(f_peso, sigma_f_peso, unit),
        "f_restriccion": _metric(0.0, 0.0, unit),
    }

    if model == "aire":
        arrastre = mass * (g - g_exp)  # positivo = hacia arriba
        sigma_arrastre = sqrt(
            ((g - g_exp) * sigma_mass) ** 2
            + (mass * sqrt(sigma_g_ref ** 2 + sigma_g_exp ** 2)) ** 2
        )
        summary["f_arrastre"] = _metric(arrastre, sigma_arrastre, unit)
        summary["g_referencia"] = _metric(g, sigma_g_ref, "m/s²")

    return summary


def force_limitations(
    motion_type: str,
    mass_kg: Optional[float] = None,
    g_m_s2: float = G_LOCAL,
    contact_model: Optional[str] = None,
    mu: Optional[float] = None,
) -> Tuple[str, ...]:
    """Limitaciones a registrar en el informe para el tipo de movimiento."""
    spec = get_motion_spec(motion_type)
    model = normalize_contact_model(motion_type, contact_model)
    g = _finite_float(g_m_s2, "g_m_s2")
    limitations = []

    if mass_kg is None:
        limitations.append(
            "No se proporcionó la masa del objeto; las fuerzas se expresan "
            "por unidad de masa (N/kg)."
        )

    if spec["family"] == "circular":
        if model == "hilo":
            limitations.append(
                "La tensión es inferida: es la fuerza requerida por la "
                "aceleración medida, no una medición directa. Se supone un "
                "hilo que solo tracciona; una componente radial negativa no "
                "sería realizable con ese modelo."
            )
        elif model == "superficie":
            limitations.append(
                "La normal y la fricción son inferidas del modelo de "
                "contacto, no medidas directamente."
            )
            if mu is not None:
                mu_val = _sigma(mu, "mu")
                limitations.append(
                    f"El coeficiente de fricción μ = {mu_val:.3g} fue "
                    "supuesto por el usuario, no medido experimentalmente."
                )
        else:
            limitations.append(
                "No se identifican fuerzas individuales (tensión, normal, "
                "fricción): se informa la fuerza de restricción requerida a "
                "partir de la aceleración medida."
            )
        if spec["plane"] == "vertical":
            limitations.append(
                "La componente del peso se calcula con g = "
                f"{g:.5f} m/s² y la convención theta = atan2(y - yc, x - xc)."
            )
    else:
        if model == "aire":
            limitations.append(
                "El arrastre se estima como m·(g_referencia − g_experimental) "
                "y supone resistencia del aire vertical. Es un valor "
                "inferido, no medido."
            )
        else:
            limitations.append(
                "Se desprecia la resistencia del aire; la resultante se "
                "atribuye al peso."
            )

    return tuple(dict.fromkeys(limitations))


def get_diagram_vectors(
    df_forces: pd.DataFrame,
    motion_type: str,
    mass_kg: Optional[float] = None,
    frame_index: Optional[int] = None,
    g_m_s2: float = G_LOCAL,
    g_exp_m_s2: Optional[float] = None,
    contact_model: Optional[str] = None,
    mu: Optional[float] = None,
) -> Dict[str, Any]:
    """Vectores (en coordenadas físicas) para dibujar el esquema de fuerzas.

    Cada vector tiene ``label``, ``fx``, ``fy``, ``unit`` y ``kind``. Las
    componentes ya incluyen la masa si se proporcionó.
    """
    spec = get_motion_spec(motion_type)
    model = normalize_contact_model(motion_type, contact_model)
    g = _finite_float(g_m_s2, "g_m_s2")
    mass = _mass_factor(mass_kg)
    unit = "N" if mass_kg is not None else "N/kg"

    row, index = _row_at(df_forces, frame_index)

    point = None
    if "x" in df_forces.columns and "y" in df_forces.columns:
        point = (float(row["x"]), float(row["y"]))

    arrows = []

    def add_arrow(label: str, fx: float, fy: float, kind: str) -> None:
        if sqrt(fx ** 2 + fy ** 2) > 1e-12:
            arrows.append({
                "label": label,
                "fx": float(fx),
                "fy": float(fy),
                "unit": unit,
                "kind": kind,
            })

    if spec["family"] == "circular":
        add_arrow(
            "F resultante",
            mass * float(row["f_especifica_x_N_por_kg"]),
            mass * float(row["f_especifica_y_N_por_kg"]),
            "resultante",
        )
        add_arrow("Peso", 0.0, -mass * g, "peso")

        rn = float(row["f_restriccion_n_N_por_kg"])
        rt = float(row["f_restriccion_t_N_por_kg"])
        un_x = float(row["un_x"])
        un_y = float(row["un_y"])
        ut_x = float(row["ut_x"])
        ut_y = float(row["ut_y"])

        if spec["plane"] == "horizontal":
            add_arrow("Normal", 0.0, mass * g, "normal")

        if model == "superficie":
            if spec["plane"] == "horizontal":
                add_arrow(
                    "Fricción requerida",
                    mass * float(row["f_especifica_x_N_por_kg"]),
                    mass * float(row["f_especifica_y_N_por_kg"]),
                    "friccion",
                )
            else:
                add_arrow(
                    "Normal (contacto)",
                    mass * rn * un_x,
                    mass * rn * un_y,
                    "normal",
                )
                add_arrow(
                    "Fricción requerida",
                    mass * rt * ut_x,
                    mass * rt * ut_y,
                    "friccion",
                )
        else:
            label = "Tensión requerida" if model == "hilo" else "Restricción requerida"
            kind = "tension" if model == "hilo" else "restriccion"
            add_arrow(
                label,
                mass * (rn * un_x + rt * ut_x),
                mass * (rn * un_y + rt * ut_y),
                kind,
            )
    else:
        g_plot = g if g_exp_m_s2 is None else _finite_float(g_exp_m_s2, "g_exp_m_s2")
        add_arrow("Peso", 0.0, -mass * g, "peso")
        add_arrow("F resultante", 0.0, -mass * g_plot, "resultante")
        if model == "aire":
            # Arrastre positivo hacia arriba cuando g_exp < g_referencia.
            add_arrow(
                "Arrastre inferido",
                0.0,
                mass * (g - g_plot),
                "arrastre",
            )

    return {
        "motion_type": motion_type,
        "contact_model": model,
        "frame_index": index,
        "point": point,
        "arrows": arrows,
    }


__all__ = [
    "G_LOCAL",
    "MOTION_TYPES",
    "available_motion_types",
    "available_contact_models",
    "get_motion_spec",
    "normalize_contact_model",
    "compute_force_columns",
    "summarize_forces",
    "force_limitations",
    "get_diagram_vectors",
]
