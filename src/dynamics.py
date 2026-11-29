"""Cálculo de fuerzas a partir de la cinemática medida.

Este módulo no identifica fuerzas individuales (tensión, normal, fricción):
informa la fuerza resultante que exige la aceleración medida y, cuando el
tipo de movimiento lo permite, la fuerza de restricción requerida.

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
    },
    "circular_vertical": {
        "label": "Circular en plano vertical",
        "family": "circular",
        "plane": "vertical",
        "experiment_type": "movimiento_circular",
    },
    "caida_libre": {
        "label": "Caída libre",
        "family": "free_fall",
        "plane": None,
        "experiment_type": "caida_libre",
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
) -> pd.DataFrame:
    """Agrega columnas de fuerza por cuadro al DataFrame cinemático.

    Requiere las columnas que ``src.kinematics.compute_circular_kinematics``
    (o ``compute_cartesian_kinematics``) ya produce. No modifica la entrada.
    """
    spec = get_motion_spec(motion_type)
    g = _finite_float(g_m_s2, "g_m_s2")
    if g <= 0.0:
        raise ValueError("g_m_s2 debe ser mayor que cero.")
    mass = _mass_factor(mass_kg)
    _sigma(sigma_mass_kg, "sigma_mass_kg")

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
        out["f_peso_y_N_por_kg"] = -g
        out["f_neta_y_N_por_kg"] = -g
        out["f_restriccion_y_N_por_kg"] = 0.0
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
) -> Dict[str, Dict[str, Any]]:
    """Resume las fuerzas con valor, incerteza y unidad.

    ``metrics`` puede contener ``omega``, ``sigma_omega``, ``r_mean``,
    ``sigma_r``, ``a_tangencial_medio`` y ``sigma_a_tangencial`` para usar la
    propagación analítica en lugar de la dispersión muestral.
    """
    spec = get_motion_spec(motion_type)
    g = _finite_float(g_m_s2, "g_m_s2")
    if g <= 0.0:
        raise ValueError("g_m_s2 debe ser mayor que cero.")
    sigma_g = _sigma(sigma_g_m_s2, "sigma_g_m_s2")
    mass = _mass_factor(mass_kg)
    sigma_mass = _sigma(sigma_mass_kg, "sigma_mass_kg")
    unit = "N" if mass_kg is not None else "N/kg"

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
        sigma_f_peso = sqrt((g * sigma_mass) ** 2 + (mass * sigma_g) ** 2)

        if spec["plane"] == "horizontal":
            f_restriccion = f_neta
            sigma_f_restriccion = sigma_f_neta
        else:
            index = len(df_forces) // 2 if frame_index is None else int(frame_index)
            index = max(0, min(index, len(df_forces) - 1))
            row = df_forces.iloc[index]
            rn = mass * float(row["f_restriccion_n_N_por_kg"])
            rt = mass * float(row["f_restriccion_t_N_por_kg"])
            f_restriccion = sqrt(rn ** 2 + rt ** 2)
            sigma_f_restriccion = sqrt(
                sigma_f_n ** 2 + sigma_f_t ** 2 + sigma_f_peso ** 2
            )

        return {
            "f_neta": _metric(f_neta, sigma_f_neta, unit),
            "f_normal": _metric(f_n, sigma_f_n, unit),
            "f_tangencial": _metric(f_t, sigma_f_t, unit),
            "f_peso": _metric(f_peso, sigma_f_peso, unit),
            "f_restriccion": _metric(
                f_restriccion, sigma_f_restriccion, unit
            ),
        }

    # Caída libre: la resultante se atribuye al peso (arrastre despreciado).
    f_peso = mass * g
    sigma_f_peso = sqrt((g * sigma_mass) ** 2 + (mass * sigma_g) ** 2)
    return {
        "f_neta": _metric(f_peso, sigma_f_peso, unit),
        "f_peso": _metric(f_peso, sigma_f_peso, unit),
        "f_restriccion": _metric(0.0, 0.0, unit),
    }


def force_limitations(
    motion_type: str,
    mass_kg: Optional[float] = None,
    g_m_s2: float = G_LOCAL,
) -> Tuple[str, ...]:
    """Limitaciones a registrar en el informe para el tipo de movimiento."""
    spec = get_motion_spec(motion_type)
    g = _finite_float(g_m_s2, "g_m_s2")
    limitations = []

    if mass_kg is None:
        limitations.append(
            "No se proporcionó la masa del objeto; las fuerzas se expresan "
            "por unidad de masa (N/kg)."
        )

    if spec["family"] == "circular":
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
        limitations.append(
            "Se desprecia la resistencia del aire; la resultante se atribuye "
            "al peso."
        )

    return tuple(dict.fromkeys(limitations))


def get_diagram_vectors(
    df_forces: pd.DataFrame,
    motion_type: str,
    mass_kg: Optional[float] = None,
    frame_index: Optional[int] = None,
    g_m_s2: float = G_LOCAL,
) -> Dict[str, Any]:
    """Vectores (en coordenadas físicas) para dibujar el esquema de fuerzas.

    Cada vector tiene ``label``, ``fx``, ``fy``, ``unit`` y ``kind``. Las
    componentes ya incluyen la masa si se proporcionó.
    """
    spec = get_motion_spec(motion_type)
    g = _finite_float(g_m_s2, "g_m_s2")
    mass = _mass_factor(mass_kg)
    unit = "N" if mass_kg is not None else "N/kg"

    index = len(df_forces) // 2 if frame_index is None else int(frame_index)
    index = max(0, min(index, len(df_forces) - 1))
    row = df_forces.iloc[index]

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
        if spec["plane"] == "vertical":
            add_arrow("Peso", 0.0, -mass * g, "peso")
            add_arrow(
                "Restricción requerida",
                mass * (
                    float(row["f_restriccion_n_N_por_kg"]) * float(row["un_x"])
                    + float(row["f_restriccion_t_N_por_kg"]) * float(row["ut_x"])
                ),
                mass * (
                    float(row["f_restriccion_n_N_por_kg"]) * float(row["un_y"])
                    + float(row["f_restriccion_t_N_por_kg"]) * float(row["ut_y"])
                ),
                "restriccion",
            )
        else:
            add_arrow("Peso", 0.0, -mass * g, "peso")
            add_arrow("Normal", 0.0, mass * g, "normal")
            add_arrow(
                "Restricción requerida",
                mass * float(row["f_especifica_x_N_por_kg"]),
                mass * float(row["f_especifica_y_N_por_kg"]),
                "restriccion",
            )
    else:
        add_arrow("Peso", 0.0, -mass * g, "peso")
        add_arrow("F resultante", 0.0, -mass * g, "resultante")

    return {
        "motion_type": motion_type,
        "frame_index": index,
        "point": point,
        "arrows": arrows,
    }


__all__ = [
    "G_LOCAL",
    "MOTION_TYPES",
    "available_motion_types",
    "get_motion_spec",
    "compute_force_columns",
    "summarize_forces",
    "force_limitations",
    "get_diagram_vectors",
]
