"""
Módulo de Visualización Gráfica y Renderizado de Video con Overlay Cinemático Vectorial.
Soporta tanto movimientos 1D/2D simples (pelota cayendo / caída libre) como movimiento circular.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple
from math import sqrt
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.report_contract import (
    CIRCULAR_DASHBOARD_BASE_PANELS,
    CIRCULAR_DASHBOARD_FORCE_PANELS,
    FREE_FALL_DASHBOARD_BASE_PANELS,
    FREE_FALL_DASHBOARD_FORCE_PANELS,
)


def ensure_h264_web_video(video_path: str) -> str:
    """
    Convierte el video generado por OpenCV al códec H.264 (yuv420p)
    utilizando imageio-ffmpeg para reproducción nativa en navegadores web (Chrome, Firefox, Streamlit).
    """
    if not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        return video_path

    try:
        import subprocess
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        temp_h264_path = video_path.replace(".mp4", "_h264_temp.mp4")

        cmd = [
            ffmpeg_exe,
            "-y",
            "-i", video_path,
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-loglevel", "error",
            temp_h264_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and os.path.exists(temp_h264_path) and os.path.getsize(temp_h264_path) > 0:
            os.replace(temp_h264_path, video_path)
    except Exception as exc:
        print(f"[ADVERTENCIA] No se pudo re-codificar a H.264 ({exc}).")

    return video_path


# Colores por tipo de fuerza para el esquema de cuerpo libre.
_FORCE_COLORS = {
    "resultante": "#8e44ad",
    "peso": "#000000",
    "normal": "#2471a3",
    "friccion": "#e67e22",
    "tension": "#1e8449",
    "restriccion": "#c0392b",
    "arrastre": "#17a589",
}


def _force_columns(df_forces: pd.DataFrame) -> Tuple[str, str, str, str, str]:
    """Devuelve (unidad, columnas F_n, F_t, F_restr_n, F_restr_t)."""
    if "f_n_N" in df_forces.columns:
        return (
            "N",
            "f_n_N",
            "f_t_N",
            "f_restriccion_n_N",
            "f_restriccion_t_N",
        )
    return (
        "N/kg",
        "f_especifica_n_N_por_kg",
        "f_especifica_t_N_por_kg",
        "f_restriccion_n_N_por_kg",
        "f_restriccion_t_N_por_kg",
    )


def _summary_lines(
    force_summary: Optional[Dict[str, Dict[str, Any]]],
) -> str:
    """Texto compacto con valor ± incerteza de las fuerzas calculadas."""
    if not force_summary:
        return ""
    labels = (
        ("f_neta", "F resultante"),
        ("f_restriccion", "F restricción req."),
        ("f_peso", "Peso"),
        ("f_tension", "Tensión req."),
        ("f_normal_contacto", "Normal (contacto)"),
        ("f_friccion_requerida", "Fricción req."),
        ("f_friccion_max", "Fricción máx. μN"),
        ("margen_friccion", "Margen μN - Fric."),
        ("f_arrastre", "Arrastre inferido"),
    )
    lines = []
    for key, label in labels:
        metric = force_summary.get(key)
        if not metric:
            continue
        lines.append(
            f"{label}: {metric['value']:.3g} ± {metric['uncertainty']:.3g} "
            f"{metric['unit']}"
        )
    return "\n".join(lines)


def _group_parallel_arrows(
    arrows: list[Dict[str, Any]],
    scale_ref: float,
    angle_tol_rad: float = 0.14,
) -> list[Dict[str, Any]]:
    """Prepara flechas con desplazamiento lateral cuando dos vectores coinciden en dirección."""
    prepared: list[Dict[str, Any]] = []
    for idx, arrow in enumerate(arrows):
        fx = float(arrow.get("fx", 0.0))
        fy = float(arrow.get("fy", 0.0))
        mag = sqrt(fx ** 2 + fy ** 2)
        angle = float(np.arctan2(fy, fx)) if mag > 1e-12 else 0.0
        prepared.append({
            "idx": idx,
            "label": str(arrow.get("label", "")),
            "kind": str(arrow.get("kind", "")),
            "unit": str(arrow.get("unit", "")),
            "fx": fx,
            "fy": fy,
            "mag": mag,
            "angle": angle,
            "sx": 0.0,
            "sy": 0.0,
            "tx": fx,
            "ty": fy,
            "side_bias": 0.0,
        })

    # Agrupar vectores no nulos con dirección prácticamente coincidente.
    used = set()
    offset_step = 0.036 * scale_ref
    for i, item in enumerate(prepared):
        if i in used or item["mag"] <= 0.08 * scale_ref:
            continue
        group = [i]
        for j in range(i + 1, len(prepared)):
            other = prepared[j]
            if j in used or other["mag"] <= 0.08 * scale_ref:
                continue
            d_ang = abs(np.arctan2(
                np.sin(other["angle"] - item["angle"]),
                np.cos(other["angle"] - item["angle"]),
            ))
            if d_ang <= angle_tol_rad:
                group.append(j)
        used.update(group)
        if len(group) < 2:
            continue

        ux = float(np.cos(item["angle"]))
        uy = float(np.sin(item["angle"]))
        perp_x, perp_y = -uy, ux
        mid = 0.5 * (len(group) - 1)
        for pos, member_idx in enumerate(group):
            shift_idx = pos - mid
            shift = shift_idx * offset_step
            entry = prepared[member_idx]
            entry["sx"] = perp_x * shift
            entry["sy"] = perp_y * shift
            entry["tx"] = entry["sx"] + entry["fx"]
            entry["ty"] = entry["sy"] + entry["fy"]
            entry["side_bias"] = 1.0 if shift_idx >= 0 else -1.0

    return prepared


def _estimate_label_box(
    cx: float,
    cy: float,
    text: str,
    scale_ref: float,
    fontsize: float,
    compact: bool = False,
) -> Tuple[float, float, float, float]:
    """Estima (xmin, xmax, ymin, ymax) aproximado en coordenadas de datos."""
    lines = text.splitlines() or [""]
    max_chars = max(len(line) for line in lines)
    font_factor = fontsize / 8.5
    # En paneles compactos de dashboard el eje mide menos pulgadas, por lo que el texto ocupa más en datos.
    panel_mult = 3.6 if compact else 1.25
    width = max(
        0.26 * scale_ref * panel_mult,
        (max_chars * 0.024 + 0.08) * scale_ref * font_factor * panel_mult,
    )
    height = max(
        0.14 * scale_ref * panel_mult,
        (len(lines) * 0.072 + 0.07) * scale_ref * font_factor * panel_mult,
    )
    return (cx - 0.5 * width, cx + 0.5 * width, cy - 0.5 * height, cy + 0.5 * height)


def _boxes_overlap_area(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
    pad: float,
) -> float:
    ox = max(0.0, min(a[1], b[1]) - max(a[0], b[0]) + pad)
    oy = max(0.0, min(a[3], b[3]) - max(a[2], b[2]) + pad)
    return ox * oy


def _point_to_segment_dist(
    px: float,
    py: float,
    ax0: float,
    ay0: float,
    ax1: float,
    ay1: float,
) -> float:
    dx, dy = ax1 - ax0, ay1 - ay0
    denom = dx * dx + dy * dy
    if denom <= 1e-18:
        return sqrt((px - ax0) ** 2 + (py - ay0) ** 2)
    t = max(0.0, min(1.0, ((px - ax0) * dx + (py - ay0) * dy) / denom))
    proj_x = ax0 + t * dx
    proj_y = ay0 + t * dy
    return sqrt((px - proj_x) ** 2 + (py - proj_y) ** 2)


def _place_force_labels(
    prepared: list[Dict[str, Any]],
    scale_ref: float,
    fontsize: float,
    compact: bool = False,
) -> list[Tuple[float, float, Tuple[float, float, float, float]]]:
    """Ubica las etiquetas evitando superposición entre sí, el origen y las flechas."""
    placed_boxes: list[Tuple[float, float, float, float]] = []
    placements: list[Tuple[float, float, Tuple[float, float, float, float]]] = []
    pad = (0.08 if compact else 0.05) * scale_ref

    # Colocar primero las flechas grandes y luego las más pequeñas para aprovechar huecos libres.
    order = sorted(range(len(prepared)), key=lambda idx: -prepared[idx]["mag"])
    results_by_idx: Dict[int, Tuple[float, float, Tuple[float, float, float, float]]] = {}

    for idx in order:
        item = prepared[idx]
        text = f"{item['label']}\n{item['mag']:.3g} {item['unit']}".strip()
        base_angle = item["angle"]
        is_tiny = item["mag"] < 0.16 * scale_ref
        bias = item["side_bias"]

        if bias > 0:
            angle_offsets_deg = [30, 55, 12, 80, -28, 105, -60, 135]
        elif bias < 0:
            angle_offsets_deg = [-30, -55, -12, -80, 28, -105, 60, -135]
        elif is_tiny:
            angle_offsets_deg = [45, -45, 78, -78, 110, -110, 145, -145]
        else:
            angle_offsets_deg = [0, 28, -28, 55, -55, 82, -82, 112, -112]

        radii = (
            [0.50 * scale_ref, 0.78 * scale_ref, 1.05 * scale_ref]
            if is_tiny
            else [
                max(item["mag"] + 0.24 * scale_ref, item["mag"] * 1.22),
                max(item["mag"] + 0.55 * scale_ref, item["mag"] * 1.48),
                max(item["mag"] + 0.90 * scale_ref, item["mag"] * 1.78),
            ]
        )

        best_score = float("inf")
        best_pos = (item["tx"], item["ty"])
        best_box = _estimate_label_box(item["tx"], item["ty"], text, scale_ref, fontsize, compact=compact)

        for rad in radii:
            for deg in angle_offsets_deg:
                ang = base_angle + np.deg2rad(deg)
                cx = item["sx"] + rad * float(np.cos(ang))
                cy = item["sy"] + rad * float(np.sin(ang))
                box = _estimate_label_box(cx, cy, text, scale_ref, fontsize, compact=compact)

                overlap_penalty = sum(
                    _boxes_overlap_area(box, existing, pad) * 1200.0
                    for existing in placed_boxes
                )
                origin_dist = sqrt(cx * cx + cy * cy)
                origin_penalty = 120.0 * max(0.0, 0.30 * scale_ref - origin_dist) ** 2

                shaft_penalty = 0.0
                for other in prepared:
                    dist_seg = _point_to_segment_dist(
                        cx, cy, other["sx"], other["sy"], other["tx"], other["ty"]
                    )
                    clearance = (0.42 if compact else 0.24) * scale_ref
                    if dist_seg < clearance:
                        shaft_penalty += 120.0 * (clearance - dist_seg) ** 2

                dist_from_tip = sqrt((cx - item["tx"]) ** 2 + (cy - item["ty"]) ** 2)
                angle_penalty = 0.03 * abs(deg) * (0.01 * scale_ref)
                score = overlap_penalty + origin_penalty + shaft_penalty + dist_from_tip + angle_penalty

                if score < best_score:
                    best_score = score
                    best_pos = (cx, cy)
                    best_box = box

        placed_boxes.append(best_box)
        results_by_idx[idx] = (best_pos[0], best_pos[1], best_box)

    for idx in range(len(prepared)):
        placements.append(results_by_idx[idx])
    return placements


def _draw_force_arrows(
    ax: Axes,
    diagram: Dict[str, Any],
    compact: bool = False,
) -> None:
    """Dibuja en ``ax`` las flechas del esquema de cuerpo libre sin superposiciones."""
    arrows = diagram.get("arrows", [])
    mags = [sqrt(float(a.get("fx", 0.0)) ** 2 + float(a.get("fy", 0.0)) ** 2) for a in arrows]
    scale_ref = max(mags + [1.0])
    fontsize = 6.5 if compact else 8.4

    ax.axhline(0.0, color="#94a3b8", linewidth=0.8, alpha=0.5, zorder=1)
    ax.axvline(0.0, color="#94a3b8", linewidth=0.8, alpha=0.5, zorder=1)
    ax.plot(0.0, 0.0, "ko", markersize=6 if compact else 7, zorder=6)

    prepared = _group_parallel_arrows(arrows, scale_ref)
    placements = _place_force_labels(prepared, scale_ref, fontsize, compact=compact)

    xs = [0.0]
    ys = [0.0]
    for item, (lx, ly, box) in zip(prepared, placements):
        color = _FORCE_COLORS.get(item["kind"], "#555555")
        ax.annotate(
            "",
            xy=(item["tx"], item["ty"]),
            xytext=(item["sx"], item["sy"]),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 2.0 if compact else 2.4,
                "color": color,
                "mutation_scale": 13 if compact else 16,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=4,
        )
        label_text = f"{item['label']}\n{item['mag']:.3g} {item['unit']}".strip()
        ax.annotate(
            label_text,
            xy=(item["tx"], item["ty"]),
            xytext=(lx, ly),
            color=color,
            fontsize=fontsize,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": color,
                "linewidth": 0.9,
                "alpha": 0.92,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "lw": 0.85,
                "alpha": 0.70,
                "shrinkA": 2,
                "shrinkB": 2,
            },
            zorder=7,
        )
        xs.extend([item["sx"], item["tx"], box[0], box[1]])
        ys.extend([item["sy"], item["ty"], box[2], box[3]])

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    span = max(x_max - x_min, y_max - y_min, 1.0)
    pad = 0.12 * span
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    half = 0.5 * span + pad
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.set_xlabel("Fx [fuerza por unidad de masa o N]")
    ax.set_ylabel("Fy [fuerza por unidad de masa o N]")


def plot_force_diagram(
    diagram: Dict[str, Any],
    save_path: Optional[str] = None,
    title: Optional[str] = None,
) -> Figure:
    """Genera el diagrama de cuerpo libre en PNG a partir de los vectores."""
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    _draw_force_arrows(ax, diagram, compact=False)

    if title is None:
        motion = diagram.get("motion_type", "movimiento")
        model = diagram.get("contact_model", "generico")
        title = f"Diagrama de cuerpo libre - {motion} ({model})"
    ax.set_title(title, fontweight="bold", fontsize=12)

    note = (
        "Fuerzas inferidas del modelo de contacto; "
        "la resultante proviene de la aceleración medida."
    )
    fig.text(0.5, 0.01, note, ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    if save_path:
        directory = os.path.dirname(save_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return fig


def _save_individual_panels(
    panel_specs: List[Tuple[int, str, str, Tuple[float, float], Callable[[Axes], None]]],
    output_dir: str,
) -> List[Dict[str, Any]]:
    """Renderiza cada panel en una figura independiente y devuelve sus rutas."""
    os.makedirs(output_dir, exist_ok=True)
    saved: List[Dict[str, Any]] = []
    for idx, slug, title, figsize, draw_fn in panel_specs:
        fig, ax = plt.subplots(figsize=figsize)
        draw_fn(ax)
        fig.tight_layout(pad=1.2)
        out_path = os.path.join(output_dir, f"{idx:02d}_{slug}.png")
        fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        saved.append(
            {
                "index": idx,
                "key": slug,
                "title": title,
                "path": out_path,
            }
        )
    return saved


def _draw_fbd_panel(
    ax: Axes,
    title: str,
    force_diagram: Optional[Dict[str, Any]],
    force_summary: Optional[Dict[str, Dict[str, Any]]],
    *,
    compact: bool,
) -> None:
    """Dibuja el panel de diagrama de cuerpo libre junto con el resumen numérico."""
    if force_diagram:
        _draw_force_arrows(ax, force_diagram, compact=compact)
    ax.set_title(title, fontweight="bold")
    summary = _summary_lines(force_summary)
    if summary:
        ax.text(
            0.5,
            -0.22 if compact else -0.16,
            summary,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.5 if compact else 8.5,
            bbox={
                "boxstyle": "round",
                "facecolor": "white",
                "edgecolor": "#888888",
                "alpha": 0.9,
            },
        )


def _free_fall_panel_specs(
    df: pd.DataFrame,
    fit_result: Optional[Dict[str, Any]],
    df_forces: Optional[pd.DataFrame],
    force_summary: Optional[Dict[str, Dict[str, Any]]],
    force_diagram: Optional[Dict[str, Any]],
    *,
    compact_fbd: bool,
) -> Tuple[bool, List[Tuple[int, str, str, Tuple[float, float], Callable[[Axes], None]]]]:
    """Construye la lista ordenada de paneles de caída libre reutilizada por dashboard y vista separada."""
    t = df["t"].values
    y = df["y"].values
    y_filt = df["y_filt"].values
    has_forces = df_forces is not None and any(
        col in df_forces.columns
        for col in ("f_neta_y_N", "f_neta_y_N_por_kg")
    )

    def _draw_height(ax: Axes) -> None:
        ax.plot(t, y, "b.", markersize=4, alpha=0.6, label="y medido (crudo)")
        ax.plot(t, y_filt, "b-", linewidth=2, label="y filtrado (Savitzky-Golay)")
        if fit_result:
            y0 = fit_result["y_0"]
            v0 = fit_result["v_0"]
            g = fit_result["g"]
            sig_g = fit_result["sigma_g"]
            y_fit_vals = y0 + v0 * t - 0.5 * g * (t**2)
            ax.plot(
                t,
                y_fit_vals,
                "r--",
                linewidth=2,
                label=f"Ajuste MRUV: g = ({g:.2f} +- {sig_g:.2f}) m/s² (R²={fit_result['r_squared']:.4f})",
            )
        ax.set_xlabel("Tiempo t [s]")
        ax.set_ylabel("Posición vertical y [m]")
        ax.set_title(FREE_FALL_DASHBOARD_BASE_PANELS[0], fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    def _draw_velocity(ax: Axes) -> None:
        ax.plot(t, df["vy_raw"], "gray", alpha=0.45, linewidth=1, label="vy cruda (diferencias finitas)")
        ax.plot(t, df["vy_filt"], "g-", linewidth=2, label="vy filtrada")
        if fit_result:
            v0 = fit_result["v_0"]
            g = fit_result["g"]
            ax.plot(t, v0 - g * t, "r--", linewidth=1.8, label="Recta v(t) = v₀ - g·t")
        ax.set_xlabel("Tiempo t [s]")
        ax.set_ylabel("Velocidad vertical vy [m/s]")
        ax.set_title(FREE_FALL_DASHBOARD_BASE_PANELS[1], fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="lower left", fontsize=9)

    def _draw_acceleration(ax: Axes) -> None:
        ax.plot(t, df["ay_raw"], "gray", alpha=0.35, linewidth=1, label="ay cruda (ruido de cuantización)")
        ax.plot(t, df["ay_filt"], "m-", linewidth=2, label="ay filtrada")
        ax.axhline(-9.80665, color="k", linestyle=":", linewidth=2, label="g estándar (-9.81 m/s²)")
        if fit_result:
            g = fit_result["g"]
            ax.axhline(-g, color="r", linestyle="--", linewidth=1.5, label=f"-g ajustado ({-g:.2f} m/s²)")
        ax.set_xlabel("Tiempo t [s]")
        ax.set_ylabel("Aceleración vertical ay [m/s²]")
        ax.set_title(FREE_FALL_DASHBOARD_BASE_PANELS[2], fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="lower right", fontsize=9)

    def _draw_trajectory(ax: Axes) -> None:
        ax.plot(df["x"], df["y"], "bo", markersize=3, alpha=0.5, label="Posiciones medidas")
        ax.plot(df["x_filt"], df["y_filt"], "b-", linewidth=1.8, label="Trayectoria filtrada")
        x_mean = float(np.mean(df["x"]))
        ax.axvline(x_mean, color="gray", linestyle=":", label=f"x medio = {x_mean:.3f} m")
        ax.set_xlabel("Posición horizontal x [m]")
        ax.set_ylabel("Posición vertical y [m]")
        ax.set_title(FREE_FALL_DASHBOARD_BASE_PANELS[3], fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    specs: List[Tuple[int, str, str, Tuple[float, float], Callable[[Axes], None]]] = [
        (1, "altura_y_tiempo", FREE_FALL_DASHBOARD_BASE_PANELS[0], (9.5, 4.8), _draw_height),
        (2, "velocidad_vertical", FREE_FALL_DASHBOARD_BASE_PANELS[1], (9.5, 4.8), _draw_velocity),
        (3, "aceleracion_vertical", FREE_FALL_DASHBOARD_BASE_PANELS[2], (9.5, 4.8), _draw_acceleration),
        (4, "trayectoria_xy", FREE_FALL_DASHBOARD_BASE_PANELS[3], (9.5, 4.8), _draw_trajectory),
    ]

    if has_forces and df_forces is not None:
        t_f = df_forces["t"].values if "t" in df_forces.columns else t[: len(df_forces)]
        unit = "N" if "f_neta_y_N" in df_forces.columns else "N/kg"
        neta_col = "f_neta_y_N" if unit == "N" else "f_neta_y_N_por_kg"
        peso_col = "f_peso_y_N" if unit == "N" else "f_peso_y_N_por_kg"
        arrastre_col = "f_arrastre_y_N" if unit == "N" else "f_arrastre_y_N_por_kg"

        def _draw_vertical_forces(ax: Axes) -> None:
            ax.plot(t_f, df_forces[neta_col], "m-", linewidth=1.8, label="Resultante medida")
            ax.axhline(
                float(df_forces[peso_col].iloc[0]),
                color="k",
                linestyle="--",
                linewidth=1.5,
                label="Peso (g de referencia)",
            )
            if arrastre_col in df_forces.columns:
                ax.plot(t_f, df_forces[arrastre_col], "c--", linewidth=1.5, label="Arrastre inferido")
            ax.axhline(0, color="gray", linestyle=":", alpha=0.7)
            ax.set_xlabel("Tiempo t [s]")
            ax.set_ylabel(f"Fuerza vertical [{unit}]")
            ax.set_title(FREE_FALL_DASHBOARD_FORCE_PANELS[0], fontweight="bold")
            ax.margins(y=0.16)
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.legend(loc="center right", fontsize=8.5 if not compact_fbd else 8)

        specs.extend([
            (5, "fuerza_vertical", FREE_FALL_DASHBOARD_FORCE_PANELS[0], (9.5, 4.8), _draw_vertical_forces),
            (
                6,
                "diagrama_cuerpo_libre",
                FREE_FALL_DASHBOARD_FORCE_PANELS[1],
                (7.5, 7.5),
                lambda ax: _draw_fbd_panel(
                    ax,
                    FREE_FALL_DASHBOARD_FORCE_PANELS[1],
                    force_diagram,
                    force_summary,
                    compact=compact_fbd,
                ),
            ),
        ])

    return has_forces, specs


def plot_free_fall_panels(
    df: pd.DataFrame,
    output_dir: str,
    fit_result: Optional[Dict[str, Any]] = None,
    df_forces: Optional[pd.DataFrame] = None,
    force_summary: Optional[Dict[str, Dict[str, Any]]] = None,
    force_diagram: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Genera un PNG independiente y legible por cada gráfico de caída libre."""
    _, specs = _free_fall_panel_specs(
        df,
        fit_result,
        df_forces,
        force_summary,
        force_diagram,
        compact_fbd=False,
    )
    return _save_individual_panels(specs, output_dir)


def plot_free_fall_dashboard(
    df: pd.DataFrame,
    fit_result: Optional[Dict[str, Any]] = None,
    save_path: Optional[str] = None,
    df_forces: Optional[pd.DataFrame] = None,
    force_summary: Optional[Dict[str, Dict[str, Any]]] = None,
    force_diagram: Optional[Dict[str, Any]] = None,
) -> Figure:
    """
    Genera el panel de gráficos de cinemática 1D/2D (Pelota cayendo):
    1. Altura y(t) vs tiempo con curva de ajuste cuadrático (g +- sigma_g).
    2. Velocidad vertical vy(t): cruda vs. filtrada vs. recta del ajuste.
    3. Aceleración vertical ay(t): cruda vs. filtrada vs. valor teórico -g.
    4. Trayectoria en el plano (x, y) confirmando movimiento vertical puro.
    Si se pasan datos de fuerzas se agregan dos paneles: fuerza vertical y
    diagrama de cuerpo libre con el resumen de fuerzas.
    """
    has_forces, specs = _free_fall_panel_specs(
        df,
        fit_result,
        df_forces,
        force_summary,
        force_diagram,
        compact_fbd=True,
    )
    n_cols = 3 if has_forces else 2
    fig, axes = plt.subplots(2, n_cols, figsize=(18 if has_forces else 14, 11))
    plt.subplots_adjust(hspace=0.3, wspace=0.25)

    positions = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)]
    for (_, _, _, _, draw_fn), (row, col) in zip(specs, positions):
        draw_fn(axes[row, col])

    plt.suptitle("Familiarización de Cinemática: Análisis de Caída Libre (1D/2D)", fontsize=16, fontweight="bold")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return fig


def render_annotated_video_cartesian(
    video_input_path: str,
    video_output_path: str,
    df_kinematics: pd.DataFrame,
    scale_px_per_m: float,
    vector_scale_v: float = 25.0,
    vector_scale_a: float = 6.0,
    df_forces: Optional[pd.DataFrame] = None,
    vector_scale_f: float = 3.0,
) -> str:
    """
    Renderiza un video MP4 anotado para caída libre / movimiento 1D-2D:
    - Trazo de la trayectoria histórica (cyan).
    - Vector velocidad v(t) (verde).
    - Vector aceleración a(t) (rojo).
    - Si se pasan fuerzas: peso (gris) y arrastre inferido (turquesa).
    - HUD con tiempo t, posición y, vy, ay y fuerzas.
    """
    cap = cv2.VideoCapture(video_input_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(video_output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_output_path, fourcc, fps, (width, height))

    records_by_frame = {int(row["frame"]): row for _, row in df_kinematics.iterrows()}
    forces_by_frame = (
        {int(row["frame"]): row for _, row in df_forces.iterrows()}
        if df_forces is not None and "frame" in df_forces.columns
        else {}
    )
    trail = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in records_by_frame:
            row = records_by_frame[frame_idx]
            px = int(round(row["x_px"]))
            py = int(round(row["y_px"]))

            trail.append((px, py))
            if len(trail) > 40:
                trail.pop(0)

            for i in range(1, len(trail)):
                cv2.line(frame, trail[i - 1], trail[i], (255, 255, 0), 2)

            cv2.circle(frame, (px, py), 7, (0, 165, 255), -1)

            # Vector velocidad (verde)
            vx_filt = row.get("vx_filt", 0.0)
            vy_filt = row.get("vy_filt", 0.0)
            vx_px = vx_filt * scale_px_per_m * (vector_scale_v / 100.0)
            vy_px = -vy_filt * scale_px_per_m * (vector_scale_v / 100.0)
            tip_v = (int(round(px + vx_px)), int(round(py + vy_px)))
            cv2.arrowedLine(frame, (px, py), tip_v, (0, 255, 0), 3, tipLength=0.25)

            # Vector aceleración (rojo)
            ax_filt = row.get("ax_filt", 0.0)
            ay_filt = row.get("ay_filt", 0.0)
            ax_px = ax_filt * scale_px_per_m * (vector_scale_a / 100.0)
            ay_px = -ay_filt * scale_px_per_m * (vector_scale_a / 100.0)
            tip_a = (int(round(px + ax_px)), int(round(py + ay_px)))
            cv2.arrowedLine(frame, (px, py), tip_a, (0, 0, 255), 3, tipLength=0.25)

            # Vectores de fuerza: peso y arrastre inferido
            hud_3 = ""
            if frame_idx in forces_by_frame and vector_scale_f > 0:
                frow = forces_by_frame[frame_idx]
                unit = "N" if "f_peso_y_N" in df_forces.columns else "N/kg"
                peso_col = "f_peso_y_N" if unit == "N" else "f_peso_y_N_por_kg"
                arrastre_col = (
                    "f_arrastre_y_N" if unit == "N" else "f_arrastre_y_N_por_kg"
                )
                k = scale_px_per_m * (vector_scale_f / 100.0)

                peso_y = float(frow.get(peso_col, 0.0))
                tip_w = (px, int(round(py - peso_y * k)))
                cv2.arrowedLine(frame, (px, py), tip_w, (210, 210, 210), 2, tipLength=0.22)

                arrastre_y = float(frow.get(arrastre_col, 0.0)) if arrastre_col in df_forces.columns else 0.0
                tip_d = (px, int(round(py - arrastre_y * k)))
                cv2.arrowedLine(frame, (px, py), tip_d, (64, 224, 208), 2, tipLength=0.22)

                hud_3 = f"Peso: {abs(peso_y):.2f} {unit}"
                if arrastre_col in df_forces.columns:
                    hud_3 += f" | Arrastre: {arrastre_y:.3f} {unit}"

            # Telemetría HUD
            hud_1 = f"t: {row['t']:.2f} s | y: {row['y']:.3f} m | vy: {vy_filt:.2f} m/s"
            hud_2 = f"ay: {ay_filt:.2f} m/s2 | |v|: {row.get('v_mag_filt', 0.0):.2f} m/s"
            hud_height = 110 if hud_3 else 80
            cv2.rectangle(frame, (10, 10), (width - 10, hud_height), (0, 0, 0), -1)
            cv2.putText(frame, hud_1, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, hud_2, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            if hud_3:
                cv2.putText(frame, hud_3, (20, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 255, 230), 2)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    return ensure_h264_web_video(video_output_path)


def _circular_panel_specs(
    df: pd.DataFrame,
    xc: float,
    yc: float,
    fit_result: Optional[Dict[str, Any]],
    df_forces: Optional[pd.DataFrame],
    force_summary: Optional[Dict[str, Dict[str, Any]]],
    force_diagram: Optional[Dict[str, Any]],
    *,
    compact_fbd: bool,
) -> Tuple[bool, List[Tuple[int, str, str, Tuple[float, float], Callable[[Axes], None]]]]:
    """Construye la lista ordenada de paneles circulares reutilizada por dashboard y vista separada."""
    has_forces = df_forces is not None and "f_especifica_n_N_por_kg" in df_forces.columns
    t = df["t"].values
    r_mean = float(np.mean(df["r"]))

    def _draw_trajectory(ax: Axes) -> None:
        ax.plot(df["x"], df["y"], "b.", markersize=3, alpha=0.5, label="Posición medida")
        ax.plot(df["x_filt"], df["y_filt"], "b-", linewidth=2, label="Trayectoria filtrada")
        ax.plot(xc, yc, "ro", markersize=8, label=f"Centro ({xc:.3f}, {yc:.3f}) m")
        angles = np.linspace(0, 2 * np.pi, 200)
        ax.plot(
            xc + r_mean * np.cos(angles),
            yc + r_mean * np.sin(angles),
            "r--",
            linewidth=1.5,
            label=f"Círculo ajustado (R={r_mean:.3f} m)",
        )
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[0], fontweight="bold")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    def _draw_radius(ax: Axes) -> None:
        ax.plot(t, df["r"], "b-", linewidth=1.5, label="R(t) medido")
        ax.axhline(r_mean, color="r", linestyle="--", label=f"R medio = {r_mean:.4f} m")
        ax.fill_between(
            t,
            r_mean - np.std(df["r"]),
            r_mean + np.std(df["r"]),
            color="red",
            alpha=0.15,
            label=f"+-1 sigma ({np.std(df['r']):.4f} m)",
        )
        ax.set_xlabel("Tiempo t [s]")
        ax.set_ylabel("Radio R [m]")
        ax.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[1], fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    def _draw_theta(ax: Axes) -> None:
        ax.plot(t, df["theta"], "k.", markersize=2, alpha=0.4, label="theta(t) desenrollado")
        ax.plot(t, df["theta_filt"], "b-", linewidth=1.8, label="theta(t) filtrado")
        if fit_result:
            if fit_result.get("model") == "MCU (Lineal)":
                th0 = fit_result["theta_0"]
                w = fit_result["omega"]
                ax.plot(
                    t,
                    th0 + w * t,
                    "r--",
                    linewidth=2,
                    label=f"Ajuste MCU: w = {w:.3f} +- {fit_result['sigma_omega']:.3f} rad/s",
                )
            elif fit_result.get("model") == "MCUV (Parabólico)":
                th0 = fit_result["theta_0"]
                w0 = fit_result["omega_0"]
                a = fit_result["alpha"]
                ax.plot(
                    t,
                    th0 + w0 * t + 0.5 * a * (t**2),
                    "r--",
                    linewidth=2,
                    label=f"Ajuste MCUV: a = {a:.3f} rad/s²",
                )
        ax.set_xlabel("Tiempo t [s]")
        ax.set_ylabel("Ángulo theta [rad]")
        ax.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[2], fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper left", fontsize=9)

    def _draw_omega(ax: Axes) -> None:
        ax.plot(t, df["omega_raw"], "gray", alpha=0.4, linewidth=1, label="omega crudo")
        ax.plot(t, df["omega_filt"], "b-", linewidth=2, label="omega filtrado (Savitzky-Golay)")
        ax.set_xlabel("Tiempo t [s]")
        ax.set_ylabel("Velocidad angular omega [rad/s]")
        ax.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[3], fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    def _draw_an_contrast(ax: Axes) -> None:
        ax.plot(t, df["a_centripeta_derivada"], "r-", linewidth=1.8, label="a_n (Proyección derivada cartesiana)")
        ax.plot(t, df["a_centripeta_cinematica"], "g--", linewidth=1.8, label="a_n = omega^2 * R (Cinemática)")
        ax.set_xlabel("Tiempo t [s]")
        ax.set_ylabel("Aceleración centrípeta a_n [m/s²]")
        ax.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[4], fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    def _draw_an_residuals(ax: Axes) -> None:
        ax.plot(t, df["discrepancia_an"], "m-", linewidth=1.5, label="Delta a_n = a_n(deriv) - omega²·R")
        ax.axhline(0, color="k", linestyle=":", alpha=0.8)
        ax.set_xlabel("Tiempo t [s]")
        ax.set_ylabel("Error residual [m/s²]")
        ax.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[5], fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    def _draw_x(ax: Axes) -> None:
        ax.plot(t, df["x"], "b.", markersize=3, alpha=0.5, label="x medido (crudo)")
        ax.plot(t, df["x_filt"], "b-", linewidth=2, label="x filtrado (Savitzky-Golay)")
        ax.set_xlabel("Tiempo t [s]")
        ax.set_ylabel("Posición horizontal x [m]")
        ax.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[6], fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    def _draw_y(ax: Axes) -> None:
        ax.plot(t, df["y"], "b.", markersize=3, alpha=0.5, label="y medido (crudo)")
        ax.plot(t, df["y_filt"], "b-", linewidth=2, label="y filtrado (Savitzky-Golay)")
        ax.set_xlabel("Tiempo t [s]")
        ax.set_ylabel("Posición vertical y [m]")
        ax.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[7], fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    specs: List[Tuple[int, str, str, Tuple[float, float], Callable[[Axes], None]]] = [
        (1, "trayectoria_xy", CIRCULAR_DASHBOARD_BASE_PANELS[0], (7.2, 7.2), _draw_trajectory),
        (2, "radio_tiempo", CIRCULAR_DASHBOARD_BASE_PANELS[1], (9.5, 4.8), _draw_radius),
        (3, "posicion_angular", CIRCULAR_DASHBOARD_BASE_PANELS[2], (9.5, 4.8), _draw_theta),
        (4, "velocidad_angular", CIRCULAR_DASHBOARD_BASE_PANELS[3], (9.5, 4.8), _draw_omega),
        (5, "contraste_aceleracion_normal", CIRCULAR_DASHBOARD_BASE_PANELS[4], (9.5, 4.8), _draw_an_contrast),
        (6, "residuos_aceleracion_normal", CIRCULAR_DASHBOARD_BASE_PANELS[5], (9.5, 4.8), _draw_an_residuals),
        (7, "posicion_x_tiempo", CIRCULAR_DASHBOARD_BASE_PANELS[6], (9.5, 4.8), _draw_x),
        (8, "posicion_y_tiempo", CIRCULAR_DASHBOARD_BASE_PANELS[7], (9.5, 4.8), _draw_y),
    ]

    if has_forces and df_forces is not None:
        unit, fn_col, ft_col, _, _ = _force_columns(df_forces)
        t_f = df_forces["t"].values if "t" in df_forces.columns else t[: len(df_forces)]

        def _draw_force_components(ax: Axes) -> None:
            ax.plot(t_f, df_forces[fn_col], "b-", linewidth=1.8, label="F normal (centrípeta)")
            ax.plot(t_f, df_forces[ft_col], "g-", linewidth=1.8, label="F tangencial")
            ax.axhline(0, color="k", linestyle=":", alpha=0.7)
            ax.set_xlabel("Tiempo t [s]")
            ax.set_ylabel(f"Fuerza [{unit}]")
            ax.set_title(CIRCULAR_DASHBOARD_FORCE_PANELS[0], fontweight="bold")
            ax.margins(y=0.16)
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.legend(loc="center right", fontsize=8.5 if not compact_fbd else 8)

        specs.extend([
            (9, "componentes_fuerza", CIRCULAR_DASHBOARD_FORCE_PANELS[0], (9.5, 4.8), _draw_force_components),
            (
                10,
                "diagrama_cuerpo_libre",
                CIRCULAR_DASHBOARD_FORCE_PANELS[1],
                (7.5, 7.5),
                lambda ax: _draw_fbd_panel(
                    ax,
                    CIRCULAR_DASHBOARD_FORCE_PANELS[1],
                    force_diagram,
                    force_summary,
                    compact=compact_fbd,
                ),
            ),
        ])

    return has_forces, specs


def plot_kinematics_panels(
    df: pd.DataFrame,
    xc: float,
    yc: float,
    output_dir: str,
    fit_result: Optional[Dict[str, Any]] = None,
    df_forces: Optional[pd.DataFrame] = None,
    force_summary: Optional[Dict[str, Dict[str, Any]]] = None,
    force_diagram: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Genera un PNG independiente y legible por cada gráfico de movimiento circular."""
    _, specs = _circular_panel_specs(
        df,
        xc,
        yc,
        fit_result,
        df_forces,
        force_summary,
        force_diagram,
        compact_fbd=False,
    )
    return _save_individual_panels(specs, output_dir)


def plot_kinematics_dashboard(
    df: pd.DataFrame,
    xc: float,
    yc: float,
    fit_result: Optional[Dict[str, Any]] = None,
    save_path: Optional[str] = None,
    df_forces: Optional[pd.DataFrame] = None,
    force_summary: Optional[Dict[str, Dict[str, Any]]] = None,
    force_diagram: Optional[Dict[str, Any]] = None,
) -> Figure:
    """
    Genera el panel de gráficos de movimiento circular:
    1. Trayectoria (x, y) con círculo y centro ajustados.
    2. Radio R(t) vs tiempo (control de perspectiva).
    3. Posición angular theta(t) vs tiempo con ajuste por cuadrados mínimos.
    4. Velocidad angular omega(t) cruda vs filtrada.
    5. Aceleración centrípeta: derivada vs formula cinematica omega^2 * R.
    6. Discrepancia residual de la aceleración centrípeta.
    7. Posición horizontal x(t) vs tiempo (cruda vs filtrada).
    8. Posición vertical y(t) vs tiempo (cruda vs filtrada).
    Si se pasan datos de fuerzas se agregan dos paneles: componentes F_n/F_t
    y diagrama de cuerpo libre con el resumen de fuerzas.
    """
    has_forces, specs = _circular_panel_specs(
        df,
        xc,
        yc,
        fit_result,
        df_forces,
        force_summary,
        force_diagram,
        compact_fbd=True,
    )
    n_rows = 5 if has_forces else 4
    fig, axes = plt.subplots(n_rows, 2, figsize=(15, 23 if has_forces else 20))
    plt.subplots_adjust(hspace=0.32, wspace=0.25)

    for idx_pos, (_, _, _, _, draw_fn) in enumerate(specs):
        draw_fn(axes[idx_pos // 2, idx_pos % 2])

    plt.suptitle("Línea III (Grupo 6) - Análisis Cinemático y Dinámico de Movimiento Circular", fontsize=16, fontweight="bold")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return fig


def render_annotated_video(
    video_input_path: str,
    video_output_path: str,
    df_kinematics: pd.DataFrame,
    scale_px_per_m: float,
    xc_px: float,
    yc_px: float,
    vector_scale_v: float = 30.0,
    vector_scale_a: float = 8.0,
    df_forces: Optional[pd.DataFrame] = None,
    vector_scale_f: float = 3.0,
    force_label: Optional[str] = None,
    force_weight: Optional[float] = None,
) -> str:
    """
    Renderiza un video MP4 anotado con vectores cinemáticos y, si se pasan
    datos de fuerzas, el esquema dinámico por cuadro:
    - Vector velocidad tangencial (verde).
    - Vector aceleración centrípeta (rojo).
    - Resultante (violeta), restricción/fuerza individual inferida (naranja)
      y peso (negro).
    - Trazo de la trayectoria histórica (estela cyan) y centro de giro.
    - Panel de telemetría en la parte superior.
    """
    cap = cv2.VideoCapture(video_input_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(video_output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_output_path, fourcc, fps, (width, height))

    records_by_frame = {int(row["frame"]): row for _, row in df_kinematics.iterrows()}
    forces_by_frame = (
        {int(row["frame"]): row for _, row in df_forces.iterrows()}
        if df_forces is not None and "frame" in df_forces.columns
        else {}
    )
    trail = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Centro de rotación
        cx_int, cy_int = int(round(xc_px)), int(round(yc_px))
        cv2.drawMarker(frame, (cx_int, cy_int), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)

        if frame_idx in records_by_frame:
            row = records_by_frame[frame_idx]
            px = int(round(row["x_px"]))
            py = int(round(row["y_px"]))

            trail.append((px, py))
            if len(trail) > 60:
                trail.pop(0)

            for i in range(1, len(trail)):
                cv2.line(frame, trail[i - 1], trail[i], (255, 255, 0), 2)

            cv2.circle(frame, (px, py), 6, (0, 165, 255), -1)

            # Vector velocidad tangencial (verde)
            vx_filt = row.get("vx_filt", 0.0)
            vy_filt = row.get("vy_filt", 0.0)
            vx_px = vx_filt * scale_px_per_m * (vector_scale_v / 100.0)
            vy_px = -vy_filt * scale_px_per_m * (vector_scale_v / 100.0)
            tip_v = (int(round(px + vx_px)), int(round(py + vy_px)))
            cv2.arrowedLine(frame, (px, py), tip_v, (0, 255, 0), 3, tipLength=0.2)

            # Vector aceleración centrípeta (rojo)
            an_val = row.get("a_centripeta_cinematica", 0.0)
            un_x = row.get("un_x", 0.0)
            un_y = row.get("un_y", 0.0)
            ax_px = an_val * un_x * scale_px_per_m * (vector_scale_a / 100.0)
            ay_px = -an_val * un_y * scale_px_per_m * (vector_scale_a / 100.0)
            tip_a = (int(round(px + ax_px)), int(round(py + ay_px)))
            cv2.arrowedLine(frame, (px, py), tip_a, (0, 0, 255), 3, tipLength=0.2)

            # Vectores de fuerza (resultante, inferida y peso)
            hud_text_3 = ""
            if frame_idx in forces_by_frame and vector_scale_f > 0:
                frow = forces_by_frame[frame_idx]
                unit = "N" if "f_neta_x_N" in df_forces.columns else "N/kg"
                fx_col = "f_neta_x_N" if unit == "N" else "f_especifica_x_N_por_kg"
                fy_col = "f_neta_y_N" if unit == "N" else "f_especifica_y_N_por_kg"
                rn_col = "f_restriccion_n_N" if unit == "N" else "f_restriccion_n_N_por_kg"
                rt_col = "f_restriccion_t_N" if unit == "N" else "f_restriccion_t_N_por_kg"

                fx = float(frow.get(fx_col, 0.0))
                fy = float(frow.get(fy_col, 0.0))
                k = scale_px_per_m * (vector_scale_f / 100.0)

                tip_f = (int(round(px + fx * k)), int(round(py - fy * k)))
                cv2.arrowedLine(frame, (px, py), tip_f, (142, 68, 173), 3, tipLength=0.22)

                rn = float(frow.get(rn_col, 0.0))
                rt = float(frow.get(rt_col, 0.0))
                un_x = float(frow.get("un_x", 0.0))
                un_y = float(frow.get("un_y", 0.0))
                ut_x = float(frow.get("ut_x", 0.0))
                ut_y = float(frow.get("ut_y", 0.0))
                rx = rn * un_x + rt * ut_x
                ry = rn * un_y + rt * ut_y
                # Si la fuerza de restricción coincide con la resultante, desplazarla unos píxeles para que ambas sean visibles.
                r_tip_x = px + rx * k
                r_tip_y = py - ry * k
                start_rx, start_ry = px, py
                if sqrt((r_tip_x - (px + fx * k)) ** 2 + (r_tip_y - (py - fy * k)) ** 2) < 5.0:
                    f_norm = sqrt(fx ** 2 + fy ** 2)
                    if f_norm > 1e-9:
                        perp_px = int(round((-fy / f_norm) * 5.0))
                        perp_py = int(round((-fx / f_norm) * 5.0))
                        start_rx += perp_px
                        start_ry += perp_py
                        r_tip_x += perp_px
                        r_tip_y += perp_py
                tip_r = (int(round(r_tip_x)), int(round(r_tip_y)))
                cv2.arrowedLine(frame, (start_rx, start_ry), tip_r, (30, 144, 255), 2, tipLength=0.22)

                if force_weight and force_weight > 0:
                    tip_w = (px, int(round(py + force_weight * k)))
                    cv2.arrowedLine(frame, (px, py), tip_w, (210, 210, 210), 2, tipLength=0.22)

                magnitude = sqrt(fx ** 2 + fy ** 2)
                hud_text_3 = f"F_res: {magnitude:.2f} {unit}"
                if force_label:
                    hud_text_3 += f" | modelo: {force_label}"

            # Telemetría HUD en pantalla
            hud_text_1 = f"t: {row['t']:.2f} s | theta: {row.get('theta', 0.0):.2f} rad | omega: {row.get('omega_filt', 0.0):.2f} rad/s"
            hud_text_2 = f"v_t: {row.get('v_tangencial', 0.0):.2f} m/s | a_n: {an_val:.2f} m/s2 | R: {row.get('r', 0.0):.3f} m"

            hud_height = 110 if hud_text_3 else 80
            cv2.rectangle(frame, (10, 10), (width - 10, hud_height), (0, 0, 0), -1)
            cv2.putText(frame, hud_text_1, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, hud_text_2, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            if hud_text_3:
                cv2.putText(frame, hud_text_3, (20, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 255), 2)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    return ensure_h264_web_video(video_output_path)
