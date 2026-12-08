"""
Pipeline reutilizable de la Línea III (Grupo 6).

Encapsula el flujo completo (calibración -> tracking -> cinemática -> render)
para que pueda ser invocado tanto desde la CLI (`scripts/procesar_video_real.py`)
como desde el frontend (`frontend/app.py`).

Expone dos pipelines:
- ``run_pipeline``: movimiento circular (plano horizontal o vertical).
- ``run_free_fall_pipeline``: caída libre / MRUV vertical.

Ambos calculan la fuerza resultante a partir de la aceleración medida y,
cuando se indica un modelo de contacto, fuerzas individuales inferidas.
"""

import os
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from src.calibration import calculate_scale, calibrate_scale_interactive, fit_circle_kasa, check_perspective_distortion
from src.dynamics import (
    G_LOCAL,
    compute_force_columns,
    force_limitations,
    get_diagram_vectors,
    get_motion_spec,
    summarize_forces,
)
from src.kinematics import (
    compute_cartesian_kinematics,
    compute_circular_kinematics,
    fit_free_fall,
    fit_mcu,
    fit_mcuv,
    get_kinematic_vectors,
)
from src.tracker_comparison import load_tracker_file, compare_trajectories
from src.tracking import VideoTracker
from src.visualizer import (
    plot_force_diagram,
    plot_free_fall_dashboard,
    plot_free_fall_panels,
    plot_kinematics_dashboard,
    plot_kinematics_panels,
    render_annotated_video,
    render_annotated_video_cartesian,
)


def _calibrate_and_track(
    video_path: str,
    pixel_dist: Optional[float],
    real_dist: float,
    pixel_uncert: float,
    real_uncert: float,
    mode: str,
    color_preset: str,
    hsv_lower: Optional[Sequence[int]],
    hsv_upper: Optional[Sequence[int]],
    progress_cb: Optional[Callable[[str, float], None]],
) -> Tuple[float, float, Any, VideoTracker]:
    """Etapa común de calibración espacial y tracking de marcador."""
    def _progress(msg: str, frac: float) -> None:
        if progress_cb is not None:
            progress_cb(msg, frac)

    _progress("Calibrando escala espacial...", 0.10)
    if pixel_dist is not None:
        scale, sigma_scale = calculate_scale(
            pixel_distance=pixel_dist,
            real_distance_meters=real_dist,
            pixel_uncertainty=pixel_uncert,
            real_uncertainty_meters=real_uncert,
        )
    else:
        _progress("Esperando calibración interactiva (2 clicks)...", 0.12)
        scale, sigma_scale, _ = calibrate_scale_interactive(
            video_path=video_path,
            real_distance_meters=real_dist,
            pixel_uncertainty=pixel_uncert,
            real_uncertainty_meters=real_uncert,
        )

    _progress(f"Tracking de marcador (modo {mode.upper()})...", 0.35)
    tracker = VideoTracker(
        video_path=video_path,
        scale_px_per_m=scale,
        sigma_scale=sigma_scale,
    )
    if mode == "hsv":
        if color_preset == "custom" and hsv_lower is not None and hsv_upper is not None:
            df_pos = tracker.process_with_hsv(
                hsv_lower=tuple(hsv_lower),
                hsv_upper=tuple(hsv_upper),
            )
        else:
            df_pos = tracker.process_with_hsv(color_preset=color_preset)
    else:
        df_pos = tracker.process_with_yolo(conf_threshold=0.30)

    if len(df_pos) < 10:
        raise ValueError(
            f"Se detectaron muy pocos puntos válidos ({len(df_pos)}). "
            "Revisar el rango HSV, el color elegido o la iluminación del video."
        )

    return float(scale), float(sigma_scale), df_pos, tracker


def run_pipeline(
    video_path: str,
    output_dir: str = "data/output",
    pixel_dist: Optional[float] = None,
    real_dist: float = 0.10,
    pixel_uncert: float = 2.0,
    real_uncert: float = 0.002,
    mode: str = "hsv",
    color_preset: str = "red",
    hsv_lower: Optional[Sequence[int]] = None,
    hsv_upper: Optional[Sequence[int]] = None,
    tracker_file: Optional[str] = None,
    savgol_window: int = 15,
    savgol_polyorder: int = 3,
    motion_type: str = "circular_horizontal",
    mass_kg: Optional[float] = None,
    sigma_mass_kg: Optional[float] = None,
    contact_model: Optional[str] = None,
    mu: Optional[float] = None,
    g_ref_m_s2: float = G_LOCAL,
    vector_scale_f: float = 3.0,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """
    Ejecuta el pipeline completo de cinemática circular sobre un video.

    Devuelve un diccionario con las métricas calculadas, las fuerzas y las
    rutas de salida. Lanza ValueError si no hay suficientes puntos detectados
    para calcular la cinemática o si el tipo de movimiento no es circular.
    """
    def _progress(msg: str, frac: float) -> None:
        if progress_cb is not None:
            progress_cb(msg, frac)

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"El video no existe: {video_path}")

    spec = get_motion_spec(motion_type)
    if spec["family"] != "circular":
        raise ValueError(
            f"run_pipeline solo admite movimiento circular; para "
            f"{motion_type!r} usá run_free_fall_pipeline."
        )

    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(video_path))[0]

    scale, sigma_scale, df_pos, tracker = _calibrate_and_track(
        video_path=video_path,
        pixel_dist=pixel_dist,
        real_dist=real_dist,
        pixel_uncert=pixel_uncert,
        real_uncert=real_uncert,
        mode=mode,
        color_preset=color_preset,
        hsv_lower=hsv_lower,
        hsv_upper=hsv_upper,
        progress_cb=progress_cb,
    )

    # 3. Centro de giro y chequeo de perspectiva
    _progress("Estimando centro de giro y perspectiva...", 0.55)
    xc, yc, r_mean, sigma_r = fit_circle_kasa(df_pos["x"].values, df_pos["y"].values)
    persp = check_perspective_distortion(df_pos["x"].values, df_pos["y"].values, xc, yc)

    # 4. Cinemática vectorial con filtrado Savitzky-Golay
    _progress("Calculando cinemática vectorial...", 0.70)
    df_kin = compute_circular_kinematics(
        df=df_pos, xc=xc, yc=yc,
        savgol_window=savgol_window, savgol_polyorder=savgol_polyorder,
    )
    mcu_res = fit_mcu(df_kin["t"].values, df_kin["theta"].values)
    try:
        mcuv_res = fit_mcuv(df_kin["t"].values, df_kin["theta"].values)
    except Exception:  # noqa: BLE001
        mcuv_res = {
            "alpha": float(np.mean(df_kin["alpha_filt"])),
            "sigma_alpha": (
                float(np.std(df_kin["alpha_filt"], ddof=1) / np.sqrt(len(df_kin)))
                if len(df_kin) > 1
                else 0.0
            ),
            "r_squared": float(mcu_res["r_squared"]),
        }

    an_deriv_mean = float(np.mean(df_kin["a_centripeta_derivada"]))
    an_cin_mean = float(np.mean(df_kin["a_centripeta_cinematica"]))
    disc_an = float(np.mean(np.abs(df_kin["discrepancia_an"])))
    a_t_mean = float(np.mean(df_kin["a_tangencial"]))
    sigma_a_t = float(np.std(df_kin["a_tangencial"], ddof=1) / np.sqrt(len(df_kin))) \
        if len(df_kin) > 1 else 0.0
    a_total_mean = float(np.mean(df_kin["a_mag_filt"]))
    sigma_a_total = float(np.std(df_kin["a_mag_filt"], ddof=1) / np.sqrt(len(df_kin))) \
        if len(df_kin) > 1 else 0.0

    alpha_fit = float(mcuv_res["alpha"])
    sigma_alpha_fit = float(mcuv_res["sigma_alpha"])
    r2_mcu = float(mcu_res["r_squared"])
    r2_mcuv = float(mcuv_res["r_squared"])
    n_pts = len(df_kin)
    omega_cv = (
        float(np.std(df_kin["omega_filt"], ddof=1) / max(abs(float(mcu_res["omega"])), 1e-9))
        if n_pts > 1
        else 0.0
    )
    an_cv = (
        float(np.std(df_kin["a_centripeta_derivada"], ddof=1) / max(abs(an_deriv_mean), 1e-9))
        if n_pts > 1
        else 0.0
    )
    a_total_cv = (
        float(np.std(df_kin["a_mag_filt"], ddof=1) / max(abs(a_total_mean), 1e-9))
        if n_pts > 1
        else 0.0
    )
    is_alpha_zero_mcu = (
        r2_mcu >= 0.992
        and abs(alpha_fit) <= max(0.08 * abs(float(mcu_res["omega"])), 3.0 * sigma_alpha_fit, 0.05)
        and omega_cv <= 0.10
    )
    is_mcuv_alpha_const = (
        not is_alpha_zero_mcu
        and r2_mcuv >= 0.992
        and abs(alpha_fit) > 2.0 * sigma_alpha_fit
    )
    polar_constancy = (
        "mcu" if is_alpha_zero_mcu else ("mcuv" if is_mcuv_alpha_const else "variable")
    )
    if is_alpha_zero_mcu and an_cv <= 0.12 and a_total_cv <= 0.12:
        intrinsic_constancy = "mcu_const_mag"
    elif is_mcuv_alpha_const:
        intrinsic_constancy = "mcuv_const_at"
    else:
        intrinsic_constancy = "variable"
    acceleration_summary = {
        "polar_constancy": polar_constancy,
        "intrinsic_constancy": intrinsic_constancy,
        "alpha_fit": alpha_fit,
        "sigma_alpha_fit": sigma_alpha_fit,
        "r_squared_mcuv": r2_mcuv,
        "omega_cv": omega_cv,
        "an_cv": an_cv,
        "a_total_cv": a_total_cv,
    }

    # 4b. Fuerzas resultantes e inferidas según el modelo de contacto
    _progress("Calculando fuerzas...", 0.76)
    df_forces = compute_force_columns(
        df_kin,
        motion_type=motion_type,
        mass_kg=mass_kg,
        sigma_mass_kg=sigma_mass_kg,
        g_m_s2=g_ref_m_s2,
        contact_model=contact_model,
    )
    representative_frame = len(df_kin) // 2
    kinematic_vectors = get_kinematic_vectors(
        df_kin,
        frame_index=representative_frame,
        motion_type=motion_type,
    )
    force_summary = summarize_forces(
        df_forces,
        motion_type=motion_type,
        mass_kg=mass_kg,
        sigma_mass_kg=sigma_mass_kg,
        metrics={
            "omega": mcu_res["omega"],
            "sigma_omega": mcu_res["sigma_omega"],
            "r_mean": r_mean,
            "sigma_r": sigma_r,
            "a_tangencial_medio": a_t_mean,
            "sigma_a_tangencial": sigma_a_t,
        },
        contact_model=contact_model,
        mu=mu,
        frame_index=representative_frame,
    )
    force_diagram_vectors = get_diagram_vectors(
        df_forces,
        motion_type=motion_type,
        mass_kg=mass_kg,
        contact_model=contact_model,
        g_m_s2=g_ref_m_s2,
        frame_index=representative_frame,
    )
    force_notes = force_limitations(
        motion_type,
        mass_kg=mass_kg,
        g_m_s2=g_ref_m_s2,
        contact_model=contact_model,
        mu=mu,
    )
    force_diagram_out = os.path.join(output_dir, f"dlf_fuerzas_{basename}.png")
    plot_force_diagram(
        force_diagram_vectors,
        save_path=force_diagram_out,
        title=f"Diagrama de cuerpo libre - {spec['label']} ({force_diagram_vectors['contact_model']})",
    )

    # 4c. Validación opcional contra Tracker (Línea II)
    tracker_comparison = None
    if tracker_file and os.path.exists(tracker_file):
        _progress("Contrastando contra mediciones de Tracker...", 0.80)
        df_tr = load_tracker_file(tracker_file)
        tracker_comparison = {
            "radio": compare_trajectories(df_kin, df_tr, col_agent="r", col_tracker="r"),
            "omega": compare_trajectories(df_kin, df_tr, col_agent="omega_filt", col_tracker="omega"),
        }

    # 5. Renderizado y exportación
    _progress("Renderizando dashboard y video anotado...", 0.90)
    dashboard_out = os.path.join(output_dir, f"dashboard_{basename}.png")
    plot_kinematics_dashboard(
        df_kin,
        xc,
        yc,
        fit_result=mcu_res,
        save_path=dashboard_out,
        df_forces=df_forces,
        force_summary=force_summary,
        force_diagram=force_diagram_vectors,
    )
    dashboard_panels = plot_kinematics_panels(
        df_kin,
        xc,
        yc,
        output_dir=os.path.join(output_dir, f"graficos_{basename}"),
        fit_result=mcu_res,
        df_forces=df_forces,
        force_summary=force_summary,
        force_diagram=force_diagram_vectors,
    )

    video_out = os.path.join(output_dir, f"video_anotado_{basename}.mp4")
    render_annotated_video(
        video_input_path=video_path,
        video_output_path=video_out,
        df_kinematics=df_kin,
        scale_px_per_m=scale,
        xc_px=xc * scale,
        yc_px=tracker.height - (yc * scale),
        df_forces=df_forces,
        vector_scale_f=vector_scale_f,
        force_label=force_diagram_vectors["contact_model"],
        force_weight=force_summary.get("f_peso", {}).get("value"),
    )

    _progress("Listo.", 1.0)

    return {
        "video_path": video_path,
        "output_dir": output_dir,
        "scale": float(scale),
        "sigma_scale": float(sigma_scale),
        "n_detected": int(len(df_pos)),
        "n_frames": int(tracker.total_frames),
        "fps": float(tracker.fps),
        "width": int(tracker.width),
        "height": int(tracker.height),
        "xc": float(xc),
        "yc": float(yc),
        "r_mean": float(r_mean),
        "sigma_r": float(sigma_r),
        "ellipticity_ratio": float(persp["ellipticity_ratio"]),
        "perspective_valid": bool(persp["is_perspective_valid"]),
        "perspective_message": persp.get("warning_message", ""),
        "omega": float(mcu_res["omega"]),
        "sigma_omega": float(mcu_res["sigma_omega"]),
        "r_squared": float(mcu_res["r_squared"]),
        "a_n_derivada": an_deriv_mean,
        "a_n_cinematica": an_cin_mean,
        "disc_an": disc_an,
        "disc_an_pct": (disc_an / an_cin_mean * 100.0) if an_cin_mean else 0.0,
        "x_min_filt": float(np.min(df_kin["x_filt"])),
        "x_max_filt": float(np.max(df_kin["x_filt"])),
        "y_min_filt": float(np.min(df_kin["y_filt"])),
        "y_max_filt": float(np.max(df_kin["y_filt"])),
        "a_tangencial_medio": a_t_mean,
        "sigma_a_tangencial": sigma_a_t,
        "a_total_medio": a_total_mean,
        "sigma_a_total": sigma_a_total,
        "alpha": alpha_fit,
        "sigma_alpha": sigma_alpha_fit,
        "r_squared_mcuv": r2_mcuv,
        "acceleration_summary": acceleration_summary,
        "motion_type": motion_type,
        "contact_model": force_diagram_vectors["contact_model"],
        "mass_kg": mass_kg,
        "sigma_mass_kg": sigma_mass_kg,
        "mu": mu,
        "g_ref_m_s2": float(g_ref_m_s2),
        "force_metrics": force_summary,
        "force_limitations": list(force_notes),
        "force_diagram_path": force_diagram_out,
        "force_diagram_vectors": force_diagram_vectors,
        "kinematic_vectors": kinematic_vectors,
        "df_forces": df_forces,
        "dashboard_path": dashboard_out,
        "dashboard_panels": dashboard_panels,
        "annotated_video_path": video_out,
        "tracker_comparison": tracker_comparison,
    }


def run_free_fall_pipeline(
    video_path: str,
    output_dir: str = "data/output",
    pixel_dist: Optional[float] = None,
    real_dist: float = 0.50,
    pixel_uncert: float = 2.0,
    real_uncert: float = 0.002,
    mode: str = "hsv",
    color_preset: str = "orange",
    hsv_lower: Optional[Sequence[int]] = None,
    hsv_upper: Optional[Sequence[int]] = None,
    savgol_window: int = 9,
    savgol_polyorder: int = 2,
    min_height_m: float = 0.20,
    mass_kg: Optional[float] = None,
    sigma_mass_kg: Optional[float] = None,
    contact_model: Optional[str] = None,
    g_ref_m_s2: float = G_LOCAL,
    vector_scale_f: float = 3.0,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """
    Ejecuta el pipeline de caída libre y ajuste de gravedad.

    ``min_height_m`` excluye los cuadros en que la pelota ya reposa en el
    suelo (heurística del demo ``scripts/demo_caida_libre.py``). Se expone
    como parámetro para poder ajustarlo al video filmado.
    """
    def _progress(msg: str, frac: float) -> None:
        if progress_cb is not None:
            progress_cb(msg, frac)

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"El video no existe: {video_path}")

    spec = get_motion_spec("caida_libre")
    if spec["family"] != "free_fall":  # pragma: no cover - guardia contractual
        raise ValueError("Este pipeline requiere un movimiento de caída libre.")

    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(video_path))[0]

    scale, sigma_scale, df_pos, tracker = _calibrate_and_track(
        video_path=video_path,
        pixel_dist=pixel_dist,
        real_dist=real_dist,
        pixel_uncert=pixel_uncert,
        real_uncert=real_uncert,
        mode=mode,
        color_preset=color_preset,
        hsv_lower=hsv_lower,
        hsv_upper=hsv_upper,
        progress_cb=progress_cb,
    )

    # 3. Filtrar etapa de vuelo (antes del rebote / reposo en el suelo)
    _progress("Filtrando etapa de vuelo...", 0.50)
    df_vuelo = df_pos[df_pos["y"] > float(min_height_m)].copy()
    if len(df_vuelo) < 10:
        raise ValueError(
            f"Quedaron {len(df_vuelo)} cuadros de vuelo con y > "
            f"{min_height_m:.3f} m. Ajustá min_height_m o el color del marcador."
        )

    # 4. Cinemática cartesiana y ajuste cuadrático
    _progress("Ajustando y(t) = y0 + v0·t - ½·g·t²...", 0.66)
    df_kin = compute_cartesian_kinematics(
        df=df_vuelo,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
    )
    fit_res = fit_free_fall(df_kin["t"].values, df_kin["y"].values)

    # 4b. Fuerzas: peso con g de referencia, resultante con g experimental
    _progress("Calculando fuerzas...", 0.76)
    df_forces = compute_force_columns(
        df_kin,
        motion_type="caida_libre",
        mass_kg=mass_kg,
        sigma_mass_kg=sigma_mass_kg,
        g_m_s2=g_ref_m_s2,
        contact_model=contact_model,
        g_exp_m_s2=fit_res["g"],
    )
    representative_frame = len(df_kin) // 2
    kinematic_vectors = get_kinematic_vectors(
        df_kin,
        frame_index=representative_frame,
        motion_type="caida_libre",
    )
    force_summary = summarize_forces(
        df_forces,
        motion_type="caida_libre",
        mass_kg=mass_kg,
        sigma_mass_kg=sigma_mass_kg,
        metrics={"g": fit_res["g"], "sigma_g": fit_res["sigma_g"]},
        g_m_s2=g_ref_m_s2,
        sigma_g_m_s2=0.0,
        contact_model=contact_model,
    )
    force_diagram_vectors = get_diagram_vectors(
        df_forces,
        motion_type="caida_libre",
        mass_kg=mass_kg,
        contact_model=contact_model,
        g_m_s2=g_ref_m_s2,
        g_exp_m_s2=fit_res["g"],
        frame_index=representative_frame,
    )
    force_notes = force_limitations(
        "caida_libre",
        mass_kg=mass_kg,
        g_m_s2=g_ref_m_s2,
        contact_model=contact_model,
    )
    force_diagram_out = os.path.join(output_dir, f"dlf_fuerzas_{basename}.png")
    plot_force_diagram(
        force_diagram_vectors,
        save_path=force_diagram_out,
        title=(
            "Diagrama de cuerpo libre - Caída libre "
            f"({force_diagram_vectors['contact_model']})"
        ),
    )

    sigma_g = float(fit_res["sigma_g"])
    z_score_g = float(fit_res["discrepancy_g"] / sigma_g) if sigma_g > 0 else 0.0

    # 5. Renderizado y exportación
    _progress("Renderizando dashboard y video anotado...", 0.90)
    dashboard_out = os.path.join(output_dir, f"dashboard_{basename}.png")
    plot_free_fall_dashboard(
        df_kin,
        fit_result=fit_res,
        save_path=dashboard_out,
        df_forces=df_forces,
        force_summary=force_summary,
        force_diagram=force_diagram_vectors,
    )
    dashboard_panels = plot_free_fall_panels(
        df_kin,
        output_dir=os.path.join(output_dir, f"graficos_{basename}"),
        fit_result=fit_res,
        df_forces=df_forces,
        force_summary=force_summary,
        force_diagram=force_diagram_vectors,
    )

    video_out = os.path.join(output_dir, f"video_anotado_{basename}.mp4")
    render_annotated_video_cartesian(
        video_input_path=video_path,
        video_output_path=video_out,
        df_kinematics=df_kin,
        scale_px_per_m=scale,
        df_forces=df_forces,
        vector_scale_f=vector_scale_f,
    )

    _progress("Listo.", 1.0)

    return {
        "video_path": video_path,
        "output_dir": output_dir,
        "scale": float(scale),
        "sigma_scale": float(sigma_scale),
        "n_detected": int(len(df_vuelo)),
        "n_frames": int(tracker.total_frames),
        "fps": float(tracker.fps),
        "width": int(tracker.width),
        "height": int(tracker.height),
        "y_0": float(fit_res["y_0"]),
        "sigma_y_0": float(fit_res["sigma_y_0"]),
        "v_0": float(fit_res["v_0"]),
        "sigma_v_0": float(fit_res["sigma_v_0"]),
        "g": float(fit_res["g"]),
        "sigma_g": sigma_g,
        "g_theoretical": float(fit_res["g_theoretical"]),
        "discrepancy_g": float(fit_res["discrepancy_g"]),
        "z_score_g": z_score_g,
        "r_squared": float(fit_res["r_squared"]),
        "rmse_residuals": float(fit_res["rmse_residuals"]),
        "min_height_m": float(min_height_m),
        "motion_type": "caida_libre",
        "contact_model": force_diagram_vectors["contact_model"],
        "mass_kg": mass_kg,
        "sigma_mass_kg": sigma_mass_kg,
        "g_ref_m_s2": float(g_ref_m_s2),
        "force_metrics": force_summary,
        "force_limitations": list(force_notes),
        "force_diagram_path": force_diagram_out,
        "force_diagram_vectors": force_diagram_vectors,
        "kinematic_vectors": kinematic_vectors,
        "df_forces": df_forces,
        "dashboard_path": dashboard_out,
        "dashboard_panels": dashboard_panels,
        "annotated_video_path": video_out,
        "tracker_comparison": None,
    }


__all__ = ["run_pipeline", "run_free_fall_pipeline"]
