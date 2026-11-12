"""UI reutilizable de calibración interactiva (2 clicks) para Streamlit."""
from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates


def render_calibration_panel(video_path: str) -> None:
    """Renderiza el panel de calibración sobre el video dado."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    v_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    v_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_s = total_frames / fps if fps > 0 else 0.0

    st.caption(
        f"📹 **Video:** `{os.path.basename(video_path)}` | "
        f"**Resolución:** {v_width}x{v_height} | **Cuadros:** {total_frames} | "
        f"**FPS:** {fps:.1f} | **Duración:** {duration_s:.1f}s"
    )

    st.markdown("### Calibración manual de escala por frame (2 clicks)")
    with st.expander("📐 Herramienta interactiva de calibración de escala", expanded=True):
        st.write(
            "1. Deslizá para elegir un cuadro donde el patrón de referencia (ej. el cartel de **10 cm**) esté visible y nítido.\n"
            "2. Hacé **click sobre la imagen** para marcar el **extremo A (P1)** y luego el **extremo B (P2)**.\n"
            "3. Podés alternar qué extremo mover con los botones o reiniciar la selección."
        )

        c_slider, c_info = st.columns([3, 1])
        with c_slider:
            calib_frame_idx = st.slider(
                "Seleccionar cuadro del video (Frame Scrubber):",
                min_value=0,
                max_value=max(0, total_frames - 1),
                value=min(st.session_state.get("calib_frame_idx", 0), max(0, total_frames - 1)),
                step=1,
                key="calib_frame_slider",
            )
            st.session_state["calib_frame_idx"] = calib_frame_idx
        with c_info:
            st.metric("Cuadro actual", f"#{calib_frame_idx}", f"{calib_frame_idx / fps:.2f} s")

        cap.set(cv2.CAP_PROP_POS_FRAMES, calib_frame_idx)
        ret, frame_bgr = cap.read()
        cap.release()

        if not ret or frame_bgr is None:
            st.error("No se pudo cargar el cuadro seleccionado del video.")
            return

        p1 = st.session_state.get("calib_p1")
        p2 = st.session_state.get("calib_p2")
        target = st.session_state.get("calib_target", "P1")

        c_btn1, c_btn2, c_btn_rst = st.columns([1, 1, 1])
        with c_btn1:
            p1_label = f"🎯 Marcar P1 {p1 if p1 else '(Extremo A)'}"
            if st.button(p1_label, type="primary" if target == "P1" else "secondary", use_container_width=True, key="calib_btn_p1"):
                st.session_state["calib_target"] = "P1"
                st.rerun()
        with c_btn2:
            p2_label = f"🎯 Marcar P2 {p2 if p2 else '(Extremo B)'}"
            if st.button(p2_label, type="primary" if target == "P2" else "secondary", use_container_width=True, key="calib_btn_p2"):
                st.session_state["calib_target"] = "P2"
                st.rerun()
        with c_btn_rst:
            if st.button("🔄 Reiniciar ambos puntos", use_container_width=True, key="calib_btn_rst"):
                st.session_state["calib_p1"] = None
                st.session_state["calib_p2"] = None
                st.session_state["calib_target"] = "P1"
                st.session_state["last_click_ts"] = None
                st.rerun()

        if p1 is None and p2 is None:
            st.info("👉 **Hacé click sobre la imagen** para marcar el primer extremo (**P1**).")
        elif p1 is not None and p2 is None:
            st.info(f"👉 **P1 fijado en {p1}**. Hacé click sobre la imagen para marcar el segundo extremo (**P2**).")
        else:
            dist_px_now = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            st.success(
                f"✅ **Patrón medido:** P1={p1}, P2={p2} ➔ **{dist_px_now:.1f} píxeles**. "
                f"(Modo actual: haciendo click moverás **{target}**)"
            )

        vis_frame = frame_bgr.copy()
        if p1 is not None:
            cv2.circle(vis_frame, p1, 7, (0, 255, 255), -1)
            cv2.circle(vis_frame, p1, 10, (0, 0, 0), 2)
            cv2.putText(vis_frame, "P1", (p1[0] + 10, p1[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if p2 is not None:
            cv2.circle(vis_frame, p2, 7, (0, 255, 0), -1)
            cv2.circle(vis_frame, p2, 10, (0, 0, 0), 2)
            cv2.putText(vis_frame, "P2", (p2[0] + 10, p2[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if p1 is not None and p2 is not None:
            cv2.line(vis_frame, p1, p2, (0, 255, 0), 3)
            d_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
            cv2.putText(vis_frame, f"{d_px:.1f} px", (mx + 12, my - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        vis_rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)

        click = streamlit_image_coordinates(
            vis_rgb,
            use_column_width=True,
            cursor="crosshair",
            image_format="JPEG",
            jpeg_quality=85,
            key="calib_click_canvas",
        )

        if click is not None and "unix_time" in click:
            ts = click["unix_time"]
            if ts != st.session_state.get("last_click_ts"):
                st.session_state["last_click_ts"] = ts
                orig_h, orig_w = frame_bgr.shape[:2]
                rend_w = click.get("width", orig_w)
                rend_h = click.get("height", orig_h)
                if rend_w and rend_h and rend_w > 0 and rend_h > 0:
                    cx = int(round(click["x"] * (orig_w / float(rend_w))))
                    cy = int(round(click["y"] * (orig_h / float(rend_h))))
                else:
                    cx = int(round(click["x"]))
                    cy = int(round(click["y"]))
                cx = max(0, min(orig_w - 1, cx))
                cy = max(0, min(orig_h - 1, cy))

                current_target = st.session_state.get("calib_target", "P1")
                if current_target == "P1":
                    st.session_state["calib_p1"] = (cx, cy)
                    if st.session_state.get("calib_p2") is None:
                        st.session_state["calib_target"] = "P2"
                else:
                    st.session_state["calib_p2"] = (cx, cy)

                p1_cur = st.session_state.get("calib_p1")
                p2_cur = st.session_state.get("calib_p2")
                if p1_cur is not None and p2_cur is not None:
                    calc_dist = float(np.hypot(p2_cur[0] - p1_cur[0], p2_cur[1] - p1_cur[1]))
                    st.session_state["calib_pixel_dist"] = round(calc_dist, 1)
                    # sincronizar con experiment
                    exp = st.session_state.get("experiment")
                    if exp is not None:
                        exp["pixel_dist"] = calc_dist
                    st.session_state["calib_just_completed"] = True

                st.rerun()

        p1 = st.session_state.get("calib_p1")
        p2 = st.session_state.get("calib_p2")
        if p1 is not None and p2 is not None:
            st.markdown("---")
            c_cm, c_sc = st.columns([1, 2])
            with c_cm:
                cm_val = st.number_input(
                    "Longitud física del patrón (cm):",
                    min_value=0.5,
                    value=float(st.session_state.get("calib_real_dist", 0.10) * 100.0),
                    step=1.0,
                    format="%.1f",
                    help="Ejemplo: si usaron un papel de 10 cm, ingresar 10.0.",
                    key="calib_cm_input",
                )
                st.session_state["calib_real_dist"] = cm_val / 100.0
                exp = st.session_state.get("experiment")
                if exp is not None:
                    exp["real_dist"] = cm_val / 100.0
            with c_sc:
                scale_val = (
                    st.session_state["calib_pixel_dist"] / st.session_state["calib_real_dist"]
                    if st.session_state["calib_real_dist"] > 0
                    else 0
                )
                st.metric(
                    "Factor de escala calibrado",
                    f"{scale_val:.2f} px/m",
                    f"{st.session_state['calib_pixel_dist']:.1f} px / {st.session_state['calib_real_dist']:.3f} m",
                )
