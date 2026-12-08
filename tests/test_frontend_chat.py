"""Tests de interfaz para navegación y contexto del chat."""

import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

if "st_copy" not in sys.modules:
    _st_copy_stub = types.ModuleType("st_copy")
    _st_copy_stub.copy_button = lambda *args, **kwargs: None
    sys.modules["st_copy"] = _st_copy_stub

from streamlit.testing.v1 import AppTest  # noqa: E402


class FrontendChatTests(unittest.TestCase):
    def test_chat_is_visible_beside_analysis_and_preserves_measurement_context(self):
        app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "app.py"))
        upload_dir = os.path.abspath(os.path.join(os.path.dirname(app_path), "..", "data", "videos", "uploads"))
        os.makedirs(upload_dir, exist_ok=True)
        descriptor, video_path = tempfile.mkstemp(suffix=".mp4", dir=upload_dir)
        os.close(descriptor)
        try:
            at = AppTest.from_file(app_path, default_timeout=15)
            at.run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.chat_input), 1)
            self.assertEqual(at.session_state["main_navigation"], "🎬 Analizar video real")
            self.assertEqual(
                [tab.label for tab in at.tabs],
                [
                    "🎬 Analizar video real",
                    "🧪 Demo sintética interactiva",
                    "📖 Guía rápida",
                ],
            )
            for navigation in (
                "🧪 Demo sintética interactiva",
                "📖 Guía rápida",
                "🎬 Analizar video real",
            ):
                at.session_state["main_navigation"] = navigation
                at.run()
                self.assertFalse(at.exception)
                self.assertEqual(len(at.chat_input), 1)

            with patch("src.report_generator.generate_chat_response", return_value="MCU tiene rapidez constante."):
                at.chat_input[0].set_value("¿Qué es MCU?").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["assistant_chat"]), 2)

            result = {
                "video_path": video_path,
                "analysis_id": "run_test_1",
                "fps": 30.0,
                "n_detected": 180,
                "n_frames": 180,
                "scale": 1200.0,
                "sigma_scale": 15.6,
                "xc": 0.5,
                "yc": 0.3,
                "r_mean": 0.25,
                "sigma_r": 0.001,
                "omega": 3.5,
                "sigma_omega": 0.001,
                "r_squared": 1.0,
                "a_n_derivada": 3.05,
                "a_n_cinematica": 3.06,
                "disc_an": 0.01,
                "disc_an_pct": 0.3,
                "ellipticity_ratio": 0.99,
                "perspective_valid": True,
                "perspective_message": "",
            }
            at.session_state["main_navigation"] = "🎬 Analizar video real"
            at.run()
            at.session_state["active_video_name"] = os.path.basename(video_path)
            at.session_state["pipeline_results"] = result
            at.selectbox[0].set_value(os.path.basename(video_path)).run()
            self.assertFalse(at.exception)
            markdown_text = "\n".join(m.value for m in at.markdown)
            self.assertIn("Coordenadas Polares", markdown_text)
            self.assertIn("Coordenadas Intrínsecas", markdown_text)
            self.assertTrue(any(m.label == "Aceleración angular α" for m in at.metric))
            self.assertTrue(any(m.label == "Aceleración total |a|" for m in at.metric))
            self.assertFalse(at.checkbox(key="manual_calibration").value)
            at.checkbox(key="manual_calibration").check().run()
            self.assertFalse(at.exception)
            self.assertTrue(at.session_state["_manual_calibration_saved"])
            self.assertTrue(
                any(metric.label == "Escala manual estimada" for metric in at.metric)
            )
            self.assertTrue(any(button.key == "ask_about_current_measurement" for button in at.button))

            at.button(key="ask_about_current_measurement").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["assistant_chat"]), 2)
            self.assertEqual(at.session_state["main_navigation"], "🎬 Analizar video real")
            self.assertTrue(at.toggle(key="assistant_chat_use_measurement").value)

            with patch("src.report_generator.generate_chat_response", return_value="Omega es 3.5 rad/s."):
                at.chat_input[0].set_value("¿Cuánto vale omega?").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["assistant_chat"]), 4)
        finally:
            os.remove(video_path)

    def test_artifacts_tab_renders_separate_dashboard_panels(self):
        app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "app.py"))
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            panel_paths = []
            for idx in (1, 2):
                p_path = os.path.join(tmp, f"0{idx}_panel.png")
                Image.new("RGB", (8, 8), color=(30, 120, 200)).save(p_path)
                panel_paths.append(p_path)

            at = AppTest.from_file(app_path, default_timeout=15)
            at.run()
            at.session_state["main_navigation"] = "🧪 Demo sintética interactiva"
            at.session_state["demo_results"] = {
                "analysis_id": "demo_panels_test",
                "motion_type": "caida_libre",
                "fps": 30.0,
                "n_detected": 10,
                "n_frames": 10,
                "scale": 650.0,
                "sigma_scale": 5.0,
                "y_0": 1.6,
                "sigma_y_0": 0.01,
                "v_0": 0.0,
                "sigma_v_0": 0.01,
                "g": 9.8,
                "sigma_g": 0.02,
                "discrepancy_g": 0.01,
                "z_score_g": 0.5,
                "r_squared": 0.9999,
                "rmse_residuals": 0.001,
                "min_height_m": 0.2,
                "g_ref_m_s2": 9.80665,
                "dashboard_panels": [
                    {"index": 1, "key": "altura", "title": "1. Altura y(t)", "path": panel_paths[0]},
                    {"index": 2, "key": "velocidad", "title": "2. Velocidad vy(t)", "path": panel_paths[1]},
                ],
            }
            at.session_state["results_tabs_report_demo_panels_test"] = "🎬 Artefactos"
            at.run()
            self.assertFalse(at.exception)
            self.assertTrue(any(r.key == "chart_view_report_demo_panels_test" for r in at.radio))
            at.radio(key="chart_view_report_demo_panels_test").set_value("single").run()
            self.assertFalse(at.exception)
            self.assertTrue(any(s.key == "chart_select_report_demo_panels_test" for s in at.selectbox))


if __name__ == "__main__":
    unittest.main()
