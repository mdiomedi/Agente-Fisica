"""Tests de interfaz para persistencia y ubicación lateral del chat."""

import os
import sys
import types
import unittest
from unittest.mock import patch

if "st_copy" not in sys.modules:
    _st_copy_stub = types.ModuleType("st_copy")
    _st_copy_stub.copy_button = lambda *args, **kwargs: None
    sys.modules["st_copy"] = _st_copy_stub

from streamlit.testing.v1 import AppTest  # noqa: E402


class FrontendChatTests(unittest.TestCase):
    def test_chat_renders_alongside_workspace_and_persists(self):
        app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "app.py"))
        at = AppTest.from_file(app_path, default_timeout=15)
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.chat_input), 1)
        self.assertTrue(at.toggle(key="show_chat_panel").value)

        with patch("src.report_generator.generate_chat_response", return_value="MCU tiene rapidez constante."):
            at.chat_input[0].set_value("¿Qué es MCU?").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["assistant_chat"]), 2)

        at.session_state["pipeline_results"] = {
            "video_path": "data/videos/movimiento_circular_sintetico.mp4",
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
        at.run()
        self.assertFalse(at.exception)
        self.assertTrue(at.toggle(key="assistant_chat_use_measurement").value)
        self.assertEqual(len(at.session_state["assistant_chat"]), 2)

        with patch("src.report_generator.generate_chat_response", return_value="Omega es 3.5 rad/s."):
            at.chat_input[0].set_value("¿Cuánto vale omega?").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["assistant_chat"]), 4)

        at.toggle(key="assistant_chat_use_measurement").set_value(False).run()
        at.toggle(key="show_chat_panel").set_value(False).run()
        at.toggle(key="show_chat_panel").set_value(True).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["assistant_chat"]), 4)
        self.assertFalse(at.toggle(key="assistant_chat_use_measurement").value)


if __name__ == "__main__":
    unittest.main()
