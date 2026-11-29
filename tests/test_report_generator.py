import json
import unittest
from unittest.mock import patch

from src.report_contract import build_report_context
from src.report_generator import (
    build_report_prompt,
    generate_chat_response,
    generate_report,
    render_deterministic_report,
)


class ReportGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.result = {
            "video_path": "data/videos/prueba.mp4",
            "fps": 30.0,
            "n_detected": 180,
            "n_frames": 180,
            "scale": 1200.0,
            "sigma_scale": 15.62,
            "xc": 0.5335,
            "yc": 0.2999,
            "r_mean": 0.2501,
            "sigma_r": 0.0007,
            "omega": 3.4998,
            "sigma_omega": 0.0001,
            "r_squared": 1.0,
            "a_n_derivada": 3.031,
            "a_n_cinematica": 3.062,
            "disc_an": 0.040,
            "disc_an_pct": 1.29,
            "ellipticity_ratio": 0.987,
            "perspective_valid": True,
            "perspective_message": "",
            "tracker_comparison": None,
            "dashboard_path": "data/output/dashboard.png",
            "annotated_video_path": "data/output/video.mp4",
        }
        self.context = build_report_context(self.result)

    def test_prompt_uses_only_context(self):
        system_prompt, user_prompt = build_report_prompt(self.context)
        self.assertIn("síntesis cualitativa", system_prompt)
        self.assertIn("No agregás números", system_prompt)
        self.assertIn("movimiento circular", user_prompt)

    @patch("src.report_generator.request.urlopen")
    def test_generate_report_accepts_valid_markdown(self, urlopen_mock):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "message": {
                        "role": "assistant",
                        "content": "# Informe\n\n## Limitaciones\n\nSin datos reales.",
                    }
                }).encode("utf-8")

        urlopen_mock.return_value = Response()
        report = generate_report(
            self.context,
            base_url="http://127.0.0.1:11434",
            model="test-model",
        )
        self.assertIn("# Informe", report)
        self.assertIn("Limitaciones", report)

    @patch("src.report_generator.request.urlopen")
    def test_generate_report_always_keeps_limitations(self, urlopen_mock):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "message": {
                        "role": "assistant",
                        "content": "Se completó el análisis y se muestran los resultados disponibles.",
                    }
                }).encode("utf-8")

        urlopen_mock.return_value = Response()
        report = generate_report(
            self.context,
            base_url="http://127.0.0.1:11434",
            model="test-model",
        )
        self.assertIn("## Limitaciones", report)

    @patch("src.report_generator.request.urlopen")
    def test_chat_response_uses_context_and_history(self, urlopen_mock):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "message": {
                        "role": "assistant",
                        "content": "La velocidad angular ajustada es 3.4998 rad/s.",
                    }
                }).encode("utf-8")

        urlopen_mock.return_value = Response()
        answer = generate_chat_response(
            self.context,
            "¿Cuál fue la velocidad angular?",
            history=[{"role": "assistant", "content": "Esta medición es circular."}],
            base_url="http://127.0.0.1:11434",
            model="test-model",
        )
        self.assertIn("3.4998", answer)

    def test_deterministic_report_keeps_real_metrics(self):
        report = render_deterministic_report(self.context)
        self.assertIn("Velocidad angular", report)
        self.assertIn("3.4998", report)
        self.assertIn("rad/s", report)
        self.assertIn("No se proporcionó un archivo de Tracker", report)
        self.assertNotIn("30.0 Hz", report)

    def test_deterministic_report_includes_forces(self):
        result = dict(self.result)
        result["force_metrics"] = {
            "f_neta": {"value": 1.5, "uncertainty": 0.1, "unit": "N"},
            "f_tension": {"value": 1.5, "uncertainty": 0.1, "unit": "N"},
        }
        result["force_limitations"] = ("Tensión inferida del modelo de hilo.",)
        context = build_report_context(result)
        report = render_deterministic_report(context)
        self.assertIn("Análisis de fuerzas", report)
        self.assertIn("Fuerza resultante", report)
        self.assertIn("Tensión requerida (inferida)", report)
        self.assertIn("inferida", report.lower())


if __name__ == "__main__":
    unittest.main()
