import unittest

from src.report_contract import (
    build_report_context,
    format_metric,
)


class ReportContractTests(unittest.TestCase):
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
            "dashboard_path": "data/output/dashboard.png",
            "annotated_video_path": "data/output/video.mp4",
            "tracker_comparison": None,
        }

    def test_build_context(self):
        context = build_report_context(self.result)
        self.assertEqual(context.video_path, "data/videos/prueba.mp4")
        self.assertIn("omega", context.metrics)
        self.assertIn(
            "No se proporcionó un archivo de Tracker",
            context.limitations[0],
        )

    def test_metric_rejects_nan(self):
        result = dict(self.result)
        result["omega"] = float("nan")
        with self.assertRaises(ValueError):
            build_report_context(result)

    def test_required_fields(self):
        result = dict(self.result)
        del result["r_squared"]
        with self.assertRaises(ValueError):
            build_report_context(result)

    def test_format_metric(self):
        context = build_report_context(self.result)
        text = format_metric(context.metrics["omega"])
        self.assertIn("3.4998", text)
        self.assertIn("0.0001", text)
        self.assertIn("rad/s", text)

    def test_free_fall_context(self):
        result = {
            "video_path": "data/videos/caida.mp4",
            "fps": 30.0,
            "n_detected": 100,
            "n_frames": 100,
            "scale": 650.0,
            "sigma_scale": 4.77,
            "y_0": 1.600,
            "sigma_y_0": 0.000,
            "v_0": 0.001,
            "sigma_v_0": 0.004,
            "g": 9.813,
            "sigma_g": 0.015,
            "r_squared": 1.0,
            "rmse_residuals": 0.0007,
        }
        context = build_report_context(
            result,
            experiment_type="caida_libre",
        )
        self.assertIn("g", context.metrics)
        self.assertIn("rmse_residuals", context.metrics)


if __name__ == "__main__":
    unittest.main()
