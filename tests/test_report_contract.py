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
        self.assertEqual(context.vectors, {})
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

    def test_infers_free_fall_experiment_type(self):
        result = dict(self.result)
        result["motion_type"] = "caida_libre"
        result.update(
            y_0=1.600,
            sigma_y_0=0.001,
            v_0=0.002,
            sigma_v_0=0.004,
            g=9.813,
            sigma_g=0.015,
            rmse_residuals=0.0007,
        )
        context = build_report_context(result)
        self.assertEqual(context.experiment_type, "caida_libre")

    def test_circular_filtered_ranges_are_optional_metrics(self):
        result = dict(self.result)
        result.update(
            x_min_filt=0.14,
            x_max_filt=0.32,
            y_min_filt=0.04,
            y_max_filt=0.215,
        )
        context = build_report_context(result)
        self.assertAlmostEqual(context.metrics["x_min_filt"].value, 0.14)
        self.assertAlmostEqual(context.metrics["y_max_filt"].value, 0.215)
        self.assertEqual(context.metrics["x_min_filt"].unit, "m")

    def test_force_metrics_and_limitations_are_in_contract(self):
        result = dict(self.result)
        result["force_metrics"] = {
            "f_neta": {"value": 1.5, "uncertainty": 0.1, "unit": "N"},
            "f_tension": {"value": 1.5, "uncertainty": 0.1, "unit": "N"},
        }
        result["force_limitations"] = ("Tensión inferida del modelo de contacto.",)
        result["force_diagram_path"] = "data/output/dcl.png"
        context = build_report_context(result)
        self.assertIn("f_neta", context.metrics)
        self.assertIn("f_tension", context.metrics)
        self.assertTrue(any("Tensión inferida" in item for item in context.limitations))
        self.assertEqual(context.artifacts["force_diagram_path"], "data/output/dcl.png")

    def test_vectors_are_included_without_recalculation(self):
        result = dict(self.result)
        result["force_diagram_vectors"] = {
            "frame_index": 90,
            "point": (0.1, 0.2),
            "contact_model": "hilo",
            "motion_type": "circular_horizontal",
            "arrows": [
                {
                    "label": "F resultante",
                    "fx": -1.5,
                    "fy": 2.0,
                    "unit": "N",
                    "kind": "resultante",
                },
                {
                    "label": "Peso",
                    "fx": 0.0,
                    "fy": -4.9,
                    "unit": "N",
                    "kind": "peso",
                },
            ],
        }
        result["kinematic_vectors"] = {
            "frame_index": 90,
            "t": 3.0,
            "motion_type": "circular_horizontal",
            "position": {"x": 0.1, "y": 0.2, "unit": "m"},
            "velocity": {
                "vx": 0.0,
                "vy": 1.25,
                "magnitude": 1.25,
                "unit": "m/s",
            },
            "acceleration": {
                "ax": -3.0,
                "ay": 0.0,
                "magnitude": 3.0,
                "unit": "m/s²",
            },
            "theta": 1.2,
            "omega": 3.5,
            "radius": 0.25,
            "basis": {
                "tangent": {"x": 0.0, "y": 1.0},
                "normal": {"x": -1.0, "y": 0.0},
            },
            "intrinsic": {
                "a_tangencial": 0.0,
                "a_centripeta_cinematica": 3.06,
            },
        }

        context = build_report_context(result)

        self.assertIn("force", context.vectors)
        self.assertIn("kinematics", context.vectors)
        self.assertEqual(context.vectors["force"]["point"], [0.1, 0.2])
        self.assertEqual(
            context.vectors["force"]["arrows"][0]["fx"],
            -1.5,
        )
        self.assertEqual(
            context.vectors["kinematics"]["velocity"]["vy"],
            1.25,
        )
        self.assertEqual(
            context.vectors["kinematics"]["basis"]["normal"]["x"],
            -1.0,
        )
        self.assertIn("vectors", context.as_dict())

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
