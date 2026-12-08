"""Tests de integración: pipelines con fuerzas y artefactos completos."""

import os
import unittest

from src.pipeline import run_free_fall_pipeline, run_pipeline
from src.report_contract import build_report_context

VIDEO_CIRCULAR = os.path.join("data", "videos", "movimiento_circular_sintetico.mp4")
VIDEO_CAIDA = os.path.join("data", "videos", "pelota_cayendo_sintetica.mp4")
GROUND_TRUTH = os.path.join("data", "tracker", "sintetico_ground_truth.csv")


class TestPipelineForces(unittest.TestCase):
    def test_circular_pipeline_reports_forces_and_diagram(self):
        with temp_output() as out:
            res = run_pipeline(
                video_path=VIDEO_CIRCULAR,
                output_dir=out,
                pixel_dist=240.0,
                real_dist=0.20,
                motion_type="circular_horizontal",
                mass_kg=0.5,
                sigma_mass_kg=0.01,
                contact_model="hilo",
                tracker_file=GROUND_TRUTH,
                vector_scale_f=0.0,
                color_preset="custom",
                hsv_lower=(10, 100, 100),
                hsv_upper=(35, 255, 255),
            )
            self.assertEqual(res["motion_type"], "circular_horizontal")
            self.assertEqual(res["force_metrics"]["f_neta"]["unit"], "N")
            self.assertGreater(res["force_metrics"]["f_neta"]["uncertainty"], 0.0)
            self.assertTrue(os.path.exists(res["force_diagram_path"]))
            self.assertTrue(os.path.exists(res["annotated_video_path"]))
            self.assertTrue(os.path.exists(res["dashboard_path"]))
            self.assertEqual(len(res["dashboard_panels"]), 10)
            self.assertTrue(all(os.path.exists(p["path"]) for p in res["dashboard_panels"]))
            self.assertIn("kinematic_vectors", res)
            self.assertIn("velocity", res["kinematic_vectors"])
            self.assertIn("acceleration", res["kinematic_vectors"])
            self.assertEqual(res["acceleration_summary"]["polar_constancy"], "mcu")
            self.assertEqual(res["acceleration_summary"]["intrinsic_constancy"], "mcu_const_mag")
            self.assertGreater(res["a_total_medio"], 2.5)
            ctx = build_report_context(res)
            self.assertEqual(ctx.experiment_type, "movimiento_circular")
            self.assertIn("force", ctx.vectors)
            self.assertIn("kinematics", ctx.vectors)
            self.assertTrue(ctx.vectors["force"]["arrows"])

    def test_free_fall_pipeline_reports_g_and_forces(self):
        with temp_output() as out:
            res = run_free_fall_pipeline(
                video_path=VIDEO_CAIDA,
                output_dir=out,
                pixel_dist=325.0,
                real_dist=0.50,
                mass_kg=0.2,
                contact_model="aire",
                vector_scale_f=0.0,
                color_preset="custom",
                hsv_lower=(10, 100, 100),
                hsv_upper=(35, 255, 255),
            )
            self.assertEqual(res["motion_type"], "caida_libre")
            self.assertGreater(res["g"], 9.0)
            self.assertIn("z_score_g", res)
            self.assertIn("f_arrastre", res["force_metrics"])
            self.assertTrue(os.path.exists(res["force_diagram_path"]))
            self.assertEqual(len(res["dashboard_panels"]), 6)
            self.assertTrue(all(os.path.exists(p["path"]) for p in res["dashboard_panels"]))
            self.assertIn("kinematic_vectors", res)
            self.assertIn("velocity", res["kinematic_vectors"])
            ctx = build_report_context(res)
            self.assertEqual(ctx.experiment_type, "caida_libre")
            self.assertIn("force", ctx.vectors)
            self.assertIn("kinematics", ctx.vectors)
            self.assertTrue(ctx.vectors["force"]["arrows"])


class temp_output:  # noqa: N801 - context manager simple para tests
    def __enter__(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        return self._tmp.name

    def __exit__(self, *args):
        self._tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
