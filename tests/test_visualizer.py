"""Tests de artefactos visuales:PNG del DCL y overlays sin vectores de fuerza."""

import os
import tempfile
import unittest
import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.visualizer import (  # noqa: E402
    _boxes_overlap_area,
    _group_parallel_arrows,
    _place_force_labels,
    plot_force_diagram,
    plot_free_fall_dashboard,
    plot_free_fall_panels,
    plot_kinematics_dashboard,
    plot_kinematics_panels,
    render_annotated_video_cartesian,
)


def circular_frame() -> pd.DataFrame:
    n = 40
    t = np.linspace(0, 1, n)
    return pd.DataFrame(
        {
            "t": t,
            "x": np.cos(t),
            "x_filt": np.cos(t),
            "y": np.sin(t),
            "y_filt": np.sin(t),
            "r": np.ones(n),
            "theta": t,
            "theta_filt": t,
            "omega_raw": np.ones(n),
            "omega_filt": np.ones(n),
            "a_centripeta_derivada": np.ones(n),
            "a_centripeta_cinematica": np.ones(n),
            "discrepancia_an": np.zeros(n),
        }
    )


def free_fall_frame() -> pd.DataFrame:
    n = 40
    t = np.linspace(0, 1, n)
    return pd.DataFrame(
        {
            "t": t,
            "y": 1.0 - t**2,
            "y_filt": 1.0 - t**2,
            "vy_raw": -2 * t,
            "vy_filt": -2 * t,
            "ay_raw": -2 * np.ones(n),
            "ay_filt": -2 * np.ones(n),
            "x": np.zeros(n),
            "x_filt": np.zeros(n),
        }
    )


class TestVisualizer(unittest.TestCase):
    def test_force_diagram_writes_png_without_warnings(self):
        diagram = {
            "motion_type": "circular_vertical",
            "contact_model": "superficie",
            "arrows": [
                {
                    "label": "Peso",
                    "kind": "peso",
                    "fx": 0.0,
                    "fy": -1.0,
                    "unit": "N/kg",
                },
                {
                    "label": "Resultante",
                    "kind": "resultante",
                    "fx": 0.5,
                    "fy": 0.5,
                    "unit": "N/kg",
                },
            ],
            "point": (0.0, 0.0),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "dcl.png")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                for _ in range(25):
                    plot_force_diagram(diagram, save_path=path)
            self.assertTrue(os.path.getsize(path) > 0)
            self.assertEqual(caught, [])

    def test_force_diagram_handles_empty_arrows(self):
        diagram = {"arrows": [], "point": (0.0, 0.0)}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "empty.png")
            plot_force_diagram(diagram, save_path=path)
            self.assertTrue(os.path.exists(path))

    def test_dashboards_write_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            circular_path = os.path.join(tmp, "circular.png")
            free_path = os.path.join(tmp, "free.png")
            plot_kinematics_dashboard(
                circular_frame(), 0.0, 0.0, save_path=circular_path
            )
            plot_free_fall_dashboard(free_fall_frame(), save_path=free_path)
            self.assertTrue(os.path.getsize(circular_path) > 0)
            self.assertTrue(os.path.getsize(free_path) > 0)

    def test_individual_panels_write_separate_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            circ_panels = plot_kinematics_panels(
                circular_frame(),
                0.0,
                0.0,
                output_dir=os.path.join(tmp, "circular_panels"),
            )
            free_panels = plot_free_fall_panels(
                free_fall_frame(),
                output_dir=os.path.join(tmp, "free_panels"),
            )
            self.assertEqual(len(circ_panels), 8)
            self.assertEqual(len(free_panels), 4)
            for panel in circ_panels + free_panels:
                self.assertTrue(os.path.exists(panel["path"]))
                self.assertTrue(os.path.getsize(panel["path"]) > 0)

    def test_annotated_video_respects_vector_scale_zero(self):
        # Sin video de entrada verificamos que el parámetro llegue a la firma
        # sin TypeError: el render falla al abrir el video, no por el argumento.
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                render_annotated_video_cartesian(
                    video_input_path=os.path.join(tmp, "missing.mp4"),
                    video_output_path=os.path.join(tmp, "out.mp4"),
                    df_kinematics=free_fall_frame(),
                    scale_px_per_m=650.0,
                    vector_scale_v=0.0,
                    vector_scale_a=0.0,
                    vector_scale_f=0.0,
                )

    def test_parallel_and_tiny_force_labels_do_not_overlap(self):
        arrows = [
            {"label": "Normal", "kind": "normal", "fx": 0.0, "fy": 4.9, "unit": "N"},
            {"label": "Peso", "kind": "peso", "fx": 0.0, "fy": -4.9, "unit": "N"},
            {"label": "F resultante", "kind": "resultante", "fx": 0.58, "fy": 1.40, "unit": "N"},
            {"label": "Fricción requerida", "kind": "friccion", "fx": 0.58, "fy": 1.40, "unit": "N"},
            {"label": "Arrastre inferido", "kind": "arrastre", "fx": 0.0, "fy": -0.007, "unit": "N"},
        ]
        prepared = _group_parallel_arrows(arrows, scale_ref=4.9)
        # Los dos vectores coincidentes deben desplazarse lateralmente para no taparse.
        self.assertNotAlmostEqual(prepared[2]["sx"], prepared[3]["sx"])
        for compact in (False, True):
            fontsize = 6.5 if compact else 8.4
            placements = _place_force_labels(prepared, scale_ref=4.9, fontsize=fontsize, compact=compact)
            boxes = [box for _, _, box in placements]
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    self.assertEqual(
                        _boxes_overlap_area(boxes[i], boxes[j], pad=0.0),
                        0.0,
                        f"Solapamiento entre etiquetas {i} y {j} (compact={compact})",
                    )


if __name__ == "__main__":
    unittest.main()
