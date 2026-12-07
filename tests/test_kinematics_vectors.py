"""Tests de extracción de vectores cinemáticos para el chat."""

import unittest

import pandas as pd

from src.kinematics import get_kinematic_vectors


def circular_frame_dataframe():
    return pd.DataFrame({
        "frame": [0, 1, 2],
        "t": [0.0, 1.0, 2.0],
        "x_filt": [0.2, 0.0, -0.2],
        "y_filt": [0.0, 0.2, 0.0],
        "vx_filt": [0.0, -1.0, 0.0],
        "vy_filt": [1.0, 0.0, -1.0],
        "v_mag_filt": [1.0, 1.0, 1.0],
        "ax_filt": [-2.0, 0.0, 2.0],
        "ay_filt": [0.0, -2.0, 0.0],
        "a_mag_filt": [2.0, 2.0, 2.0],
        "theta_filt": [0.0, 1.5708, 3.1416],
        "omega_filt": [1.0, 1.0, 1.0],
        "alpha_filt": [0.0, 0.0, 0.0],
        "r": [0.2, 0.2, 0.2],
        "ut_x": [0.0, -1.0, 0.0],
        "ut_y": [1.0, 0.0, -1.0],
        "un_x": [-1.0, 0.0, 1.0],
        "un_y": [0.0, -1.0, 0.0],
        "v_tangencial": [1.0, 1.0, 1.0],
        "v_normal_residuo": [0.0, 0.0, 0.0],
        "a_tangencial": [0.0, 0.0, 0.0],
        "a_centripeta_derivada": [2.0, 2.0, 2.0],
        "a_centripeta_cinematica": [2.0, 2.0, 2.0],
    })


class KinematicVectorsTests(unittest.TestCase):
    def test_selects_middle_frame_and_preserves_signs(self):
        vectors = get_kinematic_vectors(
            circular_frame_dataframe(),
            motion_type="circular_horizontal",
        )

        self.assertEqual(vectors["frame_index"], 1)
        self.assertEqual(vectors["motion_type"], "circular_horizontal")
        self.assertEqual(vectors["velocity"]["vx"], -1.0)
        self.assertEqual(vectors["velocity"]["vy"], 0.0)
        self.assertEqual(vectors["acceleration"]["ay"], -2.0)
        self.assertEqual(vectors["basis"]["normal"]["x"], 0.0)
        self.assertEqual(vectors["intrinsic"]["a_centripeta_cinematica"], 2.0)

    def test_omits_fields_that_are_not_in_the_dataframe(self):
        df = circular_frame_dataframe().drop(
            columns=["theta_filt", "omega_filt", "ut_x", "ut_y", "un_x", "un_y"]
        )

        vectors = get_kinematic_vectors(df, frame_index=0)

        self.assertEqual(vectors["frame_index"], 0)
        self.assertNotIn("theta", vectors)
        self.assertNotIn("basis", vectors)
        self.assertIn("velocity", vectors)
        self.assertIn("acceleration", vectors)

    def test_empty_dataframe_is_rejected(self):
        with self.assertRaises(ValueError):
            get_kinematic_vectors(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
