"""Tests del módulo de dinámica: resultante, inferencias y unidades."""

import math
import unittest

import numpy as np
import pandas as pd

from src.dynamics import (
    G_LOCAL,
    MOTION_TYPES,
    available_contact_models,
    compute_force_columns,
    force_limitations,
    get_diagram_vectors,
    get_motion_spec,
    normalize_contact_model,
    summarize_forces,
)


def circular_frame(vertical: bool = False) -> pd.DataFrame:
    """Un cuadro de circular con magnitudes cinemáticas coherentes."""
    if vertical:
        # Punto superior: un apunta hacia el centro (abajo).
        return pd.DataFrame(
            {
                "theta": [math.pi / 2],
                "a_centripeta_cinematica": [15.0],
                "a_tangencial": [1.0],
                "un_x": [0.0],
                "un_y": [-1.0],
                "ut_x": [-1.0],
                "ut_y": [0.0],
            }
        )
    return pd.DataFrame(
        {
            "a_centripeta_cinematica": [2.0],
            "a_tangencial": [0.0],
            "un_x": [1.0],
            "un_y": [0.0],
            "ut_x": [0.0],
            "ut_y": [1.0],
        }
    )


def free_fall_frame() -> pd.DataFrame:
    return pd.DataFrame({"ay_filt": [-9.0]})


class TestDynamics(unittest.TestCase):
    def test_motion_types_and_contact_models(self):
        self.assertEqual(
            set(MOTION_TYPES),
            {"circular_horizontal", "circular_vertical", "caida_libre"},
        )
        circular = set(available_contact_models("circular_horizontal"))
        free = set(available_contact_models("caida_libre"))
        self.assertEqual(circular, {"hilo", "superficie", "generico"})
        self.assertEqual(free, {"aire", "generico"})
        self.assertEqual(normalize_contact_model("caida_libre", None), "generico")
        with self.assertRaises(ValueError):
            normalize_contact_model("caida_libre", "hilo")
        self.assertEqual(get_motion_spec("circular_horizontal")["family"], "circular")
        self.assertEqual(get_motion_spec("caida_libre")["family"], "free_fall")

    def test_force_columns_without_mass_are_specific(self):
        df = compute_force_columns(
            circular_frame(),
            "circular_horizontal",
            contact_model="hilo",
        )
        self.assertIn("f_especifica_n_N_por_kg", df.columns)
        self.assertIn("f_especifica_t_N_por_kg", df.columns)
        self.assertNotIn("f_n_N", df.columns)
        np.testing.assert_allclose(df["f_especifica_n_N_por_kg"], [2.0])
        np.testing.assert_allclose(df["f_peso_n_N_por_kg"], [0.0])
        np.testing.assert_allclose(df["f_restriccion_n_N_por_kg"], [2.0])

    def test_force_columns_with_mass_use_newtons(self):
        df = compute_force_columns(
            circular_frame(),
            "circular_horizontal",
            mass_kg=2.0,
            contact_model="hilo",
        )
        self.assertIn("f_n_N", df.columns)
        self.assertIn("f_restriccion_n_N", df.columns)
        np.testing.assert_allclose(df["f_n_N"], [4.0])
        np.testing.assert_allclose(df["f_restriccion_n_N"], [4.0])

    def test_free_fall_summary_uses_experimental_g_for_resultant(self):
        df = compute_force_columns(
            free_fall_frame(),
            "caida_libre",
            mass_kg=1.0,
            contact_model="aire",
            g_exp_m_s2=9.0,
        )
        summary = summarize_forces(
            df,
            "caida_libre",
            mass_kg=1.0,
            contact_model="aire",
            metrics={"g": 9.0, "sigma_g": 0.1},
        )
        self.assertAlmostEqual(summary["f_neta"]["value"], 9.0)
        self.assertAlmostEqual(summary["f_peso"]["value"], G_LOCAL)
        self.assertAlmostEqual(summary["f_arrastre"]["value"], G_LOCAL - 9.0)
        self.assertEqual(summary["f_neta"]["unit"], "N")
        self.assertEqual(summary["g_referencia"]["unit"], "m/s²")

    def test_free_fall_summary_without_mass_is_per_unit_mass(self):
        df = compute_force_columns(
            free_fall_frame(),
            "caida_libre",
            contact_model="generico",
            g_exp_m_s2=9.6,
        )
        summary = summarize_forces(
            df,
            "caida_libre",
            contact_model="generico",
            metrics={"g": 9.6, "sigma_g": 0.2},
        )
        self.assertEqual(summary["f_neta"]["unit"], "N/kg")
        self.assertAlmostEqual(summary["f_neta"]["value"], 9.6)
        self.assertNotIn("f_arrastre", summary)

    def test_circular_vertical_infers_normal_and_friction(self):
        df = compute_force_columns(
            circular_frame(vertical=True),
            "circular_vertical",
            mass_kg=1.0,
            contact_model="superficie",
        )
        summary = summarize_forces(
            df,
            "circular_vertical",
            mass_kg=1.0,
            contact_model="superficie",
            mu=0.5,
        )
        # En el punto superior: N + mg = m*a_n -> N = a_n - g.
        self.assertAlmostEqual(
            summary["f_normal_contacto"]["value"], 15.0 - G_LOCAL
        )
        self.assertAlmostEqual(summary["f_friccion_requerida"]["value"], 1.0)
        self.assertAlmostEqual(
            summary["f_friccion_max"]["value"], 0.5 * (15.0 - G_LOCAL)
        )

    def test_diagram_vectors_include_resultant_weight_and_contact(self):
        df = compute_force_columns(
            circular_frame(),
            "circular_horizontal",
            contact_model="hilo",
        )
        diagram = get_diagram_vectors(
            df,
            "circular_horizontal",
            contact_model="hilo",
        )
        kinds = [arrow["kind"] for arrow in diagram["arrows"]]
        self.assertIn("resultante", kinds)
        self.assertIn("peso", kinds)
        self.assertIn("tension", kinds)
        self.assertEqual(diagram["contact_model"], "hilo")

    def test_limitations_flag_inferred_forces_and_missing_mass(self):
        limits = force_limitations("circular_horizontal", contact_model="hilo")
        self.assertTrue(any("masa" in limit for limit in limits))
        self.assertTrue(any("inferida" in limit for limit in limits))
        free_limits = force_limitations("caida_libre", contact_model="aire")
        self.assertTrue(any("arrastre" in limit for limit in free_limits))


if __name__ == "__main__":
    unittest.main()
