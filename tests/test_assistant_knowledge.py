import unittest

from src.assistant_knowledge import (
    format_knowledge_for_prompt,
    knowledge_sources,
    retrieve_knowledge,
)


class AssistantKnowledgeTests(unittest.TestCase):
    def test_calibration_question_retrieves_calibration_chunk(self):
        chunks = retrieve_knowledge("¿Cómo se calibra la escala en px/m?")
        self.assertEqual(chunks[0].id, "calibration")

    def test_tracking_question_retrieves_tracking_chunk(self):
        chunks = retrieve_knowledge("¿Cómo detecta el marcador con HSV o YOLO?")
        self.assertEqual(chunks[0].id, "tracking")

    def test_physics_question_retrieves_circular_motion(self):
        chunks = retrieve_knowledge("¿Qué es la aceleración centrípeta?")
        self.assertEqual(chunks[0].id, "circular_motion")

    def test_unknown_question_falls_back_to_overview(self):
        chunks = retrieve_knowledge("zzzz pregunta sin coincidencias")
        self.assertEqual([chunk.id for chunk in chunks], ["overview"])

    def test_empty_question_falls_back_to_overview(self):
        chunks = retrieve_knowledge("")
        self.assertEqual([chunk.id for chunk in chunks], ["overview"])

    def test_top_k_limits_results(self):
        chunks = retrieve_knowledge("calibración tracking física fuerzas Tracker", top_k=2)
        self.assertEqual(len(chunks), 2)

    def test_format_includes_title_and_source(self):
        chunks = retrieve_knowledge("calibración")
        text = format_knowledge_for_prompt(chunks)
        self.assertIn("[Calibración espacial y temporal]", text)
        self.assertIn("Fuente:", text)
        self.assertIn("docs/FUNCIONALIDADES_FISICAS.md", text)

    def test_sources_are_unique_preserving_order(self):
        chunks = retrieve_knowledge("calibración escala")
        sources = knowledge_sources(chunks)
        self.assertEqual(len(sources), len(set(sources)))
        self.assertEqual(sources[0], "Calibración espacial y temporal")


if __name__ == "__main__":
    unittest.main()
