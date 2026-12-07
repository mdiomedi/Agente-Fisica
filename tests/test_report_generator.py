import json
import unittest
from unittest.mock import patch

from src.report_contract import build_report_context
from src.report_generator import (
    _filter_chat_history,
    _format_context_for_chat,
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

    @patch("src.report_generator.request.urlopen")
    def test_general_chat_works_without_measurement_context(self, urlopen_mock):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "message": {
                        "role": "assistant",
                        "content": "La escala se obtiene con un patrón de longitud conocida.",
                    }
                }).encode("utf-8")

        urlopen_mock.return_value = Response()
        answer = generate_chat_response(
            None,
            "¿Cómo se calibra la escala?",
            mode="general",
            base_url="http://127.0.0.1:11434",
            model="test-model",
        )
        self.assertIn("escala", answer)

        request_object = urlopen_mock.call_args[0][0]
        payload = json.loads(request_object.data.decode("utf-8"))
        system_prompt = payload["messages"][0]["content"]
        user_prompt = payload["messages"][-1]["content"]
        self.assertIn("asistente del Agente", system_prompt)
        self.assertIn("Fragmentos verificables del proyecto", user_prompt)
        self.assertIn("Calibración espacial y temporal", user_prompt)

    def test_measurement_mode_requires_context(self):
        with self.assertRaises(ValueError):
            generate_chat_response(None, "¿Cuál fue omega?", mode="measurement")

    def test_invalid_chat_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_chat_response(None, "¿Qué hace el agente?", mode="otro")

    @patch("src.report_generator.request.urlopen")
    def test_auto_mode_uses_measurement_prompt_when_context_exists(self, urlopen_mock):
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
        generate_chat_response(
            self.context,
            "¿Cuál fue la velocidad angular?",
            base_url="http://127.0.0.1:11434",
            model="test-model",
        )

        request_object = urlopen_mock.call_args[0][0]
        payload = json.loads(request_object.data.decode("utf-8"))
        user_prompt = payload["messages"][-1]["content"]
        system_prompt = payload["messages"][0]["content"]
        self.assertIn("RESULTADOS DEL EXPERIMENTO ACTUAL", user_prompt)
        self.assertIn("Velocidad angular", user_prompt)
        self.assertIn("3.5", user_prompt)
        self.assertIn("DOCUMENTACIÓN DE REFERENCIA", user_prompt)
        self.assertIn("Centro del ajuste Y (yc, no es y(t))", user_prompt)
        self.assertIn("serie completa está en el panel", user_prompt)
        self.assertIn("omega > 0", system_prompt)
        self.assertIn("sentido antihorario", system_prompt)
        self.assertIn("posiciones x(t) o y(t)", system_prompt)
        self.assertIn("El historial puede contener respuestas incorrectas", system_prompt)
        self.assertIn("los datos actuales tienen prioridad", system_prompt)
        self.assertIn("cuadro representativo", system_prompt)
        self.assertIn("no combines componentes", system_prompt)
        self.assertIn("trabajo", system_prompt)
        self.assertNotIn("video_path", user_prompt)
        self.assertNotIn("dashboard_path", user_prompt)
        self.assertNotIn("data/output", user_prompt)
        self.assertEqual(
            set(payload["options"]),
            {"num_ctx", "temperature", "num_predict"},
        )

    @patch("src.report_generator.request.urlopen")
    def test_measurement_chat_rounds_numbers_and_keeps_sign(self, urlopen_mock):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "message": {
                        "role": "assistant",
                        "content": "omega es negativa: sentido horario.",
                    }
                }).encode("utf-8")

        result = dict(self.result)
        result.update({
            "omega": -5.3795,
            "sigma_omega": 0.0557812,
            "r_mean": 0.235402,
            "sigma_r": 0.0007,
        })
        context = build_report_context(result)

        urlopen_mock.return_value = Response()
        generate_chat_response(
            context,
            "¿En qué sentido gira?",
            base_url="http://127.0.0.1:11434",
            model="test-model",
        )

        request_object = urlopen_mock.call_args[0][0]
        payload = json.loads(request_object.data.decode("utf-8"))
        user_prompt = payload["messages"][-1]["content"]
        self.assertIn("-5.38", user_prompt)
        self.assertIn("0.235", user_prompt)
        self.assertIn("0.0558", user_prompt)
        self.assertNotIn("-5.3795", user_prompt)
        self.assertNotIn("0.235402", user_prompt)

    @patch("src.report_generator.request.urlopen")
    def test_measurement_chat_lists_artifact_names_without_paths(self, urlopen_mock):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "message": {
                        "role": "assistant",
                        "content": "Revisá el dashboard para más detalle.",
                    }
                }).encode("utf-8")

        result = dict(self.result)
        result["force_diagram_path"] = "data/output/dlf_fuerzas_prueba.png"
        result.update(
            x_min_filt=0.14,
            x_max_filt=0.32,
            y_min_filt=0.04,
            y_max_filt=0.215,
        )
        context = build_report_context(result)

        urlopen_mock.return_value = Response()
        generate_chat_response(
            context,
            "¿Cómo interpreto el movimiento?",
            base_url="http://127.0.0.1:11434",
            model="test-model",
        )

        request_object = urlopen_mock.call_args[0][0]
        payload = json.loads(request_object.data.decode("utf-8"))
        user_prompt = payload["messages"][-1]["content"]
        self.assertIn("Gráficos generados disponibles:", user_prompt)
        self.assertIn("dashboard.png: Panel de gráficos", user_prompt)
        self.assertIn("posición vertical y(t)", user_prompt)
        self.assertIn(
            "dlf_fuerzas_prueba.png: Diagrama de cuerpo libre",
            user_prompt,
        )
        self.assertIn("video.mp4: Video anotado", user_prompt)
        self.assertIn(
            "Títulos exactos de los paneles del dashboard (movimiento circular):",
            user_prompt,
        )
        self.assertIn("1. Trayectoria en el Plano (x, y)", user_prompt)
        self.assertIn("8. Posición Vertical y(t) vs. Tiempo", user_prompt)
        self.assertIn(
            "9. Componentes de la fuerza resultante (intrínsecas)",
            user_prompt,
        )
        self.assertIn("Radio medio (incertidumbre 1σ)", user_prompt)
        self.assertIn("Mínimo x filtrado: 0.14 m", user_prompt)
        self.assertIn("Máximo y filtrado: 0.215 m", user_prompt)
        self.assertNotIn("data/output/", user_prompt)

    def test_free_fall_chat_lists_its_own_dashboard_panels(self):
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
            "dashboard_path": "data/output/dashboard_caida.png",
        }
        context = build_report_context(result, experiment_type="caida_libre")
        text = _format_context_for_chat(context)
        self.assertIn(
            "1. Altura y(t) vs. Tiempo (Pelota Cayendo)",
            text,
        )
        self.assertIn(
            "4. Trayectoria Espacial en el Plano (x, y)",
            text,
        )
        self.assertNotIn("1. Trayectoria en el Plano (x, y)", text)
        self.assertIn("no están disponibles en esta medición", text)

    @patch("src.report_generator.request.urlopen")
    def test_measurement_chat_handles_empty_artifacts(self, urlopen_mock):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "message": {
                        "role": "assistant",
                        "content": "No hay gráficos para recomendar.",
                    }
                }).encode("utf-8")

        result = dict(self.result)
        result.pop("dashboard_path")
        result.pop("annotated_video_path")
        context = build_report_context(result)

        urlopen_mock.return_value = Response()
        generate_chat_response(
            context,
            "¿Hay gráficos disponibles?",
            base_url="http://127.0.0.1:11434",
            model="test-model",
        )

        request_object = urlopen_mock.call_args[0][0]
        payload = json.loads(request_object.data.decode("utf-8"))
        user_prompt = payload["messages"][-1]["content"]
        self.assertNotIn("Gráficos generados disponibles:", user_prompt)

    @patch("src.report_generator.request.urlopen")
    def test_chat_uses_configured_ollama_options(self, urlopen_mock):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "message": {
                        "role": "assistant",
                        "content": "Respuesta general.",
                    }
                }).encode("utf-8")

        urlopen_mock.return_value = Response()
        config = {
            "base_url": "http://127.0.0.1:11434",
            "model": "test-model",
            "timeout_seconds": 5.0,
            "chat_num_ctx": 4096,
            "chat_temperature": 0.1,
            "chat_num_predict": 128,
        }
        with patch("src.report_generator.get_ollama_config", return_value=config):
            generate_chat_response(None, "¿Qué hace el agente?", mode="general")

        request_object = urlopen_mock.call_args[0][0]
        payload = json.loads(request_object.data.decode("utf-8"))
        self.assertEqual(payload["options"], {
            "num_ctx": 4096,
            "temperature": 0.1,
            "num_predict": 128,
        })

    @patch("src.report_generator.request.urlopen")
    def test_chat_history_is_filtered_by_mode(self, urlopen_mock):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "message": {
                        "role": "assistant",
                        "content": "Respuesta general.",
                    }
                }).encode("utf-8")

        urlopen_mock.return_value = Response()
        generate_chat_response(
            None,
            "¿Qué hace el agente?",
            history=[
                {"role": "user", "content": "Pregunta general", "mode": "general"},
                {"role": "assistant", "content": "Respuesta general", "mode": "general"},
                {"role": "user", "content": "Pregunta medida", "mode": "measurement"},
            ],
            mode="general",
            base_url="http://127.0.0.1:11434",
            model="test-model",
        )

        request_object = urlopen_mock.call_args[0][0]
        payload = json.loads(request_object.data.decode("utf-8"))
        history_contents = [
            message["content"] for message in payload["messages"][1:-1]
        ]
        self.assertIn("Pregunta general", history_contents)
        self.assertNotIn("Pregunta medida", history_contents)

    @patch("src.report_generator.request.urlopen")
    def test_chat_history_keeps_last_twelve_messages_by_default(self, urlopen_mock):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "message": {
                        "role": "assistant",
                        "content": "Respuesta general.",
                    }
                }).encode("utf-8")

        urlopen_mock.return_value = Response()
        config = {
            "base_url": "http://127.0.0.1:11434",
            "model": "test-model",
            "timeout_seconds": 5.0,
            "chat_history_messages": 12,
            "chat_history_chars": 12000,
        }
        history = [
            {
                "role": "user" if index % 2 == 0 else "assistant",
                "content": f"Mensaje {index}",
                "mode": "general",
            }
            for index in range(25)
        ]

        with patch("src.report_generator.get_ollama_config", return_value=config):
            generate_chat_response(
                None,
                "¿Qué hace el agente?",
                history=history,
                mode="general",
            )

        request_object = urlopen_mock.call_args[0][0]
        payload = json.loads(request_object.data.decode("utf-8"))
        history_contents = [
            message["content"] for message in payload["messages"][1:-1]
        ]
        self.assertEqual(
            history_contents,
            [f"Mensaje {index}" for index in range(13, 25)],
        )

    @patch("src.report_generator.request.urlopen")
    def test_chat_history_respects_char_budget(self, urlopen_mock):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "message": {
                        "role": "assistant",
                        "content": "Respuesta general.",
                    }
                }).encode("utf-8")

        urlopen_mock.return_value = Response()
        config = {
            "base_url": "http://127.0.0.1:11434",
            "model": "test-model",
            "timeout_seconds": 5.0,
            "chat_history_messages": 20,
            "chat_history_chars": 2500,
        }
        history = [
            {
                "role": "assistant",
                "content": f"{index:02d} " + ("x" * 1000),
                "mode": "general",
            }
            for index in range(5)
        ]

        with patch("src.report_generator.get_ollama_config", return_value=config):
            generate_chat_response(
                None,
                "¿Qué hace el agente?",
                history=history,
                mode="general",
            )

        request_object = urlopen_mock.call_args[0][0]
        payload = json.loads(request_object.data.decode("utf-8"))
        history_contents = [
            message["content"] for message in payload["messages"][1:-1]
        ]
        self.assertEqual(len(history_contents), 2)
        self.assertTrue(history_contents[0].startswith("03 "))
        self.assertTrue(history_contents[1].startswith("04 "))

    def test_chat_history_can_be_disabled(self):
        history = [
            {"role": "user", "content": "Pregunta", "mode": "general"}
        ]
        self.assertEqual(
            _filter_chat_history(history, "general", max_messages=0),
            [],
        )

    def test_chat_context_includes_representative_vectors(self):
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
            "frame": 90,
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

        text = _format_context_for_chat(context)

        self.assertIn("Vectores del cuadro representativo (cuadro 90)", text)
        self.assertIn("t = 3 s", text)
        self.assertIn("X hacia la derecha, Y hacia arriba", text)
        self.assertIn("vx = 0 m/s, vy = 1.25 m/s", text)
        self.assertIn("ax = -3 m/s², ay = 0 m/s²", text)
        self.assertIn("u_n = (x = -1, y = 0) (apunta hacia el centro)", text)
        self.assertIn("F resultante: Fx = -1.5 N, Fy = 2 N", text)
        self.assertIn("Estos vectores son instantáneos", text)
        self.assertIn("no combinarlos para calcular trabajo", text)

    def test_chat_context_distinguishes_frame_and_row(self):
        result = dict(self.result)
        result["kinematic_vectors"] = {
            "frame_index": 42,
            "frame": 50,
            "velocity": {"vx": 1.0, "vy": 0.0, "unit": "m/s"},
        }
        context = build_report_context(result)

        text = _format_context_for_chat(context)

        self.assertIn("(cuadro 50, fila 42 del análisis)", text)

    def test_chat_context_labels_row_when_only_forces_exist(self):
        result = dict(self.result)
        result["force_diagram_vectors"] = {
            "frame_index": 42,
            "arrows": [
                {
                    "label": "Peso",
                    "fx": 0.0,
                    "fy": -4.9,
                    "unit": "N",
                    "kind": "peso",
                },
            ],
        }
        context = build_report_context(result)

        text = _format_context_for_chat(context)

        self.assertIn("(fila 42 del análisis)", text)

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
