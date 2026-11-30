import io
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from urllib.error import HTTPError

from streamlit.testing.v1 import AppTest

from amia.config import ROOT
from amia.groq_demo import DemoQuota, generate_demo
from amia.agent import run_web
from amia.contracts import Answer, Evidence


class AmiaTests(unittest.TestCase):
    def test_chat_opens_and_direct_submission_without_credentials(self):
        with patch.dict("os.environ", {"AMIA_ENABLE_AI": "false"}), patch(
            "amia.agent.run_web"
        ) as web:
            app = AppTest.from_file(str(ROOT / "main.py")).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.chat_input), 1)
            self.assertFalse(app.radio)
            self.assertFalse(app.get("file_uploader"))
            app.chat_input[0].set_value("Pertanyaan contoh").run()
            self.assertFalse(app.exception)
            web.assert_not_called()
            self.assertTrue(any("Layanan AI belum diaktifkan" in item.value for item in app.markdown))

    def test_one_shared_reservation(self):
        quota = DemoQuota()

        def attempt(request_id):
            try:
                quota.reserve(str(request_id), 1)
                return True
            except RuntimeError:
                return False

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(attempt, range(2))), 1)

    def test_web_sends_prompt_directly(self):
        with patch.dict("os.environ", {
            "AMIA_ENABLE_AI": "true", "GROQ_API_KEY": "test",
            "AMIA_MODEL": "test", "TAVILY_API_KEY": "test",
        }), patch("amia.agent.run_web", return_value=Answer("ok", "Jawaban uji")) as web:
            app = AppTest.from_file(str(ROOT / "main.py")).run()
            app.chat_input[0].set_value("Pertanyaan umum").run()
            self.assertFalse(app.exception)
            web.assert_called_once()
            self.assertEqual(web.call_args.args[0], "Pertanyaan umum")

    def test_new_conversation_and_rename_controls_render(self):
        with patch.dict("os.environ", {"AMIA_ENABLE_AI": "false"}):
            app = AppTest.from_file(str(ROOT / "main.py")).run()
            self.assertFalse(app.exception)
            self.assertTrue(any(button.label.endswith("Percakapan Baru") for button in app.button))
            self.assertTrue(any("Ubah nama percakapan" in item.label for item in app.text_input))

    def test_create_and_switch_conversation(self):
        with patch.dict("os.environ", {"AMIA_ENABLE_AI": "false"}):
            app = AppTest.from_file(str(ROOT / "main.py")).run()
            active = app.session_state["active_conversation"]
            next(button for button in app.button if button.label.endswith("Percakapan Baru")).click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.session_state["conversations"]), 2)
            self.assertNotEqual(app.session_state["active_conversation"], active)
            next(button for button in app.button if button.key == f"open_{active}").click().run()
            self.assertEqual(app.session_state["active_conversation"], active)

    def test_rename_and_delete_conversation(self):
        with patch.dict("os.environ", {"AMIA_ENABLE_AI": "false"}):
            app = AppTest.from_file(str(ROOT / "main.py")).run()
            first = app.session_state["active_conversation"]
            next(button for button in app.button if button.label.endswith("Percakapan Baru")).click().run()
            second = app.session_state["active_conversation"]
            rename = next(item for item in app.text_input if item.label == "Ubah nama percakapan")
            rename.set_value("Konsultasi umum").run()
            self.assertEqual(app.session_state["conversations"][second]["title"], "Konsultasi umum")
            next(item for item in app.checkbox if item.label == "Konfirmasi penghapusan").check().run()
            next(button for button in app.button if button.label == "Hapus percakapan ini").click().run()
            self.assertNotIn(second, app.session_state["conversations"])
            self.assertIn(first, app.session_state["conversations"])

    def test_configuration_messages_distinguish_missing_settings(self):
        from main import model_answer

        with patch("main.setting", side_effect=lambda name, default="": {
            "AMIA_ENABLE_AI": "true", "GROQ_API_KEY": "", "AMIA_MODEL": "model",
            "TAVILY_API_KEY": "key",
        }.get(name, default)):
            self.assertIn("Konfigurasi model", model_answer("test", [], "turn").text)

    def test_edit_prompt_regenerates_answer_from_edited_text(self):
        with patch.dict("os.environ", {
            "AMIA_ENABLE_AI": "true", "GROQ_API_KEY": "test",
            "AMIA_MODEL": "test", "TAVILY_API_KEY": "test",
        }), patch("amia.agent.run_web", return_value=Answer("ok", "Jawaban uji")) as web:
            app = AppTest.from_file(str(ROOT / "main.py")).run()
            app.chat_input[0].set_value("Pertanyaan lama").run()
            web.reset_mock()
            next(button for button in app.button if button.label == "Edit pertanyaan").click().run()
            next(item for item in app.text_input if item.label == "Edit pertanyaan").set_value("Pertanyaan baru").run()
            next(button for button in app.button if button.label == "Simpan pertanyaan").click().run()
            self.assertFalse(app.exception)
            web.assert_called_once()
            self.assertEqual(web.call_args.args[0], "Pertanyaan baru")
            self.assertEqual(app.session_state["conversations"][app.session_state["active_conversation"]]["turns"][0][0], "Pertanyaan baru")

    def test_langchain_executes_tool_and_rejects_unknown_citation(self):
        from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
        from langchain_core.messages import AIMessage

        class ToolModel(GenericFakeChatModel):
            def bind_tools(self, tools, **kwargs):
                return self

        for identifier, expected in (("W1", "ok"), ("invented", "no_evidence")):
            model = ToolModel(messages=iter([
                AIMessage(content="", tool_calls=[{
                    "name": "search_medical_web", "args": {"query": "cuci tangan"}, "id": "call-1",
                }]),
                AIMessage(content=json.dumps({"text": "Cuci tangan [W1]", "evidence_ids": [identifier]})),
            ]))
            evidence = Evidence("W1", "CDC", "Cuci tangan", "https://www.cdc.gov/")
            with patch("langchain_groq.ChatGroq", return_value=model), patch(
                "amia.agent.search_web", return_value=[evidence]
            ) as search:
                result = run_web("Cuci tangan?", [], "test", "model", "search", "turn")
                self.assertEqual(result.status, expected)
                search.assert_called_once_with("cuci tangan", "search")

    def test_demo_uses_catalog_and_reserves_once_per_id(self):
        reply = b'{"choices":[{"message":{"content":"Ringkasan."}}]}'
        quota = DemoQuota()
        with patch("amia.groq_demo.urlopen", return_value=io.BytesIO(reply)) as connection:
            args = ("Kebersihan tangan", "test-key", "test-model", quota, "same-id", 2)
            self.assertEqual(generate_demo(*args), "Ringkasan.")
            with self.assertRaises(RuntimeError):
                generate_demo(*args)
            connection.assert_called_once()
            request = connection.call_args.args[0]
            payload = json.loads(request.data)
            self.assertIn("mencuci tangan", payload["messages"][1]["content"])

    def test_rate_limit_blocks_new_requests(self):
        quota = DemoQuota()
        error = HTTPError("https://api.groq.com", 429, "limit", {"Retry-After": "30"}, None)
        with patch("amia.groq_demo.urlopen", side_effect=error) as connection:
            with self.assertRaisesRegex(RuntimeError, "Kuota penyedia"):
                generate_demo("Aktivitas fisik", "key", "model", quota, "first", 4)
            with self.assertRaisesRegex(RuntimeError, "Kuota demo"):
                generate_demo("Aktivitas fisik", "key", "model", quota, "second", 4)
            connection.assert_called_once()
