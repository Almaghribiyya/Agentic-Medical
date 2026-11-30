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
    def test_chat_opens_without_credentials_and_cancel_does_not_send(self):
        with patch.dict("os.environ", {"AMIA_ENABLE_AI": "false"}), patch(
            "amia.agent.run_web"
        ) as web:
            app = AppTest.from_file(str(ROOT / "main.py")).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.chat_input), 1)
            self.assertFalse(app.radio)
            self.assertFalse(app.get("file_uploader"))
            app.chat_input[0].set_value("Pertanyaan contoh").run()
            next(button for button in app.button if button.label == "Batalkan permintaan").click().run()
            self.assertFalse(app.text_input)
            self.assertFalse(app.exception)
            web.assert_not_called()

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

    def test_web_sends_only_confirmed_draft(self):
        with patch.dict("os.environ", {
            "AMIA_ENABLE_AI": "true", "GROQ_API_KEY": "test",
            "AMIA_MODEL": "test", "TAVILY_API_KEY": "test",
        }), patch("amia.agent.run_web", return_value=Answer("ok", "Jawaban uji")) as web:
            app = AppTest.from_file(str(ROOT / "main.py")).run()
            app.chat_input[0].set_value("Draf privat").run()
            web.assert_not_called()
            app.text_input[0].set_value("Pertanyaan umum").run()
            next(button for button in app.button if button.label == "Setujui dan kirim ke Groq").click().run()
            app.run()
            self.assertFalse(app.exception)
            web.assert_called_once()
            self.assertEqual(web.call_args.args[0], "Pertanyaan umum")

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
