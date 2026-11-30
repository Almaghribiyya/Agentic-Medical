import io
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from urllib.error import HTTPError

from pypdf import PdfWriter
from streamlit.testing.v1 import AppTest

from amia.config import DATA, ROOT
from amia.documents import read_pdf
from amia.groq_demo import DemoQuota, generate_demo
from amia.statistics import example_statistics, rank_year, read_statistics
from amia.agent import answer_document, run_web
from amia.contracts import Answer, Evidence
from amia.retrieval import DocumentIndex


class AmiaTests(unittest.TestCase):
    def test_dataset(self):
        frame = read_statistics(DATA.read_bytes())
        self.assertEqual((len(frame), frame.Year.min(), frame.Year.max()), (680, 2000, 2022))

    def test_pdf_errors(self):
        with self.assertRaisesRegex(ValueError, "bukan PDF"):
            read_pdf(b"invalid")
        writer = PdfWriter()
        writer.add_blank_page(200, 200)
        stream = io.BytesIO()
        writer.write(stream)
        with self.assertRaisesRegex(ValueError, "Teks tidak ditemukan"):
            read_pdf(stream.getvalue())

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

    def test_local_workspaces(self):
        with patch.dict("os.environ", {"AMIA_PROFILE": "local", "AMIA_ENABLE_AI": "false", "AMIA_ENABLE_PDF_UPLOAD": "false"}):
            app = AppTest.from_file(str(ROOT / "main.py")).run()
            self.assertFalse(app.exception)
            app.radio[0].set_value("Statistik Indonesia").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe), 1)
            app.radio[1].set_value("Peringkat tahunan").run()
            self.assertFalse(app.exception)
            app.radio[0].set_value("Baca PDF").run()
            self.assertFalse(app.exception)
            app.text_input[0].set_value("lampiran").run()
            self.assertEqual([element.label for element in app.expander], ["Halaman 2"])

    def test_public_profile_uses_only_demo_content(self):
        settings = {
            "AMIA_PROFILE": "portfolio", "AMIA_ENABLE_AI": "true",
            "AMIA_ENABLE_PDF_UPLOAD": "true", "AMIA_DATA_PATH": "missing.csv",
        }
        with patch.dict("os.environ", settings), patch("amia.groq_demo.urlopen") as provider:
            app = AppTest.from_file(str(ROOT / "main.py")).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.chat_input), 1)
            app.radio[0].set_value("Statistik contoh").run()
            self.assertIn("Data sintetis", app.info[0].value)
            app.radio[1].set_value("Peringkat tahunan").run()
            app.selectbox[0].set_value(2022).run()
            self.assertEqual(len(app.dataframe[0].value), 2)
            app.radio[0].set_value("Baca PDF").run()
            self.assertFalse(app.get("file_uploader"))
            app.radio[0].set_value("Tanya kesehatan").run()
            self.assertFalse(app.button)
            self.assertFalse(app.exception)
            provider.assert_not_called()

    def test_faiss_citations_follow_active_document(self):
        first = DocumentIndex([(1, "Jadwal kunjungan"), (2, "Hemoglobin tercatat 12,4 g/dL")])
        second = DocumentIndex([(2, "Hemoglobin tercatat 13,1 g/dL")])
        for index, expected in ((first, "12,4"), (second, "13,1")):
            answer = answer_document(index, "Hemoglobin")
            self.assertEqual(answer.sources[0].page, 2)
            self.assertIn(expected, answer.sources[0].excerpt)
        self.assertEqual(answer_document(first, "xyz").status, "no_evidence")

    def test_public_chat_finds_page_in_example_pdf(self):
        with patch.dict("os.environ", {"AMIA_PROFILE": "portfolio"}):
            app = AppTest.from_file(str(ROOT / "main.py")).run()
            app.radio[1].set_value("Dokumen saya").run()
            app.chat_input[0].set_value("Berapa nilai hemoglobin?").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("halaman 2" in entry.label for entry in app.expander))
            self.assertTrue(any("12,4 g/dL" in entry.value for entry in app.text))

    def test_web_sends_only_confirmed_draft(self):
        with patch.dict("os.environ", {
            "AMIA_PROFILE": "portfolio", "AMIA_ENABLE_AI": "true", "GROQ_API_KEY": "test",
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

    def test_rank_year_preserves_ties(self):
        rows = rank_year(example_statistics(), 2022)
        self.assertEqual(len(rows), 2)
        self.assertEqual(set(rows["Total Deaths"]), {18})

    def test_document_synthesis_requires_confirmation(self):
        with patch.dict("os.environ", {
            "AMIA_PROFILE": "portfolio", "AMIA_ENABLE_AI": "true",
            "GROQ_API_KEY": "test", "AMIA_MODEL": "test", "AMIA_ENABLE_PDF_UPLOAD": "false",
        }), patch("amia.agent.run_document", return_value=Answer("ok", "Ringkasan uji")) as model:
            app = AppTest.from_file(str(ROOT / "main.py")).run()
            app.radio[1].set_value("Dokumen saya").run()
            app.chat_input[0].set_value("Berapa nilai hemoglobin?").run()
            model.assert_not_called()
            next(button for button in app.button if button.label == "Setujui dan kirim ke Groq").click().run()
            self.assertFalse(app.exception)
            model.assert_called_once()
            self.assertEqual(model.call_args.args[1][0].page, 2)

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
