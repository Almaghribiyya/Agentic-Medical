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
from amia.statistics import read_statistics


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
        with patch.dict("os.environ", {"AMIA_ENABLE_AI": "false", "AMIA_ENABLE_PDF_UPLOAD": "false"}):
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
