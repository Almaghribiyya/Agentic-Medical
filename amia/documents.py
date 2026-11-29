import io

from pypdf import PdfReader

MAX_PDF_BYTES = 5 * 1024 * 1024


def read_pdf(data: bytes) -> list[tuple[int, str]]:
    if len(data) > MAX_PDF_BYTES:
        raise ValueError("Ukuran PDF melebihi 5 MB.")
    if not data.startswith(b"%PDF-"):
        raise ValueError("Berkas bukan PDF yang valid.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("PDF terkunci. Gunakan salinan tanpa kata sandi.")
        if len(reader.pages) > 50:
            raise ValueError("PDF melebihi batas 50 halaman.")
        pages = []
        remaining = 150_000
        for number, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            remaining -= len(text)
            if remaining < 0:
                raise ValueError("Teks PDF melebihi batas 150.000 karakter.")
            if text:
                pages.append((number, text))
    except ValueError:
        raise
    except Exception:
        raise ValueError("PDF rusak atau tidak dapat dibaca.") from None
    if not pages:
        raise ValueError("Teks tidak ditemukan. Gunakan PDF dengan teks yang bisa diseleksi.")
    return pages
