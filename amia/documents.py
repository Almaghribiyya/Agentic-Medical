import io

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

MAX_PDF_BYTES = 5 * 1024 * 1024


def example_pdf() -> bytes:
    writer = PdfWriter()
    lines = (
        "Contoh sintetis. Pemeriksaan dilakukan pada hari Senin.",
        "Contoh sintetis. Lampiran jadwal kunjungan. Hemoglobin 12,4 g/dL.",
    )
    for text in lines:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): DictionaryObject({
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }),
            }),
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii"))
        page.replace_contents(stream)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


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
