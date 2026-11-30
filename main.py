"""Streamlit entry point for AMIA."""

import hashlib
import time
import uuid
from pathlib import Path

import altair as alt
import streamlit as st
from amia.config import DATA, is_portfolio, load_local_environment, setting
from amia.documents import example_pdf, read_pdf
from amia.agent import answer_document, run_document, run_statistics, run_web
from amia.contracts import Answer
from amia.retrieval import DocumentIndex
from amia.groq_demo import DemoQuota
from amia.statistics import example_statistics, rank_year, read_statistics


load_local_environment()


@st.cache_data(max_entries=4)
def statistics(data):
    return read_statistics(data)


@st.cache_resource
def quota():
    return DemoQuota()


@st.cache_data
def example_pages():
    return read_pdf(example_pdf())


@st.cache_resource
def embedding_model(name):
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=name, threads=1)


def show_health():
    st.header("Tanya kesehatan")
    st.caption("Edukasi umum dan kutipan dokumen. Untuk keadaan darurat hubungi layanan darurat setempat.")
    mode = st.radio("Konteks", ["Sumber web", "Dokumen saya", "Statistik"], horizontal=True)
    identity = "demo"
    if mode == "Dokumen saya":
        st.caption("Dokumen contoh tersedia. PDF diproses di server. Kutipan hanya dikirim ke model jika Anda menyetujui pratinjau.")
        if str(setting("AMIA_ENABLE_PDF_UPLOAD", "false")).lower() == "true" and st.checkbox(
            "Saya setuju PDF diproses di server untuk sesi ini.", key="chat_upload_consent"
        ):
            generation = st.session_state.get("chat_upload_generation", 0)
            upload = st.file_uploader("PDF untuk percakapan", type=["pdf"], key=f"chat_pdf_{generation}")
            if upload is not None:
                data = upload.getvalue()
                identity = hashlib.sha256(data).hexdigest()
                if st.button("Hapus dokumen chat"):
                    st.session_state.pop("chat_document", None)
                    st.session_state.pop("document_turns", None)
                    st.session_state.pop("document_draft", None)
                    st.session_state["chat_upload_generation"] = generation + 1
                    st.rerun()
        else:
            upload = None
        embedding_name = setting("AMIA_EMBEDDING_MODEL")
        index_identity = (identity, embedding_name)
        if st.session_state.get("chat_document", (None,))[0] != index_identity:
            try:
                pages = read_pdf(data) if upload is not None else example_pages()
                index = (DocumentIndex(pages, embedding_model(embedding_name).embed)
                         if embedding_name else DocumentIndex(pages))
                st.session_state["chat_document"] = (index_identity, index)
                st.session_state.pop("document_turns", None)
                st.session_state.pop("document_draft", None)
            except (ValueError, ImportError, OSError):
                st.warning("Dokumen baru gagal diindeks. Pilih PDF yang dapat dibaca untuk melanjutkan.")
                return
        st.caption("Contoh pertanyaan: Berapa nilai hemoglobin pada dokumen?")
    elif mode == "Sumber web":
        st.caption("Contoh pertanyaan: Apa manfaat mencuci tangan dengan sabun? Gunakan pertanyaan umum tanpa data pribadi.")

    context = {"Dokumen saya": "document", "Statistik": "stats", "Sumber web": "web"}[mode]
    history = st.session_state.setdefault(f"{context}_turns", [])
    draft_key = f"{context}_draft"
    if history and st.button("Hapus riwayat percakapan"):
        history.clear()
        st.session_state.pop(draft_key, None)
        st.rerun()

    question = st.chat_input("Ketik pertanyaan Anda", max_chars=500)
    if question and question.strip():
        question = question.strip()
        if context == "document":
            previous = history[-1][0] if history else ""
            terms = f"{previous} {question}" if len(question.split()) <= 3 else question
            answer = answer_document(st.session_state["chat_document"][1], terms)
            history.append((question, answer))
            st.session_state.pop(draft_key, None)
            if answer.sources:
                st.session_state[draft_key] = (uuid.uuid4().hex, question, answer.sources)
        else:
            st.session_state[draft_key] = (uuid.uuid4().hex, question, ())

    draft = st.session_state.get(draft_key)
    if draft:
        turn_id, prompt, sources = draft
        st.caption("Pratinjau permintaan model")
        if context == "web":
            prompt = st.text_input("Pertanyaan umum yang akan dikirim", prompt, max_chars=500,
                                   key=f"preview_{turn_id}")
            st.caption("Groq menerima pertanyaan yang disetujui pada chat web. Tavily menerima kueri pencarian umum.")
        else:
            st.text(prompt)
        if sources:
            st.caption("Groq menerima pertanyaan dan kutipan berikut jika Anda menyetujui.")
            for source in sources:
                st.text(f"Halaman {source.page}: {source.excerpt}")
        submit, cancel = st.columns(2)
        if cancel.button("Batalkan permintaan"):
            st.session_state.pop(draft_key, None)
            st.rerun()
        if submit.button("Setujui dan kirim ke Groq", disabled=not prompt.strip()):
            st.session_state.pop(draft_key, None)
            with st.spinner("Mencari dan memeriksa bukti?"):
                answer = model_answer(context, prompt.strip(), history, turn_id, sources)
            history.append((prompt.strip(), answer))
            st.rerun()

    del history[:-6]
    for prompt, answer in history:
        with st.chat_message("user"):
            st.text(prompt)
        with st.chat_message("assistant"):
            st.text(answer.text)
            for source in answer.sources:
                label = f"[{source.id}] {source.title}"
                if source.url:
                    st.link_button(label, source.url)
                elif source.page is not None:
                    label += f" ? halaman {source.page}"
                with st.expander(f"Kutipan {label}"):
                    st.text(source.excerpt)
            if answer.actions:
                with st.expander("Cara jawaban diperoleh"):
                    for action in answer.actions:
                        st.text(action)


def model_answer(context, question, history, turn_id, sources):
    key = setting("GROQ_API_KEY")
    model = setting("AMIA_MODEL")
    search_key = setting("TAVILY_API_KEY")
    if str(setting("AMIA_ENABLE_AI", "false")).lower() != "true" or not all((key, model)) or (context == "web" and not search_key):
        return Answer("unavailable", "Model belum dikonfigurasi untuk konteks ini. Kutipan lokal tetap tersedia.")
    day = int(time.time() // 86_400)
    previous_day, used = st.session_state.get("session_quota", (day, 0))
    used = used if previous_day == day else 0
    if used >= 5:
        return Answer("unavailable", "Sesi ini telah mencapai batas lima permintaan model hari ini.")
    try:
        limit = int(setting("AMIA_DAILY_REQUESTS", "25"))
        if not 1 <= limit <= 1000:
            raise ValueError
        quota().reserve(turn_id, limit)
    except (ValueError, RuntimeError):
        return Answer("unavailable", "Akses pencarian sedang dibatasi. Coba lagi nanti.")
    st.session_state["session_quota"] = (day, used + 1)
    if context == "document":
        return run_document(question, sources, key, model, turn_id)
    if context == "stats":
        return run_statistics(question, example_statistics(), key, model, turn_id)
    messages = [
        {"role": role, "content": content}
        for prompt, answer in history[-3:] if answer.status == "ok"
        for role, content in (("user", prompt), ("assistant", answer.text))
    ]
    return run_web(question, messages, key, model, search_key, turn_id)


def show_statistics():
    st.header("Eksplorasi statistik")
    if is_portfolio():
        frame = example_statistics()
        st.info("Data sintetis untuk mendemonstrasikan grafik tren dan peringkat tahunan.")
    else:
        try:
            frame = statistics(Path(setting("AMIA_DATA_PATH", str(DATA))).read_bytes())
        except (OSError, ValueError, TypeError):
            st.warning("Dataset belum tersedia atau formatnya tidak valid. Hubungi pengelola.")
            return
    start, end = int(frame.Year.min()), int(frame.Year.max())
    st.caption(f"Kematian yang dilaporkan dalam dataset, {start}–{end}. Cakupan penyebab dapat berbeda menurut tahun.")
    view = st.radio("Jenis analisis", ["Tren penyebab", "Peringkat tahunan"], horizontal=True)
    if view == "Tren penyebab":
        cause = st.selectbox("Penyebab kematian", sorted(frame.Cause.unique()))
        rows = frame.loc[frame.Cause.eq(cause)].sort_values("Year")
        series = rows.set_index("Year")["Total Deaths"].reindex(range(start, end + 1))
        chart_data = series.rename_axis("Tahun").rename("Kematian dilaporkan").reset_index()
        st.altair_chart(
            alt.Chart(chart_data).mark_line(point=True, invalid="break-paths-show-domains")
            .encode(x=alt.X("Tahun:O", axis=alt.Axis(labelOverlap=True)), y="Kematian dilaporkan:Q"),
            width="stretch",
        )
        st.caption("Celah menunjukkan tahun tanpa laporan untuk penyebab ini.")
    else:
        year = st.selectbox("Tahun laporan", sorted(frame.Year.unique(), reverse=True))
        direction = st.radio("Jumlah yang dilaporkan", ["Tertinggi", "Terendah"], horizontal=True)
        rows = rank_year(frame, year, highest=direction == "Tertinggi")
    columns = {
        "Cause": "Penyebab", "Year": "Tahun", "Total Deaths": "Kematian dilaporkan",
        "Source": "Laporan", "Page at Source": "Halaman", "Source URL": "Tautan",
    }
    table = rows[list(columns)].rename(columns=columns).copy()
    table["Halaman"] = table["Halaman"].fillna("Belum tersedia")
    table["Tautan"] = table["Tautan"].where(
        table["Tautan"].fillna("").str.startswith(("https://", "http://"))
    )
    st.dataframe(table, hide_index=True, column_config={"Tautan": st.column_config.LinkColumn()})


def show_pdf():
    st.header("Baca PDF")
    if not is_portfolio() and str(setting("AMIA_ENABLE_PDF_UPLOAD", "false")).lower() == "true":
        st.caption("PDF dikirim ke server AMIA dan diproses dalam sesi ini. Untuk dokumen pribadi, jalankan AMIA di komputer sendiri.")
        generation = st.session_state.get("pdf_generation", 0)
        uploaded = st.file_uploader("Pilih PDF dengan teks yang bisa diseleksi", type=["pdf"], key=f"pdf_{generation}")
        if uploaded is None:
            st.session_state.pop("document", None)
            return
        data = uploaded.getvalue()
        identity = hashlib.sha256(data).hexdigest()
        if st.session_state.get("document", (None,))[0] != identity:
            st.session_state.pop(f"pdf_search_{generation}", None)
            try:
                with st.spinner("Membaca halaman…"):
                    pages = read_pdf(data)
            except ValueError as error:
                st.session_state.pop("document", None)
                st.warning(str(error))
                return
            st.session_state["document"] = (identity, pages)
        _, pages = st.session_state["document"]
        label = uploaded.name
        if st.button("Hapus PDF"):
            st.session_state.pop("document", None)
            st.session_state.pop(f"pdf_search_{generation}", None)
            st.session_state["pdf_generation"] = generation + 1
            st.rerun()
    else:
        st.caption("Coba pencarian halaman dengan dokumen contoh. Unggah tersedia pada instalasi pribadi.")
        pages = example_pages()
        label = "Dokumen contoh"
        generation = "demo"
    st.write(f"{label} · {len(pages)} halaman berteks")
    query = st.text_input("Cari kata atau frasa", key=f"pdf_search_{generation}").strip().casefold()
    matches = [(number, text) for number, text in pages if query in text.casefold()]
    if not matches:
        st.info("Frasa tidak ditemukan pada halaman yang terbaca.")
    for number, text in matches:
        with st.expander(f"Halaman {number}"):
            st.text(text)


def main():
    st.set_page_config(page_title="AMIA", layout="centered")
    st.title("AMIA")
    st.write("Jelajahi statistik, temukan teks per halaman, dan baca materi kesehatan berujukan.")
    label = "Statistik contoh" if is_portfolio() else "Statistik Indonesia"
    mode = st.radio(
        "Ruang kerja", ["Tanya kesehatan", label, "Baca PDF"],
        horizontal=True,
    )
    {"Tanya kesehatan": show_health, label: show_statistics, "Baca PDF": show_pdf}[mode]()


if __name__ == "__main__":
    main()
