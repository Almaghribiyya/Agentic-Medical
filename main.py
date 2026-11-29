"""Streamlit entry point for AMIA."""

import hashlib
import uuid
from pathlib import Path

import altair as alt
import streamlit as st
from amia.config import DATA, load_local_environment, setting
from amia.documents import read_pdf
from amia.education import TOPICS
from amia.groq_demo import DemoQuota, generate_demo
from amia.statistics import read_statistics


load_local_environment()


@st.cache_data(max_entries=4)
def statistics(data):
    return read_statistics(data)


@st.cache_resource
def quota():
    return DemoQuota()


def show_health():
    st.header("Tanya kesehatan")
    st.caption("Materi edukasi umum. Untuk keadaan darurat, hubungi layanan darurat setempat.")
    topic = st.selectbox("Pilih topik", list(TOPICS))
    _, fact, source = TOPICS[topic]
    st.write(fact)
    st.link_button("Buka rujukan", source)
    if str(setting("AMIA_ENABLE_AI", "false")).lower() != "true":
        return
    key = setting("GROQ_API_KEY")
    model = setting("AMIA_MODEL")
    try:
        limit = int(setting("AMIA_DAILY_REQUESTS", "25"))
        if not 1 <= limit <= 1000:
            raise ValueError
    except ValueError:
        st.info("Batas permintaan demo perlu diperiksa oleh pengelola.")
        return
    if not key or not model:
        st.info("Pengelola perlu menyiapkan kunci Groq dan nama model demo.")
        return
    st.caption("Saat diminta, AMIA mengirim materi topik ini ke Groq untuk diparafrasekan.")
    if st.button("Buat ringkasan demo", type="primary"):
        st.session_state.pop("demo_answer", None)
        if st.session_state.get("demo_attempts", 0) >= 5:
            st.warning("Batas percobaan sesi tercapai.")
            return
        st.session_state["demo_attempts"] = st.session_state.get("demo_attempts", 0) + 1
        try:
            with st.spinner("Membuat ringkasan…"):
                answer = generate_demo(topic, key, model, quota(), uuid.uuid4().hex, limit)
            st.session_state["demo_answer"] = (topic, answer)
        except RuntimeError as error:
            st.warning(str(error))
    result = st.session_state.get("demo_answer")
    if result and result[0] == topic:
        st.text(result[1])
        st.link_button("Periksa rujukan ringkasan", source)


def show_statistics():
    st.header("Statistik Indonesia")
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
        annual = frame.loc[frame.Year.eq(year)]
        totals = annual["Total Deaths"]
        rows = annual.loc[totals.eq(totals.max() if direction == "Tertinggi" else totals.min())]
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
    if str(setting("AMIA_ENABLE_PDF_UPLOAD", "false")).lower() == "true":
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
        pages = [(1, "Contoh sintetis. Pemeriksaan dilakukan pada hari Senin."),
                 (2, "Contoh sintetis. Lampiran mencatat jadwal kunjungan berikutnya.")]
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
    mode = st.radio(
        "Ruang kerja", ["Tanya kesehatan", "Statistik Indonesia", "Baca PDF"],
        horizontal=True,
    )
    {"Tanya kesehatan": show_health, "Statistik Indonesia": show_statistics, "Baca PDF": show_pdf}[mode]()


if __name__ == "__main__":
    main()
