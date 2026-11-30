"""Streamlit entry point for AMIA."""

import time
import uuid

import streamlit as st

from amia.agent import run_web
from amia.config import load_local_environment, setting
from amia.contracts import Answer
from amia.groq_demo import DemoQuota


load_local_environment()


@st.cache_resource
def quota():
    return DemoQuota()


def show_health():
    st.header("Tanya kesehatan")
    st.caption("Edukasi umum dengan rujukan web. Untuk keadaan darurat hubungi layanan darurat setempat.")
    st.caption("Contoh: Apa manfaat mencuci tangan dengan sabun? Gunakan pertanyaan umum tanpa data pribadi.")
    history = st.session_state.setdefault("web_turns", [])
    draft_key = "web_draft"
    if (history or draft_key in st.session_state) and st.button("Hapus riwayat percakapan"):
        history.clear()
        st.session_state.pop(draft_key, None)
        st.rerun()

    question = st.chat_input("Ketik pertanyaan Anda", max_chars=500)
    if question and question.strip():
        st.session_state[draft_key] = (uuid.uuid4().hex, question.strip(), ())

    draft = st.session_state.get(draft_key)
    if draft:
        turn_id, prompt = draft[:2]
        st.caption("Pratinjau permintaan model")
        prompt = st.text_input("Pertanyaan umum yang akan dikirim", prompt, max_chars=500,
                               key=f"preview_{turn_id}")
        st.caption("Groq menerima pertanyaan yang disetujui. Tavily menerima kueri pencarian umum.")
        submit, cancel = st.columns(2)
        if cancel.button("Batalkan permintaan"):
            st.session_state.pop(draft_key, None)
            st.rerun()
        if submit.button("Setujui dan kirim ke Groq", disabled=not prompt.strip()):
            st.session_state.pop(draft_key, None)
            with st.spinner("Mencari dan memeriksa bukti?"):
                answer = model_answer(prompt.strip(), history, turn_id)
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
                with st.expander(f"Kutipan {label}"):
                    st.text(source.excerpt)
            if answer.actions:
                with st.expander("Cara jawaban diperoleh"):
                    for action in answer.actions:
                        st.text(action)


def model_answer(question, history, turn_id):
    key = setting("GROQ_API_KEY")
    model = setting("AMIA_MODEL")
    search_key = setting("TAVILY_API_KEY")
    if str(setting("AMIA_ENABLE_AI", "false")).lower() != "true" or not all((key, model, search_key)):
        return Answer("unavailable", "Pencarian web belum dikonfigurasi oleh pengelola.")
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
    messages = [
        {"role": role, "content": content}
        for prompt, answer in history[-3:] if answer.status == "ok"
        for role, content in (("user", prompt), ("assistant", answer.text))
    ]
    return run_web(question, messages, key, model, search_key, turn_id)


def main():
    st.set_page_config(page_title="AMIA", layout="centered")
    st.title("AMIA")
    show_health()


if __name__ == "__main__":
    main()
