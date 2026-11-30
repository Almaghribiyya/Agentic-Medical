"""Streamlit entry point for AMIA."""

import time
import uuid

import streamlit as st
import streamlit.components.v1 as components

from amia.agent import run_web
from amia.config import load_local_environment, setting
from amia.contracts import Answer
from amia.groq_demo import DemoQuota


load_local_environment()


@st.cache_resource
def quota():
    return DemoQuota()


def conversation_state():
    conversations = st.session_state.setdefault("conversations", {})
    if not conversations:
        identifier = uuid.uuid4().hex
        conversations[identifier] = {"title": "Percakapan baru", "turns": []}
        st.session_state["active_conversation"] = identifier
    active = st.session_state.get("active_conversation")
    if active not in conversations:
        st.session_state["active_conversation"] = next(iter(conversations))
    return conversations, st.session_state["active_conversation"]


def show_sidebar(conversations, active):
    with st.sidebar:
        st.subheader("Percakapan")
        if st.button("＋ Percakapan Baru", use_container_width=True):
            identifier = uuid.uuid4().hex
            conversations[identifier] = {"title": "Percakapan baru", "turns": []}
            st.session_state["active_conversation"] = identifier
            st.rerun()
        for identifier, conversation in list(conversations.items()):
            if st.button(conversation["title"], key=f"open_{identifier}", use_container_width=True):
                st.session_state["active_conversation"] = identifier
                st.rerun()
        if active in conversations:
            title = st.text_input("Ubah nama percakapan", conversations[active]["title"], key=f"title_{active}")
            conversations[active]["title"] = title.strip() or "Percakapan baru"
            st.session_state["confirm_delete"] = st.checkbox("Konfirmasi penghapusan", key=f"confirm_delete_{active}")
            if len(conversations) > 1 and st.session_state["confirm_delete"] and st.button("Hapus percakapan ini"):
                del conversations[active]
                st.session_state.pop("active_conversation", None)
                st.rerun()


def show_health():
    st.header("Tanya kesehatan")
    st.caption("Edukasi umum dengan rujukan web. Untuk keadaan darurat hubungi layanan darurat setempat.")
    conversations, active = conversation_state()
    show_sidebar(conversations, active)
    turns = conversations[active]["turns"]
    for index, (prompt, answer) in enumerate(turns):
        with st.chat_message("user"):
            st.text(prompt)
            if st.button("Salin pertanyaan", key=f"copy_user_{active}_{index}"):
                copy_to_clipboard(prompt)
            if st.button("Edit pertanyaan", key=f"edit_{active}_{index}"):
                st.session_state["edit_turn"] = (active, index)
        with st.chat_message("assistant"):
            st.markdown(answer.text)
            if st.button("Salin jawaban", key=f"copy_assistant_{active}_{index}"):
                copy_to_clipboard(answer.text)
            for source in answer.sources:
                label = f"[{source.id}] {source.title}"
                if source.url:
                    st.link_button(label, source.url)
                with st.expander(f"Kutipan {label}"):
                    st.text(source.excerpt)
    edit = st.session_state.get("edit_turn")
    if edit and edit[0] == active:
        index = edit[1]
        revised = st.text_input("Edit pertanyaan", turns[index][0], key=f"revised_{active}_{index}")
        if st.button("Simpan pertanyaan", disabled=not revised.strip()):
            del turns[index:]
            st.session_state.pop("edit_turn", None)
            question = revised.strip()
            answer = model_answer(question, turns, uuid.uuid4().hex)
            turns.append((question, answer))
            st.rerun()
    question = st.chat_input("Ketik pertanyaan Anda", max_chars=500)
    if question and question.strip():
        identifier = uuid.uuid4().hex
        with st.spinner("Mencari dan memeriksa sumber…"):
            answer = model_answer(question.strip(), turns, identifier)
        turns.append((question.strip(), answer))
        if len(turns) == 1:
            conversations[active]["title"] = question.strip()[:40]
        del turns[:-6]
        st.rerun()


def copy_to_clipboard(value):
    import json

    components.html(
        """
        <button id="copy">Salin teks</button>
        <span id="status" role="status"></span>
        <script>
        const text = __TEXT__;
        document.getElementById("copy").addEventListener("click", async () => {
          const status = document.getElementById("status");
          try {
            await navigator.clipboard.writeText(text);
            status.textContent = "Tersalin";
          } catch {
            status.textContent = "Clipboard tidak tersedia di browser ini";
          }
        });
        </script>
        """.replace("__TEXT__", json.dumps(value)),
        height=48,
    )


def model_answer(question, history, turn_id):
    key = setting("GROQ_API_KEY")
    model = setting("AMIA_MODEL")
    search_key = setting("TAVILY_API_KEY")
    if str(setting("AMIA_ENABLE_AI", "false")).lower() != "true":
        return Answer("unavailable", "Layanan AI belum diaktifkan.")
    if not key or not model:
        return Answer("unavailable", "Konfigurasi model belum lengkap.")
    if not search_key:
        return Answer("unavailable", "Pencarian web belum dikonfigurasi.")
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
    st.set_page_config(page_title="AMIA", layout="wide")
    st.title("AMIA")
    show_health()


if __name__ == "__main__":
    main()
