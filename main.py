"""Streamlit entry point for AMIA."""

import multiprocessing
import time
import uuid

import streamlit as st

from amia.agent import answer_in_process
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
    if error := st.session_state.pop("edit_error", None):
        st.warning(error)
    busy = "answer_job" in st.session_state
    for index, (prompt, answer) in enumerate(turns):
        with st.chat_message("user"):
            if not busy and st.session_state.get("edit_turn") == (active, index):
                with st.form(f"edit_form_{active}_{index}"):
                    revised = st.text_area("Edit pertanyaan", prompt, max_chars=500)
                    if index < len(turns) - 1:
                        st.caption("Jawaban baru akan menggantikan giliran ini dan percakapan setelahnya.")
                    cancel, send = st.columns(2)
                    if cancel.form_submit_button("Batal"):
                        st.session_state.pop("edit_turn")
                        st.rerun()
                    if send.form_submit_button("Kirim ulang") and revised.strip():
                        st.session_state.pop("edit_turn")
                        start_answer(active, revised.strip(), turns[:index], index)
                        st.rerun()
            else:
                st.text(prompt)
                copy_message(data={"text": prompt, "label": "Salin pertanyaan"},
                             key=f"copy_user_{active}_{index}")
                if st.button("", icon=":material/edit:", help="Edit pertanyaan",
                             key=f"edit_{active}_{index}", disabled=busy):
                    st.session_state["edit_turn"] = (active, index)
                    st.rerun()
        with st.chat_message("assistant"):
            st.markdown(answer.text)
            copy_message(data={"text": answer.text, "label": "Salin jawaban"},
                         key=f"copy_assistant_{active}_{index}")
            for source in answer.sources:
                label = f"[{source.id}] {source.title}"
                if source.url:
                    st.link_button(label, source.url)
                with st.expander(f"Kutipan {label}"):
                    st.text(source.excerpt)
    if busy:
        show_answer_job()
    question = st.chat_input("Ketik pertanyaan Anda", max_chars=500,
                             accept_file=False, disabled=busy)
    if question and question.strip():
        st.session_state.pop("edit_turn", None)
        start_answer(active, question.strip(), turns, None)
        st.rerun()


copy_message = st.components.v2.component(
    "amia_copy",
    html='<button type="button">?</button> <span role="status"></span>',
    css="button { cursor: pointer; background: transparent; border: 0; font-size: 1.2rem; }",
    js="""
    export default ({parentElement, data}) => {
        const button = parentElement.querySelector("button");
        const status = parentElement.querySelector("span");
        button.title = data.label;
        button.setAttribute("aria-label", data.label);
        button.onclick = async () => {
            try {
                await navigator.clipboard.writeText(data.text);
                status.textContent = "Tersalin";
            } catch {
                status.textContent = "Tidak dapat menyalin";
            }
        };
    };
    """,
)


def save_answer(active, question, index, answer):
    conversation = st.session_state["conversations"].get(active)
    if conversation is None:
        return
    turns = conversation["turns"]
    if index is None:
        if not turns and conversation["title"] == "Percakapan baru":
            conversation["title"] = question[:40]
        turns.append((question, answer))
        del turns[:-6]
    elif answer.status == "unavailable":
        st.session_state["edit_error"] = answer.text
    else:
        turns[index:] = [(question, answer)]


def start_answer(active, question, history, index):
    request = prepare_request(question, history, uuid.uuid4().hex)
    if isinstance(request, Answer):
        save_answer(active, question, index, request)
        return
    context = multiprocessing.get_context("spawn")
    try:
        receiver, sender = context.Pipe(duplex=False)
    except OSError:
        save_answer(active, question, index, Answer("unavailable", "Jawaban gagal dimulai."))
        return
    process = context.Process(target=answer_in_process, args=(sender, request), daemon=True)
    try:
        process.start()
    except OSError:
        receiver.close()
        save_answer(active, question, index, Answer("unavailable", "Jawaban gagal dimulai."))
        return
    finally:
        sender.close()
    st.session_state["answer_job"] = (active, question, index, process, receiver)


@st.fragment(run_every=0.4)
def show_answer_job():
    active, question, index, process, receiver = st.session_state["answer_job"]
    st.text(question)
    st.caption("Mencari dan memeriksa sumber?")
    stopped = st.button("", icon=":material/stop_circle:", help="Hentikan jawaban", key="stop_answer")
    if not stopped and not receiver.poll() and process.is_alive():
        return
    if stopped:
        if process.is_alive():
            process.terminate()
    else:
        try:
            answer = receiver.recv()
        except EOFError:
            answer = Answer("unavailable", "Pemrosesan jawaban terhenti. Coba lagi.")
        save_answer(active, question, index, answer)
    process.join()
    receiver.close()
    process.close()
    st.session_state.pop("answer_job")
    st.rerun()


def prepare_request(question, history, turn_id):
    key = setting("GROQ_API_KEY")
    model = setting("AMIA_MODEL")
    search_key = setting("TAVILY_API_KEY")
    if str(setting("AMIA_ENABLE_AI", "false")).strip().lower() != "true":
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
    return question, messages, key, model, search_key, turn_id


def main():
    st.set_page_config(page_title="AMIA", layout="wide")
    st.title("AMIA")
    show_health()


if __name__ == "__main__":
    main()
