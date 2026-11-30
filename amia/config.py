import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Penyebab Kematian di Indonesia yang Dilaporkan - Clean.csv"


def load_local_environment():
    load_dotenv(ROOT / '.env', override=False)


def setting(name, default=""):
    if name in os.environ:
        return os.environ[name]
    try:
        return st.secrets.get(name, default)
    except StreamlitSecretNotFoundError:
        return default


def is_portfolio():
    return setting("AMIA_PROFILE", "portfolio") != "local"
