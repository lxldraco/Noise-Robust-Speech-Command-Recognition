"""Serve the Speech Commands interface and its Streamlit event bridge."""

from pathlib import Path

import streamlit as st

from speech_backend import SpeechBackend, SpeechSession

ASSETS = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Speech Command Recognition | v0.2",
    page_icon="🎙️",
    layout="wide",
)

# Let the component own the responsive layout and keep Streamlit's toolbar available.
st.html(
    """
    <style>
    [data-testid="stMain"] { background: #f0f0f5; }
    [data-testid="stMainBlockContainer"] {
        width: 100%; max-width: none; padding: 3.75rem 0 0;
    }
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
        gap: 0;
    }
    </style>
    """
)

speech_ui = st.components.v2.component(
    "speech_commands_ui_v02",
    html=(ASSETS / "index.html").read_text(encoding="utf-8"),
    css=(ASSETS / "style.css").read_text(encoding="utf-8"),
    js=(ASSETS / "app.js").read_text(encoding="utf-8"),
)
COMPONENT_KEY = "speech-commands-live-v02"
SESSION_KEY = "speech-inference-session"


@st.cache_resource
def load_backend() -> SpeechBackend:
    return SpeechBackend()


if SESSION_KEY not in st.session_state:
    st.session_state[SESSION_KEY] = SpeechSession()


def on_analyze() -> None:
    session = st.session_state[SESSION_KEY]
    request = st.session_state[COMPONENT_KEY].analyze
    session.handle(request, load_backend)


speech_ui(
    key=COMPONENT_KEY,
    data={"response": st.session_state[SESSION_KEY].response},
    on_analyze_change=on_analyze,
)
