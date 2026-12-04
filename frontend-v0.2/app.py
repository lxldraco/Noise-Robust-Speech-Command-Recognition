"""Serve the standalone Speech Commands UI preview."""

from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Speech Command Recognition | UI v0.2",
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
speech_ui(key="speech-commands-ui-v02")
