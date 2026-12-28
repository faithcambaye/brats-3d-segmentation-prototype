import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st

st.set_page_config(page_title="3D Brain Tumor Segmentation Prototype", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
.stApp, .stApp p, .stApp label, .stApp h1, .stApp button, .stApp input {
    font-family: 'IBM Plex Sans', system-ui, sans-serif; }
.stApp { background: #07090d; color: #d7dee7; }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] { background: #0c1016; border-right: 1px solid #1d2633; }
.stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp label p { color: #d7dee7; }
.block-container { padding-top: 2.5rem; max-width: 1500px; }
.stApp button { background: #0e131a; border-color: #1d2633; color: #d7dee7; }
.stApp button[kind="primary"], .stApp [data-testid="stBaseButton-primary"] {
    background: #2fb4ff; border-color: #2fb4ff; width: 100%; padding: .7rem; }
.stApp button[kind="primary"] p, .stApp [data-testid="stBaseButton-primary"] p {
    color: #07090d; font-weight: 600; }
[data-testid="stExpander"] { border-color: #1d2633; }
.title { font-size: 1.6rem; font-weight: 600; }
.muted { color: #8b98a8; font-size: .9rem; }
.intro { max-width: 640px; margin: 1rem auto; line-height: 1.6; }
.card { background: #0e131a; border: 1px solid #1d2633; border-left: 3px solid;
        border-radius: 6px; padding: .7rem .9rem; margin-bottom: .6rem; }
.card span { color: #8b98a8; font-size: .85rem; }
.card b { display: block; font-weight: 500; font-size: 1.4rem; }
.view { border-bottom: 1px solid #1d2633; padding-bottom: .25rem; }
.view span { color: #8b98a8; font-size: .85rem; margin-left: .5rem; }
[data-testid="stImage"] img { border: 1px solid #1d2633; border-radius: 4px; background: #000; }
</style>
""", unsafe_allow_html=True)

MODALITIES = ["T1", "T1ce", "T2", "FLAIR"]
MODALITY_LABELS = {
    "T1": "T1 (basic structure)",
    "T1ce": "T1ce (highlights active edge)",
    "T2": "T2 (highlights fluid)",
    "FLAIR": "FLAIR (highlights swelling)",
}