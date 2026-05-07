from pathlib import Path
from urllib.parse import quote

import streamlit as st


APP_DIR = Path(__file__).resolve().parent
HTML_PATH = APP_DIR / "index.html"


st.set_page_config(
    page_title="图像特征检测与匹配",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def load_demo_html() -> str:
    if not HTML_PATH.exists():
        st.error("未找到 index.html，请确认部署仓库中包含该文件。")
        st.stop()
    return HTML_PATH.read_text(encoding="utf-8")


html_src = "data:text/html;charset=utf-8," + quote(load_demo_html())
st.iframe(html_src, height=980)
