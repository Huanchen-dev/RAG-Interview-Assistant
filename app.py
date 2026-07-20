import streamlit as st

from backend.core import config
from frontend.api_client import get_api_health


st.set_page_config(
    page_title=config.project_full_name,
    page_icon="🎯",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1080px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] hr {
        margin: 0.75rem 0;
    }

    [data-testid="stMetric"] {
        border: 1px solid #d8dee8;
        border-radius: 6px;
        padding: 0.75rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title(config.project_name)
st.sidebar.caption(config.project_subtitle)

st.sidebar.subheader("功能导航")
choice = st.sidebar.radio(
    "功能导航",
    ["智能问答", "知识库管理"],
    label_visibility="collapsed",
)
st.sidebar.divider()

if choice == "智能问答":
    from frontend.pages.qa import render_qa_page
    render_qa_page()
else:
    from frontend.pages.upload import render_upload_page
    render_upload_page()

st.sidebar.divider()
st.sidebar.subheader("系统状态")
try:
    if get_api_health():
        st.sidebar.success("API 服务正常")
    else:
        st.sidebar.warning("API 服务状态异常")
except RuntimeError as exc:
    st.sidebar.error(str(exc))
