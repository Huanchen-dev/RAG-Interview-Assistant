import streamlit as st

st.set_page_config(page_title="编程面试八股文助手", page_icon="🎯", layout="wide")

choice = st.sidebar.radio("🧭 选择功能", ["首页", "智能客服", "知识库上传"])

if choice == "智能客服":
    exec(open("page_qa.py", encoding="utf-8").read())
elif choice == "知识库上传":
    exec(open("page_upload.py", encoding="utf-8").read())
else:
    st.title("🎯 编程面试八股文助手")
    st.divider()
    st.markdown("""
    ### 👋 欢迎使用！

    这是一个基于 **RAG（检索增强生成）** 技术的智能问答助手。

    ---

    ### 📖 使用步骤

    1. **📤 先去「知识库上传」** —— 上传你的知识点 txt 文件
    2. **💬 再去「智能客服」** —— 基于你上传的资料进行问答

    ---

    👈 在左侧侧边栏点击功能进入。
    """)