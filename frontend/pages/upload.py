import streamlit as st

from frontend.api_client import get_knowledge_base_stats, upload_knowledge_file


def render_upload_page():
    st.title("知识库管理")
    st.caption("导入并维护智能问答使用的知识库资料")
    st.divider()

    uploader_files = st.file_uploader(
        label="选择资料文件",
        type=["txt", "pdf", "docx", "pptx", "md"],
        accept_multiple_files=True,
    )

    if "upload_history" not in st.session_state:
        st.session_state["upload_history"] = []

    if st.button(
        "导入知识库",
        type="primary",
        icon=":material/upload_file:",
        disabled=not uploader_files,
    ):
        with st.spinner("正在解析文件并写入知识库..."):
            for uploader_file in uploader_files:
                try:
                    response = upload_knowledge_file(
                        uploader_file.name,
                        uploader_file.getvalue(),
                    )
                    result = response["result"]
                    status = "warning" if "【跳过】" in result else "success"
                except RuntimeError as exc:
                    result = str(exc)
                    status = "error"

                st.session_state["upload_history"].append({
                    "file_name": uploader_file.name,
                    "result": result,
                    "status": status,
                })

    st.divider()
    st.subheader("知识库状态")
    try:
        stats = get_knowledge_base_stats()
        parent_column, child_column = st.columns(2)
        parent_column.metric("父块数量", stats["parent_count"])
        child_column.metric("子块数量", stats["child_count"])
    except RuntimeError as exc:
        st.warning(str(exc))

    if st.session_state["upload_history"]:
        st.divider()
        st.subheader(
            f"导入结果 · {len(st.session_state['upload_history'])} 个文件"
        )
        for item in reversed(st.session_state["upload_history"]):
            message = f"{item['file_name']}：{item['result']}"
            if item["status"] == "success":
                st.success(message)
            elif item["status"] == "warning":
                st.warning(message)
            else:
                st.error(message)
