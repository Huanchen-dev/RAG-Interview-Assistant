from uuid import uuid4

import streamlit as st

from frontend.api_client import (
    get_chat_session_messages,
    get_chat_sessions,
    stream_qa_events,
)


def render_qa_page():
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid4().hex

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    st.sidebar.subheader("会话")
    if st.sidebar.button(
        "新建会话",
        icon=":material/add_comment:",
        use_container_width=True,
    ):
        st.session_state["session_id"] = uuid4().hex
        st.session_state["messages"] = []
        st.rerun()

    current_session_title = "新会话"
    try:
        chat_sessions = get_chat_sessions()
        if not chat_sessions:
            st.sidebar.caption("暂无历史会话")

        for chat_session in chat_sessions:
            session_id = chat_session["session_id"]
            is_current = session_id == st.session_state["session_id"]
            if is_current:
                current_session_title = chat_session["title"]

            selected_session = st.sidebar.button(
                f"{chat_session['title']} · {chat_session['message_count']} 条",
                key=f"chat_session_{session_id}",
                type="primary" if is_current else "tertiary",
                use_container_width=True,
            )
            if selected_session:
                st.session_state["session_id"] = session_id
                st.session_state["messages"] = get_chat_session_messages(session_id)
                st.rerun()
    except RuntimeError as exc:
        st.sidebar.warning(str(exc))

    st.title("智能问答")
    st.caption(
        f"当前会话：{current_session_title} · "
        f"{st.session_state['session_id'][:8]}"
    )
    st.divider()

    if not st.session_state["messages"]:
        st.info("当前会话暂无消息，可在下方输入知识库问题开始问答。")

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("source"):
                st.caption(f"回答来源：{msg['source']}")

    if question := st.chat_input("请输入与知识库资料相关的问题..."):
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        answer = ""
        source = None
        stream_completed = False

        with st.chat_message("assistant"):
            answer_placeholder = st.empty()
            source_placeholder = st.empty()

            try:
                for event in stream_qa_events(
                        question,
                        st.session_state["session_id"]
                ):
                    if event["event"] == "message":
                        answer += event["data"].get("content", "")
                        source = event["data"].get("source", source)
                        answer_placeholder.markdown(answer + "▌")
                    elif event["event"] == "error":
                        raise RuntimeError(
                            event["data"].get("message", "流式问答失败")
                        )
                    elif event["event"] == "done":
                        stream_completed = True

                if not stream_completed:
                    raise RuntimeError("流式连接提前结束，请重新提问")
                answer_placeholder.markdown(answer)
                if source:
                    source_placeholder.caption(f"回答来源：{source}")
            except RuntimeError as exc:
                answer_placeholder.error(str(exc))

        if stream_completed and answer:
            st.session_state["messages"].append({
                "role": "assistant",
                "content": answer,
                "source": source,
            })
