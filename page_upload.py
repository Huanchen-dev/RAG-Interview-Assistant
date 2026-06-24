import time
import streamlit as st
from konwledge_base import KnowledgeBaseService

st.title("知识库更新服务")

# 上传文件功能
uploader_files = st.file_uploader(
    label="请上传相关文件（可选择多个，或分次上传）",
    type=['txt'],  # 只允许 txt 文件
    accept_multiple_files=True,  # 一次可传多个
)

if "service" not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()
    # st.session_state去重作用：
    # 第一次打开页面时，"service" 还不在里面，就新建一个存进去。
    # 之后再刷新/操作，就直接用之前存好的那个，不再新建。

if "upload_history" not in st.session_state:
    st.session_state["upload_history"] = []  # 记录每次上传的结果

if uploader_files:
    # 如果上传文件存在，则展示文件基本信息
    for uploader_file in uploader_files:
        file_name = uploader_file.name
        file_type = uploader_file.type
        file_size = uploader_file.size / 1024
        # 上面三行赋值是为了"重复使用"和"可读性"

        st.subheader(f"文件名：{file_name}")
        st.write(f"格式：{file_type} | 大小：{file_size:.2f} KB")

        # 获取上传文件内容
        file_content = uploader_file.getvalue().decode("utf-8", errors='ignore')
        # getvalue() 把上传文件读成 bytes，再 decode("utf-8") 转成字符串。
        with st.expander(f"文件内容预览（{len(file_content)} 字）"):
            st.text(file_content)  # 展示文件内容，方便用户确认"我传的东西对不对"

        with st.spinner("载入知识库中"):  # 启用一个转圈动画来提升用户体验
            # time.sleep(1)
            result = st.session_state["service"].upload_by_str(file_content, file_name)
            st.write(result)

        st.session_state["upload_history"].append({
            "file_name": file_name,
            "result": result,
        })

# 显示上传历史
if st.session_state["upload_history"]:
    st.divider()
    st.subheader(f"本次会话上传记录（共 {len(st.session_state['upload_history'])} 个文件）")
    for i, item in enumerate(st.session_state["upload_history"], 1):
        st.write(f"{i}. `{item['file_name']}` —— {item['result']}")

# 显示知识库内容
st.divider()
st.subheader("知识库内容查看")
with st.expander("点击查看向量库里当前所有内容"):
    try:
        kb_service = st.session_state["service"]
        collection = kb_service.chroma._collection
        count = collection.count()
        st.write(f"向量库中共有 {count} 条数据")

        if count > 0:
            result = collection.get(include=["metadatas", "documents"])
            sources = {}
            for m in result["metadatas"]:
                if m and m.get("source"):
                    src = m["source"]
                    sources[src] = sources.get(src, 0) + 1
                else:
                    sources["（未知文件）"] = sources.get("（未知文件）", 0) + 1

            st.write("按来源文件统计：")
            for src, cnt in sources.items():
                st.write(f"- {src}：{cnt} 条")

            st.write("---")
            st.write("所有内容详情：")
            for i, (doc, meta) in enumerate(zip(result["documents"], result["metadatas"]), 1):
                source = meta.get("source") if meta else None
                src_label = f"来源：{source}" if source else "来源：未知"
                with st.expander(f"第 {i} 条 —— {src_label}（{len(doc)} 字）"):
                    st.text(doc)
    except Exception as e:
        st.warning(f"读取向量库时出错：{e}")