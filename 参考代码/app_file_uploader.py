import time
import streamlit as st
from konwledge_base import KnowledgeBaseService

st.title("知识库更新服务")

# 上传文件功能
uploader_file = st.file_uploader(
    label="请上传相关文件",
    type=['txt'],  # 只允许 txt 文件
    accept_multiple_files=False,  # 一次只能传一个
)

service = KnowledgeBaseService()
if "service" not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()
    # st.session_state去重作用：
    # 第一次打开页面时，"service" 还不在里面，就新建一个存进去。
    # 之后再刷新/操作，就直接用之前存好的那个，不再新建。

if uploader_file is not None:
    # 如果上传文件存在，则展示文件基本信息
    file_name = uploader_file.name
    file_type = uploader_file.type
    file_size = uploader_file.size / 1024
    # 上面三行赋值是为了“重复使用”和“可读性”

    st.subheader(f"文件名：{file_name}")
    st.write(f"格式：{file_type} | 大小：{file_size:.2f} KB")

    # 获取上传文件内容
    file_content = uploader_file.getvalue().decode("utf-8", errors='ignore')
    # getvalue() 把上传文件读成 bytes，再 decode("utf-8") 转成字符串。
    st.subheader("文件内容预览")
    st.text(file_content)  # 展示文件内容，方便用户确认"我传的东西对不对"

    with st.spinner("载入知识库中"):  # 启用一个转圈动画来提升用户体验
        # time.sleep(1)
        result = st.session_state["service"].upload_by_str(file_content, file_name)
        st.write(result)
