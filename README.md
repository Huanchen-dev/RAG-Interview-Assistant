# 编程面试八股文助手

基于 **RAG（检索增强生成）** 技术的智能问答助手，使用 Streamlit 构建界面。

## 功能

-  **知识库上传**：上传 txt 文件，内容会被切分并存入向量数据库
-  **智能客服**：基于你上传的知识库资料进行问答，答案会标注来源文件

## 技术栈

- **前端/界面**：Streamlit
- **向量数据库**：Chroma（`chroma_db/`）
- **大模型**：阿里云 百炼（qwen3-max）
- **向量模型**：DashScope Embeddings（text-embedding-v4）

## 目录结构

```
├── app.py              # 主入口（侧边栏切换页面）
├── page_upload.py      # 文件上传页面
├── page_qa.py          # 智能客服页面
├── konwledge_base.py   # 知识库服务（文件上传→向量库）
├── rag.py              # RAG 核心（检索 + 生成）
├── vector_stores.py    # 向量数据库封装
├── config_data.py      # 全局配置（模型名、路径等）
├── file_history.py     # 聊天历史存储
├── data/               # 示例 txt 文件（可选，自行上传）
├── chroma_db/          # 向量数据库（运行时生成，.gitignore 不提交）
├── chat_history/       # 对话记录（运行时生成，.gitignore 不提交）
└── md5.txt             # 内容去重记录（运行时生成，.gitignore 不提交）
```

## 安装与运行

```bash
# 安装依赖
pip install streamlit langchain-chroma langchain-community dashscope chromadb

# 启动
streamlit run app.py
```

浏览器打开 `http://localhost:8501`：

1. 左侧选「知识库上传」→ 上传你的 txt 文件
2. 左侧选「智能客服」→ 向 AI 提问，它会基于上传的资料回答

## 首次使用说明

- `chroma_db/`、`chat_history/`、`md5.txt` 在首次运行时自动生成
- 这些是运行时数据，不会提交到代码仓库（已在 `.gitignore` 中排除）