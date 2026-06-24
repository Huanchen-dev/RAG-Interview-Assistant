md5_path = "md5.txt"

# Chroma
collection_name = "rag"
persist_directory = "chroma_db"

# Splitter
chunk_size = 1000  # 每段最多 1000 个字符
chunk_overlap = 100  # 相邻两段重叠 100 个字符，防止一句话刚好被切断导致语义丢失
separators = ["\n\n", "\n", ".", "。", "!", "！", "?", "？", " ", ""]
max_split_char_number = 1000  # 用 Python 内置的 len() 来统计字符数

similarity_threshold = 3  # 检索返回匹配的文档数量

embedding_model_name="text-embedding-v4"
chat_model_name="qwen3-max"

# Session Config
session_config = {
    "configurable": {
        "session_id": "user_001",
    }
}