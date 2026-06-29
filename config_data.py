md5_path = "md5.txt"

# Milvus
collection_name_child = "child"
collection_name_parent = "parent"
persist_directory = "milvus_data.db"

# Splitter
parent_chunk_size = 2000  # 每段最多字符限制
parent_chunk_overlap = 200  # 相邻两段重叠字符数量，防止一句话刚好被切断导致语义丢失
parent_separators = ["\n\n", "\n", ".", "。", "!", "！", "?", "？", " ", ""]

child_chunk_size = 200
child_chunk_overlap = 50
child_separators = ["\n\n", "\n", ".", "。", "!", "！", "?", "？", " ", ""]

max_split_char_number = 1000  # 用 Python 内置的 len() 来统计字符数

similarity_threshold = 3  # 检索返回匹配的文档数量

embedding_model_name = "BAAI/bge-m3"
chat_model_name = "qwen3-max"

# Session Config
session_config = {
    "configurable": {
        "session_id": "user_001",
    }
}
