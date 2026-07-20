import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
CHAT_HISTORY_DIR = PROJECT_ROOT / "chat_history"
LOG_DIR = PROJECT_ROOT / "logs"

project_name = "编程面试知识库助手"
project_subtitle = "基于混合检索的RAG智能问答系统"
project_full_name = f"{project_name}：{project_subtitle}"


def get_bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


md5_path = DATA_DIR / "md5.txt"

# Milvus
collection_name_child = "child"
collection_name_parent = "parent"
persist_directory = PROJECT_ROOT / "milvus_data.db"

# Splitter
parent_chunk_size = 2000  # 每段最多字符限制
parent_chunk_overlap = 200  # 相邻两段重叠字符数量，防止一句话刚好被切断导致语义丢失
parent_separators = ["\n\n", "\n", ".", "。", "!", "！", "?", "？", " ", ""]

child_chunk_size = 200
child_chunk_overlap = 50
child_separators = ["\n\n", "\n", ".", "。", "!", "！", "?", "？", " ", ""]

top_k = 3  # 检索返回匹配的文档数量

embedding_model_name = "BAAI/bge-m3"
chat_model_name = "qwen3-max"

# Session Config
session_config = {
    "configurable": {
        "session_id": "0" * 32,
    }
}

# MySQL 配置
enable_faq = get_bool_env("RAG_ENABLE_FAQ", False)
mysql_host = os.getenv("RAG_MYSQL_HOST", "localhost")
mysql_user = os.getenv("RAG_MYSQL_USER", "root")
mysql_password = os.getenv("RAG_MYSQL_PASSWORD", "")
mysql_database = os.getenv("RAG_MYSQL_DATABASE", "rag_faq")

# Redis 配置
enable_redis_cache = get_bool_env("RAG_ENABLE_REDIS_CACHE", False)
redis_host = os.getenv("RAG_REDIS_HOST", "localhost")
redis_port = int(os.getenv("RAG_REDIS_PORT", "6379"))
redis_db = int(os.getenv("RAG_REDIS_DB", "0"))
