import hashlib
import json

import redis

from backend.core.logger import get_logger

logger = get_logger(__name__)


class RedisCache:
    def __init__(self, host="localhost", port=6379, db=0):
        # decode_responses=True 让返回 str 而不是 bytes
        self.client = redis.Redis(host=host, port=port, db=db, decode_responses=True)
        logger.info("Redis 连接成功: %s:%d", host, port)

    def _make_key(self, question: str, session_id: str | None = None) -> str:
        """
        生成带会话作用域的缓存 key。

        问答结果可能依赖历史消息，因此不同会话不能共用同一条缓存。
        """
        normalized_question = question.strip().lower()
        question_md5 = hashlib.md5(normalized_question.encode()).hexdigest()
        session_scope = session_id or "default"
        return f"qa:{session_scope}:{question_md5}"

    def get(self, question: str, session_id: str | None = None) -> dict | None:
        """获取缓存，返回 {"answer": ..., "source": ...} 或 None"""
        key = self._make_key(question, session_id)
        cached = self.client.get(key)
        if cached:
            logger.info("Redis 缓存命中: %s", question[:30])
            return json.loads(cached)  # 字符串转字典
        return None

    def set(
        self,
        question: str,
        answer: str,
        source: str = "RAG",
        expire: int = 3600,
        session_id: str | None = None,
    ) -> None:
        """
        设置缓存
        expire: 过期时间（秒），默认 1 小时
        """
        key = self._make_key(question, session_id)
        data = {"answer": answer, "source": source}
        self.client.set(key, json.dumps(data), ex=expire)  # ex 是过期时间参数
        logger.info("Redis 缓存设置: %s (过期: %d秒)", question[:30], expire)

    def clear(self):
        """清空当前 db 的所有缓存（调试时用）"""
        self.client.flushdb()
        logger.info("Redis 缓存已清空")
