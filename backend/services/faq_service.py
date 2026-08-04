import pymysql
from backend.core.logger import get_logger

logger = get_logger(__name__)

class FAQService:
    def __init__(self, host="localhost", user="root", password="", database="rag_faq"):
        # 连接 MySQL
        self.conn = pymysql.connect(
            host=host, user=user, password=password, database=database,
            charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor,
            autocommit=True,  # 每次查询读取最新 FAQ，避免长连接停留在旧事务视图
        )
        logger.info("MySQL FAQ 连接成功: %s", database)
        self._create_table()  # 初始化表结构

    def _create_table(self):
        """如果表不存在则创建（幂等操作，每次启动都执行也没问题）"""
        with self.conn.cursor() as cursor:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS faq (
                    id INT PRIMARY KEY AUTO_INCREMENT,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    category VARCHAR(50),        -- 分类：Python/网络/数据库
                    hit_count INT DEFAULT 0,     -- 被问次数，用于统计热度
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
        self.conn.commit()

    def add(self, question: str, answer: str, category: str = "通用") -> int:
        """添加 FAQ，返回新插入的 id"""
        with self.conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO faq (question, answer, category) VALUES (%s, %s, %s)",
                (question, answer, category)
            )
        self.conn.commit()
        logger.info("FAQ 添加成功: %s", question[:30])
        return cursor.lastrowid

    def search(self, question: str) -> dict:
        """
        根据问题精确搜索 FAQ
        返回 {"answer": ..., "source": "FAQ"} 或 None
        """
        with self.conn.cursor() as cursor:
            cursor.execute("SELECT * FROM faq WHERE question = %s", (question,))
            result = cursor.fetchone()

        if result:
            # 命中次数 +1
            with self.conn.cursor() as cursor:
                cursor.execute(
                    "UPDATE faq SET hit_count = hit_count + 1 WHERE id = %s",
                    (result["id"],)
                )
            self.conn.commit()
            logger.info("FAQ 命中: %s (命中次数: %d)", question[:30], result["hit_count"])
            return {"answer": result["answer"], "source": "FAQ"}
        return None

    def list_all(self) -> list:
        """列出所有 FAQ，按热度排序"""
        with self.conn.cursor() as cursor:
            cursor.execute("SELECT * FROM faq ORDER BY hit_count DESC")
            return cursor.fetchall()

    def close(self):
        self.conn.close()
