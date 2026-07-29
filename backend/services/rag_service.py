from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough,
    RunnableWithMessageHistory,
)

from backend.core import config
from backend.core.logger import get_logger
from backend.repositories.chat_history import get_history
from backend.repositories.vector_store import VectorStoreRepository

logger = get_logger(__name__)


class RagService:
    def __init__(self):
        self.vector_repository = VectorStoreRepository()
        self.faq_service = self._init_faq_service()
        self.cache = self._init_cache()
        logger.info("RAGService 初始化完成")

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system",
                "你是编程面试知识库助手，请根据提供的参考资料回答用户问题。"
                "\n\n回答规则：\n"
                "1. 回答中的事实和结论必须能够从参考资料中获得支持。\n"
                "2. 可以对参考资料进行总结、整理、对比和通俗解释，"
                "但不要补充资料无法支持的事实。\n"
                "3. 如果参考资料只能回答部分问题，先回答能够确认的部分，"
                "再说明其余部分缺少资料支持。\n"
                "4. 如果参考资料与问题无关，请明确说明当前知识库中没有找到相关内容。\n"
                "5. 可以结合历史消息理解用户的指代和追问，"
                "但回答事实仍以本轮参考资料为准。"
                "\n\n参考资料：\n{context}"),
                MessagesPlaceholder("history"),
                ("human", "请回答用户提问：{input}")
            ]
        )

        self.chat_model = ChatTongyi(
            model=config.chat_model_name,
            streaming=True,
        )

        self.chain = self._build_chain()

    def _init_faq_service(self):
        if not config.enable_faq:
            logger.info("FAQ/MySQL 增强未启用，跳过初始化")
            return None
        try:
            from backend.services.faq_service import FAQService

            return FAQService(
                host=config.mysql_host,
                user=config.mysql_user,
                password=config.mysql_password,
                database=config.mysql_database,
            )
        except Exception as exc:
            logger.warning("FAQ/MySQL 初始化失败，已降级为仅使用 RAG: %s", exc)
            return None

    def _init_cache(self):
        if not config.enable_redis_cache:
            logger.info("Redis 缓存增强未启用，跳过初始化")
            return None
        try:
            from backend.repositories.redis_cache import RedisCache

            cache = RedisCache(
                host=config.redis_host,
                port=config.redis_port,
                db=config.redis_db,
            )
            cache.client.ping()
            return cache
        except Exception as exc:
            logger.warning("Redis 初始化失败，已降级为无缓存模式: %s", exc)
            return None

    def _format_history_for_retrieval(
        self,
        history: list[BaseMessage] | None,
    ) -> str:
        """提取最近三轮对话，帮助 HyDE 理解当前问题中的指代。"""
        if not history:
            return "无"

        lines = []
        for message in history[-6:]:
            content = str(message.content).strip()
            if not content:
                continue
            role = "用户" if message.type == "human" else "助手"
            lines.append(f"{role}：{content}")
        return "\n".join(lines) or "无"

    def hyde_rewrite(
        self,
        query: str,
        history: list[BaseMessage] | None = None,
    ) -> str:
        """HyDE: 结合近期对话生成假设回答，再用假设回答做检索。"""
        hyde_prompt = ChatPromptTemplate.from_template(
            "请结合对话历史理解当前问题中的指代，并为当前问题生成一段"
            "简短的假设答案，用于知识库检索。\n"
            "如果没有历史或历史无关，只回答当前问题；如果不确定，"
            "给出你认为最可能的回答。\n\n"
            "对话历史：\n{history}\n\n"
            "当前问题：{query}\n\n"
            "假设答案："
        )
        chain = hyde_prompt | self.chat_model | StrOutputParser()
        return chain.invoke({
            "history": self._format_history_for_retrieval(history),
            "query": query,
        })

    def retrieve_docs(
        self,
        query: str,
        top_k: int | None = None,
        history: list[BaseMessage] | None = None,
    ) -> list:
        rewritten = self.hyde_rewrite(query, history=history)
        return self.vector_repository.search(
            rewritten,
            top_k=top_k or config.top_k,
        )

    def format_docs(self, docs: list) -> str:
        """把 search 返回的字典列表格式化成 prompt 里的参考资料文本。"""
        if not docs:
            return "无相关参考资料"
        formatted = ""
        for i, doc in enumerate(docs, 1):
            source = doc.get("source", "未知")
            formatted += f"【参考资料 {i}】（来源文件：{source}）\n{doc['text']}\n\n"
        return formatted

    def _build_chain(self):

        def retrieve(value: dict) -> str:
            query = value["input"]
            docs = self.retrieve_docs(
                query,
                history=value.get("history", []),
            )
            return self.format_docs(docs)

        def format_for_prompt(value: dict) -> dict:
            # {input, context, history}
            return {
                "input": value["input"]["input"],
                "context": value["context"],
                "history": value["input"]["history"]
            }

        chain = (
                {
                    "input": RunnablePassthrough(),
                    "context": RunnableLambda(retrieve)
                }
                | RunnableLambda(format_for_prompt)
                | self.prompt_template
                | self.chat_model
                | StrOutputParser()
        )

        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )

        return conversation_chain

    def _build_session_config(self, session_id: str | None = None) -> dict:
        if session_id is None:
            return config.session_config
        return {
            "configurable": {
                "session_id": session_id,
            }
        }

    def _save_history_turn(
        self,
        question: str,
        answer: str,
        session_id: str | None,
    ) -> None:
        """为没有经过 conversation_chain 的快速返回路径补写会话历史。"""
        session_config = self._build_session_config(session_id)
        history_session_id = session_config["configurable"]["session_id"]
        get_history(history_session_id).add_messages([
            HumanMessage(content=question),
            AIMessage(content=answer),
        ])

    def ask(self, question: str, session_id: str | None = None) -> dict:
        """
        问答入口：Redis → FAQ → RAG 三层查询。
        Redis/FAQ 是可选增强，启动失败时自动降级到主 RAG 链路。
        """
        logger.info("收到问题: %s", question[:50])

        # 第1层：查 Redis 缓存
        if self.cache:
            cached = self.cache.get(question, session_id=session_id)
            if cached:
                cached["source"] = "Redis缓存"
                self._save_history_turn(
                    question,
                    cached["answer"],
                    session_id,
                )
                return cached

        # 第2层：查 MySQL FAQ
        if self.faq_service:
            faq_result = self.faq_service.search(question)
            if faq_result:
                if self.cache:
                    self.cache.set(
                        question,
                        faq_result["answer"],
                        source="FAQ",
                        expire=3600,
                        session_id=session_id,
                    )
                self._save_history_turn(
                    question,
                    faq_result["answer"],
                    session_id,
                )
                return faq_result

        # 第3层：走 RAG
        answer = self.chain.invoke(
            {"input": question},
            self._build_session_config(session_id),
        )
        logger.info("RAG 生成答案完成")

        if self.cache:
            self.cache.set(
                question,
                answer,
                source="RAG",
                expire=1800,
                session_id=session_id,
            )

        return {"answer": answer, "source": "RAG"}

    def stream(self, question: str, session_id: str | None = None):
        """
        流式问答入口：Redis/FAQ 命中时返回完整答案，RAG 逐块生成。
        每次产出包含 content 和 source，交给接口层包装成 SSE 事件。
        """
        logger.info("收到流式问题: %s", question[:50])

        if self.cache:
            cached = self.cache.get(question, session_id=session_id)
            if cached:
                self._save_history_turn(
                    question,
                    cached["answer"],
                    session_id,
                )
                yield {"content": cached["answer"], "source": "Redis缓存"}
                return

        if self.faq_service:
            faq_result = self.faq_service.search(question)
            if faq_result:
                if self.cache:
                    self.cache.set(
                        question,
                        faq_result["answer"],
                        source="FAQ",
                        expire=3600,
                        session_id=session_id,
                    )
                self._save_history_turn(
                    question,
                    faq_result["answer"],
                    session_id,
                )
                yield {"content": faq_result["answer"], "source": "FAQ"}
                return

        answer_chunks = []
        for chunk in self.chain.stream(
            {"input": question},
            self._build_session_config(session_id),
        ):
            if not chunk:
                continue
            answer_chunks.append(chunk)
            yield {"content": chunk, "source": "RAG"}

        if self.cache and answer_chunks:
            self.cache.set(
                question,
                "".join(answer_chunks),
                source="RAG",
                expire=1800,
                session_id=session_id,
            )
        logger.info("RAG 流式生成完成")

    def ask_for_eval(self, question: str) -> dict:
        """
        RAGAS 评估入口：只走 RAG 主链路，并返回本次检索到的上下文。
        """
        docs = self.retrieve_docs(question)
        context = self.format_docs(docs)

        evaluation_chain = (
            self.prompt_template
            | self.chat_model
            | StrOutputParser()
        )
        response = evaluation_chain.invoke({
            "input": question,
            "context": context,
            "history": []
        })

        return {
            "user_input": question,
            "response": response,
            "retrieved_contexts": [doc["text"] for doc in docs],
        }
