import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda

from backend.core import config
from backend.repositories.chat_history import get_history
from backend.services.rag_service import RagService


SESSION_ID = "1" * 32


class FakeCache:
    def __init__(self, result=None):
        self.result = result

    def get(self, question, session_id=None):
        return self.result

    def set(self, *args, **kwargs):
        return None


class FakeFaqService:
    def __init__(self, result=None):
        self.result = result

    def search(self, question):
        return self.result


class RagServiceHistoryTest(unittest.TestCase):
    def setUp(self):
        self.service = RagService.__new__(RagService)

    def test_retrieval_history_keeps_recent_three_turns(self):
        history = []
        for index in range(4):
            history.extend([
                HumanMessage(content=f"问题{index}"),
                AIMessage(content=f"回答{index}"),
            ])

        formatted = self.service._format_history_for_retrieval(history)

        self.assertNotIn("问题0", formatted)
        self.assertNotIn("回答0", formatted)
        self.assertIn("用户：问题1", formatted)
        self.assertIn("助手：回答3", formatted)

    def test_retrieve_docs_passes_history_to_hyde(self):
        history = [HumanMessage(content="BGE-M3是什么？")]
        captured = {}

        def fake_hyde(query, history=None):
            captured["query"] = query
            captured["history"] = history
            return "改写后的检索文本"

        class FakeVectorRepository:
            def search(self, query, top_k):
                captured["rewritten"] = query
                captured["top_k"] = top_k
                return []

        self.service.hyde_rewrite = fake_hyde
        self.service.vector_repository = FakeVectorRepository()

        self.service.retrieve_docs(
            "它有什么优点？",
            top_k=2,
            history=history,
        )

        self.assertEqual(captured["query"], "它有什么优点？")
        self.assertEqual(captured["history"], history)
        self.assertEqual(captured["rewritten"], "改写后的检索文本")
        self.assertEqual(captured["top_k"], 2)

    def test_conversation_chain_passes_loaded_history_to_retrieval(self):
        history_store = InMemoryChatMessageHistory()
        history_store.add_messages([
            HumanMessage(content="BGE-M3是什么？"),
            AIMessage(content="它是一种嵌入模型。"),
        ])
        captured = {}

        def fake_retrieve_docs(query, top_k=None, history=None):
            captured["query"] = query
            captured["history"] = [
                message.content for message in history
            ]
            return [{"text": "参考资料", "source": "test.md"}]

        self.service.retrieve_docs = fake_retrieve_docs
        self.service.prompt_template = ChatPromptTemplate.from_messages([
            MessagesPlaceholder("history"),
            ("human", "{input}\n{context}"),
        ])
        self.service.chat_model = RunnableLambda(
            lambda prompt: AIMessage(content="模型答案")
        )

        with patch(
            "backend.services.rag_service.get_history",
            return_value=history_store,
        ):
            chain = self.service._build_chain()
            result = chain.invoke(
                {"input": "它有什么优点？"},
                {"configurable": {"session_id": SESSION_ID}},
            )

        self.assertEqual(result, "模型答案")
        self.assertEqual(captured["query"], "它有什么优点？")
        self.assertEqual(
            captured["history"],
            ["BGE-M3是什么？", "它是一种嵌入模型。"],
        )

    def test_cache_stream_hit_is_saved_to_history(self):
        self.service.cache = FakeCache({
            "answer": "缓存答案",
            "source": "RAG",
        })
        self.service.faq_service = None

        with tempfile.TemporaryDirectory() as temp_dir, patch.object(
            config,
            "CHAT_HISTORY_DIR",
            Path(temp_dir),
        ):
            chunks = list(self.service.stream("重复问题", SESSION_ID))
            stored_messages = get_history(SESSION_ID).messages

        self.assertEqual(
            chunks,
            [{"content": "缓存答案", "source": "Redis缓存"}],
        )
        self.assertEqual(
            [message.content for message in stored_messages],
            ["重复问题", "缓存答案"],
        )

    def test_faq_stream_hit_is_saved_to_history(self):
        history = InMemoryChatMessageHistory()
        self.service.cache = None
        self.service.faq_service = FakeFaqService({
            "answer": "FAQ答案",
            "source": "FAQ",
        })

        with patch(
            "backend.services.rag_service.get_history",
            return_value=history,
        ):
            chunks = list(self.service.stream("常见问题", SESSION_ID))

        self.assertEqual(
            chunks,
            [{"content": "FAQ答案", "source": "FAQ"}],
        )
        self.assertEqual(
            [message.content for message in history.messages],
            ["常见问题", "FAQ答案"],
        )


if __name__ == "__main__":
    unittest.main()
