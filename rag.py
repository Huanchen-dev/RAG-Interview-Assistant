from xml.dom.minidom import Document

from langchain_classic.schema import retriever
from langchain_community.chat_models import ChatTongyi
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda, RunnableWithMessageHistory

from vector_stores import VectorStoreService
from langchain_community.embeddings import DashScopeEmbeddings
import config_data as config
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_models import ChatTongyi

from file_history import get_history


def print_prompt(prompt):
    print("——" * 20)
    print(prompt)
    print("——" * 20)

    return prompt


class RagService(object):
    def __init__(self):
        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model=config.embedding_model_name)
        )

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system",
                 "你是一个基于知识库的问答助手。"
                 "请严格依据下面提供的参考资料回答用户问题。"
                 "\n\n重要规则：\n"
                 "1. 只回答参考资料中明确提到的内容。\n"
                 "2. 如果参考资料里没有提到答案，请直接告诉用户："
                 "\"抱歉，参考资料中没有找到与这个问题相关的内容，无法基于现有知识库回答。\""
                 "3. 不要自己推理、猜测或编造任何参考资料以外的信息。"
                 "\n\n参考资料：\n{context}"),
                ("system", "并且我提供用户的对话历史记录，如下："),
                MessagesPlaceholder("history"),
                ("human", "请回答用户提问：{input}")
            ]
        )

        self.chat_model = ChatTongyi(model=config.chat_model_name)

        self.chain = self.__get_chain()

    def __get_chain(self):
        retriever = self.vector_service.get_retriever()

        def format_document(docs: list[Document]):
            if not docs:
                return "无相关参考资料"

# # formatted_str = ""
#             for doc in docs:
#                 formatted_str += (f"文档片段：{doc.page_content}\n"
#                                   f"文档元数据{doc.metadata}\n\n")

            formatted_str = ""
            for i, doc in enumerate(docs, 1):
                source = doc.metadata.get("source") if doc.metadata else None
                src_info = f"（来源文件：{source}）" if source else "（来源：未知）"
                formatted_str += f"【参考资料 {i}】{src_info}\n{doc.page_content}\n\n"

            return formatted_str

        def format_for_retriever(value: dict) -> str:
            return value["input"]

        def format_for_prompt_template(value):
            # {input, context, history}
            new_value = {}
            new_value["input"] = value["input"]["input"]
            new_value["context"] = value["context"]
            new_value["history"] = value["input"]["history"]
            return new_value

        chain = (
                {
                    "input": RunnablePassthrough(),
                    "context": RunnableLambda(format_for_retriever) | retriever | format_document
                } | RunnableLambda(
            format_for_prompt_template) | self.prompt_template | print_prompt | self.chat_model | StrOutputParser()
        )

        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )

        return conversation_chain

if __name__ == '__main__':
    # session id 配置
    session_config = {
        "configurable": {
            "session_id": "user_001",
        }
    }

    res = RagService().chain.invoke({"input": ""}, session_config)
    print(res)