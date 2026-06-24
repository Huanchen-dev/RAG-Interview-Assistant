from langchain_chroma import Chroma
import config_data


class VectorStoreService(object):
    def __init__(self, embedding):
        self.embedding = embedding
        self.vector_store = Chroma(
            embedding_function=self.embedding,  # 调用同样的模型来让用户的问题向量化
            collection_name=config_data.collection_name,  # "rag"
            persist_directory=config_data.persist_directory,  # "chroma_db"
        )

    def get_retriever(self):
        return self.vector_store.as_retriever(
            # .as_retriever是LangChain 的约定接口
            # 把"向量库"变成"能被 Chain 调用的检索组件
            search_kwargs={"k": config_data.similarity_threshold}
            # 每次检索只返回最相关的结果
        )
