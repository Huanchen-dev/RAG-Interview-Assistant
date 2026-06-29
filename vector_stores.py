from pymilvus import MilvusClient, CollectionSchema, DataType
from FlagEmbedding import BGEM3FlagModel
import config_data as config


class VectorStoreService(object):
    def __init__(self):
        # 第一步：连接Milvus Lite
        self.client = MilvusClient(config.persist_directory)

        # 第二步:加载BGE-M3模型
        self.model = BGEM3FlagModel(config.embedding_model_name, use_fp16=True)

        # 第三步:建子块表
        if not self.client.has_collection(config.collection_name_child):
            schema = CollectionSchema(enable_dynamic_field=False)
            schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)
            schema.add_field("text", DataType.VARCHAR, max_length=65535)
            schema.add_field("parent_id", DataType.VARCHAR, max_length=64)
            schema.add_field("source", DataType.VARCHAR, max_length=512)
            self.client.create_collection(
                collection_name=config.collection_name_child,
                schema=schema
            )

        # 建父块表
        if not self.client.has_collection(config.collection_name_parent):
            schema = CollectionSchema(enable_dynamic_field=False)
            schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)
            schema.add_field("text", DataType.VARCHAR, max_length=65535)
            schema.add_field("source", DataType.VARCHAR, max_length=512)
            self.client.create_collection(
                collection_name=config.collection_name_parent,
                schema=schema
            )

    def search(self, query: str, top_k: int = 3):
        # 第1步：用 BGE-M3 把查询文本编码成稠密向量
        output = self.model.encode([query], return_dense=True)
        query_vector = output["dense_vecs"][0].tolist()  # 返回的dense_vecs是numpy数组，需要.tolist()转成Python列表

        # 第2步：用 Milvus 搜索
        results = self.client.search(
            collection_name=config.collection_name_child,
            data=[query_vector],
            limit=top_k,
            output_fields=["text", "parent_id"]  # 搜索结果除了 id 和距离分数，还要额外返回哪些字段
        )

        # 第3步：从命中的子块里收集 parent_id
        parent_ids = list(set([hit["parent_id"] for hit in results[0]]))

        # 第4步：用 parent_id 去父块表查完整文本
        parents = self.client.query(
            collection_name=config.collection_name_parent,
            filter=f'id in {parent_ids}',
            output_fields=["text", "source"]
        )

        # 第5步：整理返回结果——把 docs 从子块文本换成父块文本
        docs = []
        for parent in parents:
            docs.append({
                "text": parent["text"],
                "source": parent["source"]
            })
        return docs

    def insert(self, children, parents):
        child_texts = [c["text"] for c in children]
        # 把每个 child 的 text 编码成稠密向量
        output = self.model.encode(child_texts, return_dense=True)
        child_vector = output["dense_vecs"]
        for i in range(len(children)):
            children[i]["vector"] = child_vector[i].tolist()

        self.client.insert(
            collection_name=config.collection_name_child,
            data=children
        )

        for parent in parents:
            parent["vector"] = [0.0] * 1024

        self.client.insert(
            collection_name=config.collection_name_parent,
            data=parents
        )
