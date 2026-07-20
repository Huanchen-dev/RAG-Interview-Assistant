import os
from threading import Lock

from FlagEmbedding import BGEM3FlagModel
from pymilvus import CollectionSchema, DataType, FieldSchema, MilvusClient

from backend.core import config
from backend.core.logger import get_logger

logger = get_logger(__name__)

EMBEDDING_BATCH_SIZE = 8

# 定义RRF函数
def reciprocal_rank_fusion(dense_ids: list, sparse_ids: list, k: int = 60) -> list:
    """RRF 合并两路搜索结果的排名，返回去重后的 id 列表（按 RRF 分数降序）"""
    scores = {}
    for rank, doc_id in enumerate(dense_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank)
    for rank, doc_id in enumerate(sparse_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank)
    # 按分数降序排列，只返回 id 列表
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


class VectorStoreRepository:
    def __init__(self):
        # 第一步：连接Milvus Lite
        self.client = MilvusClient(os.fspath(config.persist_directory))

        # FastAPI 启动时先不加载重模型，第一次检索或入库时再加载。
        self.model: BGEM3FlagModel | None = None
        self._model_lock = Lock()
        self._encode_lock = Lock()

        # 建子块表
        if not self.client.has_collection(config.collection_name_child):
            child_fields = [
                FieldSchema("id", DataType.VARCHAR, is_primary=True, max_length=64),
                FieldSchema("dense_vector", DataType.FLOAT_VECTOR, dim=1024),
                FieldSchema("sparse_vector", DataType.SPARSE_FLOAT_VECTOR),
                FieldSchema("text", DataType.VARCHAR, max_length=65535),
                FieldSchema("parent_id", DataType.VARCHAR, max_length=64),
                FieldSchema("source", DataType.VARCHAR, max_length=512),
            ]
            child_schema = CollectionSchema(fields=child_fields, enable_dynamic_field=False)
            self.client.create_collection(
                collection_name=config.collection_name_child,
                schema=child_schema
            )

        # 建父块表
        if not self.client.has_collection(config.collection_name_parent):
            parent_fields = [
                FieldSchema("id", DataType.VARCHAR, is_primary=True, max_length=64),
                FieldSchema("dense_vector", DataType.FLOAT_VECTOR, dim=1024),
                FieldSchema("text", DataType.VARCHAR, max_length=65535),
                FieldSchema("source", DataType.VARCHAR, max_length=512),
            ]
            parent_schema = CollectionSchema(fields=parent_fields, enable_dynamic_field=False)
            self.client.create_collection(
                collection_name=config.collection_name_parent,
                schema=parent_schema
            )

    def _get_model(self) -> BGEM3FlagModel:
        """首次使用时加载 BGE-M3，后续复用同一个模型实例。"""
        if self.model is not None:
            return self.model

        # 两个请求可能同时第一次使用模型；锁保证只会创建一个实例。
        with self._model_lock:
            if self.model is not None:
                return self.model

            logger.info("首次使用向量能力，开始加载 BGE-M3")
            try:
                from modelscope import snapshot_download

                model_dir = snapshot_download(config.embedding_model_name)
                self.model = BGEM3FlagModel(
                    model_dir,
                    use_fp16=True,
                    batch_size=EMBEDDING_BATCH_SIZE,
                )
            except RuntimeError as exc:
                logger.exception("BGE-M3 加载失败")
                message = str(exc).lower()
                if "not enough memory" in message or "out of memory" in message:
                    raise RuntimeError(
                        "BGE-M3 加载失败：当前可用内存不足。"
                        "请关闭占用内存较高的程序后重新发起检索或导入。"
                    ) from exc
                raise

            logger.info("BGE-M3 加载完成，后续请求将复用当前实例")
            return self.model

    def _encode(self, texts: list[str]) -> dict:
        """复用懒加载模型，并限制同一时刻只执行一次向量编码。"""
        model = self._get_model()
        with self._encode_lock:
            return model.encode(
                texts,
                return_dense=True,
                return_sparse=True,
            )

    def search(self, query: str, top_k: int = 3):
        # 第一步：用 BGE-M3 把查询文本编码成稠密向量
        output = self._encode([query])
        dense_vector = output["dense_vecs"][0].tolist()  # 返回的dense_vecs是numpy数组，需要.tolist()转成Python列表
        sparse_vector = output["lexical_weights"][0]  # BGE-M3 返回的稀疏向量键名是 "lexical_weights"

        # 第二步:稠密搜索
        dense_results = self.client.search(
            collection_name=config.collection_name_child,
            data=[dense_vector],
            limit=10,
            output_fields=["text", "parent_id"],  # 搜索结果除了 id 和距离分数，还要额外返回哪些字段
            anns_field="dense_vector"  # 规则：指定搜哪个向量字段
        )

        # 第三步：稀疏搜索
        sparse_results = self.client.search(
            collection_name=config.collection_name_child,
            data=[sparse_vector],
            limit=10,
            output_fields=["text", "parent_id"],
            anns_field="sparse_vector"
        )

        # 第四步：提取两路的 id 列表，用 RRF 合并
        dense_ids = [hit["id"] for hit in dense_results[0]]
        sparse_ids = [hit["id"] for hit in sparse_results[0]]
        fused_ids = reciprocal_rank_fusion(dense_ids, sparse_ids)

        # 第五步：用合并后的 id 去子块表查出完整数据（包括 parent_id）
        fused_top = fused_ids[:top_k]  # 取前 top_k 个
        if not fused_top:
            return []

        children = self.client.query(
            collection_name=config.collection_name_child,
            filter=f'id in {fused_top}',
            output_fields=["id", "text", "parent_id", "source"]
        )

        # Milvus 的 query 不保证返回顺序，先恢复 RRF 排名顺序。
        children_by_id = {child["id"]: child for child in children}
        ordered_children = [
            children_by_id[child_id]
            for child_id in fused_top
            if child_id in children_by_id
        ]

        # 第六步：按首次命中顺序去重 parent_id，再查父块表。
        parent_ids = list(dict.fromkeys(
            child["parent_id"] for child in ordered_children
        ))
        if not parent_ids:
            return []

        parents = self.client.query(
            collection_name=config.collection_name_parent,
            filter=f'id in {parent_ids}',
            output_fields=["id", "text", "source"]
        )

        # 第七步：恢复父块排名，避免 RRF 排序在回查父块时丢失。
        parents_by_id = {parent["id"]: parent for parent in parents}
        return [
            {
                "text": parents_by_id[parent_id]["text"],
                "source": parents_by_id[parent_id]["source"],
            }
            for parent_id in parent_ids
            if parent_id in parents_by_id
        ]

    def insert(self, children, parents):
        child_texts = [c["text"] for c in children]
        # 把每个 child 的 text 编码成稠密向量
        output = self._encode(child_texts)
        child_vector = output["dense_vecs"]
        for i in range(len(children)):
            children[i]["dense_vector"] = child_vector[i].tolist()
            children[i]["sparse_vector"] = output["lexical_weights"][i]

        self.client.insert(
            collection_name=config.collection_name_child,
            data=children
        )

        for parent in parents:
            parent["dense_vector"] = [0.0] * 1024

        self.client.insert(
            collection_name=config.collection_name_parent,
            data=parents
        )

    def get_stats(self) -> dict:
        child_stats = self.client.get_collection_stats(
            config.collection_name_child
        )
        parent_stats = self.client.get_collection_stats(
            config.collection_name_parent
        )
        return {
            "parent_count": int(parent_stats["row_count"]),
            "child_count": int(child_stats["row_count"]),
        }
