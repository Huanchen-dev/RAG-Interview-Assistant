# ========================================
# 第10课（阶段7）练习代码：Milvus + BGE-M3
# 运行前安装：pip install pymilvus FlagEmbedding torch
# ========================================


# ────────────────────────────────────────
# 1. Milvus Lite 基础操作
# ────────────────────────────────────────
from pymilvus import (
    MilvusClient,
    CollectionSchema, FieldSchema, DataType,
)

# 连接 Milvus Lite（本地文件模式，跟 ChromaDB 一样简单）
client = MilvusClient("./milvus_demo.db")

# 创建 Collection（相当于建表）
# 最快的方式：用 create_collection 一行搞定
client.create_collection(
    collection_name="demo_collection",
    dimension=1024,            # 向量维度（BGE-M3 的稠密向量是 1024 维）
)

# 上面是最简模式，自动创建了 id(主键) + vector(向量) + text(文本) 三个字段
# 如果需要自定义 Schema（加 metadata 等），用完整版：

schema = CollectionSchema(enable_dynamic_field=True)
schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=1024)
schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
schema.add_field("text", DataType.VARCHAR, max_length=65535)
schema.add_field("source", DataType.VARCHAR, max_length=512)  # 来源文件


# ────────────────────────────────────────
# 2. BGE-M3 嵌入模型
# ────────────────────────────────────────
from FlagEmbedding import BGEM3FlagModel

# 加载模型（首次会自动下载，约 2GB）
# use_fp16=True 减半显存占用，精度损失可忽略
model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

# 编码文本
texts = [
    "Python的GIL（全局解释器锁）保证同一时刻只有一个线程执行Python字节码",
    "什么是全局解释器锁？GIL是CPython解释器中的一个互斥锁",
    "Redis是一个基于内存的键值数据库，支持多种数据结构",
]

# encode 返回三种向量
output = model.encode(
    texts,
    return_dense=True,      # 稠密向量（语义搜索用）
    return_sparse=True,     # 稀疏向量（关键词匹配用）
    return_colbert_vecs=False,  # ColBERT向量（高级用法，暂时不用）
)

dense_vecs = output["dense_vecs"]        # shape: (3, 1024)，numpy 数组
sparse_vecs = output["lexical_weights"]  # list of dict: {token_id: weight}

print(f"文本数量：{len(texts)}")
print(f"稠密向量维度：{dense_vecs.shape}")
print(f"稀疏向量示例：{sparse_vecs[0]}")  # {token_id: 权重} 的形式


# ────────────────────────────────────────
# 3. 插入数据到 Milvus
# ────────────────────────────────────────
# 准备插入数据（用最简模式的 collection）
data = [
    {
        "vector": dense_vecs[0].tolist(),
        "text": texts[0],
    },
    {
        "vector": dense_vecs[1].tolist(),
        "text": texts[1],
    },
    {
        "vector": dense_vecs[2].tolist(),
        "text": texts[2],
    },
]

# 插入
result = client.insert(collection_name="demo_collection", data=data)
print(f"插入成功，共 {result['insert_count']} 条")


# ────────────────────────────────────────
# 4. 搜索
# ────────────────────────────────────────
# 编码查询
query = "Python多线程为什么不能并行执行"
query_output = model.encode([query], return_dense=True, return_sparse=True)
query_dense = query_output["dense_vecs"][0].tolist()

# 稠密向量搜索（语义相似度）
search_results = client.search(
    collection_name="demo_collection",
    data=[query_dense],
    limit=3,                    # 返回最相似的 3 条
    output_fields=["text"],     # 返回时带上 text 字段
    search_params={"metric_type": "COSINE"},  # 余弦相似度
)

print("\n=== 稠密向量搜索结果 ===")

for hit in search_results[0]:
    print(f"  相似度: {hit['distance']:.4f} | {hit['text'][:50]}...")


# ────────────────────────────────────────
# 5. 稀疏向量搜索（关键词匹配）
# ────────────────────────────────────────
# 稀疏向量需要单独的 Collection 或使用混合搜索
# 这里展示稀疏向量的格式：
# {token_id: weight} — 每个 token 的 id 和对应的权重
# 例如：{35378: 0.73, 89: 0.51, 302: 0.45}
# 意思是：token 35378 的权重是 0.73，token 89 的权重是 0.51...

# BGE-M3 的稀疏向量本质上就是 learned BM25
# 它比传统 BM25 更好，因为是通过神经网络学习出来的权重

# 用稀疏向量搜索需要用完整 Schema 的 Collection
# （包含 sparse_vector 字段），这里仅展示格式
query_sparse = query_output["lexical_weights"][0]
print(f"\n查询的稀疏向量（部分）：")
for token_id, weight in list(query_sparse.items())[:5]:
    print(f"  token {token_id}: weight {weight:.4f}")


# ────────────────────────────────────────
# 6. 清理
# ────────────────────────────────────────
# 删除 demo collection
client.drop_collection("demo_collection")
print("\n清理完成")
