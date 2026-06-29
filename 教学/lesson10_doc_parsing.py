# ========================================
# 第10课（阶段7）练习代码：多格式文档解析 + 父子块拆分
# 运行前安装：pip install PyMuPDF python-docx python-pptx langchain-text-splitters
# ========================================


# ────────────────────────────────────────
# 1. 统一文档解析器（工厂模式）
# ────────────────────────────────────────
import os


def parse_document(file_path: str) -> str:
    """根据文件后缀自动选择解析方式，返回纯文本"""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".txt" or ext == ".md":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    elif ext == ".pdf":
        import fitz  # pip install PyMuPDF
        doc = fitz.open(file_path)
        pages = []
        for page in doc:
            pages.append(page.get_text())
        doc.close()
        return "\n\n".join(pages)

    elif ext == ".docx":
        from docx import Document  # pip install python-docx
        doc = Document(file_path)
        return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

    elif ext == ".pptx":
        from pptx import Presentation  # pip install python-pptx
        prs = Presentation(file_path)
        texts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        if para.text.strip():
                            texts.append(para.text)
        return "\n".join(texts)

    else:
        raise ValueError(f"不支持的文件格式: {ext}")


# 使用示例
# text = parse_document("report.pdf")
# text = parse_document("notes.docx")
# text = parse_document("slides.pptx")


# ────────────────────────────────────────
# 2. 父子块拆分
# ────────────────────────────────────────
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib
import uuid


def split_parent_child(text: str, source: str = ""):
    """
    父子块拆分：
    - 父块 2000字（提供完整上下文）
    - 子块 300字（用于精确检索）

    返回：
    - parents: [{id, text, source}]
    - children: [{id, text, parent_id, source}]
    """
    # 父块切割器
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
        separators=["\n\n", "\n", "。", ".", "！", "!", "？", "?"],
    )

    # 子块切割器
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=30,
        separators=["\n\n", "\n", "。", ".", "！", "!", "？", "?", " ", ""],
    )

    parents = []
    children = []

    # 第一步：切成父块
    parent_chunks = parent_splitter.split_text(text)

    for parent_text in parent_chunks:
        parent_id = str(uuid.uuid4())
        parents.append({
            "id": parent_id,
            "text": parent_text,
            "source": source,
        })

        # 第二步：每个父块再切成子块
        child_chunks = child_splitter.split_text(parent_text)
        for child_text in child_chunks:
            children.append({
                "id": str(uuid.uuid4()),
                "text": child_text,
                "parent_id": parent_id,  # 关键：记住自己属于哪个父块
                "source": source,
            })

    return parents, children


# 使用示例
sample_text = """
Python是一种广泛使用的高级编程语言，由Guido van Rossum于1991年首次发布。
Python的设计哲学强调代码的可读性和简洁性，其语法允许程序员用更少的代码行数表达概念。
Python支持多种编程范式，包括面向对象、命令式、函数式和过程式编程。
它拥有丰富的标准库和活跃的社区，使其成为初学者和专业开发者的热门选择。
Python被广泛应用于Web开发、数据科学、人工智能、自动化脚本、科学计算等领域。
在Web开发方面，Django和Flask是最流行的Python Web框架。
在数据科学领域，NumPy、Pandas和Matplotlib构成了数据分析的三大基石。
在人工智能领域，TensorFlow和PyTorch是最主流的深度学习框架。
Python的包管理工具pip使得安装和管理第三方库变得非常简单。
虚拟环境工具（如venv和conda）可以帮助开发者隔离不同项目的依赖，避免版本冲突。
Python的全局解释器锁（GIL）是CPython实现中的一个互斥锁，它确保同一时刻只有一个线程执行Python字节码。
这意味着在CPU密集型任务中，Python的多线程并不能实现真正的并行计算。
但对于I/O密集型任务（如网络请求、文件读写），多线程仍然可以提高程序的整体吞吐量。
如果需要真正的并行计算，可以使用multiprocessing模块创建多个进程，每个进程有自己独立的GIL。
""" * 5  # 复制5遍以产生足够多的内容

parents, children = split_parent_child(sample_text, source="python_intro.txt")

print(f"父块数量：{len(parents)}")
print(f"子块数量：{len(children)}")
print(f"\n第一个父块（前100字）：{parents[0]['text'][:100]}...")
print(f"\n属于第一个父块的子块数：{sum(1 for c in children if c['parent_id'] == parents[0]['id'])}")


# ────────────────────────────────────────
# 3. 模拟完整的 解析→拆分→编码 流程
# ────────────────────────────────────────

def process_file(file_path: str):
    """完整的文档处理流水线：解析 → 父子块拆分"""

    # 第一步：解析文档
    text = parse_document(file_path)
    source = os.path.basename(file_path)
    print(f"[解析完成] {source}，共 {len(text)} 字")

    # 第二步：父子块拆分
    parents, children = split_parent_child(text, source=source)
    print(f"[拆分完成] 父块 {len(parents)} 个，子块 {len(children)} 个")

    # 第三步（下一步要做的事）：用 BGE-M3 编码 + 存入 Milvus
    # from FlagEmbedding import BGEM3FlagModel
    # model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
    #
    # child_texts = [c["text"] for c in children]
    # embeddings = model.encode(child_texts, return_dense=True, return_sparse=True)
    #
    # for i, child in enumerate(children):
    #     child["dense_vec"] = embeddings["dense_vecs"][i].tolist()
    #     child["sparse_vec"] = embeddings["lexical_weights"][i]
    #
    # 然后存入 Milvus 的 child_collection 和 parent_collection...

    return parents, children


# 使用示例（如果有文件的话）
# parents, children = process_file("report.pdf")


# ────────────────────────────────────────
# 4. 父子块检索的核心逻辑（伪代码）
# ────────────────────────────────────────
"""
查询流程：
1. 用户提问 → BGE-M3 编码 query
2. 在 child_collection 中做向量搜索 → 命中 top-K 个子块
3. 取出子块的 parent_id
4. 用 parent_id 去 parent_collection 查询 → 得到完整父块文本
5. 把父块文本送给 LLM 生成回答

好处：
- 检索用子块（300字）→ 精度高，噪声少
- 返回用父块（2000字）→ 上下文丰富，回答质量好
"""
