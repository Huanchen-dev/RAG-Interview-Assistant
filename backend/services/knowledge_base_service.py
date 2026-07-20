import os
import hashlib
import uuid

import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from docx import Document
from pptx import Presentation

from backend.core import config
from backend.repositories.vector_store import VectorStoreRepository


def check_md5(md5_str: str):
    config.md5_path.parent.mkdir(parents=True, exist_ok=True)
    if not os.path.exists(config.md5_path):
        config.md5_path.touch()
        return False

    with config.md5_path.open("r", encoding="utf-8") as md5_file:
        for line in md5_file:
            line = line.strip()
            if line == md5_str:
                return True

    return False


def save_md5(md5_str: str):
    config.md5_path.parent.mkdir(parents=True, exist_ok=True)
    with config.md5_path.open("a", encoding="utf-8") as f:
        f.write(md5_str + '\n')


def get_string_md5(input_str: str, encoding='utf-8'):
    # 把字符串转换成bytes字节数组
    input_bytes = input_str.encode(encoding)

    # 创建md5对象
    md5_obj = hashlib.md5()  # 得到md5对象实例
    md5_obj.update(input_bytes)  # 更新md5对象，把数据放进去
    md5_hex = md5_obj.hexdigest()  # 得到md5的32位十六进制字符串

    return md5_hex


# 接收文件路径，根据后缀名自动选择解析方式，返回纯文本
def parse_document(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".txt" or ext == ".md":
        with open(file_path, 'r', encoding="utf-8") as f:
            return f.read()

    elif ext == ".pdf":
        doc = fitz.open(file_path)
        pages = []
        for page in doc:
            pages.append(page.get_text())
        doc.close()
        return "\n\n".join(pages)

    elif ext == ".docx":
        doc = Document(file_path)
        return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

    elif ext == ".pptx":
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


class KnowledgeBaseService:
    def __init__(
        self,
        vector_repository: VectorStoreRepository | None = None,
    ):
        self.vector_repository = vector_repository or VectorStoreRepository()

        # 文本分割器
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.parent_chunk_size,  # 分割后的本文段最大长度
            chunk_overlap=config.parent_chunk_overlap,  # 连续文本段之间的字符重叠数量
            separators=config.parent_separators,  # 规定划分段落的符号
            length_function=len,  # len函数做长度统计
        )

        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.child_chunk_size,  # 分割后的本文段最大长度
            chunk_overlap=config.child_chunk_overlap,  # 连续文本段之间的字符重叠数量
            separators=config.child_separators,  # 规定划分段落的符号
            length_function=len,  # len函数做长度统计
        )

    def upload_file(self, file_path: str, source_name: str | None = None) -> str:
        # 解析文件
        text = parse_document(file_path)
        source = source_name or os.path.basename(file_path)
        if not text.strip():
            raise ValueError(f"文件没有可导入的文本内容: {source}")

        # 算md5，查重
        md5_hex = get_string_md5(text)
        if check_md5(md5_hex):
            return "【跳过】内容已经存在于知识库中了"


        # 切出父块
        parent_chunks = self.parent_splitter.split_text(text)

        # 遍历父块，每个父块再切子块，组织成列表
        parents = []
        children = []
        for parent_text in parent_chunks:
            parent_id = str(uuid.uuid4())
            parents.append({
                "id": parent_id,
                "text": parent_text,
                "source": source
            })

            # 这个父块切出子块
            child_chunks = self.child_splitter.split_text(parent_text)
            for child_text in child_chunks:
                children.append({
                    "id": str(uuid.uuid4()),
                    "text": child_text,
                    "parent_id": parent_id,  # 记住属于哪个父块
                    "source": source
                })

        # 交给向量仓储层持久化
        self.vector_repository.insert(children, parents)

        # 记录 MD5，下次就会被判定为"已存在"
        save_md5(md5_hex)
        return f"【成功】已载入知识库：{len(parents)} 个父块，{len(children)} 个子块"

    def get_stats(self) -> dict:
        return self.vector_repository.get_stats()
