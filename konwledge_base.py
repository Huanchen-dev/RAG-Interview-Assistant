import os
import config_data as config
import hashlib
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime


def check_md5(md5_str: str):
    if not os.path.exists(config.md5_path):
        # 如果文件不存在，则此md5没有被处理过
        open(config.md5_path, 'w', encoding='utf-8').close()
        # 先创建一个空的 md5.txt（文件不存在就建一个）
        return False
    else:
        for line in open(config.md5_path, 'r', encoding='utf-8').readlines():
            line = line.strip()  # 处理字符串前后的空格和回车
            if line == md5_str:
                return True

        return False


def save_md5(md5_str: str):
    with open(config.md5_path, 'a', encoding='utf-8') as f:
        f.write(md5_str + '\n')


def get_string_md5(input_str: str, encoding='utf-8'):
    # 把字符串转换成bytes字节数组
    input_bytes = input_str.encode(encoding)

    # 创建md5对象
    md5_obj = hashlib.md5()  # 得到md5对象实例
    md5_obj.update(input_bytes)  # 更新md5对象，把数据放进去
    md5_hex = md5_obj.hexdigest()  # 得到md5的32位十六进制字符串

    return md5_hex


class KnowledgeBaseService(object):
    def __init__(self):
        # 文件夹不存在则创建，存在则跳过
        os.makedirs(config.persist_directory, exist_ok=True)

        # Chroma向量库对象
        self.chroma = Chroma(
            embedding_function=DashScopeEmbeddings(model="text-embedding-v4"),
            # Chroma 在存数据和查数据时，会自动调用这个函数把文本转成向量。这里用的是阿里云百炼的 text-embedding-v4 模型
            collection_name=config.collection_name,  # 数据库表名
            persist_directory=config.persist_directory  # 数据库本地存储文件夹，数据存在哪
        )

        # 文本分割器对象
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,  # 分割后的本文段最大长度
            chunk_overlap=config.chunk_overlap,  # 连续文本段之间的字符重叠数量
            separators=config.separators,  # 规定划分段落的符号
            length_function=len,  # len函数做长度统计
        )

    def upload_by_str(self, data: str, filename: str):

        # 先算md5，查重
        md5_hex = get_string_md5(data)
        if check_md5(md5_hex):
            return "【跳过】内容已经存在于知识库中了"

        #判断大小：文本量超出才切，否则直接整段存
        if len(data) > config.max_split_char_number:
            knowledge_chunks: list[str] = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]

        #每一份都加上“附加信息”
        metadata = {
            "source": filename,
            "creat_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operate": "浣晨"
        }

        #写入向量库
        self.chroma.add_texts(
            knowledge_chunks,
            metadatas=[metadata for _ in knowledge_chunks],
            #将附加信息和每次写入向量库的数据拼接在一起，从而记录载入数据的时间和操作人
        )

        #记录 MD5，下次就会被判定为"已存在"
        save_md5(md5_hex)
        return "【成功】内容已经成功载入向量库"