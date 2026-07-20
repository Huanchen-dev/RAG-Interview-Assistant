import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Sequence

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict

from backend.core import config


SESSION_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def get_history(session_id):
    return FileChatMessageHistory(session_id, config.CHAT_HISTORY_DIR)


def list_chat_sessions(
    storage_path: str | Path = config.CHAT_HISTORY_DIR,
) -> list[dict]:
    storage_path = Path(storage_path)
    if not storage_path.exists():
        return []

    sessions = []
    for file_name in os.listdir(storage_path):
        if not SESSION_ID_PATTERN.fullmatch(file_name):
            continue

        file_path = os.path.join(storage_path, file_name)
        if not os.path.isfile(file_path):
            continue

        messages = FileChatMessageHistory(file_name, storage_path).messages
        if not messages:
            continue

        first_question = next(
            (
                str(message.content).strip()
                for message in messages
                if message.type == "human" and str(message.content).strip()
            ),
            "新会话",
        )
        modified_at = os.path.getmtime(file_path)
        sessions.append({
            "session_id": file_name,
            "title": first_question.replace("\n", " ")[:20],
            "message_count": len(messages),
            "updated_at": datetime.fromtimestamp(modified_at).isoformat(
                timespec="seconds"
            ),
            "_modified_at": modified_at,
        })

    sessions.sort(key=lambda item: item["_modified_at"], reverse=True)
    for session in sessions:
        session.pop("_modified_at")
    return sessions


def load_chat_session(
    session_id: str,
    storage_path: str | Path = config.CHAT_HISTORY_DIR,
) -> list[dict]:
    storage_path = Path(storage_path)
    if not SESSION_ID_PATTERN.fullmatch(session_id):
        raise ValueError("无效的会话ID")

    file_path = os.path.join(storage_path, session_id)
    if not os.path.isfile(file_path):
        raise FileNotFoundError(session_id)

    messages = FileChatMessageHistory(session_id, storage_path).messages
    return [
        {
            "role": "user" if message.type == "human" else "assistant",
            "content": str(message.content),
        }
        for message in messages
        if message.type in {"human", "ai"}
    ]


class FileChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, session_id, storage_path):
        if not SESSION_ID_PATTERN.fullmatch(session_id):
            raise ValueError("无效的会话ID")

        self.session_id = session_id        # 会话id
        self.storage_path = os.fspath(storage_path)
        # 完整的文件路径
        self.file_path = os.path.join(self.storage_path, self.session_id)

        # 确保文件夹是存在的
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        # Sequence序列 类似list、tuple
        all_messages = list(self.messages)      # 已有的消息列表
        all_messages.extend(messages)           # 新的和已有的融合成一个list

        # 将数据同步写入到本地文件中
        # 类对象写入文件 -> 一堆二进制
        # 为了方便，可以将BaseMessage消息转为字典（借助json模块以json字符串写入文件）
        # 官方message_to_dict：单个消息对象（BaseMessage类实例） -> 字典
        # new_messages = []
        # for message in all_messages:
        #     d = message_to_dict(message)
        #     new_messages.append(d)

        new_messages = [message_to_dict(message) for message in all_messages]
        # 将数据写入文件
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump(new_messages, f, ensure_ascii=False, indent=2)

    @property       # @property装饰器将messages方法变成成员属性用
    def messages(self) -> list[BaseMessage]:
        # 当前文件内： list[字典]
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                messages_data = json.load(f)    # 返回值就是：list[字典]
                return messages_from_dict(messages_data)
        except FileNotFoundError:
            return []

    def clear(self) -> None:
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False, indent=2)
