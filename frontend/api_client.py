import json
import mimetypes
import os
import uuid
from collections.abc import Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


API_BASE_URL = os.getenv("RAG_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def _read_json_response(request: Request, timeout: int = 120) -> dict:
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"FastAPI 请求失败（{exc.code}）：{detail}") from exc
    except URLError as exc:
        raise RuntimeError("无法连接 FastAPI，请确认 API 服务已经启动") from exc


def stream_qa_events(question: str, session_id: str) -> Iterator[dict]:
    """调用后端 /qa/stream 接口，逐条返回 SSE 事件。"""
    payload = json.dumps(
        {
            "question": question,
            "session_id": session_id,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = Request(
        f"{API_BASE_URL}/qa/stream",
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=120) as response:
            event_name = "message"
            for raw_line in response:
                line = raw_line.decode("utf-8").rstrip("\r\n")
                if line.startswith("event: "):
                    event_name = line.removeprefix("event: ")
                elif line.startswith("data: "):
                    data = json.loads(line.removeprefix("data: "))
                    yield {
                        "event": event_name,
                        "data": data,
                    }
                elif not line:
                    event_name = "message"
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"FastAPI 请求失败（{exc.code}）：{detail}") from exc
    except URLError as exc:
        raise RuntimeError("无法连接 FastAPI，请确认 API 服务已经启动") from exc


def get_api_health() -> bool:
    request = Request(
        f"{API_BASE_URL}/health",
        method="GET",
    )
    response = _read_json_response(request, timeout=10)
    return response.get("status") == "ok"


def upload_knowledge_file(file_name: str, file_bytes: bytes) -> dict:
    boundary = f"----RAGUpload{uuid.uuid4().hex}"
    content_type = mimetypes.guess_type(file_name)[0] or "application/octet-stream"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{file_name}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8")
    body += file_bytes
    body += f"\r\n--{boundary}--\r\n".encode("utf-8")

    request = Request(
        f"{API_BASE_URL}/knowledge/files",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    return _read_json_response(request)


def get_knowledge_base_stats() -> dict:
    request = Request(
        f"{API_BASE_URL}/knowledge/stats",
        method="GET",
    )
    return _read_json_response(request, timeout=30)


def get_chat_sessions() -> list[dict]:
    request = Request(
        f"{API_BASE_URL}/chat/sessions",
        method="GET",
    )
    response = _read_json_response(request, timeout=30)
    return response["sessions"]


def get_chat_session_messages(session_id: str) -> list[dict]:
    request = Request(
        f"{API_BASE_URL}/chat/sessions/{session_id}",
        method="GET",
    )
    response = _read_json_response(request, timeout=30)
    return response["messages"]
