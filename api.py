import json
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.core import config
from backend.core.logger import get_logger
from backend.repositories.chat_history import (
    SESSION_ID_PATTERN,
    list_chat_sessions,
    load_chat_session,
)
from backend.services.knowledge_base_service import KnowledgeBaseService
from backend.services.rag_service import RagService

logger = get_logger(__name__)

ALLOWED_FILE_SUFFIXES = {".txt", ".pdf", ".docx", ".pptx", ".md"}


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")
    session_id: str = Field(
        ...,
        pattern=SESSION_ID_PATTERN.pattern,
        description="32 位十六进制会话 ID",
    )


class QuestionResponse(BaseModel):
    answer: str
    source: str


class UploadResponse(BaseModel):
    file_name: str
    result: str


class KnowledgeBaseStatsResponse(BaseModel):
    parent_count: int
    child_count: int


class ChatMessageResponse(BaseModel):
    role: str
    content: str


class ChatSessionSummaryResponse(BaseModel):
    session_id: str
    title: str
    message_count: int
    updated_at: str


class ChatSessionListResponse(BaseModel):
    sessions: list[ChatSessionSummaryResponse]


class ChatSessionResponse(BaseModel):
    session_id: str
    messages: list[ChatMessageResponse]


# FastAPI 服务启动时初始化一次 RagService；
# 每次 /qa 请求只复用这个对象调用 ask()。
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("FastAPI 服务启动，初始化 RAGService")
    app.state.rag_service = RagService()
    app.state.knowledge_base_service = KnowledgeBaseService(
        vector_repository=app.state.rag_service.vector_repository,
    )
    try:
        yield
    finally:
        logger.info("FastAPI 服务关闭")


app = FastAPI(
    title=config.project_full_name,
    description="提供知识库管理、智能问答、SSE 流式输出和历史会话接口。",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", summary="检查服务状态")
def health_check() -> dict:
    return {"status": "ok"}


@app.post(
    "/knowledge/files",
    response_model=UploadResponse,
    summary="导入知识库资料",
)
async def upload_knowledge_file(file: UploadFile = File(...)) -> UploadResponse:
    file_name = Path(file.filename or "").name
    suffix = Path(file_name).suffix.lower()
    if suffix not in ALLOWED_FILE_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"不支持的文件格式: {suffix}")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name
            while chunk := await file.read(1024 * 1024):
                temp_file.write(chunk)

        result = app.state.knowledge_base_service.upload_file(
            temp_path,
            source_name=file_name,
        )
        return UploadResponse(file_name=file_name, result=result)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("知识库文件上传失败: %s", file_name)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        await file.close()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.get(
    "/knowledge/stats",
    response_model=KnowledgeBaseStatsResponse,
    summary="查询知识库状态",
)
def get_knowledge_base_stats() -> KnowledgeBaseStatsResponse:
    stats = app.state.knowledge_base_service.get_stats()
    return KnowledgeBaseStatsResponse(**stats)


@app.get(
    "/chat/sessions",
    response_model=ChatSessionListResponse,
    summary="查询历史会话",
)
def get_chat_sessions() -> ChatSessionListResponse:
    return ChatSessionListResponse(sessions=list_chat_sessions())


@app.get(
    "/chat/sessions/{session_id}",
    response_model=ChatSessionResponse,
    summary="恢复指定会话",
)
def get_chat_session(session_id: str) -> ChatSessionResponse:
    try:
        messages = load_chat_session(session_id)
        return ChatSessionResponse(
            session_id=session_id,
            messages=messages,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc


def format_sse_event(event: str, data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def stream_answer_events(
    rag_service: RagService,
    question: str,
    session_id: str | None = None,
):
    try:
        for chunk in rag_service.stream(question, session_id):
            yield format_sse_event("message", chunk)
        yield format_sse_event("done", {"message": "生成完成"})
    except Exception as exc:
        logger.exception("流式问答接口处理失败")
        yield format_sse_event("error", {"message": str(exc)})


@app.post("/qa", response_model=QuestionResponse, summary="普通智能问答")
def ask_question(request: QuestionRequest) -> QuestionResponse:
    try:
        result = app.state.rag_service.ask(
            request.question,
            request.session_id,
        )
        return QuestionResponse(answer=result["answer"], source=result["source"])
    except Exception as exc:
        logger.exception("问答接口处理失败")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/qa/stream", summary="SSE 流式智能问答")
def stream_question(request: QuestionRequest) -> StreamingResponse:
    return StreamingResponse(
        stream_answer_events(
            app.state.rag_service,
            request.question,
            request.session_id,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
