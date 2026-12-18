# 网页与 RAGFlow 之间的接口层。启动后访问 /docs 可逐个查看参数、响应和校验规则。
import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Path as PathParam, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from .lab import router as lab_router
from .chat_support import ChatCompanion, conversation_reply
from .ragflow import INSUFFICIENT_EVIDENCE, RAGFlow, RAGFlowError, sources_from


# Load only this checkout’s optional configuration, outside the static directory.
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
# 限制库、文档和会话编号的字符，避免拼接上游路径时混入斜杠。问题先去首尾空白再验长度。
ID_PATTERN = r"^[a-zA-Z0-9_-]{1,128}$"
PathID = Annotated[str, PathParam(pattern=ID_PATTERN)]
SessionID = Annotated[str, StringConstraints(pattern=ID_PATTERN)]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
# 按字节限制每份文件。扩展名决定转发给 RAGFlow 的媒体类型，不能据此验证文件内容。
MAX_FILE_SIZE = 20 * 1024 * 1024
MEDIA_TYPES = {
    ".txt": "text/plain",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
# 不同版本会返回数字或状态名。统一后前端只需判断 RUNNING、SCHEDULE 等少数状态。
DOCUMENT_STATUSES = {
    "0": "UNSTART", "1": "RUNNING", "2": "CANCEL",
    "3": "DONE", "4": "FAIL", "5": "SCHEDULE",
    "CREATED": "SCHEDULE", "SCHEDULED": "SCHEDULE", "STOPPING": "RUNNING",
    "COMPLETED": "DONE", "FAILED": "FAIL", "STOPPED": "CANCEL",
}


# 请求体由 FastAPI 交给 Pydantic 验证，空库名和空问题会在进入业务函数前返回 422。
class DatasetInput(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]


class QuestionInput(BaseModel):
    question: Question


# 实验时可指定候选片段数与关键词权重。权重省略时沿用上游设置，0 也是合法值。
class RetrievalInput(QuestionInput):
    page_size: int = Field(default=6, ge=1, le=30)
    keywords_similarity_weight: float | None = Field(default=None, ge=0, le=1)


# 浏览器只能传用户和助手消息。限制单条长度与消息条数，控制本地补全的输入规模。
class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]


# 新对话省略 session_id。直接调接口默认严格模式，页面会显式提交用户选择的模式。
class ChatInput(QuestionInput):
    session_id: SessionID | None = None
    mode: Literal["strict", "assisted"] = "strict"
    context: list[ChatTurn] = Field(default_factory=list, max_length=6)


# 生命周期内复用 HTTP 连接池。yield 前初始化，关闭服务时由退出栈逆序释放客户端。
@asynccontextmanager
async def lifespan(app: FastAPI):
    url = os.getenv("RAGFLOW_BASE_URL", "").strip()
    key = os.getenv("RAGFLOW_API_KEY", "").strip()
    app.state.ragflow = None
    app.state.chat_companion = None
    async with AsyncExitStack() as stack:
        # 没有完整连接配置时仍能打开网页、看预设问答并检索内置 TXT。
        if url and key:
            chat_model = os.getenv("RAGFLOW_CHAT_MODEL", "").strip()
            app.state.ragflow = await stack.enter_async_context(RAGFlow.connect(
                url, key, os.getenv("RAGFLOW_EMBEDDING_MODEL", "").strip(), chat_model,
            ))
            local_model = os.getenv("OLLAMA_CHAT_MODEL", "").strip()
            # 本机模型名优先取显式配置。否则从“模型名@提供方@Ollama”取第一段给 Ollama 调用。
            if not local_model and chat_model.lower().endswith("@ollama"):
                local_model = chat_model.split("@", 1)[0]
            if local_model:
                local_client = await stack.enter_async_context(httpx.AsyncClient(
                    base_url="http://127.0.0.1:11434", timeout=httpx.Timeout(25, connect=2), trust_env=False,
                ))
                app.state.chat_companion = ChatCompanion(local_client, local_model)
        yield


# 启动脚本中 backend.main:app 的冒号右侧就是这个应用实例。
app = FastAPI(title="MarsRAG", lifespan=lifespan)
app.include_router(lab_router)


# 需要在线知识库的路由共用此依赖。前端根据 not_configured 区分缺配置和连接异常。
def get_ragflow(request: Request) -> RAGFlow:
    ragflow = request.app.state.ragflow
    if ragflow is None:
        raise RAGFlowError(
            "请在 .env 中设置 RAGFlow 服务地址和 API 密钥，然后重启应用。",
            status=503, reason="not_configured",
        )
    return ragflow


Gateway = Annotated[RAGFlow, Depends(get_ragflow)]


# 把服务异常转成统一的 HTTP 状态和可显示的中文说明，供 app.js 的 api() 处理。
@app.exception_handler(RAGFlowError)
async def handle_upstream_error(_request: Request, error: RAGFlowError):
    return JSONResponse(
        status_code=error.status, content={"detail": str(error), "reason": error.reason}
    )


# 资料库列表和问答下拉框共用这份结果，只挑出界面实际需要的字段。
@app.get("/api/datasets")
async def list_datasets(ragflow: Gateway):
    datasets = await ragflow.list_all("datasets")
    return [{
        "id": dataset["id"],
        "name": dataset["name"],
        "description": dataset.get("description") or "",
        "document_count": dataset.get("document_count") or 0,
        "embedding_model": dataset.get("embedding_model") or dataset.get("embd_id") or "",
    } for dataset in datasets]


# 网页“新建知识库”提交库名，返回的 id 用于选择新库。创建成功的状态码为 201。
@app.post("/api/datasets", status_code=201)
async def create_dataset(body: DatasetInput, ragflow: Gateway):
    dataset = await ragflow.create_dataset(body.name)
    return {"id": dataset["id"], "name": dataset["name"]}


# 列表和详情共用状态、片段数和日志格式。进度日志可能由多行消息组成。
def document_summary(doc: dict) -> dict:
    status = doc.get("ingestion_status") or doc.get("run")
    message = doc.get("progress_msg") or ""
    if isinstance(message, list):
        message = "\n".join(str(line) for line in message)
    return {
        "id": doc["id"],
        "name": doc["name"],
        "size": doc.get("size", 0),
        "status": DOCUMENT_STATUSES.get(str(status), status or "UNKNOWN"),
        "progress": doc.get("progress") or 0,
        "message": str(message),
        "chunk_count": doc.get("chunk_count") or 0,
    }


# 资料库刷新和自动轮询都走这里。上游把文档数组放在 docs 字段内。
@app.get("/api/datasets/{dataset_id}/documents")
async def list_documents(dataset_id: PathID, ragflow: Gateway):
    docs = await ragflow.list_all(f"datasets/{dataset_id}/documents", "docs")
    return [document_summary(doc) for doc in docs]


# 提取上游已使用的配置，供“解析详情”展示。实际切片由 RAGFlow 执行。
def parsing_settings(doc: dict) -> dict:
    config = doc.get("parser_config")
    if not isinstance(config, dict):
        config = {}
    # 新版流水线的节点名带动态编号，按前缀定位。下面同时兼容旧版扁平参数。
    parser = next((value for key, value in config.items() if key.startswith("Parser:")), {})
    chunker = next((value for key, value in config.items() if key.startswith("GeneralChunker:")), {})
    suffix = Path(doc["name"]).suffix.removeprefix(".").lower()
    file_config = parser.get("text&code" if suffix == "txt" else suffix, {})
    return {
        "method": doc.get("chunk_method") or doc.get("parser_id"),
        "layout_engine": file_config.get("parse_method") or (config.get("layout_recognize") if suffix == "pdf" else None),
        "extract_main_content": "main_content" in (file_config.get("preprocess") or []),
        "target_tokens": chunker.get("chunk_token_size", config.get("chunk_token_num")),
        "overlap_percent": chunker.get("overlapped_percent", config.get("overlapped_percent")),
        "delimiters": chunker.get("delimiters", config.get("delimiter")),
    }


# 先在指定库确认文档身份，再分页查片段，防止将其他文档的详情显示在当前窗口。
@app.get("/api/datasets/{dataset_id}/documents/{document_id}/inspection")
async def inspect_document(
    dataset_id: PathID, document_id: PathID, ragflow: Gateway,
    page: Annotated[int, Query(ge=1)] = 1,
):
    path = f"datasets/{dataset_id}/documents"
    data = await ragflow.request("GET", path, params={"id": document_id, "page_size": 1})
    documents = data.get("docs") if isinstance(data, dict) else data
    if not isinstance(documents, list):
        raise RAGFlowError("RAGFlow 返回了无法识别的文档列表。")
    doc = next((item for item in documents if item.get("id") == document_id), None)
    if doc is None:
        raise HTTPException(404, "所选知识库中找不到此文档。")

    summary = document_summary(doc)
    # 每页最多返回 12 个片段，前端用 total 和 page_size 算页数。
    page_size = 12
    result = {
        **summary, "settings": parsing_settings(doc),
        "duration_seconds": doc.get("process_duration"), "token_count": doc.get("token_count"),
        "chunks": [], "chunk_error": "", "total": summary["chunk_count"],
        "page": page, "page_size": page_size,
    }
    # 尚未解析时跳过片段请求。读取片段失败仍保留文档设置、状态与日志，便于定位问题。
    if result["total"] or summary["status"] == "DONE":
        try:
            data = await ragflow.request("GET", f"{path}/{document_id}/chunks", params={"page": page, "page_size": page_size})
            if not isinstance(data, dict) or not isinstance(data.get("chunks"), list):
                raise RAGFlowError("RAGFlow 返回了无法识别的片段列表。")
        except RAGFlowError as error:
            result["chunk_error"] = str(error)
        else:
            if isinstance(data.get("total"), int):
                result["total"] = data["total"]
            for chunk in data["chunks"]:
                # 一个片段可跨页，也可在同一页多次出现。位置数组的首项是页码，去重后排序。
                pages = sorted({position[0] for position in chunk.get("positions") or []
                                if isinstance(position, (list, tuple)) and position and type(position[0]) is int})
                result["chunks"].append({
                    "content": chunk.get("content") or "",
                    "available": chunk.get("available", chunk.get("available_int")),
                    "pages": pages,
                })
    return result


# 多选上传由前端拆成逐文件请求。去掉客户端路径后，分别检查类型、空文件和大小。
@app.post("/api/datasets/{dataset_id}/documents", status_code=201)
async def upload_document(dataset_id: PathID, file: Annotated[UploadFile, File()], ragflow: Gateway):
    name = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    media_type = MEDIA_TYPES.get(Path(name).suffix.lower())
    if media_type is None:
        raise HTTPException(415, "支持 PDF、TXT 和 DOCX 文件。")
    if file.size == 0:
        raise HTTPException(400, "文件为空。")
    if file.size is not None and file.size > MAX_FILE_SIZE:
        raise HTTPException(413, "每份文档最大 20 MB。")
    data = await ragflow.request(
        "POST", f"datasets/{dataset_id}/documents", files={"file": (name, file.file, media_type)}
    )
    # 上游可能返回对象或单元素列表。没有文档编号就无法继续提交解析。
    uploaded = data[0] if isinstance(data, list) and data else data
    if not isinstance(uploaded, dict) or not uploaded.get("id"):
        raise RAGFlowError("RAGFlow 未返回文档编号，请刷新文档列表检查上传结果。")
    return {"id": uploaded["id"], "name": uploaded.get("name") or name}


# “解析”提交异步任务。202 只代表已受理，需等文档状态为 DONE 且片段数大于 0。
@app.post("/api/datasets/{dataset_id}/documents/{document_id}/parse", status_code=202)
async def parse_document(dataset_id: PathID, document_id: PathID, ragflow: Gateway):
    await ragflow.request("POST", f"datasets/{dataset_id}/chunks", json={"document_ids": [document_id]})
    return {"id": document_id}


# 只把当前行的文档编号放入 ids。删除成功返回 204，前端随后刷新列表。
@app.delete("/api/datasets/{dataset_id}/documents/{document_id}", status_code=204)
async def delete_document(dataset_id: PathID, document_id: PathID, ragflow: Gateway):
    await ragflow.request(
        "DELETE", f"datasets/{dataset_id}/documents", json={"ids": [document_id]}
    )


# 一次提问的总入口。按寒暄、资料问答、可选常识补充的顺序处理。
@app.post("/api/datasets/{dataset_id}/chat")
async def chat(dataset_id: PathID, body: ChatInput, ragflow: Gateway, request: Request):
    reply = conversation_reply(body.question)
    # “谢谢”等短句使用固定回复。仍要创建或核对会话，使下一轮有可续用的编号。
    if reply is not None:
        session_id = await ragflow.ensure_session(dataset_id, body.question, body.session_id)
        return {"answer": reply, "session_id": session_id, "sources": []}

    # 仅“资料优先”且已配置本地模型时才启用补全。首轮不采纳浏览器传来的历史。
    companion = request.app.state.chat_companion if body.mode == "assisted" else None
    history = [turn.model_dump() for turn in body.context] if body.session_id else []
    question = await companion.resolve_question(body.question, history) if companion else body.question
    # 普通问答由 RAGFlow 助手完成检索和生成，不会再调用下方的独立检索接口。
    result = await ragflow.ask(dataset_id, question, body.session_id)
    # 只在明确缺证时尝试补充。上游报错不走此分支，常识回复单独标记且无资料引用。
    if companion and result["answer"] == INSUFFICIENT_EVIDENCE:
        supplement = await companion.supplement(question, history)
        if supplement:
            return {**result, "answer": supplement, "answer_kind": "general"}
    return result


# 实验用的单库检索，只返回候选片段。库编号取自路径，关键词权重为 None 时不发送。
@app.post("/api/datasets/{dataset_id}/retrieve")
async def retrieve(dataset_id: PathID, body: RetrievalInput, ragflow: Gateway):
    parameters = body.model_dump(exclude_none=True)
    parameters["dataset_ids"] = [dataset_id]
    data = await ragflow.request(
        "POST", "retrieval", json=parameters
    )
    return {"sources": sources_from(data)}


# 多条网页地址共用一个 HTML。app.js 根据地址切换视图，以便刷新后仍在原页面。
@app.get("/knowledge", include_in_schema=False)
@app.get("/chat", include_in_schema=False)
@app.get("/design", include_in_schema=False)
async def frontend():
    return FileResponse(ROOT / "frontend" / "index.html")


# 仅公开前端资源目录，供页面加载脚本、样式、图片和内置 TXT。
app.mount("/static", StaticFiles(directory=ROOT / "frontend"), name="static")


# “跨库查原文”独立于在线服务。scope 限定主题，默认返回 5 份，最多 10 份。
@app.get("/api/archive/search")
async def archive_search(
    q: Annotated[str, Query(min_length=1, max_length=240)],
    scope: Literal["all", "C", "M", "S"] = "all",
    limit: Annotated[int, Query(ge=1, le=10)] = 5,
):
    from .archive import search_archive
    return search_archive(q, scope, limit)
