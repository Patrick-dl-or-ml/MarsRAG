# 集中处理上游协议。页面和测试调用本项目的 /api，只有此处负责拼接 RAGFlow 的 /api/v1。
import asyncio
import re
from contextlib import asynccontextmanager
from typing import Any

import httpx


# 用同一句缺证提示衔接空检索、无有效引用和资料优先模式的后续处理。
INSUFFICIENT_EVIDENCE = "当前知识库未检索到足以回答这个问题的资料。"
# 保留两版旧提示词用于精确匹配，升级已有助手时避免覆盖用户自行改写的提示。
LEGACY_ASSISTANT_PROMPT = (
    "你负责根据火星车档案回答问题。结合对话上下文定位问题所指的对象，"
    "只用下面的资料回答被问到的内容。用简洁的中文，避免无关场景、类比、背景和总结。"
    "资料未直接回答的问题不推测。"
    f"若资料中没有直接支持答案的片段，只回复这句话：{INSUFFICIENT_EVIDENCE}不要添加其他内容。\n\n"
    "{knowledge}"
)
PREVIOUS_ASSISTANT_PROMPT = (
    "你是火星车资料的问答助手。先根据对话识别追问所指的对象，再从资料里找能直接回答本轮问题的句子。"
    "用一到三句简体中文回答，准确保留资料中的设备名称、位置、动作和数值。"
    "只写资料直接支持、与这一问相关的事实，不猜测，也不补充其他情形、例子或结尾提示。"
    f"资料不足时，只回复「{INSUFFICIENT_EVIDENCE}」。"
    "资料足以作答时，回答完即结束。\n\n资料：\n{knowledge}"
)
# 新助手使用此提示。{knowledge} 是留给 RAGFlow 注入检索片段的占位符。
ASSISTANT_PROMPT = (
    "你是火星车资料的中文问答助手。先根据对话识别追问所指的对象，再找出直接支持答案的资料。"
    "用一到三句简体中文回答。若只输入任务名或术语，简要解释它在所选资料库中的含义。"
    "准确保留资料中的设备名称、位置、动作和数值，只写直接支持本轮答案的事实。"
    "不用资料未提到的例子，不用结尾提示。"
    f"资料不足时，只回复「{INSUFFICIENT_EVIDENCE}」。"
    "\n\n资料：\n{knowledge}"
    "\n\n输出要求：英文资料也要先理解再用简体中文回答。任务名和缩写可以保留英文，"
    "表述事实的句子用中文。"
)
# 低温度减少措辞波动，限制生成长度。回答能否展示还要由 ask 核对引用。
ANSWER_SETTINGS = {"temperature": 0.1, "max_tokens": 384, "thinking": False}
# 支持 ##0$$ 和 [ID:0] 两种标记。保留原编号，页面显示时再加一。
CITATION_MARKER = re.compile(r"##([0-9]+)\$\$|\[ID:([0-9]+)\]")
# 处理标记插入缩写中间的情况，例如 U##0$$HF 应显示为 UHF 后跟引用。
ACRONYM_SPLITTING_CITATION = re.compile(
    rf"(?<![A-Za-z0-9])(?P<prefix>[A-Z])[ \t]*(?P<marker>{CITATION_MARKER.pattern})"
    r"(?P<suffix>[A-Z]+)(?![A-Za-z0-9])"
)


# status 对应项目 HTTP 状态，reason 供网页判断是否需要补配置或补充上下文。
class RAGFlowError(Exception):
    def __init__(self, message: str, status: int = 502, reason: str | None = None):
        super().__init__(message)
        self.status = status
        self.reason = reason


# 每个应用实例持有一个客户端和模型配置，多个异步请求共用连接池。
class RAGFlow:
    def __init__(self, client: httpx.AsyncClient, embedding_model: str = "", chat_model: str = ""):
        self.client = client
        self.embedding_model = embedding_model
        self.chat_model = chat_model
        # 串行执行同一实例内的查找和创建，减少两次首问同时创建同名助手的风险。
        self.assistant_lock = asyncio.Lock()

    # 由 main.lifespan 打开和关闭。密钥只放在后端请求头，本地地址绕过环境代理。
    @classmethod
    @asynccontextmanager
    async def connect(cls, url: str, key: str, embedding_model: str = "", chat_model: str = ""):
        async with httpx.AsyncClient(
            base_url=url.rstrip("/") + "/api/v1/",
            headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
            timeout=httpx.Timeout(120, connect=5),
            trust_env=httpx.URL(url).host not in {"localhost", "127.0.0.1", "::1"},
        ) as client:
            yield cls(client, embedding_model, chat_model)

    # 所有上游请求的公共入口。区分连接失败、等待超时、权限问题与业务失败。
    async def request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = await self.client.request(method, path, **kwargs)
        except httpx.TimeoutException as error:
            raise RAGFlowError("RAGFlow 响应超时，请刷新状态后重试。", 504) from error
        except httpx.RequestError as error:
            raise RAGFlowError("无法连接 RAGFlow，请检查服务地址和运行状态。", 503) from error

        if response.status_code in (401, 403):
            raise RAGFlowError("RAGFlow 拒绝访问，请检查 API 密钥和账户权限。")
        try:
            envelope = response.json()
        except ValueError as error:
            raise RAGFlowError("RAGFlow 返回了非 JSON 响应，请检查服务地址和 API 版本。") from error
        if not isinstance(envelope, dict) or "code" not in envelope:
            raise RAGFlowError("RAGFlow 返回了无法识别的响应。")
        # 即使 HTTP 为 200，业务码非零也必须报错。调用者只接收成功响应中的 data。
        if not response.is_success or envelope["code"] != 0:
            message = envelope.get("message") or f"错误码 {envelope['code']}"
            raise RAGFlowError(f"RAGFlow：{message}")
        return envelope.get("data")

    # 每页取 100 条，直到不足一页。兼容直接返回数组和包在 docs、chats 字段中的数组。
    async def list_all(self, path: str, field: str | None = None, **filters: str) -> list[dict]:
        records = []
        page = 1
        while True:
            data = await self.request("GET", path, params={"page": page, "page_size": 100, **filters})
            batch = data.get(field) if field and isinstance(data, dict) else data
            if not isinstance(batch, list):
                raise RAGFlowError("RAGFlow 返回的列表格式不正确。")
            records.extend(batch)
            if len(batch) < 100:
                return records
            page += 1

    # 新库采用中文和通用解析器。未指定向量模型时由 RAGFlow 使用默认配置。
    async def create_dataset(self, name: str) -> dict:
        payload = {
            "name": name,
            "language": "Chinese",
            "parse_type": 1,
            "parser_id": "general",
        }
        if self.embedding_model:
            payload["embedding_model"] = self.embedding_model
        return await self.request("POST", "datasets", json=payload)

    # 用知识库编号生成稳定助手名。助手决定检索哪个库，同一助手下可以有多段对话。
    async def assistant_for(self, dataset_id: str) -> str:
        name = f"MarsRAG {dataset_id}"
        async with self.assistant_lock:
            chats = await self.list_all("chats", "chats", keywords=name)
            for chat in chats:
                if chat["name"] == name:
                    # 搜索命中同名助手后还要核对绑定库。仅迁移已知旧提示词，保留会话和原模型参数。
                    if chat["dataset_ids"] == [dataset_id]:
                        config = chat.get("prompt_config") or {}
                        if config.get("system") in (PREVIOUS_ASSISTANT_PROMPT, LEGACY_ASSISTANT_PROMPT):
                            await self.request("PATCH", f"chats/{chat['id']}", json={
                                "prompt_config": {**config, "system": ASSISTANT_PROMPT, "refine_multiturn": False},
                                "llm_setting": {**ANSWER_SETTINGS, **(chat.get("llm_setting") or {})},
                            })
                        return chat["id"]
                    raise RAGFlowError("同名问答助手绑定了其他知识库，请在 RAGFlow 中检查该助手。", 409)

            payload = {
                "name": name,
                "dataset_ids": [dataset_id],
                "llm_setting": ANSWER_SETTINGS,
                "prompt_config": {
                    "system": ASSISTANT_PROMPT,
                    "parameters": [{"key": "knowledge", "optional": False}],
                    "empty_response": INSUFFICIENT_EVIDENCE,
                    # 请求返回引用，关闭上游自动追问改写，本项目可在资料优先模式自行补全问题。
                    "quote": True,
                    "refine_multiturn": False,
                },
            }
            if self.chat_model:
                payload["llm_id"] = self.chat_model
            chat = await self.request("POST", "chats", json=payload)
            return chat["id"]

    # 由 main.chat 调用。返回正文、会话编号和能与正文对应的片段。
    async def ask(self, dataset_id: str, question: str, session_id: str | None) -> dict:
        chat_id = None
        # “123？”这类纯数字需要语境。向上游核对真实用户历史，避免依赖浏览器伪造的上下文。
        if question.rstrip("?!？！。 \t").isdecimal():
            history = []
            if session_id is not None:
                chat_id = await self.assistant_for(dataset_id)
                history = await self._session_user_questions(chat_id, session_id)
            if not any(character.isalpha() for previous in history for character in previous):
                raise RAGFlowError(
                    "只收到一个数字。请补充它指什么，例如文档编号、时延或故障代码。",
                    status=422, reason="question_needs_context",
                )
        # 区分助手和会话。首次提问建会话，追问传回已有 session_id，整段接收答案后统一核验。
        chat_id = chat_id or await self.assistant_for(dataset_id)
        if session_id is None:
            session_id = await self._create_session(chat_id, question)
        answer = await self.request(
            "POST", "chat/completions",
            json={"chat_id": chat_id, "session_id": session_id, "question": question, "stream": False},
        )
        if not isinstance(answer, dict) or not isinstance(answer.get("answer"), str) or not answer["answer"].strip():
            raise RAGFlowError("RAGFlow 没有返回有效答案。")
        # 拒绝错配的会话编号，以免把其他会话的回答写入当前历史。
        if answer.get("session_id", session_id) != session_id:
            raise RAGFlowError("RAGFlow 返回的会话编号与当前会话不一致。")
        text = answer["answer"].strip()
        # 候选片段可能多于正文实际引用。取标记编号与非空片段的交集，不按过滤后的顺序重新编号。
        cited_indices = {int(match.group(1) or match.group(2)) for match in CITATION_MARKER.finditer(text)}
        sources = [
            source for source in sources_from(answer.get("reference"))
            if source["index"] in cited_indices
            and isinstance(source["content"], str) and source["content"].strip()
        ]
        is_refusal = CITATION_MARKER.sub("", text).strip() == INSUFFICIENT_EVIDENCE
        # 缺证或引用完全失配时不展示候选原文。有匹配只能说明来源可定位，事实仍需对照原文。
        if is_refusal or not sources:
            return {"answer": INSUFFICIENT_EVIDENCE, "session_id": session_id, "sources": []}
        # 部分引用失效时删掉悬空标记，再整理尾部误带的缺证提示和被拆开的英文缩写。
        available_indices = {source["index"] for source in sources}
        text = CITATION_MARKER.sub(
            lambda match: match[0] if int(match[1] or match[2]) in available_indices else "",
            text,
        ).strip().removesuffix(INSUFFICIENT_EVIDENCE).rstrip()
        text = ACRONYM_SPLITTING_CITATION.sub(r"\g<prefix>\g<suffix> \g<marker>", text)
        return {
            "answer": text,
            "session_id": session_id,
            "sources": sources,
        }

    # 固定寒暄也要有会话编号。已有会话先核对归属，这条路径不提交生成请求。
    async def ensure_session(self, dataset_id: str, question: str, session_id: str | None) -> str:
        chat_id = await self.assistant_for(dataset_id)
        if session_id is None:
            return await self._create_session(chat_id, question)
        await self._session_user_questions(chat_id, session_id)
        return session_id

    # 截取前 60 个字符作为上游会话名，完整问题仍由问答接口发送。
    async def _create_session(self, chat_id: str, question: str) -> str:
        session = await self.request("POST", f"chats/{chat_id}/sessions", json={"name": question[:60]})
        return session["id"]

    # 实测脚本用此入口核对两轮用户消息的保存顺序。
    async def session_user_questions(self, dataset_id: str, session_id: str) -> list[str]:
        chat_id = await self.assistant_for(dataset_id)
        return await self._session_user_questions(chat_id, session_id)

    # 同时核对会话和助手编号，只提取用户发言，避免用助手自己的话给纯数字补背景。
    async def _session_user_questions(self, chat_id: str, session_id: str) -> list[str]:
        session = await self.request("GET", f"chats/{chat_id}/sessions/{session_id}")
        if (not isinstance(session, dict) or session.get("id") != session_id
                or session.get("chat_id") != chat_id or not isinstance(session.get("messages"), list)):
            raise RAGFlowError("RAGFlow 返回的会话记录格式不正确。")
        return [
            message["content"] for message in session["messages"]
            if isinstance(message, dict) and message.get("role") == "user"
            and isinstance(message.get("content"), str)
        ]


# 统一聊天 reference 和检索结果。chunks 可能是列表，也可能是按编号索引的字典。
def sources_from(reference: dict | None) -> list[dict]:
    chunks = (reference or {}).get("chunks") or []
    indexed_chunks = chunks.items() if isinstance(chunks, dict) else enumerate(chunks)
    sources = []
    for index, chunk in indexed_chunks:
        if not isinstance(chunk, dict):
            continue
        # 不同版本使用不同文档名、正文键。统一后前端和评测脚本可用同一套字段。
        sources.append({
            "index": int(index) if str(index).isdigit() else len(sources),
            "document_id": chunk.get("document_id") or chunk.get("doc_id"),
            "document_name": (
                chunk.get("document_name") or chunk.get("document_keyword")
                or chunk.get("docnm_kwd") or chunk.get("doc_name") or "未命名文档"
            ),
            "content": chunk.get("content") or chunk.get("content_with_weight") or "",
            "similarity": chunk.get("similarity"),
        })
    return sources
