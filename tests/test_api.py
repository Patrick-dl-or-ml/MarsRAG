# 离线回归。执行 python -m unittest tests.test_api -v。
import json
import os
import unittest
from contextlib import contextmanager
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

from backend.chat_support import ChatCompanion
from backend.main import ROOT, app
from backend.ragflow import ASSISTANT_PROMPT, INSUFFICIENT_EVIDENCE, PREVIOUS_ASSISTANT_PROMPT, RAGFlow
from tests import verify_mars


# 模拟上游的响应外壳，业务码与 HTTP 状态码可独立测试。
def reply(data=None, code=0, message="success"):
    return httpx.Response(200, json={"code": code, "message": message, "data": data})


# TestClient 运行真实 FastAPI 路由，MockTransport 按顺序提供假响应。
# 用 calls 核对后端实际发出的路径、请求体和调用次数，无需启动 Docker。
@contextmanager
def client_for(*responses):
    calls = []

    def upstream(request):
        calls.append(request)
        return responses[len(calls) - 1]

    with patch.dict(os.environ, {"RAGFLOW_BASE_URL": "", "RAGFLOW_API_KEY": ""}):
        with TestClient(app) as client:
            app.state.ragflow = RAGFlow(httpx.AsyncClient(
                base_url="http://ragflow.test/api/v1/",
                transport=httpx.MockTransport(upstream),
            ))
            try:
                yield client, calls
            finally:
                client.portal.call(app.state.ragflow.client.aclose)


class SystemTests(unittest.TestCase):
    # 静态页面即使没有上游也能打开，访问知识库则应得到可识别的配置提示。
    def test_web_pages(self):
        with client_for() as (client, calls):
            for url in ("/", "/knowledge", "/chat", "/design", "/static/app.js", "/static/styles.css"):
                with self.subTest(url=url):
                    self.assertEqual(client.get(url).status_code, 200)
        self.assertFalse(calls)

    def test_missing_configuration(self):
        with patch.dict(os.environ, {"RAGFLOW_BASE_URL": "", "RAGFLOW_API_KEY": ""}):
            with TestClient(app) as client:
                result = client.get("/api/datasets")
        self.assertEqual(result.status_code, 503)
        self.assertIn(".env", result.json()["detail"])
        self.assertEqual(result.json()["reason"], "not_configured")

    def test_create_dataset(self):
        with client_for(reply({"id": "kb1", "name": "自然语言处理基础"})) as (client, calls):
            result = client.post("/api/datasets", json={"name": " 自然语言处理基础 "})
        self.assertEqual(result.status_code, 201)
        self.assertEqual(result.json()["id"], "kb1")
        self.assertEqual(json.loads(calls[0].content), {
            "name": "自然语言处理基础", "language": "Chinese", "parse_type": 1, "parser_id": "general",
        })

    # 用一个满页和一个尾页验证翻页，不让第 101 个知识库丢失。
    def test_list_datasets_with_pagination(self):
        first = [{"id": f"kb{i}", "name": str(i), "document_count": 5} for i in range(100)]
        with client_for(reply(first), reply([{"id": "next", "name": "虚构校园服务"}])) as (client, calls):
            result = client.get("/api/datasets")
        self.assertEqual(len(result.json()), 101)
        self.assertEqual(calls[1].url.params["page"], "2")
        self.assertEqual(result.json()[0]["document_count"], 5)

    # 检查三种上传类型以及拒绝条件，非法文件必须在本地拦截。
    def test_upload_txt_pdf_docx(self):
        # Transport tests only. RAGFlow owns the actual format parsers.
        assets = {
            "network.txt": (ROOT / "frontend/samples/地火通信与轨道中继/01 火星中继网络.txt").read_bytes(),
            "sample.pdf": b"%PDF-1.4\n%%EOF",
            "sample.docx": b"PK\x03\x04test",
        }
        for filename, content in assets.items():
            with self.subTest(asset=filename):
                with client_for(reply([{"id": "doc1", "name": filename}])) as (client, calls):
                    result = client.post("/api/datasets/kb1/documents", files={"file": (filename, content)})
                self.assertEqual(result.status_code, 201)
                self.assertIn(b'name="file"', calls[0].content)
                self.assertIn(content, calls[0].content)

    def test_reject_invalid_uploads(self):
        with client_for() as (client, calls):
            for name, content, code in (("x.exe", b"x", 415), ("empty.txt", b"", 400)):
                with self.subTest(name=name):
                    response = client.post("/api/datasets/kb1/documents", files={"file": (name, content)})
                    self.assertEqual(response.status_code, code)
        self.assertFalse(calls)

    # 提交解析和查询进度是两次请求，验证状态转换和前端所需字段。
    def test_parse_and_show_status(self):
        with client_for(reply(), reply({"docs": [
            {"id": "doc1", "name": "01 分词.txt", "run": "1", "progress": 0.35},
            {"id": "doc2", "name": "02 TF-IDF.txt", "run": "DONE", "chunk_count": 3},
            {"id": "doc3", "name": "03 词向量.txt", "run": "4", "progress_msg": "模型不可用"},
            {"id": "doc4", "name": "04 中继通信.pdf", "ingestion_status": "COMPLETED",
             "status": "1", "chunk_count": 1},
            {"id": "doc5", "name": "05 自主导航.docx", "ingestion_status": "SCHEDULED",
             "status": "1"},
        ]})) as (client, calls):
            started = client.post("/api/datasets/kb1/documents/doc1/parse")
            documents = client.get("/api/datasets/kb1/documents").json()
        self.assertEqual(started.status_code, 202)
        self.assertEqual(calls[0].url.path, "/api/v1/datasets/kb1/chunks")
        self.assertEqual(json.loads(calls[0].content), {"document_ids": ["doc1"]})
        self.assertEqual([(d["status"], d["chunk_count"]) for d in documents],
                         [("RUNNING", 0), ("DONE", 3), ("FAIL", 0), ("DONE", 1), ("SCHEDULE", 0)])
        self.assertEqual(documents[2]["message"], "模型不可用")

    # 详情必须来自上游配置和实际片段，未解析或不属于当前库时不应继续取片段。
    def test_document_inspection_uses_parser_settings_and_indexed_chunks(self):
        document = {
            "id": "doc1", "name": "地火通信.pdf", "ingestion_status": "COMPLETED", "progress": 1,
            "chunk_method": "general", "chunk_count": 13, "token_count": 1248,
            "parser_config": {
                "Parser:installed": {"pdf": {"parse_method": "DeepDOC", "preprocess": ["main_content"]}},
                "GeneralChunker:installed": {"chunk_token_size": 512, "overlapped_percent": 0, "delimiters": ["\n", "。"]},
            },
            "progress_msg": ["开始解析", "已写入索引"], "process_duration": 2.31,
        }
        chunks = {"total": 13, "chunks": [{"available": True, "content": "可检索的片段",
                                          "positions": [[2, 9], [1, 200], [2, 14]]}]}
        with client_for(reply({"docs": [document]}), reply(chunks)) as (client, calls):
            response = client.get("/api/datasets/kb1/documents/doc1/inspection?page=2")
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["settings"], {"method": "general", "layout_engine": "DeepDOC",
                                             "extract_main_content": True, "target_tokens": 512,
                                             "overlap_percent": 0, "delimiters": ["\n", "。"]})
        self.assertEqual((result["status"], result["message"], result["total"], result["page"], result["duration_seconds"]),
                         ("DONE", "开始解析\n已写入索引", 13, 2, 2.31))
        self.assertEqual(result["chunks"], [{"content": "可检索的片段", "available": True, "pages": [1, 2]}])
        self.assertEqual(calls[0].url.params["id"], "doc1")
        self.assertEqual(calls[1].url.path, "/api/v1/datasets/kb1/documents/doc1/chunks")
        self.assertEqual(dict(calls[1].url.params), {"page": "2", "page_size": "12"})

    def test_document_inspection_avoids_chunk_lookup_when_unparsed_or_not_in_dataset(self):
        document = {"id": "doc1", "name": "草稿.txt", "run": "0"}
        with client_for(reply({"docs": [document]}), reply({"docs": [document]})) as (client, calls):
            unparsed = client.get("/api/datasets/kb1/documents/doc1/inspection")
            missing = client.get("/api/datasets/kb1/documents/other/inspection")
        self.assertEqual(unparsed.json()["chunks"], [])
        self.assertEqual(unparsed.json()["status"], "UNSTART")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(len(calls), 2)

    # 删除请求必须精确携带选中文档的 id。
    def test_delete_selected_document(self):
        with client_for(reply()) as (client, calls):
            result = client.delete("/api/datasets/kb1/documents/doc1")
        self.assertEqual(result.status_code, 204)
        self.assertEqual(json.loads(calls[0].content), {"ids": ["doc1"]})

    # 检索范围独立于实验权重，两者都要如实传给 RAGFlow。
    def test_retrieval_is_limited_to_selected_dataset(self):
        data = {"chunks": [{"document_keyword": "01 图书馆开放.txt", "content": "周末 09:00 开放"}]}
        with client_for(reply(data)) as (client, calls):
            result = client.post("/api/datasets/kb2/retrieve", json={"question": "图书馆周末何时开放？"})
        self.assertEqual(json.loads(calls[0].content)["dataset_ids"], ["kb2"])
        self.assertEqual(result.json()["sources"][0]["document_name"], "01 图书馆开放.txt")

    def test_retrieval_comparison_passes_weight_and_page_size(self):
        with client_for(reply({"chunks": []})) as (client, calls):
            result = client.post("/api/datasets/kb2/retrieve", json={
                "question": "火星车如何回传照片？", "page_size": 24, "keywords_similarity_weight": 0.8,
            })
        self.assertEqual(result.status_code, 200)
        self.assertEqual(json.loads(calls[0].content), {
            "dataset_ids": ["kb2"], "question": "火星车如何回传照片？",
            "page_size": 24, "keywords_similarity_weight": 0.8,
        })

    # 依次模拟查助手、建助手、建会话和生成，核对新建与续问走的请求序列。
    def test_first_question_creates_assistant_and_returns_sources(self):
        quote = {"document_name": "02 图书续借.txt", "content": "续借后延长 15 天。"}
        candidate = {"document_name": "01 其他文档.txt", "content": "候选资料"}
        with client_for(
            reply({"chats": []}), reply({"id": "chat2"}), reply({"id": "session2"}),
            reply({"answer": "延长 15 天。##0$$ [ID:7] " + INSUFFICIENT_EVIDENCE,
                   "reference": {"chunks": {"0": quote, "1": candidate}}}),
        ) as (client, calls):
            result = client.post("/api/datasets/kb2/chat", json={"question": "续借多久？"})
        self.assertEqual(result.json()["session_id"], "session2")
        self.assertEqual(result.json()["answer"], "延长 15 天。##0$$")
        self.assertEqual([s["content"] for s in result.json()["sources"]], [quote["content"]])
        self.assertEqual(json.loads(calls[1].content)["dataset_ids"], ["kb2"])
        self.assertEqual(json.loads(calls[3].content)["session_id"], "session2")

    def test_followup_reuses_session(self):
        assistant = {"name": "MarsRAG kb2", "id": "chat2", "dataset_ids": ["kb2"]}
        for session_id, status in (("session2", 200), ("other-session", 502)):
            with self.subTest(session_id=session_id):
                with client_for(
                    reply({"chats": [assistant]}), reply({"answer": "逾期时不能续借。", "session_id": session_id}),
                ) as (client, calls):
                    result = client.post("/api/datasets/kb2/chat", json={
                        "session_id": "session2", "question": "逾期了还可以吗？",
                    })
                self.assertEqual(result.status_code, status)
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[1].url.path, "/api/v1/chat/completions")
                self.assertEqual(json.loads(calls[1].content)["session_id"], "session2")

    # 升级旧提示时沿用原助手和会话，避免丢失历史。
    def test_existing_assistant_gets_new_prompt_without_replacing_session(self):
        assistant = {
            "name": "MarsRAG kb2", "id": "chat2", "dataset_ids": ["kb2"],
            "prompt_config": {"system": PREVIOUS_ASSISTANT_PROMPT, "quote": True},
            "llm_setting": {"temperature": 0.2},
        }
        with client_for(reply({"chats": [assistant]}), reply(), reply({"answer": "已查询。"})) as (client, calls):
            result = client.post("/api/datasets/kb2/chat", json={"session_id": "session2", "question": "多久？"})
        self.assertEqual(result.json()["session_id"], "session2")
        self.assertEqual(calls[1].method, "PATCH")
        self.assertEqual(calls[1].url.path, "/api/v1/chats/chat2")
        settings = json.loads(calls[1].content)
        self.assertEqual(settings["prompt_config"], {
            "system": ASSISTANT_PROMPT, "quote": True, "refine_multiturn": False,
        })
        self.assertEqual(settings["llm_setting"]["temperature"], 0.2)

    # 候选片段不等于有效引用，拒答时不应附带无关文档。
    def test_refusal_discards_unrelated_retrieval_candidates(self):
        assistant = {"name": "MarsRAG kb2", "id": "chat2", "dataset_ids": ["kb2"]}
        suggestion = {"document_name": "无关资料.txt", "content": "无关片段"}
        response = reply({"answer": INSUFFICIENT_EVIDENCE + " [ID:0]", "reference": {"chunks": [suggestion]}})
        with client_for(reply({"chats": [assistant]}), response) as (client, _):
            result = client.post("/api/datasets/kb2/chat", json={"session_id": "session2", "question": "库外问题"})
        self.assertEqual(result.json(), {"answer": INSUFFICIENT_EVIDENCE, "session_id": "session2", "sources": []})

    # 礼貌回应保留当前会话，避免为一句确认语调用检索生成。
    def test_acknowledgment_keeps_the_session_without_searching(self):
        assistant = {"name": "MarsRAG kb2", "id": "chat2", "dataset_ids": ["kb2"]}
        history = {"id": "session2", "chat_id": "chat2", "messages": []}
        with client_for(reply({"chats": [assistant]}), reply(history)) as (client, calls):
            result = client.post("/api/datasets/kb2/chat", json={"question": "ＯＫ！", "session_id": "session2"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["session_id"], "session2")
        self.assertEqual(result.json()["sources"], [])
        self.assertTrue(result.json()["answer"].startswith("好的"))
        self.assertEqual([request.method for request in calls], ["GET", "GET"])

    # 替身模型分别模拟追问改写、常识补充，严格模式不得调用它。
    def test_assisted_followup_rewrites_search_and_labels_the_supplement(self):
        assistant = {"name": "MarsRAG kb2", "id": "chat2", "dataset_ids": ["kb2"]}
        question = "那地球呢？"
        context = [{"role": "user", "content": "为什么要把车发射到火星？"}]
        rewrite = "为什么不需要发射探测车去地球地表？"
        supplement = "地面调查可以直接在地球上部署车辆。"
        companion = AsyncMock(spec=ChatCompanion)
        companion.resolve_question.return_value = rewrite
        companion.supplement.return_value = supplement
        with client_for(reply({"chats": [assistant]}), reply({"answer": INSUFFICIENT_EVIDENCE})) as (client, calls):
            client.app.state.chat_companion = companion
            result = client.post("/api/datasets/kb2/chat", json={
                "question": question, "session_id": "session2", "mode": "assisted", "context": context,
            })
        self.assertEqual(json.loads(calls[-1].content)["question"], rewrite)
        self.assertEqual(result.json(), {"answer": supplement, "session_id": "session2", "sources": [],
                                         "answer_kind": "general"})
        companion.supplement.assert_awaited_once_with(rewrite, context)

    def test_strict_mode_never_uses_the_supplement_model(self):
        assistant = {"name": "MarsRAG kb2", "id": "chat2", "dataset_ids": ["kb2"]}
        companion = AsyncMock(spec=ChatCompanion)
        with client_for(reply({"chats": [assistant]}), reply({"answer": INSUFFICIENT_EVIDENCE})) as (client, _):
            client.app.state.chat_companion = companion
            result = client.post("/api/datasets/kb2/chat", json={
                "question": "那地球呢？", "session_id": "session2", "mode": "strict",
            })
        self.assertEqual(result.json(), {"answer": INSUFFICIENT_EVIDENCE, "session_id": "session2", "sources": []})
        companion.resolve_question.assert_not_called()
        companion.supplement.assert_not_called()

    # 用悬空引用和缩写中插入引用两类边界输入检查答案整理。
    def test_answer_with_unresolved_citation_is_replaced_with_refusal(self):
        assistant = {"name": "MarsRAG kb2", "id": "chat2", "dataset_ids": ["kb2"]}
        candidate = {"document_name": "入库文档.txt", "content": "入库文档片段"}
        response = reply({"answer": "一个未经证实的回答 [ID:13]", "reference": {"chunks": [candidate]}})
        with client_for(reply({"chats": [assistant]}), response) as (client, _):
            result = client.post("/api/datasets/kb2/chat", json={"session_id": "session2", "question": "库外问题"})
        self.assertEqual(result.json(), {"answer": INSUFFICIENT_EVIDENCE, "session_id": "session2", "sources": []})

    def test_citation_does_not_split_an_acronym(self):
        assistant = {"name": "MarsRAG kb2", "id": "chat2", "dataset_ids": ["kb2"]}
        quote = {"document_name": "06 毅力号命名.txt", "content": "NASA 公布了名称。"}
        for before, after in (
            ("N [ID:0]ASA 公布了名称。", "NASA [ID:0] 公布了名称。"),
            ("NASA [ID:0]Perseverance 是一辆火星车。", "NASA [ID:0]Perseverance 是一辆火星车。"),
        ):
            with self.subTest(before=before):
                upstream = reply({"answer": before, "reference": {"chunks": [quote]}})
                with client_for(reply({"chats": [assistant]}), upstream) as (client, _):
                    result = client.post("/api/datasets/kb2/chat", json={"session_id": "session2", "question": "谁公布的？"})
                self.assertEqual(result.json()["answer"], after)
                self.assertEqual(result.json()["sources"][0]["document_name"], quote["document_name"])

    # 验收脚本还会回查上游保存的用户问题，防止只凭相同会话号判定多轮成功。
    def test_mars_followup_checks_persisted_user_messages(self):
        first, followup = verify_mars.CHAT_CASES[:2]
        assistant = {"name": "MarsRAG kb2", "id": "chat2", "dataset_ids": ["kb2"]}
        chat_list = reply({"chats": [assistant]})
        for history, expected_status in (([first[1], followup[1]], "待核对答案"), ([followup[1]], "失败")):
            with self.subTest(history=history):
                messages = [{"role": "assistant", "content": "你好"}]
                messages.extend({"role": "user", "content": question} for question in history)
                with (
                    patch.object(verify_mars, "CHAT_CASES", (first, followup)),
                    patch.object(verify_mars, "SEARCH_CASES", ()),
                    patch.object(verify_mars, "check_library", return_value={"dataset_id": "kb2"}),
                    client_for(
                        chat_list, reply({"id": "session2"}), reply({
                            "answer": "由轨道器中继。##0$$",
                            "reference": {"chunks": [{"document_name": first[2] + ".txt", "content": first[3]}]},
                        }),
                        chat_list, reply({
                            "answer": "约 **3 至 22.4 分钟。##0$$**",
                            "reference": {"chunks": [{"document_name": followup[2] + ".pdf", "content": followup[3]}]},
                        }),
                        chat_list, reply({"id": "session2", "chat_id": "chat2", "messages": messages}),
                    ) as (client, calls),
                ):
                    result = verify_mars.verify(client, {}, False, 1)[-1]
                self.assertEqual(calls[-1].method, "GET")
                self.assertEqual(calls[-1].url.path, "/api/v1/chats/chat2/sessions/session2")
                self.assertEqual(result["RAGFlow 会话中的用户消息"], history)
                self.assertTrue(result["正文引用命中标注文档"])
                self.assertEqual(result["状态"], expected_status)

    # 检查业务错误、空问题及纯数字缺少上下文时的提示和状态码。
    def test_upstream_business_error_is_visible(self):
        with client_for(reply(code=102, message="embedding model unavailable")) as (client, _):
            result = client.get("/api/datasets")
        self.assertEqual(result.status_code, 502)
        self.assertIn("embedding model unavailable", result.json()["detail"])

    def test_empty_question_is_rejected(self):
        with client_for() as (client, calls):
            result = client.post("/api/datasets/kb2/chat", json={"question": "  "})
        self.assertEqual(result.status_code, 422)
        self.assertFalse(calls)

    def test_number_without_context_gets_clarification(self):
        for question in ("111", " １１１？ "):
            with self.subTest(question=question), client_for() as (client, calls):
                result = client.post("/api/datasets/kb2/chat", json={"question": question})
                self.assertEqual(result.status_code, 422)
                self.assertEqual(result.json()["reason"], "question_needs_context")
                self.assertFalse(calls)

        assistant = {"name": "MarsRAG kb2", "id": "chat2", "dataset_ids": ["kb2"]}
        for previous, expected in (("111", 422), ("上一条说的是哪份文档编号？", 200)):
            with self.subTest(previous=previous):
                history = {"id": "session2", "chat_id": "chat2", "messages": [{"role": "user", "content": previous}]}
                with client_for(
                    reply({"chats": [assistant]}), reply(history), reply({"answer": INSUFFICIENT_EVIDENCE}),
                ) as (client, calls):
                    followup = client.post("/api/datasets/kb2/chat", json={"question": "111", "session_id": "session2"})
                self.assertEqual(followup.status_code, expected)
                if expected == 200:
                    self.assertEqual(json.loads(calls[-1].content)["session_id"], "session2")
                else:
                    self.assertEqual(followup.json()["reason"], "question_needs_context")
                    self.assertEqual(calls[-1].method, "GET")


if __name__ == "__main__":
    unittest.main()
