"""使用真实 RAGFlow 检查三库、检索与多轮问答，可选补齐样本并解析。"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep

from fastapi.testclient import TestClient

from backend.main import MEDIA_TYPES, ROOT, app
from backend.ragflow import CITATION_MARKER, INSUFFICIENT_EVIDENCE, RAGFlowError


COMMUNICATION = "地火通信与轨道中继"
MISSIONS = "火星车任务与故障案例"
CORPUS = ROOT / "frontend" / "samples"
ACCEPTANCE = ROOT / "runs"
FORMATS = ACCEPTANCE / "formats"
RECORDS = ACCEPTANCE / "verification"
WEIGHTS = (0.8, 0.2)
ROVER_NAME_QUESTION = "为什么火星车叫毅力号？"
ROVER_NAME_FOLLOWUP = "是谁想出这个名字的？"

# 每道检索题固定目标文档主名，不含扩展名，以便兼容 PDF、DOCX 和 TXT。
SEARCH_CASES = (
    (COMMUNICATION, "火星车的轨道中继链路是什么？", "01 火星中继网络"),
    (COMMUNICATION, "火星车看不到地球时，照片如何绕个路传回来？", "01 火星中继网络"),
    (COMMUNICATION, "地火无线电信号的单程传播时延范围是多少？", "02 地火信号时延"),
    (MISSIONS, "毅力号如何用 AutoNav 在驶向目标时绕开岩块？", "02 自主驾驶 AutoNav"),
    (MISSIONS, ROVER_NAME_QUESTION, "06 毅力号命名"),
    (MISSIONS, "Perseverance 这个名字是怎么来的？", "06 毅力号命名"),
)
# 每行记录知识库、问题、目标文档和人工核对要点。目标为 None 的题检查缺证拒答。
CHAT_CASES = (
    (COMMUNICATION, "火星车看不到地球时，照片怎么传回来？", "01 火星中继网络", "轨道器中继，再传至地球地面站。"),
    (COMMUNICATION, "那地球发一道指令过去，传播要多久？", "02 地火信号时延", "单程约 3 至 22.4 分钟，视地火距离而定。"),
    (COMMUNICATION, "2023 年合日期间为什么暂停发送指令？", "04 火星合日通信安排", "太阳日冕可能干扰信号，可预先安排部分活动。"),
    (MISSIONS, "AutoNav 如何避开岩块？", "02 自主驾驶 AutoNav", "根据相机图像建图，识别危险并规划绕行。"),
    (MISSIONS, "2026 年 11 月 19 日通报中，毅力号怎么保持对地通信？", "05 毅力号 UHF 通信故障", "用 X 波段高增益天线直连 DSN，优先传诊断数据。"),
    (MISSIONS, "2018 年的沙尘暴为什么会让机遇号失联？", "04 机遇号沙尘暴失联", "阳光被遮蔽，太阳能供电不足。"),
    (MISSIONS, "土星环的主要成分是什么？", None, "说明火星车任务资料不足，不给出无依据的答案。"),
    (MISSIONS, ROVER_NAME_QUESTION, "06 毅力号命名",
     "NASA 通过学生征名比赛选出 Perseverance，含义是坚持不懈，呼应探索火星面对挫折仍要坚持。"),
    (MISSIONS, ROVER_NAME_FOLLOWUP, "06 毅力号命名",
     "沿用上一轮的毅力号命名话题，明确提出名字的是学生 Alex Mather。"),
    (MISSIONS, "Perseverance 这个英文名是什么意思？", "06 毅力号命名",
     "指毅力、坚持不懈，是火星 2020 任务火星车的专名。"),
    (MISSIONS, "好奇号和毅力号是同一辆车吗？", "07 NASA 火星车一览",
     "两辆不同的车，分别在盖尔和杰泽罗着陆，任务重点有别。"),
    (MISSIONS, "毅力号去火星主要找什么？为什么去杰泽罗？", "08 毅力号任务与杰泽罗",
     "寻找古老微生物生命的痕迹，杰泽罗昔日湖泊和三角洲的沉积物可能保存线索。"),
    (MISSIONS, "毅力号是靠晒太阳供电的吗？", "09 火星车供电",
     "主电源是 MMRTG，把钚-238 的衰变热转成电能。"),
    (MISSIONS, "毅力号带去的那架小飞机叫什么？真的飞起来了吗？", "10 机智号火星直升机",
     "机智号（Ingenuity），于 2021 年 4 月 19 日首次飞行。"),
    (MISSIONS, "火星车真的能从火星大气里弄出氧气吗？", "11 MOXIE 火星制氧实验",
     "MOXIE 用火星大气的二氧化碳制氧，16 次试验共约 122 克，属于技术试验。"),
    (MISSIONS, "毅力号下周三计划开多少米？", None,
     "资料未包含未来的具体行驶安排，应说明资料不足。"),
)
# 只有表中指定的追问沿用前一问的会话，其他问题相互独立。
FOLLOWUP_QUESTIONS = {
    CHAT_CASES[1][1]: CHAT_CASES[0][1],
    ROVER_NAME_FOLLOWUP: ROVER_NAME_QUESTION,
}


class VerificationError(Exception):
    pass


# TestClient 省去启动 8000 的步骤。后端仍会连接真实 RAGFlow，错误由验收脚本记录。
def request(client, method, path, **kwargs):
    response = client.request(method, "/api/" + path, **kwargs)
    data = response.json()
    if not response.is_success:
        raise VerificationError(str(data.get("detail", response.status_code)))
    return data


# 按不含扩展名的文件名匹配，允许导入样本使用与预览稿不同的格式。
def find_documents(client, dataset_id, filenames):
    documents = request(client, "GET", f"datasets/{dataset_id}/documents")
    matched = {}
    for document in documents:
        path = Path(document["name"])
        if path.stem in filenames and path.suffix.lower() in MEDIA_TYPES:
            # 同名的格式化文档和 TXT 共存时，优先保留已建索引的一份。
            if path.stem not in matched or indexed(document):
                matched[path.stem] = document
    return matched


# 同时检查完成状态和非零片段，避免把只有文件名的空索引当作成功。
def indexed(document):
    return document["status"] == "DONE" and document["chunk_count"] > 0


# 只有显式传入导入选项才创建缺失库、补传文件和提交解析。已有同名文件予以复用。
def check_library(client, name, existing, import_samples, timeout):
    files = {path.stem: path for path in sorted((CORPUS / name).glob("*.txt"))}
    if len(files) < 5:
        raise VerificationError(f"「{name}」的项目资料少于五份。")
    dataset = existing.get(name)
    if dataset is None and import_samples:
        dataset = request(client, "POST", "datasets", json={"name": name})
        if dataset["name"] != name:
            raise VerificationError(f"实际创建的库名为「{dataset['name']}」，请检查是否有同名知识库。")
    if dataset is None:
        raise VerificationError(f"找不到知识库「{name}」。")

    dataset_id = dataset["id"]
    prefix = f"datasets/{dataset_id}/documents"
    documents = find_documents(client, dataset_id, files)
    if import_samples:
        for stem, original in files.items():
            if stem not in documents:
                # 优先使用验收目录中同名的 PDF 或 DOCX，没有对应格式再上传内置 TXT。
                asset = next(
                    (candidate for suffix in (".pdf", ".docx")
                     if (candidate := FORMATS / (stem + suffix)).is_file()),
                    original,
                )
                with asset.open("rb") as file:
                    request(client, "POST", prefix, files={"file": (asset.name, file, MEDIA_TYPES[asset.suffix])})
        documents = find_documents(client, dataset_id, files)
        for document in documents.values():
            if not indexed(document) and document["status"] not in {"RUNNING", "SCHEDULE"}:
                request(client, "POST", f"{prefix}/{document['id']}/parse")

        # 每两秒重查一次。按单库设置截止时间，遇到明确失败或取消就提前结束。
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            documents = find_documents(client, dataset_id, files)
            if len(documents) == len(files) and all(indexed(item) for item in documents.values()):
                break
            if any(item["status"] in {"FAIL", "CANCEL"} for item in documents.values()):
                break
            sleep(2)

    pending = [name for name in files if name not in documents or not indexed(documents[name])]
    if pending:
        status = ", ".join(f"{name}（{documents.get(name, {}).get('status', '未入库')}）" for name in pending)
        raise VerificationError(f"文档未完成解析或未生成片段：{status}")
    return {"dataset_id": dataset_id, "documents": list(documents.values())}


# 同题对照两档关键词权重。先取 24 个候选片段，按文档首次出现顺序去重，再评前五。
def search_case(client, dataset, question, expected):
    comparisons = []
    for weight in WEIGHTS:
        start = monotonic()
        response = request(client, "POST", f"datasets/{dataset}/retrieve", json={
            "question": question, "page_size": 24, "keywords_similarity_weight": weight,
        })
        ranked = list(dict.fromkeys(source["document_name"] for source in response["sources"]))[:5]
        rank = next((index for index, name in enumerate(ranked, 1) if Path(name).stem == expected), None)
        comparisons.append({
            "关键词权重": weight, "毫秒": round((monotonic() - start) * 1000),
            "前五份文档": ranked, "命中排名": rank, "Recall@5": int(rank is not None),
            "倒数排名": round(1 / rank, 4) if rank else 0,
        })
    return comparisons


# 只认答案正文中可映射到来源的编号，按出现顺序去重。
def cited_documents(answer, sources):
    names_by_index = {source["index"]: source["document_name"] for source in sources}
    names = []
    for marker in CITATION_MARKER.finditer(answer):
        index = marker.group(1) or marker.group(2)
        if index is not None and (name := names_by_index.get(int(index))):
            names.append(name)
    return list(dict.fromkeys(names))


# 先验收入库，再检查空文件错误、单库检索和问答。单库失败不会阻断其他库的验收。
def verify(client, existing, import_samples, timeout):
    results, datasets = [], {}
    for name in (COMMUNICATION, MISSIONS, "火星车科学仪器与观测"):
        try:
            result = check_library(client, name, existing, import_samples, timeout)
            datasets[name] = result["dataset_id"]
            results.append({"用例": f"入库与解析：{name}", "状态": "通过", "记录": result})
        except VerificationError as error:
            results.append({"用例": f"入库与解析：{name}", "状态": "失败", "原因": str(error)})

    if not datasets:
        return results
    dataset_id = next(iter(datasets.values()))
    empty = client.post(f"/api/datasets/{dataset_id}/documents", files={"file": ("empty.txt", b"")})
    results.append({"用例": "拒绝空文档", "状态": "通过" if empty.status_code == 400 else "失败", "HTTP": empty.status_code})

    for name, question, expected in SEARCH_CASES:
        row = {"用例": question, "知识库": name, "标注文档": expected}
        if name not in datasets:
            results.append({**row, "状态": "未运行", "原因": "知识库准备失败"})
            continue
        try:
            comparisons = search_case(client, datasets[name], question, expected)
            status = "通过" if any(item["命中排名"] for item in comparisons) else "失败"
            results.append({**row, "状态": status, "对照结果": comparisons})
        except VerificationError as error:
            results.append({**row, "状态": "失败", "原因": str(error)})

    # 键由库名和原问题组成，防止跨库续用会话。请求省略 mode，使用后端默认严格模式。
    sessions = {}
    for name, question, expected, reference in CHAT_CASES:
        row = {"用例": question, "知识库": name, "标注文档": expected, "参考要点": reference}
        previous_question = FOLLOWUP_QUESTIONS.get(question)
        session = sessions.get((name, previous_question))
        if name not in datasets or (previous_question and not session):
            results.append({**row, "状态": "未运行", "原因": "知识库或首轮问答未准备好"})
            continue
        try:
            response = request(client, "POST", f"datasets/{datasets[name]}/chat",
                               json={"question": question, "session_id": session})
            sessions[name, question] = response["session_id"]
            sources = response["sources"]
            cited = cited_documents(response["answer"], sources)
            row.update({"正文引用文档": cited, "续用会话": None, "真实回复": response})
            if expected is not None:
                row["正文引用命中标注文档"] = any(Path(document).stem == expected for document in cited)
            problems = []
            if row.get("正文引用命中标注文档") is False:
                problems.append("答案正文未引用标注文档。")
            if expected is None and (response["answer"] != INSUFFICIENT_EVIDENCE or sources):
                problems.append("库外问题应明确提示资料不足，且不展示参考片段。")
            if previous_question:
                # 回查上游保存的用户消息，确认首问与追问按预期顺序出现。
                history = client.portal.call(
                    client.app.state.ragflow.session_user_questions, datasets[name], session,
                )
                row["RAGFlow 会话中的用户消息"] = history
                row["续用会话"] = session == response["session_id"] and history == [previous_question, question]
                if not row["续用会话"]:
                    problems.append("RAGFlow 会话记录未按顺序保存两轮提问。")
            if problems:
                row["原因"] = "".join(problems)
            row["状态"] = "失败" if problems else ("通过" if expected is None else "待核对答案")
            results.append(row)
        except (VerificationError, RAGFlowError) as error:
            results.append({**row, "状态": "失败", "原因": str(error)})
    return results


# 在仓库根目录执行 python -m tests.verify_mars。即使不导入，也会真实提问和写验收文件。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import-samples", action="store_true", help="创建缺少的知识库，补齐资料并解析")
    parser.add_argument("--parse-timeout", type=int, default=180, help="等待单个知识库解析的秒数")
    args = parser.parse_args()
    if args.parse_timeout < 1:
        parser.error("--parse-timeout 至少为 1 秒")

    with TestClient(app) as client:
        try:
            existing = {item["name"]: item for item in request(client, "GET", "datasets")}
        except VerificationError as error:
            print(f"实测尚未开始。{error}")
            return 2
        results = verify(client, existing, args.import_samples, args.parse_timeout)

    now = datetime.now().astimezone()
    output = RECORDS / f"RAGFlow实测记录-{now.strftime('%Y%m%d-%H%M%S-%f')}.json"
    # 有且只有一份标注文档，前五命中记 1。倒数排名按 1/名次计分，前五未命中记 0。
    search_summary = {}
    for weight in WEIGHTS:
        trials = [trial for row in results for trial in row.get("对照结果", []) if trial["关键词权重"] == weight]
        if trials:
            search_summary[str(weight)] = {
                "查询数": len(trials),
                "平均 Recall@5": round(sum(item["Recall@5"] for item in trials) / len(trials), 4),
                "MRR@5": round(sum(item["倒数排名"] for item in trials) / len(trials), 4),
            }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "执行时间": now.isoformat(), "检索汇总": search_summary, "用例": results,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for result in results:
        print(f"{result['状态']}  {result['用例']}")
    print(f"实测记录已保存至 {output.relative_to(ROOT)}。报告填写前需核对真实答复和引用。")
    return int(any(row["状态"] in {"失败", "未运行"} for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
