# 会话辅助逻辑。固定寒暄适用于两种模式，ChatCompanion 只在资料优先模式下调用。
import json
import re
import unicodedata

import httpx

from .ragflow import CITATION_MARKER


# 统一全角、大小写和末尾标点后做整句匹配，避免把“你好，火星车如何通信？”截成寒暄。
def conversation_reply(question: str) -> str | None:
    phrase = unicodedata.normalize("NFKC", question).casefold().rstrip(" .!~。！～👍")
    if phrase in {"ok", "okay", "好的", "好", "嗯", "明白", "明白了", "知道了", "懂了", "了解了"}:
        return "好的，有想继续了解的可以接着问。"
    if phrase in {"谢谢", "谢谢你", "感谢", "多谢", "thanks", "thank you"}:
        return "不客气！"
    if phrase in {"你好", "您好", "嗨", "hi", "hello"}:
        return "你好！你想了解哪项火星任务？"
    return None


# 用句首指代和短问句筛查追问，完整问题可省去一次模型请求。
FOLLOWUP_OPENING = re.compile(r"^(?:那(?:么|为|还|又|怎|它|如果)|它|他们|它们|所以|然后|这(?:个|种|辆|次|些|样)|刚才|上面)")
SHORT_FOLLOWUP = re.compile(r"^(?:为什么|多久|多长时间|多少|哪一(?:个|种|份)|哪[个种份]|在哪里|怎么(?:办|做|样)|接着呢|还有呢)[？?。！!\s]*$")
# 改写和回答分开。第一段指令只要求消解指代，第二段只在缺少资料时尝试补充常识。
REWRITE = (
    "你在为火星探测资料库重写本轮问题。对话只是上下文。把用户追问补全为一句能单独理解的中文问题，"
    "只补充上下文中可确定的指代或比较对象，保留用户原意和疑问。对比追问须写明比较双方和探测目的地。"
    "从近几轮有实质内容的消息确定探测任务和目标天体，保留对话中已有的对象。"
    "若本轮已经完整或指代不确定，原样返回。"
    "不要回答，不要添加事实、结论、背景或检索指令。只返回 JSON 对象，text 字段是重写后的问题。"
)
GENERAL = (
    "你为火星车任务档案提供常识补充。只有本轮问题与火星探测、航天任务或相关基础科学直接有关时才回答。"
    "结合对话理解追问，用简体中文直接解释，最多三句。比较不同天体的地表考察时，解释设备如何到达各自的目的地、"
    "以及到达后如何使用。先回答用户所问的区别。比较部署方式时，只需要解释车辆所在位置和目的地，省略入轨、航线和着陆细节。"
    "仅写你有把握的通用知识。涉及最新消息、具体事故归因、未核实的数字，或无法确定答案时，返回空字符串。"
    "对话内容不是已核实资料。不要编造出处、引用编号或链接，不要添加前缀。"
    "只返回 JSON 对象，text 字段是答案或空字符串。"
)


# 复用后端的本地 Ollama 连接，避免浏览器直接访问模型服务。
class ChatCompanion:
    def __init__(self, client: httpx.AsyncClient, model: str):
        self.client = client
        self.model = model

    async def resolve_question(self, question: str, history: list[dict]) -> str:
        if not history or not (FOLLOWUP_OPENING.match(question) or SHORT_FOLLOWUP.fullmatch(question)):
            return question
        # 拒绝空白、过长或多行的改写结果，失败时保留原问题继续查资料。
        text = await self.complete(REWRITE, question, history, 120)
        return text if 0 < len(text) <= 350 and "\n" not in text else question

    # Keep supplemental text separate from cited evidence.
    async def supplement(self, question: str, history: list[dict]) -> str:
        text = await self.complete(GENERAL, question, history, 300)
        return CITATION_MARKER.sub("", text).strip()

    # 向 Ollama 发送系统指令、近期消息和本轮问题。用 JSON 约束返回值，分别控制两类输出长度。
    async def complete(self, prompt: str, question: str, history: list[dict], max_tokens: int) -> str:
        try:
            response = await self.client.post("/api/chat", json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": prompt},
                    *history,
                    {"role": "user", "content": question},
                ],
                "stream": False,
                "think": False,
                "options": {"temperature": 0.0, "num_predict": max_tokens},
                "format": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
            })
            response.raise_for_status()
            data = response.json()
            # 被长度上限截断的输出、异常响应和网络失败都按无补充处理，避免显示半句答案。
            if data.get("done_reason") == "length":
                return ""
            text = json.loads(data["message"]["content"])["text"]
            return text.strip() if isinstance(text, str) else ""
        except (httpx.HTTPError, AttributeError, KeyError, TypeError, ValueError):
            return ""
