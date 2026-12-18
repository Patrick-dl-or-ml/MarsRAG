"""仅检索内置 TXT 的只读 BM25 索引。用户上传的文件由 RAGFlow 管理。"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import log
from pathlib import Path
import re
import unicodedata

# 目录名映射到 C、M、S，拼接文件名前两位得到稳定编号，如科学仪器第 06 份为 S06。
LIBRARIES = {'地火通信与轨道中继': 'C', '火星车任务与故障案例': 'M', '火星车科学仪器与观测': 'S'}


# 全半角和英文大小写归一。中文连续串取相邻两字，如“火星车”产生“火星”“星车”。
# 英文缩写和连续数字各自保留为一个词项，便于按 RIMFAX 这类设备名检索。
def tokens(text):
    normalized = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(c for c in normalized if not unicodedata.combining(c))
    words = re.findall(r'[一-鿿]+|[a-z]+|[0-9]+', folded)
    for word in words:
        if len(word) > 1 and '一' <= word[0] <= '鿿':
            yield from (word[i:i+2] for i in range(len(word)-1))
        else:
            yield word


# 每份资料对应一条记录。正文与链接供展示，Counter 保存词频，查询时无需再次分词。
@dataclass(frozen=True)
class Record:
    key: str
    library: str
    title: str
    paragraphs: tuple[str, ...]
    source: str
    counts: Counter


# 第一次查询时读取内置语料，之后在进程内复用。修改 TXT 后重启应用以重建缓存。
@lru_cache(maxsize=1)
def records():
    base = Path(__file__).resolve().parents[1]/'frontend'/'samples'
    result = []
    for name, prefix in LIBRARIES.items():
        for path in sorted((base/name).glob('*.txt')):
            # 按空行分段，首段是标题。末段只有通过 NASA 域名校验时才独立作为出处。
            title, *paragraphs, ref = re.split(r'\n\s*\n', path.read_text(encoding='utf-8').strip())
            link = ref.removeprefix('资料来源：')
            if not re.fullmatch(r'https://(?:[\w-]+\.)*nasa\.gov/\S+', link):
                paragraphs.append(ref)
                link = ''
            # 标题和正文参与词频统计，已单独提取的来源网址不计分。
            counts = Counter(tokens(re.sub(r'https?://\S+', '', '\n'.join([title, *paragraphs]))))
            result.append(Record(prefix+path.name[:2], name, title, tuple(paragraphs), link, counts))
    return tuple(result)


# 先按主题缩小候选集，再计算该范围内的平均长度和稀有程度。同一文档跨范围得分可变化。
def search_archive(query, scope='all', limit=5):
    docs = [d for d in records() if scope == 'all' or d.key[0] == scope]
    # 查询词去重，重复输入相同设备名不会让它被反复加分。
    query_terms = sorted(set(tokens(query)))
    if not query_terms or not docs:
        return []
    mean_length = sum(d.counts.total() for d in docs) / len(docs)
    # 含某词的文档越少，这个词的区分度越高。分母加 0.5 做平滑。
    idf = {t: log((len(docs)+1)/(0.5+sum(t in d.counts for d in docs))) for t in query_terms}
    ranked = []
    for doc in docs:
        # BM25 取 k1=1.5、b=0.75。按篇幅修正词频，2.5 即 k1+1，重复出现的增益逐渐减小。
        norm = 1.5*(.25+.75*doc.counts.total()/mean_length)
        score = sum(idf[t]*doc.counts[t]*2.5/(doc.counts[t]+norm) for t in query_terms if doc.counts[t])
        if score > 0:
            ranked.append((score, doc))
    # 只保留正分，分数相同按编号升序，截断后再舍入展示分数，保证排序稳定。
    ranked.sort(key=lambda r: (-r[0], r[1].key))
    return [dict(key=d.key, library=d.library, title=d.title, paragraphs=d.paragraphs,
                 source=d.source, score=round(s, 6)) for s,d in ranked[:limit]]
