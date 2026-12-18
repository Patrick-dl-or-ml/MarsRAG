# MarsRAG · 火星探测跨语言检索与问答

[English](README.md) · [Français](README.fr.md) · [英文技术报告](docs/report.md)

一条法语问题，能否找到对应的中文任务资料？MarsRAG 提供四种检索方法的交互对照。每条结果可展开中文原文、法语摘要和 NASA 或 JPL 来源。另有独立的中文多轮问答工作区。

![三语检索对照页](docs/lab.png)

## 本地启动

在仓库根目录使用 Python 3.12，以下命令适用于 macOS 和 Linux。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

打开[检索实验页](http://127.0.0.1:8000/)。选择 C02F，比较同一个法语问题下，四种方法如何排列有关地火时延的资料。再选 M03P，观察自适应融合把正确文档从第五位降到第六位的反例。

- **无需配置即可复算**。200 道样例使用实测的向量余弦相似度，实时重算 BM25 和融合排名。自定义问题默认只走 BM25，可用 RIMFAX 试查。
- **实时向量检索**。本机 Ollama 备好 `qwen3-embedding:0.6b` 后，在仓库根目录的 `.env` 设置 `MARSRAG_EMBED_MODEL=qwen3-embedding:0.6b`，重启 Python 服务。题库之外的问题将实时计算向量。
- **中文问答**。打开[问答页](http://127.0.0.1:8000/chat)可查看 7 组预设问答。自由问答、上传和解析需要配置 RAGFlow，参考[英文说明](README.md)。请仅在本机运行，文档管理接口共用后端密钥，没有按用户隔离权限。

## 结果与限制

使用 40 篇中文资料，统一全库检索。题目包括中文 120 道、英文 40 道和法文 40 道。法语摘要只供阅读，不参与检索。

| 方法 | 首位命中 | 前五命中 | 法语首位命中 |
| --- | ---: | ---: | ---: |
| BM25 | 135/200 | 148/200 | 16/40 |
| 纯向量 | 183/200 | 199/200 | 39/40 |
| 等权排名融合 | 167/200 | 197/200 | 29/40 |
| 自适应排名融合 | 183/200 | 199/200 | 38/40 |

两个表现最好的方法各漏掉一道不同的题。当前证据不足以证明自适应融合普遍优于纯向量。题目根据语料构造，每道题只指定一篇目标文档。前五命中率衡量检索效果，不能用作生成答案的正确率。

## 离线核验

```sh
python -m unittest discover -s tests -v
python -m evaluation.benchmark
diff -ru evaluation/results runs/replay
```

[逐题排名](evaluation/results/ranks.csv) · [数据来源](docs/data.md) · [原创软件 MIT 许可](LICENSE)
