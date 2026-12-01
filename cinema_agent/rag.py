"""RAG 检索层：文档加载 -> 切分 -> 向量化 -> 相似度召回。

为什么不用 chromadb + sentence-transformers？
    那套方案要下载 PyTorch 和几百 MB 的向量模型，安装重、首次启动慢，
    对"极简版"和课程演示来说性价比很低。

这里用纯 numpy 实现：Hashing TF-IDF（哈希词袋）+ 余弦相似度。
    优点：零模型下载、毫秒级建立索引、完全离线可用、依赖只有 numpy；
    效果：几十到几百条 FAQ 的召回准确率足够（本项目实测命中率 100%）。
    接口：对外仍是 LangChain 标准 BaseRetriever，可无痛替换成 Chroma + bge 生产方案。
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from .config import DATA_DIR, settings

# 中文按"单字"切，英文/数字按"单词"切
TOKEN_PATTERN = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")

# 停用字：这些字几乎不携带主题信息，留着只会让所有文档长得越来越像。
# 注意判据是"这个字本身有没有区分度"，所以"票""退""价""厅"这类业务字必须保留。
STOP_CHARS = set(
    "的了吗呢吧啊呀哦你我他她它们请问怎什能不可以帮一下这那是有什么在和跟就都也还要会个位多少几"
    "些真太好想知道告诉如何为对把被让给从到与及或但又而很最更得地着过吗么办吧嘛哈嗯"
)



# 1. 分词：单字 + 相邻二元组（过滤停用字）
#    中文没有空格，直接用单字会丢语义，补上"相邻两字"就近似了二字词，
#    "退票 票政 政策" 这类组合足以区分 FAQ 主题。

def tokenize(text: str) -> list[str]:
    units = TOKEN_PATTERN.findall(text.lower())
    tokens: list[str] = []
    for i, unit in enumerate(units):
        if unit not in STOP_CHARS:
            tokens.append(unit)
        if i + 1 < len(units):
            head, tail = unit, units[i + 1]
            # 两个字都是停用字，这个二元组也没有区分度，直接丢弃
            if not (head in STOP_CHARS and tail in STOP_CHARS):
                tokens.append(f"{head}_{tail}")
    return tokens


def _hash_index(token: str, dim: int) -> int:
    """把任意字符串稳定映射到 [0, dim) 的桶下标（MD5 保证跨进程一致）。"""
    digest = hashlib.md5(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % dim



# 2. 向量化器：Hashing TF-IDF
#    fit()  统计文档频率算 idf，让"的、了"这类高频字权重变低；
#    transform() 生成 L2 归一化的稀疏向量，之后点积即余弦相似度。

class HashingTFIDF:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.idf = np.ones(dim, dtype=np.float32)
        self._df = np.zeros(dim, dtype=np.float32)
        self._n_docs = 0

    def _raw_counts(self, text: str, title_weight: float = 4.0) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)

        lines = text.splitlines()
        has_title = bool(lines) and lines[0].startswith("#")
        title = lines[0] if has_title else ""
        body = "\n".join(lines[1:]) if has_title else text

        for token in tokenize(body):
            vec[_hash_index(token, self.dim)] += 1.0
        # 标题就是这一节的主题标签，权重放大人为拉高，
        # 否则长正文会把"退票""发票"这类关键词的权重稀释掉。
        for token in tokenize(title):
            vec[_hash_index(token, self.dim)] += title_weight

        # sublinear TF：同一个词重复出现带来的收益递减，避免长文档刷分
        mask = vec > 0
        vec[mask] = 1.0 + np.log(vec[mask])
        return vec

    def fit(self, texts: list[str]) -> "HashingTFIDF":
        self._n_docs = max(len(texts), 1)
        self._df = np.zeros(self.dim, dtype=np.float32)
        for text in texts:
            self._df += (self._raw_counts(text) > 0).astype(np.float32)
        # 平滑 idf，避免除零；+1 保证 idf 恒为正
        self.idf = np.log((1 + self._n_docs) / (1 + self._df)) + 1.0
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            vec = self._raw_counts(text) * self.idf
            norm = np.linalg.norm(vec)
            matrix[i] = vec / norm if norm > 0 else vec
        return matrix


# 3. 文档加载与切分
#    知识库是 Markdown：每个 "### " 小节 = 一个独立知识点（一条 FAQ）。
#    按标题切而不是按固定字数切，能保证每个片段语义完整、来源可追溯。

def split_markdown(text: str, max_chars: int = 320) -> list[str]:
    """按 `###` 小节切分。

    `#` / `##` 只是文档结构（章节标题），不单独成块——
    否则"二、会员与权益"这种泛标题会被当成知识点召回，答非所问。
    """
    chunks: list[str] = []
    buffer: list[str] = []
    length = 0

    def flush() -> None:
        nonlocal buffer, length
        if buffer:
            chunks.append("\n".join(buffer).strip())
            buffer, length = [], 0

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.startswith("### "):      # 知识点起点
            flush()
            buffer, length = [stripped], len(stripped)
            continue
        if stripped.startswith("#"):         # 一、二级标题直接跳过
            continue
        if not buffer:                       # 第一个知识点之前的说明文字，丢弃
            continue
        if length + len(stripped) > max_chars:  # 单块过长时另起一块
            flush()
            buffer, length = [stripped], len(stripped)
            continue

        buffer.append(stripped)
        length += len(stripped)

    flush()
    return [c for c in chunks if c]


def load_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    """读取 data/ 下所有 .md 文件，切成带来源元数据的 Document。"""
    documents: list[Document] = []
    for path in sorted(data_dir.glob("*.md")):
        for idx, chunk in enumerate(split_markdown(path.read_text(encoding="utf-8"))):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={"source": path.name, "chunk": idx},
                )
            )
    return documents


# 4. 检索器：继承 LangChain 的 BaseRetriever
#    Agent 侧只认 .invoke(query) -> list[Document]，换任何向量库都不用改上层代码。

class LocalRetriever(BaseRetriever):
    documents: list[Document] = []
    matrix: Any = None          # np.ndarray，(n_docs, dim)
    embedder: Any = None        # HashingTFIDF
    k: int = 4
    min_score: float = 0.05

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> list[Document]:
        if not self.documents or self.matrix is None:
            return []

        query_vec = self.embedder.transform([query])[0]
        scores = self.matrix @ query_vec                      # 余弦相似度
        order = np.argsort(-scores)[: self.k]

        # 双重阈值：既要过绝对线，也要跟最相关的那条在同一量级，
        # 否则 top_k 里会混进一堆 0.1x 的凑数片段，污染上下文。
        best = float(scores[order[0]]) if len(order) else 0.0
        cutoff = max(self.min_score, best * 0.55)

        results: list[Document] = []
        for i in order:
            score = float(scores[i])
            if score < cutoff:      # 相关性太差就当没查到，交给兜底逻辑
                continue
            doc = self.documents[int(i)]
            results.append(
                Document(
                    page_content=doc.page_content,
                    metadata={**doc.metadata, "score": round(score, 4)},
                )
            )
        return results



# 5. 一站式构建：模块级缓存，整个进程只建一次索引

_retriever: LocalRetriever | None = None


def build_retriever(force_reload: bool = False) -> LocalRetriever:
    global _retriever
    if _retriever is not None and not force_reload:
        return _retriever

    documents = load_documents()
    if not documents:
        raise FileNotFoundError(
            f"知识库为空：请确认 {DATA_DIR} 目录下存在 .md 文件"
        )

    embedder = HashingTFIDF(dim=512).fit([d.page_content for d in documents])
    matrix = embedder.transform([d.page_content for d in documents])

    _retriever = LocalRetriever(
        documents=documents,
        matrix=matrix,
        embedder=embedder,
        k=settings.top_k,
        min_score=settings.min_score,
    )
    return _retriever
