"""中文分词与 TF-IDF 相似计算的共享实现。

相似案例匹配、分拣台首页、意图预测原先各写了一遍分词与相似计算，
统一收拢到本模块；各入口的样本集合、阈值与无命中处理仍留在各自服务里。

既有切分口径（不要改动，否则两个评分入口的历史分数无法复算）：
- 中文按连续汉字段切双字 bigram，单字保留；
- 数字与英文按小写单词整体切分（不区分大小写）。
"""
from __future__ import annotations

from collections import Counter
from math import log, sqrt
import re


def tokenize(text: str) -> Counter:
    """中文双字 bigram、数字与英文小写单词的既有切分口径。"""
    chunks = re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", text.lower())
    tokens: Counter = Counter()
    for chunk in chunks:
        if chunk.isascii() or len(chunk) == 1:
            tokens[chunk] += 1
        else:
            for i in range(len(chunk) - 1):
                tokens[chunk[i : i + 2]] += 1
    return tokens


def tfidf_vector(
    counts: Counter,
    doc_count: int,
    freq: Counter,
    *,
    smooth_idf: bool = True,
) -> dict[str, float]:
    """由词频统计构建 TF-IDF 向量。

    smooth_idf=True：首页预测与意图预测口径 (1+log((1+N)/(1+f)))。
    smooth_idf=False：相似案例两两对比口径 log((N+1)/max(f,1))。
    """
    if smooth_idf:
        return {
            t: (1 + log(n)) * (1 + log((1 + doc_count) / (1 + freq[t])))
            for t, n in counts.items()
        }
    return {
        t: (1 + log(n)) * log((doc_count + 1) / max(freq[t], 1))
        for t, n in counts.items()
    }


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """两个稀疏向量的余弦相似度。"""
    dot = sum(v * b.get(t, 0) for t, v in a.items())
    na = sqrt(sum(v * v for v in a.values()))
    nb = sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0
