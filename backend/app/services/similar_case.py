"""相似案例领域服务：基于共享 TF-IDF 相似度查找历史案例，辅助客服判断分类参考。"""
from __future__ import annotations

from collections import Counter
from typing import Any

from app import score_evidence
from app.services.base import BaseModuleService
from app.store import store
from app.text_similarity import cosine, tfidf_vector, tokenize


def _sim_tokenize(text: str) -> Counter:
    """保留旧入口名；分词实现已收拢到 app.text_similarity.tokenize。"""
    return tokenize(text)


def _sim_score(a: str, b: str) -> float:
    """计算两段文本的 TF-IDF 余弦相似度（两文档独立语料口径，保持既有行为）。"""
    ta = tokenize(a)
    tb = tokenize(b)
    # Document frequency: how many docs each term appears in
    df = Counter()
    for term in set(ta):
        df[term] += 1
    for term in set(tb):
        df[term] += 1
    va = tfidf_vector(ta, 2, df, smooth_idf=False)
    vb = tfidf_vector(tb, 2, df, smooth_idf=False)
    return cosine(va, vb)


class SimilarCaseService(BaseModuleService):
    MODULE = "similar_case"
    ENTITY = "历史案例"
    OPERATION_TERM = "匹配案例"
    ACTION_HOLD = None
    LIST_FIELDS = ["参考咨询", "参考分类", "相似度分值", "匹配日期", "登记编号", "负责人", "生效版本", "备注说明"]
    REQUIRED_FIELDS = ["参考咨询", "参考分类", "相似度分值"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"匹配案例": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    def _confirmed_sources(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """评分当时的候选样本范围：已确认咨询记录 + 已确认历史案例。"""
        confirmed_inquiries = [
            row for row in store.rows("inquiry")
            if row.get("status") == "已确认"
        ]
        confirmed_cases = [
            row for row in store.rows(self.MODULE)
            if row.get("status") == "已确认"
        ]
        return confirmed_inquiries, confirmed_cases

    def _scored_candidates(
        self,
        inquiry_text: str,
        confirmed_inquiries: list[dict[str, Any]],
        confirmed_cases: list[dict[str, Any]],
    ) -> list[tuple[float, dict[str, Any], dict[str, Any]]]:
        scored: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
        for inq in confirmed_inquiries:
            content = inq.get("咨询内容", "")
            if content:
                sim = _sim_score(inquiry_text, content)
                if sim > 0.1:
                    scored.append((sim, {
                        "参考咨询": content,
                        "参考分类": inq.get("登记编号", ""),
                        "相似度分值": str(round(sim, 4)),
                        "source_type": "咨询记录",
                    }, inq))
        for case in confirmed_cases:
            ref = case.get("参考咨询", "")
            if ref:
                sim = _sim_score(inquiry_text, ref)
                if sim > 0.1:
                    scored.append((sim, case, case))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    def find_similar(self, inquiry_text: str, top_k: int = 5) -> list[dict[str, Any]]:
        """查找与咨询文本最相似的已确认历史案例。"""
        confirmed_inquiries, confirmed_cases = self._confirmed_sources()
        scored = self._scored_candidates(inquiry_text, confirmed_inquiries, confirmed_cases)
        return [
            {**item, "相似度分值": str(round(score, 4))}
            for score, item, _ in scored[:top_k]
        ]

    def match_with_evidence(self, inquiry_text: str, top_k: int = 5) -> dict[str, Any]:
        """执行匹配案例查询并留存评分取证记录。

        取证记录冻结评分当时的候选样本范围（已确认咨询 + 已确认案例）与
        每条候选的相似度分值；之后案例撤回、首页语料更新都不回写本次结果，
        复核时按取证编号即可复算核查。
        """
        inquiry_text = (inquiry_text or "").strip()
        confirmed_inquiries, confirmed_cases = self._confirmed_sources()
        scored = self._scored_candidates(inquiry_text, confirmed_inquiries, confirmed_cases)

        candidates = [
            {
                "登记编号": source.get("登记编号", ""),
                "参考咨询": item.get("参考咨询", ""),
                "参考分类": item.get("参考分类", ""),
                "相似度分值": str(round(score, 4)),
                "source_type": item.get("source_type", "历史案例"),
            }
            for score, item, source in scored[:top_k]
        ]
        sample_scope = {
            "来源": "工作台相似案例",
            "命中阈值": 0.1,
            "top_k": top_k,
            "已确认咨询记录": [
                {"id": row["id"], "登记编号": row.get("登记编号", ""), "咨询内容": row.get("咨询内容", "")}
                for row in confirmed_inquiries
            ],
            "已确认历史案例": [
                {"id": row["id"], "登记编号": row.get("登记编号", ""),
                 "参考咨询": row.get("参考咨询", ""), "参考分类": row.get("参考分类", "")}
                for row in confirmed_cases
            ],
        }
        evidence = score_evidence.record(
            "similar_case", inquiry_text, {"候选": candidates}, sample_scope
        )
        return {
            "取证编号": evidence["取证编号"],
            "输入文本": inquiry_text,
            "候选": candidates,
            "样本范围": {
                "来源": "工作台相似案例",
                "已确认咨询记录": len(confirmed_inquiries),
                "已确认历史案例": len(confirmed_cases),
                "候选总数": len(confirmed_inquiries) + len(confirmed_cases),
                "命中阈值": 0.1,
            },
            "说明": "相似案例评分基于工作台已确认咨询记录与已确认历史案例，两两独立计算相似度；"
            "与首页意图预测的全语料模型分数口径不同，不能互相替代。",
        }
