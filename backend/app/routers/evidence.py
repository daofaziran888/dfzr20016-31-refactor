"""评分取证接口：相似案例匹配取证、按取证登记复核、取证复算核查。"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app import score_evidence

router = APIRouter(prefix="/api/feature", tags=["评分取证"])


class MatchRequest(BaseModel):
    text: str = Field(min_length=2, max_length=1500, pattern=r"\S")
    top_k: int = Field(default=5, ge=1, le=20)


class ReviewFromEvidenceRequest(BaseModel):
    取证编号: str
    案例编号: list[str] = Field(min_length=1)
    原预测分类: str
    人工判定: str
    修正原因: str
    复核人: str = ""
    负责人: str = ""
    备注说明: str = ""


@router.post("/similar-case-match")
def similar_case_match(item: MatchRequest) -> dict[str, Any]:
    """工作台匹配案例查询：返回候选并留存评分取证记录。"""
    from app.services.similar_case import SimilarCaseService

    return SimilarCaseService().match_with_evidence(item.text.strip(), item.top_k)


@router.post("/review-from-evidence")
def review_from_evidence(item: ReviewFromEvidenceRequest) -> dict[str, Any]:
    """从相似案例取证记录选取证据案例，登记历史误判调查（人工复核）。"""
    from app.services.human_review import HumanReviewService

    entry, message, evidence = HumanReviewService().create_from_evidence(
        item.取证编号,
        [ref.strip() for ref in item.案例编号 if ref.strip()],
        item.model_dump(),
    )
    if entry is None:
        return {"ok": False, "message": message}
    candidates = {
        c.get("登记编号", ""): c for c in (evidence or {}).get("result", {}).get("候选", [])
    }
    return {
        "ok": True,
        "message": message,
        "调查受理编号": entry.get("登记编号"),
        "entry": entry,
        "证据": [candidates[ref] for ref in item.案例编号 if ref in candidates],
        "样本范围": score_evidence.scope_summary((evidence or {}).get("sample_scope", {})),
        "与首页差别": "本调查依据工作台相似案例取证（两两独立相似度）；"
        "首页意图预测基于基础样本加复核回流语料的全语料模型分数，"
        "两者样本范围与分数口径不同，不能互相替代。",
    }


@router.get("/score-evidence/{ref}")
def get_score_evidence(ref: str) -> dict[str, Any]:
    """按取证编号读取评分取证记录（含冻结的样本范围与得分）。"""
    rec = score_evidence.get(ref)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"评分取证记录{ref}不存在")
    return rec


@router.post("/score-evidence/{ref}/verify")
def verify_score_evidence(ref: str) -> dict[str, Any]:
    """按取证记录冻结的样本范围复算得分，核对与记录是否一致。"""
    result = score_evidence.verify(ref)
    if not result.get("ok"):
        raise HTTPException(status_code=404, detail=result.get("message"))
    return result
