"""人工复核领域服务：低置信度预测转人工判定，修正结果回流到分类反馈训练。"""
from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any

from app import score_evidence
from app.services.base import BaseModuleService
from app.store import store

# 备注说明中留存的取证编号（EVID-0001）与证据案例编号（SIMI-0001 / INQU-0001）。
EVIDENCE_REF = re.compile(r"EVID-\d{4,}")
CASE_REF = re.compile(r"(?:SIMI|INQU)-\d{4,}")


class HumanReviewService(BaseModuleService):
    MODULE = "human_review"
    ENTITY = "复核记录"
    OPERATION_TERM = "提交复核"
    ACTION_HOLD = None
    LIST_FIELDS = ["原预测分类", "人工判定", "修正原因", "复核人", "登记编号", "负责人", "生效版本", "备注说明"]
    REQUIRED_FIELDS = ["原预测分类", "人工判定", "修正原因"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"提交复核": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    def run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        """重写 run_action，将本模块修改与跨模块反馈分开。"""
        with store.edit(self.MODULE):
            entry, msg = self._run_action_core(entry_id, action)
        if entry and action == "提交复核" and entry.get("人工判定") != entry.get("原预测分类"):
            self._feedback_to_label_training(entry)
        return entry, msg

    def _run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        return self._run_action_core(entry_id, action)

    def _run_action_core(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        entry = store.find(self.MODULE, entry_id)
        if entry is None:
            return None, f"{self.ENTITY} {entry_id} 不存在"
        target = self.ACTION_RULES.get(action)
        if target is None:
            return None, f"动作「{action}」不在可执行范围内"

        if action == "提交复核":
            problem = self._precheck_evidence(entry)
            if problem:
                return None, problem
            if entry.get("人工判定") != entry.get("原预测分类"):
                entry["abnormal"] = True
            else:
                entry["abnormal"] = False
            entry["复核人"] = entry.get("复核人") or entry.get("负责人", "系统")
            entry["status"] = "已确认"
            entry["pending"] = False
            return entry, f"{self.ENTITY}已{action}"

        entry["status"] = target
        entry["pending"] = target not in ("已确认", self.STATUS_ORDER[-1])
        entry["abnormal"] = action in self.NEGATIVE_ACTIONS
        return entry, f"{self.ENTITY}已{action}"

    def create_from_evidence(
        self,
        evidence_ref: str,
        case_refs: list[str],
        values: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, str, dict[str, Any] | None]:
        """从工作台相似案例取证记录选取证据，登记历史误判调查（人工复核）。

        只接受相似案例入口的取证记录，证据案例编号必须全部出自该记录的
        候选范围；原来取得的相似度分值原样留存在备注说明里。
        """
        evidence = score_evidence.get(evidence_ref)
        if evidence is None:
            return None, (
                f"评分取证记录{evidence_ref}不存在，无法登记复核；"
                "可办范围：重新在工作台查询相似案例取得取证编号"
            ), None
        if evidence["entry_point"] != "similar_case":
            return None, (
                f"取证记录{evidence['取证编号']}来自{evidence['评分入口']}，"
                "不能用首页模型分数冒充旧案例分数；"
                "可办范围：在工作台重新匹配案例，取得相似案例取证记录"
            ), None

        candidates = {c.get("登记编号", ""): c for c in evidence["result"].get("候选", [])}
        unknown = [ref for ref in case_refs if ref not in candidates]
        if unknown:
            return None, (
                f"案例编号{'、'.join(unknown)}不在取证记录{evidence['取证编号']}的候选范围内，"
                "预查分数不能与后来重查的候选混用；"
                "可办范围：重新查询相似案例取得新取证编号"
            ), None

        basis = "、".join(f"{ref}={candidates[ref]['相似度分值']}" for ref in case_refs)
        merged = {field: values.get(field, "") for field in self.LIST_FIELDS}
        note = f"取证{evidence['取证编号']} 相似依据{basis}"
        merged["备注说明"] = f"{merged['备注说明']} | {note}" if merged.get("备注说明") else note

        with store.edit(self.MODULE):
            entry, missing = self._create_entry(merged)
            if entry and not entry.get("登记编号"):
                entry["登记编号"] = f"HUMA-{entry['id']:04d}"
        if missing:
            return None, f"缺少必填字段：{'、'.join(missing)}", None
        return entry, f"{self.ENTITY}已登记，调查受理编号{entry['登记编号']}", evidence

    def _precheck_evidence(self, entry: dict[str, Any]) -> str | None:
        """提交复核前核对评分取证记录；无取证引用的记录保持既有流转。"""
        refs = EVIDENCE_REF.findall(str(entry.get("备注说明", "")))
        if not refs:
            return None
        evidence = score_evidence.get(refs[0])
        if evidence is None:
            return (
                f"评分取证记录{refs[0]}不存在，无法核对相似依据；"
                "可办范围：撤回记录后重新在工作台查询相似案例发起复核"
            )
        if evidence["entry_point"] != "similar_case":
            return (
                f"取证记录{refs[0]}来自{evidence['评分入口']}，"
                "不能用首页模型分数冒充旧案例分数；"
                "可办范围：改按首页预测复核流程处理，或重新在工作台匹配案例"
            )
        valid = {c.get("登记编号", "") for c in evidence["result"].get("候选", [])}
        foreign = [ref for ref in CASE_REF.findall(str(entry.get("备注说明", ""))) if ref not in valid]
        if foreign:
            return (
                f"证据{'、'.join(foreign)}不在取证记录{refs[0]}的候选范围内，"
                "预查分数不能与后来重查的候选混用；"
                "可办范围：更正证据编号，或重新查询相似案例取得新取证编号"
            )
        return None

    def _feedback_to_label_training(self, review: dict[str, Any]) -> None:
        """复核修正结果回流到标注工具（在 edit 上下文外）。"""
        with store.edit("label_tool"):
            label_rows = store.rows("label_tool")
            label_id = max((int(row.get("id", 0)) for row in label_rows), default=0) + 1
            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
            label_rows.append({
                "id": label_id,
                "原始文本": review.get("修正原因", ""),
                "标注类别": review.get("人工判定", ""),
                "标注人员": review.get("复核人", "系统反馈"),
                "标注日期": now,
                "登记编号": f"LABE-{label_id:04d}",
                "负责人": review.get("负责人", ""),
                "生效版本": review.get("生效版本", "v1.0"),
                "备注说明": f"来源：复核修正 HUMA-{review['id']:04d}",
                "status": "草稿",
                "pending": True,
                "abnormal": False,
            })
