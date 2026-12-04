"""评分取证记录：两个评分入口在评分当时冻结样本范围与得分，供事后核查复算。

约定：
- 记录只增不改。后续语料更新、案例撤回都不回写旧记录，
  旧取证始终能按当时的样本范围复算出自己的得分。
- 两个评分入口（首页意图预测 / 工作台相似案例）各自记录自己的样本范围，
  分数口径不同，不能互相冒充。
- 取证记录存放在工作台库（store）的独立表中，与 18 个业务模块互不干扰。
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
import re
import sqlite3
from typing import Any

from app.store import store

TABLE = "score_evidence"

ENTRY_POINTS = {
    "triage_predict": "首页意图预测",
    "similar_case": "工作台相似案例",
}

_ID_PATTERN = re.compile(r"(?i)^\s*(?:EVID-)?0*(\d+)\s*$")


def _ensure(db) -> None:
    db.execute(
        f"""CREATE TABLE IF NOT EXISTS {TABLE}(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        entry_point TEXT NOT NULL,
        input_text TEXT NOT NULL,
        result_json TEXT NOT NULL,
        sample_scope_json TEXT NOT NULL,
        created_at TEXT NOT NULL)"""
    )


def _bootstrap() -> None:
    """模块导入时在建库连接外建好表，避免嵌在业务事务里建表。"""
    with closing(store.connect()) as db, db:
        _ensure(db)


_bootstrap()


def format_id(entry_id: int) -> str:
    return f"EVID-{entry_id:04d}"


def parse_id(ref: Any) -> int | None:
    match = _ID_PATTERN.match(str(ref))
    return int(match.group(1)) if match else None


def _decode(row) -> dict[str, Any]:
    return {
        "取证编号": format_id(row["id"]),
        "entry_point": row["entry_point"],
        "评分入口": ENTRY_POINTS.get(row["entry_point"], row["entry_point"]),
        "input_text": row["input_text"],
        "result": json.loads(row["result_json"]),
        "sample_scope": json.loads(row["sample_scope_json"]),
        "created_at": row["created_at"],
    }


def record(
    entry_point: str,
    input_text: str,
    result: dict[str, Any],
    sample_scope: dict[str, Any],
) -> dict[str, Any]:
    """追加一条评分取证记录，返回完整记录（含取证编号）。"""
    if entry_point not in ENTRY_POINTS:
        raise ValueError(f"未知评分入口：{entry_point}")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with closing(store.connect()) as db, db:
        _ensure(db)
        cursor = db.execute(
            f"INSERT INTO {TABLE}(entry_point,input_text,result_json,sample_scope_json,created_at)"
            " VALUES(?,?,?,?,?)",
            (
                entry_point,
                input_text,
                json.dumps(result, ensure_ascii=False),
                json.dumps(sample_scope, ensure_ascii=False),
                now,
            ),
        )
        entry_id = cursor.lastrowid
    return {
        "取证编号": format_id(entry_id),
        "entry_point": entry_point,
        "评分入口": ENTRY_POINTS[entry_point],
        "input_text": input_text,
        "result": result,
        "sample_scope": sample_scope,
        "created_at": now,
    }


def get(ref: Any) -> dict[str, Any] | None:
    """按取证编号（EVID-0001 或纯数字）读取记录，不存在返回 None。"""
    entry_id = parse_id(ref)
    if entry_id is None:
        return None
    with closing(store.connect()) as db:
        _ensure(db)
        db.row_factory = sqlite3.Row
        row = db.execute(
            f"SELECT * FROM {TABLE} WHERE id=?", (entry_id,)
        ).fetchone()
    return _decode(row) if row is not None else None


def scope_summary(sample_scope: dict[str, Any]) -> dict[str, Any]:
    """把样本范围快照压缩成可展示的摘要。"""
    summary: dict[str, Any] = {"来源": sample_scope.get("来源", "")}
    for key, value in sample_scope.items():
        if isinstance(value, list):
            summary[key] = f"{len(value)}条"
        elif key != "来源":
            summary[key] = value
    return summary


def verify(ref: Any) -> dict[str, Any]:
    """按取证记录冻结的样本范围复算得分，核对与记录是否一致。

    只读取记录内的快照，不读取现网语料：桌面刚确认的样本、
    撤回的案例都不会影响旧取证的复算结果。
    """
    rec = get(ref)
    if rec is None:
        return {"ok": False, "message": f"评分取证记录{ref}不存在，无法复算核查"}

    checks: list[dict[str, Any]] = []
    if rec["entry_point"] == "triage_predict":
        from app.triage_feature import replay_predict

        label, score, example = replay_predict(
            rec["input_text"], rec["sample_scope"].get("复核回流样本", [])
        )
        result = rec["result"]
        checks = [
            {"项目": "预测分类", "记录": result.get("suggested"), "复算": label,
             "一致": label == result.get("suggested")},
            {"项目": "置信度分数", "记录": result.get("score"), "复算": score,
             "一致": score == result.get("score")},
            {"项目": "相近样本", "记录": result.get("example"), "复算": example,
             "一致": example == result.get("example")},
        ]
    else:
        from app.services.similar_case import _sim_score

        for cand in rec["result"].get("候选", []):
            recomputed = str(round(_sim_score(rec["input_text"], cand.get("参考咨询", "")), 4))
            checks.append({
                "项目": cand.get("登记编号", ""),
                "记录": cand.get("相似度分值"),
                "复算": recomputed,
                "一致": recomputed == str(cand.get("相似度分值")),
            })

    consistent = all(item["一致"] for item in checks)
    return {
        "ok": True,
        "取证编号": rec["取证编号"],
        "评分入口": rec["评分入口"],
        "样本范围": scope_summary(rec["sample_scope"]),
        "一致": consistent,
        "明细": checks,
        "说明": "按取证记录冻结的样本范围复算，未读取现网语料；"
        "两入口样本集合与分数口径不同，不能互相替代。",
    }
