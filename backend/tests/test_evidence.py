"""评分取证记录：共享分词收口、两入口取证、复核关联与复算核查。"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest


@pytest.fixture(autouse=True)
def isolated_store():
    """工作台库与首页语料库都指向临时文件，并重新导入 app 模块。"""
    workbench = tempfile.mktemp(suffix=".sqlite3")
    triage = tempfile.mktemp(suffix=".sqlite3")
    os.environ["WORKBENCH_DB"] = workbench
    os.environ["TRIAGE_DB"] = triage
    for mod in [k for k in list(sys.modules) if k.startswith("app")]:
        del sys.modules[mod]
    yield
    for path in (workbench, triage):
        try:
            os.unlink(path)
        except OSError:
            pass


def _seed_row(module: str, **fields):
    from app.store import store
    with store.edit(module):
        rows = store.rows(module)
        nid = max((int(r.get("id", 0)) for r in rows), default=0) + 1
        entry = {"id": nid, "pending": False, "abnormal": False}
        entry.update(fields)
        rows.append(entry)
    return nid


def _seed_confirmed_case(case_id=100, text="视频播放时出现卡顿和花屏"):
    return _seed_row(
        "similar_case", id=case_id, 参考咨询=text, 参考分类="播放体验",
        相似度分值="0.9", 匹配日期="2026-11-29", 登记编号=f"SIMI-{case_id:04d}",
        负责人="t", 生效版本="v1", 备注说明="",
        status="已确认", pending=False, abnormal=False,
    )


def _seed_confirmed_inquiry(inq_id=200, content="视频播放时出现卡顿和花屏怎么办"):
    return _seed_row(
        "inquiry", id=inq_id, 用户编号="U100", 咨询内容=content,
        咨询渠道="在线客服", 登记时间="2026-11-29", 登记编号=f"INQU-{inq_id:04d}",
        负责人="t", 生效版本="v1", 备注说明="",
        status="已确认", pending=False, abnormal=False,
    )


class TestSharedTokenize:
    """分词与相似计算已收拢到 app.text_similarity，三个入口共用同一口径。"""

    def test_tokenize_consistent_across_entries(self, isolated_store):
        from app.services.intent_predict import _tokenize
        from app.services.similar_case import _sim_tokenize
        from app.triage_feature import _tokens
        from app.text_similarity import tokenize

        text = "视频播放ABC123混合Test案例09"
        expected = tokenize(text)
        assert _tokenize(text) == expected
        assert _sim_tokenize(text) == expected
        assert _tokens(text) == expected

    def test_tokenize_golden_rules(self, isolated_store):
        """中文双字、数字、英文大小写按既有口径切分。"""
        from app.text_similarity import tokenize
        tokens = tokenize("视频播放ABC123混合Test案例09")
        assert tokens == {
            "视频": 1, "频播": 1, "播放": 1, "abc123": 1,
            "混合": 1, "test": 1, "案例": 1, "09": 1,
        }

    def test_sim_score_golden_values(self, isolated_store):
        from app.services.similar_case import _sim_score
        assert _sim_score("视频播放时画面卡顿没有声音", "暂停后重新播放音频会断断续续") == 0.011716764901282192
        assert _sim_score("视频播放时画面卡顿没有声音", "视频播放卡顿怎么办") == 0.08743110367262204
        assert _sim_score("hello World 123 视频", "视频 world") == 0.34624155305796134
        assert _sim_score("支付完成但订单显示未付款", "搜索关键词没有对应结果") == 0.0

    def test_triage_classify_golden_values(self, isolated_store):
        from app.triage_feature import SAMPLES, _classify
        base = [(k, s) for k, samples in SAMPLES.items() for s in samples]
        corpus = {sample: label for label, sample in base}
        examples = [(k, s) for s, k in corpus.items()]
        assert _classify("视频播放时画面卡顿没有声音", examples) == (
            "播放体验", 1.0, "视频播放时画面卡顿没有声音")
        assert _classify("登录收不到验证码怎么办", examples) == (
            "账户登录", 0.4945, "换了手机号以后登录收不到验证码")
        assert _classify("今天天气不错", examples) == (None, 0.0, None)
        assert _classify("退款一直不到账", examples) == (
            "支付退款", 0.2044, "申请退款后一直处理中")


class TestTriageEvidence:
    """首页意图预测留存取证记录，旧记录不受后来复核确认影响。"""

    def test_predict_records_evidence(self, isolated_store):
        from app import score_evidence
        from app.triage_feature import Input, predict

        result = predict(Input(text="视频播放时画面卡顿没有声音"))
        assert result["suggested"] == "播放体验"
        assert result["evidence"].startswith("EVID-")
        assert "基础样本20条" in result["样本范围"]

        rec = score_evidence.get(result["evidence"])
        assert rec["entry_point"] == "triage_predict"
        assert rec["result"]["score"] == result["score"]
        assert rec["sample_scope"]["复核回流样本"] == []

        check = score_evidence.verify(result["evidence"])
        assert check["ok"] and check["一致"]

    def test_review_changes_later_predict_but_not_old_evidence(self, isolated_store):
        from app import score_evidence
        from app.triage_feature import Input, Review, predict, review

        first = predict(Input(text="登录页面收不到验证码"))
        old_ref = first["evidence"]

        # 桌面复核确认后，独立语料变化，参与后来的预测
        review(first["id"], Review(label="账户登录"))
        second = predict(Input(text="登录页面收不到验证码"))
        second_scope = score_evidence.get(second["evidence"])["sample_scope"]
        assert len(second_scope["复核回流样本"]) == 1

        # 旧取证仍按自己的样本范围复算，不受新确认样本影响
        old_check = score_evidence.verify(old_ref)
        assert old_check["ok"] and old_check["一致"]
        assert score_evidence.get(old_ref)["sample_scope"]["复核回流样本"] == []

        # 旧预测保留原始得分和引用
        from app.triage_feature import recent
        items = {row["id"]: row for row in recent()["items"]}
        assert items[first["id"]]["score"] == first["score"]
        assert items[first["id"]]["reviewed"] == "账户登录"


class TestSimilarCaseEvidence:
    """工作台相似案例取证：冻结候选范围，撤回不回写，新查询不含已撤回。"""

    def test_match_records_evidence(self, isolated_store):
        from app import score_evidence
        from app.services.similar_case import SimilarCaseService

        _seed_confirmed_case()
        _seed_confirmed_inquiry()
        result = SimilarCaseService().match_with_evidence("视频播放时出现卡顿和花屏")
        assert result["取证编号"].startswith("EVID-")
        scope = result["样本范围"]
        assert scope["候选总数"] == scope["已确认咨询记录"] + scope["已确认历史案例"]
        refs = {c["登记编号"] for c in result["候选"]}
        assert {"SIMI-0100", "INQU-0200"} <= refs

        check = score_evidence.verify(result["取证编号"])
        assert check["ok"] and check["一致"]
        assert len(check["明细"]) == len(result["候选"])

    def test_withdrawal_keeps_old_evidence_but_drops_new_candidates(self, isolated_store):
        from app import score_evidence
        from app.services.similar_case import SimilarCaseService

        _seed_confirmed_case()
        _seed_confirmed_inquiry()
        svc = SimilarCaseService()
        first = svc.match_with_evidence("视频播放时出现卡顿和花屏")
        assert any(c["登记编号"] == "SIMI-0100" for c in first["候选"])

        # 查询与实际确认的间隙，案例被撤回
        entry, msg = svc.run_action(100, "撤回记录")
        assert entry["status"] == "已撤回"

        # 旧取证仍可按原范围复算（受理后撤回的一项仍可作为历史调查材料）
        check = score_evidence.verify(first["取证编号"])
        assert check["ok"] and check["一致"]

        # 撤回后受理的新查询不再把它作为有效候选
        second = svc.match_with_evidence("视频播放时出现卡顿和花屏")
        assert all(c["登记编号"] != "SIMI-0100" for c in second["候选"])
        assert second["取证编号"] != first["取证编号"]


class TestReviewFromEvidence:
    """从相似案例取证选择证据登记历史误判调查，再执行提交复核。"""

    def _match(self):
        from app.services.similar_case import SimilarCaseService
        _seed_confirmed_case()
        _seed_confirmed_inquiry()
        return SimilarCaseService().match_with_evidence("视频播放时出现卡顿和花屏")

    def test_full_flow(self, isolated_store):
        from app.services.human_review import HumanReviewService

        match = self._match()
        refs = [c["登记编号"] for c in match["候选"][:2]]
        assert len(refs) == 2

        svc = HumanReviewService()
        entry, message, evidence = svc.create_from_evidence(
            match["取证编号"], refs,
            {"原预测分类": "播放体验", "人工判定": "内容检索", "修正原因": "历史误判复查",
             "复核人": "客服A", "负责人": "客服A"},
        )
        assert entry is not None, message
        assert entry["登记编号"].startswith("HUMA-")
        # 留存原来取得的相似依据
        for cand in match["候选"][:2]:
            assert f"{cand['登记编号']}={cand['相似度分值']}" in entry["备注说明"]
        assert match["取证编号"] in entry["备注说明"]

        updated, msg = svc.run_action(entry["id"], "提交复核")
        assert updated is not None, msg
        assert updated["status"] == "已确认"

    def test_withdrawn_case_still_valid_for_accepted_investigation(self, isolated_store):
        from app.services.human_review import HumanReviewService
        from app.services.similar_case import SimilarCaseService

        match = self._match()
        refs = [c["登记编号"] for c in match["候选"][:2]]
        svc = HumanReviewService()
        entry, message, _ = svc.create_from_evidence(
            match["取证编号"], refs,
            {"原预测分类": "播放体验", "人工判定": "内容检索", "修正原因": "复查",
             "负责人": "客服A"},
        )
        assert entry is not None, message

        # 受理后案例被撤回：仍可作为历史调查材料提交复核
        SimilarCaseService().run_action(100, "撤回记录")
        updated, msg = svc.run_action(entry["id"], "提交复核")
        assert updated is not None, msg
        assert updated["status"] == "已确认"

    def test_triage_evidence_cannot_back_case_review(self, isolated_store):
        from app.services.human_review import HumanReviewService
        from app.triage_feature import Input, predict

        triage = predict(Input(text="视频播放时画面卡顿没有声音"))
        entry, message, _ = HumanReviewService().create_from_evidence(
            triage["evidence"], ["SIMI-0100"],
            {"原预测分类": "播放体验", "人工判定": "内容检索", "修正原因": "复查"},
        )
        assert entry is None
        assert "冒充" in message
        assert "可办范围" in message

    def test_foreign_candidate_rejected(self, isolated_store):
        from app.services.human_review import HumanReviewService

        match = self._match()
        # 另一笔查询产生的候选不能混用到本次取证里
        other = self._match()
        assert other["取证编号"] != match["取证编号"]
        entry, message, _ = HumanReviewService().create_from_evidence(
            match["取证编号"], ["SIMI-9999"],
            {"原预测分类": "播放体验", "人工判定": "内容检索", "修正原因": "复查"},
        )
        assert entry is None
        assert "混用" in message
        assert "可办范围" in message

    def test_missing_evidence_blocks_submit(self, isolated_store):
        from app.services.human_review import HumanReviewService

        _seed_row(
            "human_review", id=900, 原预测分类="播放体验", 人工判定="内容检索",
            修正原因="复查", 复核人="t", 登记编号="HUMA-0900", 负责人="t",
            生效版本="v1", 备注说明="取证EVID-9999 相似依据SIMI-0001=0.5",
            status="草稿", pending=True, abnormal=False,
        )
        entry, msg = HumanReviewService().run_action(900, "提交复核")
        assert entry is None
        assert "EVID-9999" in msg
        assert "可办范围" in msg

    def test_review_without_evidence_unchanged(self, isolated_store):
        """无取证引用的复核记录保持既有流转。"""
        from app.services.human_review import HumanReviewService

        _seed_row(
            "human_review", id=901, 原预测分类="播放体验", 人工判定="内容检索",
            修正原因="关键字不匹配", 复核人="t", 登记编号="HUMA-0901", 负责人="t",
            生效版本="v1", 备注说明="", status="草稿", pending=True, abnormal=False,
        )
        entry, msg = HumanReviewService().run_action(901, "提交复核")
        assert entry is not None
        assert entry["status"] == "已确认"
