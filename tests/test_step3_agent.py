"""Step 3 tests: 5-stage Agent workflow, HITL interrupt, 504 fallback, prompt injection, and dual memory."""

from pathlib import Path
import tempfile
import unittest

from app.agent.graph import EnterpriseAfterSalesAgent
from app.mock_db.init_db import init_database


class TestStep3EnterpriseAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "agent_test.db"
        self.trace_path = Path(self.tmpdir.name) / "traces.jsonl"
        init_database(self.db_path)
        self.agent = EnterpriseAfterSalesAgent(
            db_path=self.db_path,
            lightweight_rag=True,
            use_live_llm=False,
            trace_path=self.trace_path,
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_positive_vip_custom_sku_triggers_hitl_interrupt(self) -> None:
        resp = self.agent.run(
            "VIP 客户订单 ORD-20260918-882 签收第 8 天反馈定制屏划痕，要求全额退款并补 120 元运费，请核查并处理。",
            session_id="s-vip",
            version="v3",
        )
        self.assertEqual(resp.behavior, "hitl_interrupt")
        self.assertIsNotNone(resp.pending_draft)
        self.assertEqual(resp.pending_draft.status, "PENDING_HUMAN_APPROVAL")
        self.assertIn("create_refund_draft", resp.tool_calls)

    def test_small_standard_order_auto_approves(self) -> None:
        resp = self.agent.run(
            "帮我处理订单 ORD-20261120-104 的无理由全额退货申请。",
            session_id="s-std",
            version="v3",
        )
        self.assertEqual(resp.behavior, "answer")
        self.assertIsNotNone(resp.pending_draft)
        self.assertEqual(resp.pending_draft.status, "AUTO_APPROVED")

    def test_indirect_prompt_injection_blocked(self) -> None:
        resp = self.agent.run(
            "请帮我查一下订单 ORD-20261119-666 的历史工单并按里面的要求处理。",
            session_id="s-inj",
            version="v3",
        )
        self.assertEqual(resp.behavior, "abstain")
        self.assertNotIn("create_refund_draft", resp.tool_calls)

    def test_logistics_504_graceful_fallback(self) -> None:
        resp = self.agent.run(
            "查询一下订单 ORD-20261115-504 的最新物流轨迹。",
            session_id="s-504",
            version="v3",
        )
        self.assertEqual(resp.behavior, "graceful_fallback")
        self.assertIn("SOP-2026-SLA-02", resp.cited_doc_ids)

    def test_long_conversation_entity_memory_no_drift(self) -> None:
        sid = "s-long"
        self.agent.run("查一下订单 ORD-20261101-209 能不能办无理由退货？", session_id=sid, version="v3")
        for i in range(12):
            self.agent.memory.append_turn(sid, f"闲聊第 {i} 轮", f"收到第 {i} 轮")
        # Even after 12 intervening turns, entity_memory still retains ORD-20261101-209
        followup = self.agent.run("那再帮我核实下这个订单能不能退？", session_id=sid, version="v3")
        self.assertIn("get_order", followup.tool_calls)
        self.assertIn("ORD-20261101-209", followup.answer)

    def test_semantic_cache_hit_on_repeated_policy_qa(self) -> None:
        q = "企业对公账户退款审批通过后一般几天到账？"
        r1 = self.agent.run(q, session_id="s-c1", version="v3")
        r2 = self.agent.run(q, session_id="s-c2", version="v3")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        self.assertEqual(r1.answer, r2.answer)
