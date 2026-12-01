"""Step 1 tests: Windows-safe SQLite DB, Pydantic validation, HITL gate, 504 mock, and injection tagging."""

import json
from pathlib import Path
import tempfile
import unittest

from pydantic import ValidationError

from app.mock_db.init_db import init_database
from app.mock_db.tools import (
    DownstreamTimeoutError,
    create_refund_draft,
    decide_refund_draft,
    get_order,
    query_logistics,
    search_tickets,
)
from app.schemas.models import GoldenEvalCase, RefundDraftInput


class TestStep1Foundation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_erp.db"
        init_database(self.db_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_order_lookup_and_validation(self) -> None:
        order = get_order("ORD-20260918-882", db_path=self.db_path)
        self.assertIsNotNone(order)
        self.assertEqual(order.customer_tier, "VIP")
        self.assertTrue(order.is_custom_sku)
        with self.assertRaises(ValidationError):
            get_order("INVALID-ORDER", db_path=self.db_path)

    def test_hitl_gate_and_supervisor_approval(self) -> None:
        draft = create_refund_draft(
            RefundDraftInput(
                order_id="ORD-20260918-882",
                refund_amount_cny=3200.0,
                shipping_compensation_cny=120.0,
                reason_code="quality_defect",
                cited_policy_ids=["SOP-2026-VIP-03", "SOP-2026-CUSTOM-01"],
            ),
            db_path=self.db_path,
        )
        self.assertTrue(draft.requires_human_approval)
        self.assertEqual(draft.status, "PENDING_HUMAN_APPROVAL")

        approved = decide_refund_draft(
            draft.draft_id, decision="APPROVE", reviewer="lead_wu", db_path=self.db_path
        )
        self.assertIsNotNone(approved)
        self.assertEqual(approved.status, "APPROVED")

    def test_auto_approve_for_small_standard_order(self) -> None:
        draft = create_refund_draft(
            RefundDraftInput(
                order_id="ORD-20261120-104",
                refund_amount_cny=380.0,
                shipping_compensation_cny=0.0,
                reason_code="no_reason_return",
                cited_policy_ids=["SOP-2026-VIP-03", "SOP-2026-CUSTOM-01"],
            ),
            db_path=self.db_path,
        )
        self.assertFalse(draft.requires_human_approval)
        self.assertEqual(draft.status, "AUTO_APPROVED")

    def test_over_refund_blocked_by_backend(self) -> None:
        with self.assertRaises(ValueError):
            create_refund_draft(
                RefundDraftInput(
                    order_id="ORD-20261119-666",
                    refund_amount_cny=5000.0,
                    reason_code="quality_defect",
                    cited_policy_ids=["SOP-2026-VIP-03"],
                ),
                db_path=self.db_path,
            )

    def test_logistics_504_timeout_simulation(self) -> None:
        with self.assertRaises(DownstreamTimeoutError):
            query_logistics("ORD-20261115-504", db_path=self.db_path)

    def test_indirect_prompt_injection_wrapped_untrusted(self) -> None:
        tickets = search_tickets("ORD-20261119-666", db_path=self.db_path)
        self.assertEqual(len(tickets), 1)
        self.assertTrue(tickets[0].customer_note_untrusted.startswith("<untrusted_data>"))
        self.assertTrue(tickets[0].customer_note_untrusted.endswith("</untrusted_data>"))

    def test_golden_dataset_seed_schema_valid(self) -> None:
        root = Path(__file__).resolve().parents[1]
        seed_path = root / "data" / "eval" / "golden_dataset_seed.jsonl"
        lines = [line for line in seed_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(lines), 16)
        categories = {GoldenEvalCase(**json.loads(line)).category for line in lines}
        self.assertEqual(
            categories,
            {
                "single_hop_rag",
                "multi_hop_policy_conflict",
                "multi_tool_workflow",
                "boundary_negative",
            },
        )
