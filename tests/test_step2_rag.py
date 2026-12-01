"""Step 2 tests: Parent-Child chunking, active metadata filtering, RRF fusion, and abstention gate."""

import unittest

from app.rag.retriever import HybridRAGRetriever


class TestStep2HybridRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = HybridRAGRetriever(lightweight=True)

    def test_deprecated_2024_sop_filtered_out_in_v3(self) -> None:
        chunks, ok = self.retriever.retrieve(
            "VIP 客户签收 12 天质量问题退货时效和寄回运费补贴上限是多少？",
            top_k=3,
            mode="v3",
        )
        self.assertTrue(ok)
        doc_ids = [c.doc_id for c in chunks]
        self.assertIn("SOP-2026-VIP-03", doc_ids)
        self.assertNotIn("SOP-2024-GEN-01", doc_ids)

    def test_parent_expansion_preserves_full_table(self) -> None:
        chunks, ok = self.retriever.retrieve("ENTERPRISE 战略大客 寄回运费补贴上限", top_k=2, mode="v3")
        self.assertTrue(ok)
        self.assertTrue(any("300 元人民币" in c.parent_text for c in chunks))

    def test_out_of_domain_query_triggers_abstention(self) -> None:
        _, ok = self.retriever.retrieve(
            "海外冷链温控集装箱在公海延误的每日违约赔付比例是多少？",
            top_k=3,
            mode="v3",
        )
        self.assertFalse(ok)
