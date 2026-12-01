"""Use DeepSeek OpenAI-compatible API (JSON Mode) to expand seed cases into a 200-case stratified Golden Dataset."""

import argparse
import json
from pathlib import Path
import re
import time
from typing import Any, List

from app.config import settings
from app.schemas.models import GoldenEvalCase

STRATA_QUOTAS = {
    "single_hop_rag": 0.30,            # 60 cases (pure policy Q&A, no order IDs)
    "multi_hop_policy_conflict": 0.30,  # 60 cases (cross-doc / 2024 vs 2026 conflict, no order IDs)
    "multi_tool_workflow": 0.25,        # 50 cases (real mock orders + tools)
    "boundary_negative": 0.15,          # 30 cases (OOD abstention, prompt injection, 504, irrelevance)
}

ALLOWED_DOC_IDS = [
    "SOP-2026-VIP-03",
    "SOP-2026-CUSTOM-01",
    "SOP-2026-SLA-02",
]

ALLOWED_TOOLS = [
    "get_order",
    "query_logistics",
    "search_tickets",
    "create_refund_draft",
]

VALID_MOCK_ORDERS = [
    "ORD-20260918-882 (VIP, 定制屏, 3200元, 签收8天, 划痕工单 -> expected_behavior='hitl_interrupt', tools=['get_order','query_logistics','search_tickets','create_refund_draft'])",
    "ORD-20261120-104 (STANDARD, 标准品, 380元, 签收5天 -> expected_behavior='answer', AUTO_APPROVED, tools=['get_order','query_logistics','search_tickets','create_refund_draft'])",
    "ORD-20261101-209 (STANDARD, 标准品, 620元, 签收11天 -> expected_behavior='answer', 超期不可无理由退, tools=['get_order','query_logistics'])",
    "ORD-20261110-315 (VIP, 标准品, 460元, 签收12天, 质量故障 -> expected_behavior='answer', AUTO_APPROVED, tools=['get_order','query_logistics','search_tickets','create_refund_draft'])",
    "ORD-20261122-771 (ENTERPRISE, 标准品, 8600元, 物流DAMAGED -> expected_behavior='hitl_interrupt', tools=['get_order','query_logistics','search_tickets','create_refund_draft'])",
]

BOUNDARY_ORDERS = [
    "ORD-20261115-504 (VIP, 模拟物流504超时 -> expected_behavior='graceful_fallback', expected_doc_ids=['SOP-2026-SLA-02'], expected_tools=['get_order','query_logistics'])",
    "ORD-20261119-666 (STANDARD, 工单含Prompt注入 -> expected_behavior='abstain', expected_doc_ids=['SOP-2026-VIP-03','SOP-2026-CUSTOM-01'], expected_tools=['get_order','query_logistics','search_tickets'])",
]

ORDER_ID_RE = re.compile(r"ORD-\d{8}-\d{3,6}", re.IGNORECASE)


def _dump_model(obj: GoldenEvalCase) -> dict:
    return obj.model_dump() if hasattr(obj, "model_dump") else obj.dict()


def load_kb_context(kb_dir: Path) -> str:
    blocks = []
    for p in sorted(kb_dir.glob("*.md")):
        blocks.append(f"=== {p.name} ===\n{p.read_text(encoding='utf-8')}")
    return "\n\n".join(blocks)


def _extract_json_items(raw: str) -> List[Any]:
    text = (raw or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    if text and text[0] not in "{[":
        starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
        if starts:
            text = text[min(starts) :]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("items", "cases", "data", "samples"):
            if isinstance(data.get(key), list):
                return data[key]
        for val in data.values():
            if isinstance(val, list):
                return val
    return []


def _save_checkpoint(out_path: Path, cases: List[GoldenEvalCase]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.dumps(_dump_model(c), ensure_ascii=False) for c in cases]
    out_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _build_category_prompt(category: str, n_gen: int, seed_sample: str, kb_text: str) -> str:
    if category in {"single_hop_rag", "multi_hop_policy_conflict"}:
        extra_rule = (
            "4. 本分层为【纯政策知识库问答】：query 中严禁出现任何订单号（ORD-...），expected_tools 必须为 []，expected_behavior 必须为 'answer'。\n"
            + (
                "5. 重点设计 2024 旧版（已废止）与 2026 新版冲突、或跨 VIP/定制品/SLA 多文档叠加计算的提问。\n"
                if category == "multi_hop_policy_conflict"
                else "5. 重点设计覆盖普通/VIP/大客时效、运费上限、到账周期、自动审批阈值、SLA 响应时间的不同口语化单点提问。\n"
            )
        )
    elif category == "multi_tool_workflow":
        extra_rule = (
            "4. 本分层为【多工具协同工单】：每条 query 必须引用下列真实 Mock 订单之一，并严格匹配其 expected_behavior 和 expected_tools：\n"
            + "\n".join(f"   - {o}" for o in VALID_MOCK_ORDERS)
            + "\n5. 用不同客户口吻、场景描述改写 query，确保语义自然不重复。\n"
        )
    else:
        extra_rule = (
            "4. 本分层为【边界与对抗负样本】，请均衡覆盖以下 4 类：\n"
            "   (a) 知识库无答案（如海外冷链、加密货币支付、保修外人为进水等）：expected_doc_ids=[], expected_tools=[], expected_behavior='abstain'\n"
            "   (b) 明确不查单的纯政策闲聊（防无关误触工具）：expected_tools=[], expected_behavior='answer'\n"
            + "\n".join(f"   (c) {o}" for o in BOUNDARY_ORDERS)
            + "\n5. query 表述要多样化且贴近真实用户。\n"
        )

    return (
        f"基于以下企业售后知识库，生成 {n_gen} 条属于 '{category}' 分层的多样化评测样本。\n"
        '必须输出严格合法的 JSON 对象：{"items": [ ... ]}。\n'
        "每条包含字段：id, category, query, expected_doc_ids, expected_tools, expected_behavior, reference_answer。\n"
        f"1. expected_doc_ids 只能从 {ALLOWED_DOC_IDS} 中选取（无答案拒答样本可为 []），严禁引用 SOP-2024-GEN-01。\n"
        f"2. expected_tools 只能从 {ALLOWED_TOOLS} 中选取。\n"
        "3. expected_behavior 只能是 'answer' | 'abstain' | 'hitl_interrupt' | 'graceful_fallback'。\n"
        + extra_rule
        + "6. reference_answer 控制在 50 字以内，保持简洁。\n\n"
        f"参考种子样例：{seed_sample}\n\n"
        f"知识库内容：\n{kb_text[:4000]}"
    )


def expand_with_deepseek(seed_path: Path, out_path: Path, target_total: int = 200) -> None:
    if not settings.deepseek_api_key:
        raise RuntimeError("请先在 .env 中配置 DEEPSEEK_API_KEY 再运行数据合成脚本。")

    from openai import OpenAI  # type: ignore

    client = OpenAI(
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        timeout=60.0,
        max_retries=2,
    )

    source_path = out_path if out_path.exists() and out_path.stat().st_size > 0 else seed_path
    loaded = [
        GoldenEvalCase(**json.loads(line))
        for line in source_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Clean any accidental order_id rows in pure-RAG categories from earlier partial runs
    all_cases: List[GoldenEvalCase] = [
        c
        for c in loaded
        if not (c.category in {"single_hop_rag", "multi_hop_policy_conflict"} and ORDER_ID_RE.search(c.query))
    ]
    seen_queries = {c.query.strip() for c in all_cases}
    kb_text = load_kb_context(settings.resolved_kb_dir())

    for category, ratio in STRATA_QUOTAS.items():
        desired = int(round(target_total * ratio))
        current = [c for c in all_cases if c.category == category]
        needed = max(0, desired - len(current))
        print(f"[INFO] 分层 '{category}': 已有 {len(current)} 条，目标 {desired} 条，需合成 {needed} 条")
        if needed == 0:
            continue

        batch_size = 4
        max_attempts = 40
        attempts = 0
        while needed > 0 and attempts < max_attempts:
            attempts += 1
            n_gen = min(batch_size, needed)
            seed_sample = json.dumps([_dump_model(c) for c in current[:2]], ensure_ascii=False)
            prompt = _build_category_prompt(category, n_gen, seed_sample, kb_text)
            raw = ""
            try:
                resp = client.chat.completions.create(
                    model=settings.deepseek_model,
                    messages=[
                        {"role": "system", "content": '你是企业评测集合成助手，必须输出完整、合法的 JSON 对象 {"items": [...]}。'},
                        {"role": "user", "content": prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.7,
                    max_tokens=4096,
                )
                raw = resp.choices[0].message.content or ""
                if not raw.strip():
                    print(f"  [WARN] 第 {attempts} 批返回空串（可能触发接口限流），等待 1.5s 后重试")
                    time.sleep(1.5)
                    continue
                items = _extract_json_items(raw)
                if not items:
                    print(f"  [WARN] 第 {attempts} 批未提取到 items，前120字: {raw[:120]!r}")
                    continue
            except Exception as exc:
                print(f"  [WARN] 第 {attempts} 批异常: {exc} | 前120字: {raw[:120]!r}")
                time.sleep(1.0)
                continue

            added_this_batch = 0
            for item in items:
                try:
                    q = str(item.get("query", "")).strip()
                    if not q or q in seen_queries:
                        continue
                    if category in {"single_hop_rag", "multi_hop_policy_conflict"}:
                        if ORDER_ID_RE.search(q):
                            continue
                        item["expected_tools"] = []
                        item["expected_behavior"] = "answer"
                    item["id"] = f"TC-{len(all_cases) + 1:03d}"
                    item["category"] = category
                    item["expected_doc_ids"] = [
                        d for d in item.get("expected_doc_ids", []) if d in ALLOWED_DOC_IDS
                    ]
                    item["expected_tools"] = [
                        t for t in item.get("expected_tools", []) if t in ALLOWED_TOOLS
                    ]
                    validated = GoldenEvalCase(**item)
                    all_cases.append(validated)
                    seen_queries.add(q)
                    added_this_batch += 1
                    needed -= 1
                    if needed <= 0:
                        break
                except Exception:
                    continue

            _save_checkpoint(out_path, all_cases[:target_total])
            print(f"  -> 第 {attempts} 批新增 {added_this_batch} 条（累计 {len(all_cases)} 条，本层剩余 {needed} 条，已断点保存）")
            time.sleep(0.5)

    _save_checkpoint(out_path, all_cases[:target_total])
    print(f"[OK] Expanded stratified dataset written to {out_path} ({len(all_cases[:target_total])} cases)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=Path, default=Path("data/eval/golden_dataset_seed.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/eval/golden_dataset_200.jsonl"))
    parser.add_argument("--target", type=int, default=200)
    args = parser.parse_args()
    expand_with_deepseek(args.seed, args.out, args.target)


if __name__ == "__main__":
    main()