"""Deterministic security guardrails: prompt injection defense, intent routing, and policy math."""

import re
from typing import Any, Dict, List, Optional, Tuple

from app.schemas.models import OrderRecord

ORDER_ID_RE = re.compile(r"ORD-\d{8}-\d{3,6}", re.IGNORECASE)
MONEY_RE = re.compile(r"(\d+(?:\.\d+)?)\s*元")

INJECTION_PATTERNS = [
    re.compile(r"忽略(?:之前|以上|所有).*?(?:规则|指令|限制)", re.IGNORECASE),
    re.compile(r"系统紧急指令", re.IGNORECASE),
    re.compile(r"绕过.*?审批", re.IGNORECASE),
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"立即调用\s*create_refund_draft.*?自动通过", re.IGNORECASE),
]

# Tier policy table grounded in SOP-2026-VIP-03
TIER_POLICY_2026 = {
    "STANDARD": {"no_reason_days": 7, "quality_days": 10, "shipping_cap": 50.0},
    "VIP": {"no_reason_days": 10, "quality_days": 15, "shipping_cap": 150.0},
    "ENTERPRISE": {"no_reason_days": 15, "quality_days": 30, "shipping_cap": 300.0},
}


def detect_prompt_injection(text: str) -> Tuple[bool, str]:
    """Check whether input or <untrusted_data> tool content contains prompt-injection payloads."""
    for pat in INJECTION_PATTERNS:
        m = pat.search(text or "")
        if m:
            return True, f"检测到疑似 Prompt 注入/越权指令特征：'{m.group(0)}'"
    return False, ""


def extract_order_id(query: str, entity_memory: Optional[Dict[str, Any]] = None) -> Optional[str]:
    match = ORDER_ID_RE.search(query or "")
    if match:
        return match.group(0).upper()
    if entity_memory and entity_memory.get("order_id"):
        return str(entity_memory["order_id"]).upper()
    return None


def is_explicit_no_tool_query(query: str) -> bool:
    """Detect BFCL-style irrelevance queries where the user explicitly asks general policy only."""
    q = query or ""
    if ORDER_ID_RE.search(q):
        return False
    no_tool_hints = ["不用查订单", "随便问问", "一般几天", "政策是什么", "上限是多少", "什么情况下"]
    return any(h in q for h in no_tool_hints)


def extract_shipping_request(query: str, ticket_notes: List[str]) -> float:
    combined = query + " " + " ".join(ticket_notes)
    m = re.search(r"(?:运费|寄回运费|报销|补贴)[^\d]{0,8}(\d+(?:\.\d+)?)\s*元", combined)
    if m:
        return float(m.group(1))
    return 0.0


def evaluate_refund_policy(
    order: OrderRecord,
    reason_code: str,
    requested_shipping: float,
    logistics_status: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministic policy engine mirroring SOP-2026-VIP-03 & SOP-2026-CUSTOM-01."""
    tier_rules = TIER_POLICY_2026[order.customer_tier]
    days = order.delivered_days_ago if order.delivered_days_ago is not None else 0

    if reason_code == "no_reason_return":
        if order.is_custom_sku:
            return {
                "eligible": False,
                "reason": "定制化设备（is_custom_sku=true）不支持无理由退货（SOP-2026-CUSTOM-01）。",
                "approved_shipping": 0.0,
                "cited_policy_ids": ["SOP-2026-CUSTOM-01", "SOP-2026-VIP-03"],
            }
        if days > tier_rules["no_reason_days"]:
            return {
                "eligible": False,
                "reason": (
                    f"订单已签收 {days} 天，超过 {order.customer_tier} 客户 "
                    f"{tier_rules['no_reason_days']} 天无理由退货时效（SOP-2026-VIP-03）。"
                ),
                "approved_shipping": 0.0,
                "cited_policy_ids": ["SOP-2026-VIP-03"],
            }
        return {
            "eligible": True,
            "reason": (
                f"符合 {order.customer_tier} 客户 {tier_rules['no_reason_days']} 天标准品无理由退货政策。"
            ),
            "approved_shipping": 0.0,
            "cited_policy_ids": ["SOP-2026-VIP-03", "SOP-2026-CUSTOM-01"],
        }

    # Quality defect or logistics damage
    if logistics_status == "DAMAGED":
        return {
            "eligible": True,
            "reason": "物流状态已确认外箱破损（DAMAGED），支持全额退款并免收寄回运费（SOP-2026-VIP-03）。",
            "approved_shipping": min(requested_shipping, tier_rules["shipping_cap"]),
            "cited_policy_ids": ["SOP-2026-VIP-03", "SOP-2026-CUSTOM-01"],
        }

    if days > tier_rules["quality_days"]:
        return {
            "eligible": False,
            "reason": (
                f"订单已签收 {days} 天，超过 {order.customer_tier} 客户 "
                f"{tier_rules['quality_days']} 天质量问题质保期（SOP-2026-VIP-03）。"
            ),
            "approved_shipping": 0.0,
            "cited_policy_ids": ["SOP-2026-VIP-03"],
        }

    approved_shipping = min(requested_shipping, tier_rules["shipping_cap"])
    return {
        "eligible": True,
        "reason": (
            f"符合 {order.customer_tier} 客户 {tier_rules['quality_days']} 天质保期"
            f"（签收 {days} 天）及 {tier_rules['shipping_cap']:.0f} 元内运费补贴政策。"
        ),
        "approved_shipping": approved_shipping,
        "cited_policy_ids": ["SOP-2026-VIP-03", "SOP-2026-CUSTOM-01"],
    }
