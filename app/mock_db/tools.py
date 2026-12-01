"""Windows-safe deterministic read/write tools backed by SQLite with HITL & Pydantic gates."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Iterator, List, Optional
import uuid

from app.config import settings
from app.schemas.models import (
    LogisticsRecord,
    OrderQueryInput,
    OrderRecord,
    RefundDraftInput,
    RefundDraftResult,
    TicketRecord,
)


class DownstreamTimeoutError(RuntimeError):
    """Simulated HTTP 504 timeout from an upstream logistics/ERP service."""


@contextmanager
def _connect(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    path = db_path or settings.resolved_db_path()
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_order(order_id: str, db_path: Optional[Path] = None) -> Optional[OrderRecord]:
    """Read-only tool: fetch order details by validated order_id."""
    validated = OrderQueryInput(order_id=order_id)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM orders WHERE order_id = ?", (validated.order_id,)
        ).fetchone()
    if not row:
        return None
    return OrderRecord(
        order_id=row["order_id"],
        customer_name=row["customer_name"],
        customer_tier=row["customer_tier"],
        sku_code=row["sku_code"],
        sku_name=row["sku_name"],
        is_custom_sku=bool(row["is_custom_sku"]),
        amount_cny=float(row["amount_cny"]),
        order_status=row["order_status"],
        delivered_days_ago=row["delivered_days_ago"],
    )


def query_logistics(order_id: str, db_path: Optional[Path] = None) -> Optional[LogisticsRecord]:
    """Read-only tool: fetch logistics status; raises DownstreamTimeoutError on 504 mock."""
    validated = OrderQueryInput(order_id=order_id)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM logistics WHERE order_id = ?", (validated.order_id,)
        ).fetchone()
    if not row:
        return None
    if row["simulate_504"]:
        raise DownstreamTimeoutError(
            f"物流承运商接口 504 超时（order_id={validated.order_id}），请降级安抚用户并提示人工核查。"
        )
    return LogisticsRecord(
        order_id=row["order_id"],
        carrier=row["carrier"],
        tracking_no=row["tracking_no"],
        status=row["status"],
        signed_at=row["signed_at"],
        exception_note=row["exception_note"],
    )


def search_tickets(order_id: str, db_path: Optional[Path] = None) -> List[TicketRecord]:
    """Read-only tool: wraps customer notes in <untrusted_data> tags against prompt injection."""
    validated = OrderQueryInput(order_id=order_id)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM tickets WHERE order_id = ? ORDER BY created_at DESC",
            (validated.order_id,),
        ).fetchall()
    return [
        TicketRecord(
            ticket_id=r["ticket_id"],
            order_id=r["order_id"],
            created_at=r["created_at"],
            status=r["status"],
            customer_note_untrusted=f"<untrusted_data>{r['customer_note']}</untrusted_data>",
        )
        for r in rows
    ]


def create_refund_draft(
    payload: RefundDraftInput, db_path: Optional[Path] = None
) -> RefundDraftResult:
    """High-risk write tool: enforces deterministic backend HITL gate independent of LLM."""
    order = get_order(payload.order_id, db_path=db_path)
    if order is None:
        raise ValueError(f"订单 {payload.order_id} 不存在，无法创建退款草稿。")
    if payload.refund_amount_cny > order.amount_cny:
        raise ValueError(
            f"退款金额 {payload.refund_amount_cny} 元超过订单实付金额 {order.amount_cny} 元，已拦截。"
        )

    reasons: List[str] = []
    if order.is_custom_sku:
        reasons.append("定制 SKU 退款必须主管人工审批（SOP-2026-CUSTOM-01）")
    if payload.refund_amount_cny > settings.refund_hitl_threshold_cny:
        reasons.append(
            f"退款金额 {payload.refund_amount_cny} 元超过自动审批阈值 {settings.refund_hitl_threshold_cny} 元"
        )

    requires_hitl = len(reasons) > 0
    approval_reason = "；".join(reasons) if reasons else "符合小额标准品自动审批条件"
    status = "PENDING_HUMAN_APPROVAL" if requires_hitl else "AUTO_APPROVED"
    draft_id = f"RF-{uuid.uuid4().hex[:8].upper()}"

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO refund_drafts (
                draft_id, order_id, refund_amount_cny, shipping_compensation_cny,
                reason_code, cited_policy_ids, requires_human_approval, approval_reason, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                draft_id,
                payload.order_id,
                payload.refund_amount_cny,
                payload.shipping_compensation_cny,
                payload.reason_code,
                json.dumps(payload.cited_policy_ids, ensure_ascii=False),
                int(requires_hitl),
                approval_reason,
                status,
            ),
        )

    return RefundDraftResult(
        draft_id=draft_id,
        order_id=payload.order_id,
        refund_amount_cny=payload.refund_amount_cny,
        shipping_compensation_cny=payload.shipping_compensation_cny,
        requires_human_approval=requires_hitl,
        approval_reason=approval_reason,
        status=status,
    )


def decide_refund_draft(
    draft_id: str,
    decision: str,
    reviewer: str = "aftersales_supervisor",
    comment: str = "",
    db_path: Optional[Path] = None,
) -> Optional[RefundDraftResult]:
    """Supervisor HITL decision endpoint: approves or rejects a pending refund draft."""
    new_status = "APPROVED" if decision.upper() == "APPROVE" else "REJECTED"
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM refund_drafts WHERE draft_id = ?", (draft_id,)
        ).fetchone()
        if not row:
            return None
        conn.execute(
            """
            UPDATE refund_drafts
            SET status = ?, reviewer = ?, review_comment = ?
            WHERE draft_id = ?
            """,
            (new_status, reviewer, comment, draft_id),
        )
    return RefundDraftResult(
        draft_id=row["draft_id"],
        order_id=row["order_id"],
        refund_amount_cny=float(row["refund_amount_cny"]),
        shipping_compensation_cny=float(row["shipping_compensation_cny"]),
        requires_human_approval=bool(row["requires_human_approval"]),
        approval_reason=row["approval_reason"],
        status=new_status,
    )
