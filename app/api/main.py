"""FastAPI async service exposing SSE streaming, sync chat, and HITL supervisor approval."""

import asyncio
import json
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from app.agent.graph import EnterpriseAfterSalesAgent
from app.mock_db.init_db import init_database
from app.mock_db.tools import decide_refund_draft
from app.schemas.models import AgentResponse, ChatRequest, HITLApprovalRequest, RefundDraftResult

app = FastAPI(
    title="Enterprise After-Sales & Policy-Compliant Ops Agent",
    version="3.0.0",
    description="LangGraph 5-Stage Agent + Hybrid RAG + HITL Gate + FastAPI SSE",
)

_agent: EnterpriseAfterSalesAgent | None = None


def get_agent() -> EnterpriseAfterSalesAgent:
    global _agent
    if _agent is None:
        init_database()
        _agent = EnterpriseAfterSalesAgent(use_live_llm=True)
    return _agent


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "enterprise-aftersales-agent", "version": "3.0.0"}


@app.post("/v1/chat", response_model=AgentResponse)
async def chat_sync(req: ChatRequest) -> AgentResponse:
    agent = get_agent()
    return await asyncio.to_thread(
        agent.run, req.query, req.session_id, req.version
    )


@app.post("/v1/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    agent = get_agent()

    async def event_generator() -> AsyncGenerator[str, None]:
        def sse(event: str, data: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        yield sse("node_progress", {"stage": "guardrail_router", "status": "running"})
        result = await asyncio.to_thread(agent.run, req.query, req.session_id, req.version)

        for trace in result.tool_trace:
            yield sse("tool_call", trace)

        if result.behavior == "hitl_interrupt" and result.pending_draft:
            draft_dict = (
                result.pending_draft.dict()
                if hasattr(result.pending_draft, "dict")
                else result.pending_draft.model_dump()
            )
            yield sse("hitl_interrupt", draft_dict)

        # Stream answer in clean chunks to demonstrate SSE UX
        chunk_size = 24
        for i in range(0, len(result.answer), chunk_size):
            yield sse("token", {"text": result.answer[i : i + chunk_size]})
            await asyncio.sleep(0.01)

        yield sse(
            "done",
            {
                "behavior": result.behavior,
                "cited_doc_ids": result.cited_doc_ids,
                "tool_calls": result.tool_calls,
                "cache_hit": result.cache_hit,
                "latency_ms": result.latency_ms,
            },
        )

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/v1/hitl/approve", response_model=RefundDraftResult)
async def approve_hitl_draft(req: HITLApprovalRequest) -> RefundDraftResult:
    updated = decide_refund_draft(
        draft_id=req.draft_id,
        decision=req.decision,
        reviewer=req.reviewer,
        comment=req.comment,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"未找到退款草稿 {req.draft_id}")
    return updated
