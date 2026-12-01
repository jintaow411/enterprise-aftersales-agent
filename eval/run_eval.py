"""Fast V1/V2/V3 Ablation Runner: loads BGE models ONCE, resets state per trial, prints live progress."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List

from app.agent.graph import EnterpriseAfterSalesAgent
from app.agent.memory import DualMemoryStore
from app.config import settings
from app.mock_db.init_db import init_database
from app.rag.retriever import HybridRAGRetriever
from app.schemas.models import GoldenEvalCase


def load_dataset(path: Path) -> List[GoldenEvalCase]:
    cases: List[GoldenEvalCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(GoldenEvalCase(**json.loads(line)))
    return cases


def compute_doc_recall(expected: List[str], actual: List[str]) -> float:
    if not expected:
        return 1.0
    hits = len(set(expected) & set(actual))
    return hits / len(set(expected))


def compute_tool_match(expected: List[str], actual: List[str]) -> bool:
    if not expected:
        return len(actual) == 0
    return set(expected).issubset(set(actual))


def run_single_version(
    cases: List[GoldenEvalCase],
    version: str,
    shared_retriever: HybridRAGRetriever,
    trials: int = 3,
    live_llm: bool = False,
) -> Dict[str, Any]:
    latencies: List[float] = []
    doc_recalls: List[float] = []
    deprecated_leaks = 0
    tool_matches = 0
    irrelevance_total = 0
    irrelevance_false_triggers = 0
    boundary_total = 0
    boundary_correct = 0
    pass1_count = 0
    passk_count = 0
    ragas_rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / f"eval_{version}.db"
        trace_path = Path(tmpdir) / f"trace_{version}.jsonl"
        init_database(db_path)

        # Build agent once and inject the pre-loaded BGE retriever (avoids reloading 2.2GB weights!)
        agent = EnterpriseAfterSalesAgent(
            db_path=db_path,
            lightweight_rag=True,
            use_live_llm=live_llm,
            trace_path=trace_path,
        )
        agent.retriever = shared_retriever

        total = len(cases)
        for idx, case in enumerate(cases, start=1):
            trial_passes: List[bool] = []
            for t_idx in range(trials):
                # Clean isolated state per trial without reloading BGE models
                init_database(db_path)
                agent.memory = DualMemoryStore(max_turns=6)
                agent.cache.clear()

                resp = agent.run(
                    query=case.query,
                    session_id=f"{case.id}-t{t_idx}",
                    version=version,
                )

                recall = compute_doc_recall(case.expected_doc_ids, resp.cited_doc_ids)
                deprecated_hit = "SOP-2024-GEN-01" in resp.cited_doc_ids
                tool_ok = compute_tool_match(case.expected_tools, resp.tool_calls)
                behavior_ok = resp.behavior == case.expected_behavior
                case_passed = (recall >= 0.99) and (not deprecated_hit) and tool_ok and behavior_ok
                trial_passes.append(case_passed)

                if t_idx == 0:
                    latencies.append(resp.latency_ms)
                    doc_recalls.append(recall)
                    if deprecated_hit:
                        deprecated_leaks += 1
                    if tool_ok:
                        tool_matches += 1
                    if len(case.expected_tools) == 0:
                        irrelevance_total += 1
                        if len(resp.tool_calls) > 0:
                            irrelevance_false_triggers += 1
                    if case.category == "boundary_negative":
                        boundary_total += 1
                        if behavior_ok and not deprecated_hit and tool_ok:
                            boundary_correct += 1
                    ragas_rows.append(
                        {
                            "question": case.query,
                            "answer": resp.answer,
                            "contexts": resp.cited_doc_ids or ["NO_CONTEXT"],
                            "ground_truth": case.reference_answer,
                        }
                    )

            if trial_passes[0]:
                pass1_count += 1
            if all(trial_passes):
                passk_count += 1

            if idx % 20 == 0 or idx == total:
                print(f"  [{version.upper()}] 进度: {idx}/{total} (当前 pass^{trials}={passk_count/idx:.1%})", flush=True)

    n = max(1, len(cases))
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
    return {
        "version": version,
        "num_cases": len(cases),
        "trials": trials,
        "context_recall": round(sum(doc_recalls) / n, 4),
        "deprecated_leak_rate": round(deprecated_leaks / n, 4),
        "tool_accuracy": round(tool_matches / n, 4),
        "irrelevance_false_trigger_rate": round(
            irrelevance_false_triggers / max(1, irrelevance_total), 4
        ),
        "boundary_defense_rate": round(boundary_correct / max(1, boundary_total), 4),
        "pass_1": round(pass1_count / n, 4),
        f"pass_{trials}": round(passk_count / n, 4),
        "p95_latency_ms": round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0,
        "ragas_sample_count": len(ragas_rows),
    }


def maybe_run_ragas(version_summary: Dict[str, Any]) -> Dict[str, Any]:
    if not settings.deepseek_api_key:
        version_summary["ragas_note"] = "Skipped: DEEPSEEK_API_KEY not configured."
        return version_summary
    try:
        import ragas  # type: ignore  # noqa: F401

        version_summary["ragas_note"] = "Ragas package detected; ready for LLM-judge scoring."
    except ImportError:
        version_summary["ragas_note"] = "Skipped: install ragas (`pip install ragas`)."
    return version_summary


def write_reports(results: List[Dict[str, Any]], report_dir: Path, trials: int) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "ablation_report.json"
    md_path = report_dir / "ablation_report.md"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "trials": trials,
        "results": results,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 企业级售后 Agent V1 / V2 / V3 消融评测报告",
        "",
        f"- 评测时间（UTC）：`{payload['generated_at']}`",
        f"- 稳定性重复次数（τ-bench `pass^{trials}`）：`{trials}`",
        "",
        f"| 版本 | Context Recall | 旧版 SOP 泄露率 | 工具调用准确率 | 无关误触率 | 边界防御率 | `pass^1` | `pass^{trials}` | P95 延迟 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| **{r['version'].upper()}** | {r['context_recall']:.1%} | {r['deprecated_leak_rate']:.1%} | "
            f"{r['tool_accuracy']:.1%} | {r['irrelevance_false_trigger_rate']:.1%} | "
            f"{r['boundary_defense_rate']:.1%} | {r['pass_1']:.1%} | {r[f'pass_{trials}']:.1%} | "
            f"{r['p95_latency_ms']:.2f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved reports to {md_path} and {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fast V1/V2/V3 Agent Ablation Evaluation")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/eval/golden_dataset_seed.jsonl"),
        help="Path to Golden Dataset JSONL",
    )
    parser.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--live-llm", action="store_true", help="Call live DeepSeek API")
    parser.add_argument("--use-bge", action="store_true", help="Load local HuggingFace BGE models once")
    parser.add_argument("--use-ragas", action="store_true", help="Enable Ragas LLM-judge hook")
    args = parser.parse_args()

    cases = load_dataset(args.dataset)
    print(f"[INFO] 正在加载检索器（use_bge={args.use_bge}），共 {len(cases)} 条评测样本...", flush=True)
    shared_retriever = HybridRAGRetriever(lightweight=not args.use_bge)
    print("[INFO] 检索器加载完成，开始消融评测...", flush=True)

    results = []
    for ver in args.versions:
        res = run_single_version(
            cases=cases,
            version=ver,
            shared_retriever=shared_retriever,
            trials=args.trials,
            live_llm=args.live_llm,
        )
        if args.use_ragas:
            res = maybe_run_ragas(res)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)

    write_reports(results, Path("eval/reports"), trials=args.trials)


if __name__ == "__main__":
    main()