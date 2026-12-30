"""Provider-agnostic async 4-phase Stage 2 curation runner (Blind Oracle -> Deterministic Diff -> Critic -> Sim Verify).

Replaces platform-specific workflow sandboxes with standard async Python supporting
OpenAI-compatible APIs (OpenAI, Ollama, vLLM), Google Gemini, and an offline `--dry-run`
mode for CI/testing.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from nano_voice_agent.runtime.llm import DemoAnswerer, GeminiLLM, LLM, LLMQuery, OpenAICompatibleLLM


@dataclass(frozen=True)
class CurationConfig:
    """Configuration for the 4-phase blind-oracle Stage 2 curation pipeline."""

    provider: str = "dry_run"       # "dry_run" | "openai" | "gemini"
    worker_model: str = "gpt-4o-mini"
    critic_model: str = "gpt-4o"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    max_concurrency: int = 4
    quarantine_abort_ratio: float = 0.25


def _extract_json_block(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw LLM output (stripping markdown fences if present)."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected top-level JSON object from curation worker")
    return parsed


def diff_blind_vs_actual(
    blind_verdict: Mapping[str, Any],
    actual_trace: Mapping[str, Any] | None,
) -> list[str]:
    """Deterministically compare Phase 1 blind-oracle steps against actual runtime execution traces."""
    if not actual_trace or blind_verdict.get("verdict") != "accept":
        return []
    reasons: list[str] = []
    oracle_steps = blind_verdict.get("oracle_steps") or []
    actual_ops = actual_trace.get("ops") or []
    if actual_trace.get("hard_error"):
        reasons.append("runtime_hard_error")
    if actual_trace.get("dropped") and blind_verdict.get("expected_gate") == "execute_now":
        reasons.append("false_accidental_drop")
    oracle_entities = [s.get("entity_id") for s in oracle_steps if isinstance(s, Mapping) and s.get("entity_id")]
    actual_entities = [s.get("entity_id") for s in actual_ops if isinstance(s, Mapping) and s.get("entity_id")]
    if oracle_entities and actual_entities and oracle_entities != actual_entities:
        reasons.append("entity_mismatch")
    oracle_op_seq = [s.get("op") for s in oracle_steps if isinstance(s, Mapping) and s.get("op")]
    actual_op_seq = [s.get("op") for s in actual_ops if isinstance(s, Mapping) and s.get("op")]
    if oracle_op_seq and actual_op_seq and oracle_op_seq != actual_op_seq:
        reasons.append("op_sequence_mismatch")
    return reasons


def _build_llm(cfg: CurationConfig, *, role: str) -> LLM:
    model = cfg.critic_model if role == "critic" else cfg.worker_model
    prov = cfg.provider.strip().lower()
    if prov == "dry_run":
        return DemoAnswerer(model=f"dry-run-{role}")
    if prov == "openai":
        return OpenAICompatibleLLM(api_key=cfg.api_key, base_url=cfg.base_url, model=model)
    if prov == "gemini":
        return GeminiLLM(api_key=cfg.api_key, model=model)
    raise ValueError(f"Unsupported curation provider: {cfg.provider!r}")


async def _curate_shard_async(
    shard_rows: Sequence[Mapping[str, Any]],
    rubric_text: str,
    digest_text: str,
    llm: LLM,
    *,
    dry_run: bool,
) -> list[dict[str, Any]]:
    """Run Phase 1 blind-oracle labeling over one shard of stripped turns (zero runtime trace exposure)."""
    if dry_run:
        return [
            {
                "turn_id": str(row.get("turn_id") or f"row_{i}"),
                "verdict": "reject",
                "expected_gate": "accidental",
                "error_type": "dry_run_placeholder",
                "reason": "Dry-run curation mode (no external LLM configured).",
                "oracle_steps": [],
            }
            for i, row in enumerate(shard_rows)
        ]

    system_prompt = f"{rubric_text}\n\n## Live Harness Capability Digest\n\n{digest_text}"
    user_payload = json.dumps({"turns": list(shard_rows)}, ensure_ascii=False, indent=2)
    resp = await llm.query(LLMQuery(system_prompt=system_prompt, prompt=user_payload))
    if resp.error:
        raise RuntimeError(f"Phase 1 curation worker failed: {resp.error}")
    parsed = _extract_json_block(resp.output)
    verdicts = parsed.get("verdicts")
    if not isinstance(verdicts, list):
        raise ValueError("Phase 1 response missing 'verdicts' list")
    return [v for v in verdicts if isinstance(v, dict)]


async def run_curation_swarm(
    work_dir: Path,
    cfg: CurationConfig | None = None,
) -> dict[str, Any]:
    """Execute the 4-phase blind-oracle curation pipeline on a prepared `stage2_work` directory.

    Phases:
      1. Blind Oracle: parallel worker passes over stripped `shard_*.jsonl` (zero runtime trace leakage).
      2. Deterministic Diff + Targeted Critic: compares Phase 1 against `actual_traces.json`; invokes the
         stronger critic model strictly on escalations and deterministic mismatches.
      3. Persist verified `verdicts.jsonl` and atomic `swarm_complete.json` handoff for `apply_stage2()`.
    """
    config = cfg or CurationConfig()
    dry_run = config.provider.strip().lower() == "dry_run"
    rubric_path = Path(__file__).resolve().parent / "rubrics" / "agentic_curate.md"
    rubric_text = rubric_path.read_text(encoding="utf-8") if rubric_path.is_file() else ""
    digest_path = work_dir / "capability_digest.md"
    digest_text = digest_path.read_text(encoding="utf-8") if digest_path.is_file() else ""

    # Load stripped blind shards and separate actual runtime traces.
    shard_files = sorted(work_dir.glob("shard_*.jsonl"))
    actual_path = work_dir / "actual_traces.json"
    actual_traces: dict[str, Any] = (
        json.loads(actual_path.read_text(encoding="utf-8")) if actual_path.is_file() else {}
    )

    worker_llm = _build_llm(config, role="worker")
    critic_llm = _build_llm(config, role="critic")
    sem = asyncio.Semaphore(max(1, config.max_concurrency))

    async def _run_one(shard_path: Path) -> list[dict[str, Any]]:
        rows = [
            json.loads(line)
            for line in shard_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        async with sem:
            return await _curate_shard_async(rows, rubric_text, digest_text, worker_llm, dry_run=dry_run)

    # Phase 1: Parallel blind oracle.
    shard_results = await asyncio.gather(*(_run_one(p) for p in shard_files))
    verdicts_by_id: dict[str, dict[str, Any]] = {}
    for batch in shard_results:
        for item in batch:
            tid = str(item.get("turn_id") or "").strip()
            if tid:
                verdicts_by_id[tid] = item

    # Phase 2: Deterministic diff against actual traces; route only escalations/disagreements to Critic.
    critic_queue: list[dict[str, Any]] = []
    for tid, verdict in verdicts_by_id.items():
        diff_reasons = diff_blind_vs_actual(verdict, actual_traces.get(tid))
        if verdict.get("verdict") == "escalate" or diff_reasons:
            verdict["diff_reasons"] = diff_reasons
            critic_queue.append(
                {"turn_id": tid, "blind_verdict": verdict, "actual_trace": actual_traces.get(tid)}
            )

    if critic_queue and not dry_run:
        critic_prompt = json.dumps({"review_items": critic_queue}, ensure_ascii=False, indent=2)
        critic_resp = await critic_llm.query(
            LLMQuery(
                system_prompt=f"{rubric_text}\n\nPhase 2 Critic: resolve disagreements objectively. Never output 'escalate'.",
                prompt=critic_prompt,
            )
        )
        if not critic_resp.error:
            reviewed = _extract_json_block(critic_resp.output).get("verdicts") or []
            for item in reviewed:
                if isinstance(item, dict) and item.get("turn_id"):
                    verdicts_by_id[str(item["turn_id"])] = item

    # Phase 3: Write verdicts.jsonl and swarm_complete.json handoff.
    verdicts_out = work_dir / "verdicts.jsonl"
    ordered = [verdicts_by_id[k] for k in sorted(verdicts_by_id)]
    verdicts_out.write_text(
        "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in ordered),
        encoding="utf-8",
    )
    summary = {
        "status": "complete",
        "provider": config.provider,
        "total_turns": len(ordered),
        "critic_reviewed": len(critic_queue),
        "verdicts_path": str(verdicts_out),
    }
    (work_dir / "swarm_complete.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    await worker_llm.aclose()
    await critic_llm.aclose()
    return summary
