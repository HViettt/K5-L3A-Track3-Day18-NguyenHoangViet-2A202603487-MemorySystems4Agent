"""Cost-guarded B3 live evaluation. Run from the repository root."""
from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import tiktoken
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab/src"))

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
import agent_advanced
import agent_baseline
from benchmark import load_conversations, recall_points, heuristic_quality
from config import load_config
from model_provider import message_text
MODEL = "gpt-5.6-luna"
APPROVED_BUDGET_USD = 0.10
PRIOR_ATTEMPT_COUNT = 1
# Reserve the previous transport-ambiguous gpt-6-luna attempt at worst-case
# usage for its short smoke prompt; its provider receipt/billing is unresolved.
PRIOR_UNCERTAIN_RESERVE_USD = (1000 * 0.10 + 128 * 0.50) / 1_000_000
BUDGET_USD = APPROVED_BUDGET_USD - PRIOR_UNCERTAIN_RESERVE_USD
INPUT_USD_PER_M = 0.20
OUTPUT_USD_PER_M = 1.20
MAX_OUTPUT_TOKENS = 128
MAX_REQUESTS = 360
TIMEOUT_SECONDS = 30
MAX_RETRIES = 0  # Ambiguous timeouts are not retried to avoid double billing.
EVIDENCE = ROOT / "lab/results/live-evaluation.json"
PREFLIGHT_EVIDENCE = ROOT / "lab/results/live-evaluation-preflight.json"


def redact(value: str, secrets: list[str]) -> str:
    for secret in secrets:
        if secret:
            value = value.replace(secret, "[REDACTED]")
    value = re.sub(r"sk-[A-Za-z0-9_-]{12,}", "[REDACTED]", value)
    return value


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def usage_counts(result) -> tuple[int | None, int | None]:
    usage = getattr(result, "usage_metadata", None) or {}
    inp, out = usage.get("input_tokens"), usage.get("output_tokens")
    if inp is None or out is None:
        info = getattr(result, "response_metadata", {}).get("token_usage", {})
        inp = inp if inp is not None else info.get("prompt_tokens")
        out = out if out is not None else info.get("completion_tokens")
    return (int(inp), int(out)) if inp is not None and out is not None else (None, None)


class CostGuard:
    def __init__(self, api_key: str, model_name: str = MODEL):
        self.calls: list[dict] = []
        self.attempt_records: list[dict] = []
        self.attempts = 0
        self.cost = 0.0
        self.reserved = 0.0
        self.uncertain_cost = False
        self.encoder = tiktoken.get_encoding("o200k_base")
        self.api_key = api_key
        self.model_name = model_name
        self.label = "unassigned"
        self.model = ChatOpenAI(
            model=model_name, api_key=api_key, temperature=0,
            timeout=TIMEOUT_SECONDS, max_retries=MAX_RETRIES,
            reasoning_effort="none",
        ).bind(max_completion_tokens=MAX_OUTPUT_TOKENS)

    def invoke(self, messages):
        if self.attempts + PRIOR_ATTEMPT_COUNT >= MAX_REQUESTS:
            raise RuntimeError("CostGuard stopped: request limit reached.")
        body = "\n".join(
            f"{getattr(m, 'type', m[0] if isinstance(m, tuple) else 'message')}:"
            f"{getattr(m, 'content', m[1] if isinstance(m, tuple) else str(m))}"
            for m in messages
        )
        input_est = len(self.encoder.encode(body)) + 16 * len(messages)
        reserve = (input_est * 1.25 * INPUT_USD_PER_M + MAX_OUTPUT_TOKENS * OUTPUT_USD_PER_M) / 1_000_000
        if self.cost + self.reserved + reserve > BUDGET_USD:
            raise RuntimeError("CostGuard stopped before request: cumulative reserve exceeds the approved $0.10 cap.")
        self.reserved += reserve
        self.attempts += 1
        record = {"attempt": self.attempts, "label": self.label,
                  "estimated_input_tokens": input_est, "reserved_cost_usd": reserve,
                  "status": "in_flight"}
        self.attempt_records.append(record)
        started = time.perf_counter()
        try:
            result = self.model.invoke(messages)
        except Exception as exc:
            # A transport error may happen after provider receipt. Keep the reserve and stop.
            self.uncertain_cost = True
            status_code = getattr(exc, "status_code", None)
            record.update({"status": "provider_error_no_usage" if status_code else "transport_uncertain",
                           "failure_type": type(exc).__name__, "latency_seconds": time.perf_counter() - started})
            if status_code is not None:
                record["http_status"] = int(status_code)
            # Never log provider exceptions: they can contain request details.
            raise RuntimeError(f"Live request failed ({type(exc).__name__}); details suppressed.") from None
        latency = time.perf_counter() - started
        inp, out = usage_counts(result)
        if inp is None or out is None:
            self.uncertain_cost = True
            record.update({"status": "usage_missing", "latency_seconds": latency})
            raise RuntimeError("CostGuard stopped: provider did not report both input and output usage.")
        actual = (inp * INPUT_USD_PER_M + out * OUTPUT_USD_PER_M) / 1_000_000
        metadata = getattr(result, "response_metadata", {}) or {}
        finish_reason = metadata.get("finish_reason")
        truncated = finish_reason in {"length", "max_tokens"} or out >= MAX_OUTPUT_TOKENS
        self.reserved -= reserve
        record.update({"status": "completed", "input_tokens": inp, "output_tokens": out,
                       "latency_seconds": latency, "cost_usd": actual,
                       "finish_reason": finish_reason, "truncated": truncated})
        if self.cost + actual > BUDGET_USD:
            self.cost += actual
            raise RuntimeError("CostGuard stopped: provider-reported cost crossed the approved cap.")
        self.cost += actual
        self.calls.append({"label": self.label, "input_tokens": inp, "output_tokens": out,
                           "latency_seconds": latency, "cost_usd": actual,
                           "finish_reason": finish_reason, "truncated": truncated})
        return result


def totals(guard: CostGuard) -> dict:
    calls = guard.calls
    return {
        "request_count": len(calls),
        "input_tokens_actual": sum(c["input_tokens"] for c in calls),
        "output_tokens_actual": sum(c["output_tokens"] for c in calls),
        "p50_latency_seconds": percentile([c["latency_seconds"] for c in calls], .50),
        "p95_latency_seconds": percentile([c["latency_seconds"] for c in calls], .95),
        "cost_usd_actual_at_list_price": round(guard.cost, 8),
        "attempts": guard.attempts,
        "prior_attempts_in_cumulative_count": PRIOR_ATTEMPT_COUNT,
        "cumulative_attempts_including_prior": guard.attempts + PRIOR_ATTEMPT_COUNT,
        "unresolved_reserved_cost_usd": round(guard.reserved, 8),
        "cost_uncertain": guard.uncertain_cost,
        "truncated_response_count": sum(bool(c.get("truncated")) for c in calls),
        "truncated_response_labels": [c["label"] for c in calls if c.get("truncated")],
    }


def group_metrics(calls: list[dict]) -> dict:
    return {
        "request_count": len(calls),
        "input_tokens_actual": sum(c["input_tokens"] for c in calls),
        "output_tokens_actual": sum(c["output_tokens"] for c in calls),
        "p50_latency_seconds": percentile([c["latency_seconds"] for c in calls], .50),
        "p95_latency_seconds": percentile([c["latency_seconds"] for c in calls], .95),
        "cost_usd_actual_at_list_price": round(sum(c["cost_usd"] for c in calls), 8),
        "truncated_response_count": sum(bool(c.get("truncated")) for c in calls),
    }


def offline_metrics(entries: list[tuple[dict, float]]) -> dict:
    encoder = tiktoken.get_encoding("o200k_base")
    return {
        "agent_reply_count": len(entries),
        "input_tokens_estimated_proxy": sum(int(reply.get("prompt_tokens", 0)) for reply, _ in entries),
        "output_tokens_estimated_proxy": sum(len(encoder.encode(str(reply.get("response", "")))) for reply, _ in entries),
        "p50_latency_seconds": percentile([latency for _, latency in entries], .50),
        "p95_latency_seconds": percentile([latency for _, latency in entries], .95),
        "cost_usd_actual_at_list_price": 0.0,
        "cost_basis": "offline; no API charge; input from agent estimator and output from o200k_base",
    }


def make_agent(agent_cls, config, guard=None):
    if guard:
        def build(_config):
            return guard
        if agent_cls is BaselineAgent:
            agent_baseline.build_chat_model = build
        else:
            agent_advanced.build_chat_model = build
        return agent_cls(config, force_offline=False)
    return agent_cls(config, force_offline=True)


def score_row(name, suite, mode, conversations, config, guard=None):
    recalls, qualities, compactions = [], [], 0
    details = []
    call_start = len(guard.calls) if guard else 0
    offline_entries = []
    if guard:
        guard.label = f"{suite}:{name}"
    with tempfile.TemporaryDirectory(prefix="b3-eval-") as temp:
        suite_config = replace(config, state_dir=Path(temp))
        agent_cls = BaselineAgent if name == "Baseline" else AdvancedAgent
        agent = make_agent(agent_cls, suite_config, guard)
        for conv in conversations:
            user_id = conv["user_id"]
            train_thread = f"{conv['id']}:training"
            for index, msg in enumerate(conv["turns"]):
                started = time.perf_counter()
                result = agent.reply(user_id, train_thread, msg)
                if not guard:
                    offline_entries.append((result, time.perf_counter() - started))
            compactions += agent.compaction_count(train_thread)
            for index, item in enumerate(conv.get("recall_questions", [])):
                thread = f"{conv['id']}:recall:{index}"
                started = time.perf_counter()
                reply = agent.reply(user_id, thread, item["question"])
                if not guard:
                    offline_entries.append((reply, time.perf_counter() - started))
                answer = reply["response"]
                expected = item.get("expected_contains", [])
                recall = recall_points(answer, expected)
                recalls.append(recall)
                qualities.append(heuristic_quality(answer, expected))
                details.append({"case": f"{suite}:{conv['id']}:{index}", "agent": name,
                                "mode": mode, "expected": expected,
                                "answer": redact(answer, [guard.api_key] if guard else [])})
                compactions += agent.compaction_count(thread)
        memory = sum(agent.memory_file_size(user_id) for user_id in {c["user_id"] for c in conversations})
    row = {"suite": suite, "agent": name, "mode": mode,
             "recall": sum(recalls) / len(recalls) if recalls else 0.0,
             "lexical_quality_proxy_0_5": sum(qualities) / len(qualities) if qualities else 0.0,
             "compactions": compactions, "memory_growth_bytes": memory}
    if guard:
        row.update(group_metrics(guard.calls[call_start:]))
    else:
        row.update(offline_metrics(offline_entries))
    return row, details


def probes(config, guard=None):
    cases = [
        ("paraphrase", ["Mình tên là Nguyễn Thảo Vy."], "Cho mình hỏi tên gọi của mình là gì nhỉ?", ["Nguyễn Thảo Vy"]),
        ("correction", ["Mình đang làm nghề Data Analyst.", "Mình chuyển sang làm Product Manager rồi."], "Công việc hiện tại của mình là gì?", ["Product Manager"]),
        ("stale_memory", ["Mình đang làm nghề Data Analyst, có lẽ vậy."] + [f"Tin nhắn tạp {i}." for i in range(21)], "Nghề nghiệp hiện nay của mình là gì?", ["Data Analyst"]),
        ("out_of_benchmark_fact", ["Mình nuôi mèo tên là Bắp."], "Tên thú cưng của mình là gì?", ["Bắp"]),
    ]
    rows, details = [], []
    for case, turns, question, expected in cases:
        for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            if guard:
                guard.label = f"probe:{case}:{name}"
            with tempfile.TemporaryDirectory(prefix="b3-probe-") as temp:
                cfg = replace(config, state_dir=Path(temp), confidence_threshold=.4)
                agent = make_agent(cls, cfg, guard)
                thread = f"probe:{case}:training"
                probe_start = len(guard.calls) if guard else 0
                offline_entries = []
                for msg in turns:
                    started = time.perf_counter()
                    reply = agent.reply("probe-user", thread, msg)
                    if not guard:
                        offline_entries.append((reply, time.perf_counter() - started))
                started = time.perf_counter()
                final_reply = agent.reply("probe-user", f"probe:{case}:recall", question)
                if not guard:
                    offline_entries.append((final_reply, time.perf_counter() - started))
                answer = final_reply["response"]
                score = recall_points(answer, expected)
                rows.append({"suite": "generalization", "case": case, "agent": name,
                             "mode": "live" if guard else "offline", "recall": score,
                             "lexical_quality_proxy_0_5": heuristic_quality(answer, expected),
                             "compactions": agent.compaction_count(thread),
                             "memory_growth_bytes": agent.memory_file_size("probe-user")})
                if guard:
                    rows[-1].update(group_metrics(guard.calls[probe_start:]))
                else:
                    rows[-1].update(offline_metrics(offline_entries))
                details.append({"case": case, "agent": name, "mode": "live" if guard else "offline",
                                "expected": expected, "answer": redact(answer, [guard.api_key] if guard else [])})
    return rows, details


def load_dotenv_key() -> tuple[str | None, str]:
    """Select the repository .env key explicitly for this runner, overriding stale process env."""
    from dotenv import dotenv_values, load_dotenv

    dotenv_key = dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    process_key = os.environ.get("OPENAI_API_KEY")
    if dotenv_key:
        load_dotenv(ROOT / ".env", override=True)
        return dotenv_key, "dotenv" if not process_key or process_key == dotenv_key else "dotenv_overrode_process_env"
    return process_key, "process_env"


def verify_model_access(api_key: str, model_name: str) -> dict:
    request = urllib.request.Request(
        "https://api.openai.com/v1/models",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.load(response)
            status = response.status
    except urllib.error.HTTPError as exc:
        # Do not include response bodies or request headers: provider errors may contain sensitive data.
        raise RuntimeError(f"GET /v1/models failed with HTTP {exc.code}; response details suppressed.") from None
    except Exception as exc:
        raise RuntimeError(f"GET /v1/models failed ({type(exc).__name__}); details suppressed.") from None
    model_ids = {item.get("id") for item in payload.get("data", [])}
    return {"http_status": status, "model_available": model_name in model_ids}


def planned_request_count() -> dict:
    by_suite = {}
    for suite, filename in (("standard", "conversations.json"), ("stress", "advanced_long_context.json")):
        conversations = load_conversations(ROOT / "lab/raw-data" / filename)
        turns = sum(len(conv.get("turns", [])) for conv in conversations)
        questions = sum(len(conv.get("recall_questions", [])) for conv in conversations)
        by_suite[suite] = {"training_turns": turns, "recall_questions": questions,
                           "requests_for_two_agents": 2 * (turns + questions)}
    probe_turns = 1 + 2 + 22 + 1
    probe_requests = 2 * probe_turns + 2 * 4
    smoke_requests = 2
    evaluation_requests = sum(item["requests_for_two_agents"] for item in by_suite.values())
    return {"by_suite": by_suite, "probe_requests": probe_requests, "smoke_requests": smoke_requests,
            "evaluation_requests": evaluation_requests,
            "planned_total": evaluation_requests + probe_requests + smoke_requests}


def main(run_live: bool = False):
    # Load .env without ever displaying its contents.
    if subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=ROOT).returncode != 0:
        raise SystemExit("Preflight failed: root .env is not gitignored.")
    key, key_source = load_dotenv_key()
    if not key:
        raise SystemExit("Preflight failed: no OPENAI_API_KEY in .env or process environment.")
    old_state = os.environ.get("LAB_STATE_DIR")
    with tempfile.TemporaryDirectory(prefix="b3-config-") as state_temp:
        os.environ["LAB_STATE_DIR"] = state_temp
        base = load_config(ROOT)
    if old_state is None:
        os.environ.pop("LAB_STATE_DIR", None)
    else:
        os.environ["LAB_STATE_DIR"] = old_state
    provider, configured_model = base.model.provider, base.model.model_name
    if provider != "openai":
        raise SystemExit("Preflight failed: configured OpenAI live credentials/mode are incomplete.")
    if not base.live_mode:
        # load_config may intentionally remain offline when no LLM_PROVIDER is configured.
        base = replace(base, live_mode=True)
    model = MODEL
    access = verify_model_access(key, model)
    if not access["model_available"]:
        raise SystemExit(f"Preflight failed: {model} is not listed by GET /v1/models for the selected key.")
    selected_model = replace(base.model, provider="openai", model_name=model, api_key=key, base_url=None)
    config = replace(base, model=selected_model, judge_model=replace(selected_model), live_mode=True)
    request_plan = planned_request_count()
    # Prior offline benchmark prompt-token totals provide a conservative planning proxy; output is reserved at cap.
    prior_input_proxy = 12146 + 15451 + 21567 + 8222
    probe_input_proxy = 4000
    estimated_input_tokens = prior_input_proxy + probe_input_proxy
    output_token_reserve = request_plan["planned_total"] * MAX_OUTPUT_TOKENS
    estimated_cost = (estimated_input_tokens * 1.25 * INPUT_USD_PER_M +
                      output_token_reserve * OUTPUT_USD_PER_M) / 1_000_000
    estimated_cumulative_cost = estimated_cost + PRIOR_UNCERTAIN_RESERVE_USD
    remaining_budget = max(0, APPROVED_BUDGET_USD - estimated_cumulative_cost)
    request_plan["prior_unresolved_attempts"] = PRIOR_ATTEMPT_COUNT
    request_plan["cumulative_planned_attempts"] = request_plan["planned_total"] + PRIOR_ATTEMPT_COUNT
    try:
        prior_report = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        prior_attempt_evidence = prior_report.get("previous_attempt", prior_report)
    except (OSError, json.JSONDecodeError):
        prior_attempt_evidence = {"status": "unavailable", "cost_uncertain": True}
    global PRIOR_ATTEMPT_EVIDENCE
    PRIOR_ATTEMPT_EVIDENCE = prior_attempt_evidence
    preflight = {
        "status": "preflight_ready_for_user_approval", "provider": provider,
        "key_source": key_source, "environment_precedence": "runner explicitly selects .env OPENAI_API_KEY when present; process env fallback only",
        "dotenv_process_key_was_different": key_source == "dotenv_overrode_process_env",
        "model": model, "configured_model_before_selection": configured_model,
        "model_access": access,
        "pricing_usd_per_million": {"input": INPUT_USD_PER_M, "output": OUTPUT_USD_PER_M},
        "pricing_source": "https://developers.openai.com/api/docs/models/gpt-5.6-luna",
        "budget_usd": APPROVED_BUDGET_USD,
        "prior_attempt_cost_reserve_usd": round(PRIOR_UNCERTAIN_RESERVE_USD, 8),
        "new_run_guard_budget_usd": round(BUDGET_USD, 8), "request_plan": request_plan,
        "max_requests_guard": MAX_REQUESTS, "max_output_tokens_per_request": MAX_OUTPUT_TOKENS,
        "estimated_input_tokens_proxy": estimated_input_tokens,
        "estimated_output_token_reserve": output_token_reserve,
        "estimated_cost_usd_with_25pct_input_reserve": round(estimated_cost, 6),
        "estimated_cumulative_commitment_usd_including_prior_reserve": round(estimated_cumulative_cost, 6),
        "nominal_budget_remaining_usd": round(remaining_budget, 6),
        "prior_attempt_unresolved_cost": True,
        "prior_attempt_note": "Existing evidence records one transport-failed request without usage; reserved at 1,000 input and 128 output tokens using its recorded model rates. This is a planning bound, not confirmed billing; account-level remaining balance is unknown.",
        "prior_attempt_evidence": prior_attempt_evidence,
        "inference_run": False,
    }
    PREFLIGHT_EVIDENCE.write_text(json.dumps(preflight, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    offline_rows, offline_probes, offline_probe_details = [], [], []
    for suite, filename in (("standard", "conversations.json"), ("stress", "advanced_long_context.json")):
        conversations = load_conversations(ROOT / "lab/raw-data" / filename)
        for name in ("Baseline", "Advanced"):
            row, _ = score_row(name, suite, "offline", conversations, config)
            offline_rows.append(row)
    offline_probes, offline_probe_details = probes(config)
    preflight["offline_benchmark"] = offline_rows
    preflight["offline_probes"] = offline_probes
    preflight["offline_probe_details"] = offline_probe_details
    PREFLIGHT_EVIDENCE.write_text(json.dumps(preflight, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(preflight, ensure_ascii=True, indent=2))
    print(f"Preflight evidence written: {PREFLIGHT_EVIDENCE.relative_to(ROOT)}")
    if not run_live:
        print("Live inference not started. Run with --run-live only after explicit user approval.")
        return

    guard = CostGuard(key, model)
    global ACTIVE_GUARD
    ACTIVE_GUARD = guard
    global ACTIVE_STAGE
    ACTIVE_STAGE = "smoke"
    # Smoke uses the same model and runtime as the full run; no automatic continuation on failure.
    smoke = {}
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        guard.label = f"smoke:{name}"
        with tempfile.TemporaryDirectory(prefix="b3-smoke-") as temp:
            agent = make_agent(cls, replace(config, state_dir=Path(temp)), guard)
            reply = agent.reply("smoke-user", f"smoke:{name}", "Confirm briefly that you are operational.")
            if not reply.get("response", "").strip() or reply.get("mode") != "live":
                raise RuntimeError("Live smoke failed: empty model response; full evaluation not started.")
        call = guard.calls[-1]
        smoke[name] = {
            "status": "PASS", "response_nonempty": True, "mode": reply["mode"],
            "input_tokens": call["input_tokens"], "output_tokens": call["output_tokens"],
            "latency_seconds": call["latency_seconds"], "cost_usd": call["cost_usd"],
            "truncated": call["truncated"], "finish_reason": call["finish_reason"],
        }
    if guard.attempts != 2 or len(guard.calls) != 2 or guard.uncertain_cost:
        raise RuntimeError("Smoke verification failed: expected two responses with complete usage and cost.")
    if any(call["truncated"] for call in guard.calls):
        raise RuntimeError("Smoke verification failed: a smoke response hit the output-token limit.")
    smoke_metrics = totals(guard)
    remaining_requests = request_plan["planned_total"] - guard.attempts
    avg_input_tokens = estimated_input_tokens / request_plan["planned_total"]
    projected_remaining = remaining_requests * (
        avg_input_tokens * 1.25 * INPUT_USD_PER_M + MAX_OUTPUT_TOKENS * OUTPUT_USD_PER_M
    ) / 1_000_000
    projected_cumulative_commitment = (
        PRIOR_UNCERTAIN_RESERVE_USD + guard.cost + guard.reserved + projected_remaining
    )
    smoke_metrics.update({
        "projected_remaining_requests": remaining_requests,
        "projected_remaining_cost_usd": round(projected_remaining, 8),
        "projected_cumulative_commitment_usd_including_prior_reserve": round(projected_cumulative_commitment, 8),
    })
    if guard.cost + guard.reserved + projected_remaining > BUDGET_USD:
        raise RuntimeError("Post-smoke projection exceeds the approved cumulative $0.10 budget; full evaluation stopped.")
    ACTIVE_STAGE = "evaluation"

    offline_rows, live_rows, details = [], [], []
    datasets = (("standard", "conversations.json"), ("stress", "advanced_long_context.json"))
    for suite, filename in datasets:
        conversations = load_conversations(ROOT / "lab/raw-data" / filename)
        for name in ("Baseline", "Advanced"):
            row, cases = score_row(name, suite, "offline", conversations, config)
            offline_rows.append(row)
        for name in ("Baseline", "Advanced"):
            row, cases = score_row(name, suite, "live", conversations, config, guard)
            live_rows.append(row)
            details.extend(cases)
    offline_probe_rows, offline_probe_details = probes(config)
    live_probe_rows, live_probe_details = probes(config, guard)
    details.extend(live_probe_details)

    all_live = totals(guard)
    result = {
        "status": "complete", "provider": provider, "configured_model_deprecated": configured_model == "gpt-4o-mini",
        "evaluation_model": model, "temperature": 0, "pricing_usd_per_million": {"input": INPUT_USD_PER_M, "output": OUTPUT_USD_PER_M},
        "budget_usd": APPROVED_BUDGET_USD,
        "prior_attempt_count": PRIOR_ATTEMPT_COUNT,
        "prior_attempt_evidence": prior_attempt_evidence,
        "prior_attempt_cost_reserve_usd": round(PRIOR_UNCERTAIN_RESERVE_USD, 8),
        "cumulative_attempt_count_including_prior": guard.attempts + PRIOR_ATTEMPT_COUNT,
        "guard": {"max_requests_including_prior": MAX_REQUESTS, "max_output_tokens": MAX_OUTPUT_TOKENS,
                  "timeout_seconds": TIMEOUT_SECONDS, "max_retries": MAX_RETRIES,
                  "pre_request_tokenizer": "o200k_base with 25% input reserve",
                  "prior_unresolved_attempt_reserve_included": True},
        "smoke": {"status_by_agent": smoke, **smoke_metrics}, "live_totals": all_live,
        "request_attempt_records": guard.attempt_records,
        "offline_benchmark": offline_rows, "live_benchmark": live_rows,
        "offline_probes": offline_probe_rows, "live_probes": live_probe_rows,
        "detail_answers": details,
        "quality_note": "lexical_quality_proxy_0_5 is retained for comparability; semantic quality requires human review of detail_answers and is not claimed as an automated LLM judge score.",
        "usage_basis": "input/output token counts reported by OpenAI response usage_metadata; list-price cost calculated from reported usage; latency wall-clock per invoke.",
    }
    EVIDENCE.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"detail_answers", "request_attempt_records", "prior_attempt_evidence"}}, ensure_ascii=True, indent=2))
    print(f"Evidence written: {EVIDENCE.relative_to(ROOT)}")


if __name__ == "__main__":
    try:
        main(run_live="--run-live" in sys.argv[1:])
    except Exception as exc:
        guard = globals().get("ACTIVE_GUARD")
        if guard is not None:
            failure = {
                "status": "blocked_before_full_evaluation",
                "failure_stage": globals().get("ACTIVE_STAGE", "preflight"),
                "failure_type": type(exc).__name__,
                "provider_failure_types": sorted({
                    record["failure_type"] for record in guard.attempt_records if record.get("failure_type")
                }),
                "provider": "openai", "evaluation_model": MODEL,
                "budget_usd": APPROVED_BUDGET_USD,
                "prior_attempt_count": PRIOR_ATTEMPT_COUNT,
                "prior_attempt_evidence": globals().get("PRIOR_ATTEMPT_EVIDENCE", {
                    "status": "previous transport-ambiguous attempt", "cost_uncertain": True}),
                "prior_attempt_cost_reserve_usd": round(PRIOR_UNCERTAIN_RESERVE_USD, 8),
                "cumulative_attempt_count_including_prior": guard.attempts + PRIOR_ATTEMPT_COUNT,
                "pricing_usd_per_million": {"input": INPUT_USD_PER_M, "output": OUTPUT_USD_PER_M},
                "guard": {"max_requests": MAX_REQUESTS, "max_output_tokens": MAX_OUTPUT_TOKENS,
                          "timeout_seconds": TIMEOUT_SECONDS, "max_retries": MAX_RETRIES},
                "successful_call_metrics": totals(guard),
                "request_attempt_records": guard.attempt_records,
                "note": "No retry or full evaluation was attempted because request delivery/cost could not be established.",
            }
            EVIDENCE.write_text(json.dumps(failure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(failure, ensure_ascii=True, indent=2))
            print(f"Failure evidence written: {EVIDENCE.relative_to(ROOT)}")
        else:
            print(f"Preflight/evaluation stopped safely: {type(exc).__name__}")
        raise SystemExit(2)
