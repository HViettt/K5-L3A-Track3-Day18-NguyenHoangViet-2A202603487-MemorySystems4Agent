from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import tempfile
import unicodedata
from dataclasses import replace

from memory_store import estimate_tokens
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """TODO CP4: read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """TODO CP4: return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    answer = unicodedata.normalize("NFC", answer).casefold()
    hits = sum(unicodedata.normalize("NFC", item).casefold() in answer for item in expected)
    fraction = hits / len(expected)
    return 1.0 if fraction == 1 else (0.5 if fraction > 0 else 0.0)


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """TODO CP4: add a lightweight quality score for offline mode."""

    # Reproducible lexical proxy: 5 points for covering all expected facts, scaled linearly.
    return 5.0 * recall_points(answer, expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """TODO CP4: evaluate one agent over many conversations.

    Pseudocode:
    1. For each conversation: feed its turns, then immediately ask its recall questions.
    2. Track `agent tokens only`.
    3. Track `prompt tokens processed`.
    4. Give EVERY recall question its own fresh thread. Include those turns in token totals.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.
    """

    token_before = {}
    prompt_before = {}
    memory_before = {}
    compactions = 0
    scores, qualities = [], []
    for conversation in conversations:
        user_id = conversation["user_id"]
        training_thread = f"{conversation['id']}:training"
        threads = [training_thread]
        for message in conversation["turns"]:
            agent.reply(user_id, training_thread, message)
        for index, item in enumerate(conversation.get("recall_questions", [])):
            thread = f"{conversation['id']}:recall:{index}"
            threads.append(thread)
            answer = agent.reply(user_id, thread, item["question"])["response"]
            expected = item.get("expected_contains", [])
            scores.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))
        for thread in threads:
            token_before[thread] = agent.token_usage(thread)
            prompt_before[thread] = agent.prompt_token_usage(thread)
            compactions += agent.compaction_count(thread)
    users = {c["user_id"] for c in conversations}
    # Isolated suite starts with empty memory; report resulting profile bytes.
    growth = sum(agent.memory_file_size(user) for user in users)
    return BenchmarkRow(agent_name, sum(token_before.values()), sum(prompt_before.values()),
                        sum(scores) / len(scores) if scores else 0.0,
                        sum(qualities) / len(qualities) if qualities else 0.0, growth, compactions)


def format_rows(rows: list[BenchmarkRow]) -> str:
    """TODO CP4: print a markdown table or tabulated output."""

    headers = ["Agent", "Agent tokens only", "Prompt tokens processed", "Cross-session recall", "Response quality", "Memory growth (bytes)", "Compactions"]
    data = [[r.agent_name, r.agent_tokens_only, r.prompt_tokens_processed, f"{r.recall_score:.3f}", f"{r.response_quality:.2f}", r.memory_growth_bytes, r.compactions] for r in rows]
    return "| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in headers) + " |\n" + "\n".join("| " + " | ".join(map(str, row)) + " |" for row in data)


def main() -> None:
    """TODO CP4: run both benchmark suites.

    Required benchmark sections:
    - Standard benchmark from `lab/raw-data/conversations.json`
    - Long-context stress benchmark from `lab/raw-data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as listed in README.md:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """

    config = load_config(Path(__file__).resolve().parents[2])

    # TODO CP4:
    # - load both datasets from root/lab/raw-data
    # - use tempfile.TemporaryDirectory and dataclasses.replace for isolated suite state
    # - initialize baseline and advanced agents with force_offline=True
    # - run benchmarks
    # - print comparison tables
    for title, dataset in (("Standard benchmark", "conversations.json"), ("Long-context stress benchmark", "advanced_long_context.json")):
        conversations = load_conversations(config.data_dir / dataset)
        rows = []
        for cls, name in ((BaselineAgent, "Baseline"), (AdvancedAgent, "Advanced")):
            with tempfile.TemporaryDirectory(prefix="memory-lab-") as temp:
                suite_config = replace(config, state_dir=Path(temp))
                agent = cls(suite_config, force_offline=True)
                rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
        print(f"\n## {title}\n")
        print(format_rows(rows))


if __name__ == "__main__":
    main()
