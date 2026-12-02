from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore, CompactMemoryManager
from dataclasses import replace
from benchmark import load_conversations, run_agent_benchmark


def make_config(tmp_path: Path):
    """TODO CP5: build an isolated config for tests."""

    base = load_config(Path(__file__).resolve().parents[3])
    return replace(base, state_dir=tmp_path / "state", compact_threshold_tokens=100, compact_keep_messages=2)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify persistent CRUD and single-occurrence edit."""
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    path = store.write_text("alice", "Nơi ở: Huế; nơi dự phòng: Huế")
    assert path.exists() and store.file_size("alice") > 0
    assert store.edit_text("alice", "Huế", "Đà Lạt")
    assert store.read_text("alice") == "Nơi ở: Đà Lạt; nơi dự phòng: Huế"
    assert not store.edit_text("alice", "missing", "x")



def test_compact_trigger(tmp_path: Path) -> None:
    """Verify compaction retains recent turns and earlier summary."""
    manager = CompactMemoryManager(threshold_tokens=40, keep_messages=2)
    manager.append("t", "user", "Mình tên là An. " * 10)
    for i in range(8):
        manager.append("t", "user", f"Chi tiết dài {i}. " * 12)
    ctx = manager.context("t")
    assert manager.compaction_count("t") > 0
    assert len(ctx["messages"]) <= 2
    assert "An" in ctx["summary"]


def test_profession_correction_generalizes_across_agent_modes(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    for agent_cls in (BaselineAgent, AdvancedAgent):
        agent = agent_cls(config, force_offline=True)
        agent.reply("u", "work", "Mình đang làm nghề Data Analyst.")
        agent.reply("u", "work", "Mình chuyển sang làm Product Manager rồi.")
        answer = agent.reply("u", "work", "Công việc hiện tại của mình là gì?")["response"].casefold()
        assert "product manager" in answer
        assert "data analyst" not in answer



def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify durable memory crosses threads while baseline stays thread-local."""
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    advanced.reply("u", "old", "Mình tên là Thu Hà.")
    baseline.reply("u", "old", "Mình tên là Thu Hà.")
    assert "thu hà" in advanced.reply("u", "new", "Mình tên gì?")["response"].casefold()
    assert "thu hà" not in baseline.reply("u", "new", "Mình tên gì?")["response"].casefold()



def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Verify compact memory lowers processed prompt tokens on a long thread."""
    config = make_config(tmp_path)
    baseline, advanced = BaselineAgent(config, force_offline=True), AdvancedAgent(config, force_offline=True)
    for i in range(24):
        message = (f"Turn {i}: bối cảnh kỹ thuật có nhiều chi tiết. " * 10)
        baseline.reply("u", "long", message)
        advanced.reply("u", "long", message)
    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")


def test_confidence_threshold_changes_profile_writes(tmp_path: Path) -> None:
    base = make_config(tmp_path)
    strict = AdvancedAgent(replace(base, confidence_threshold=0.9), force_offline=True)
    strict.reply("strict", "one", "Có lẽ mình đang ở Huế.")
    assert "location" not in strict._profile_dict("strict")
    strict.reply("strict", "one", "Mình đang sống ở Huế.")
    assert strict._profile_dict("strict")["location"] == "Huế"

    permissive = AdvancedAgent(replace(base, state_dir=tmp_path / "permissive", confidence_threshold=0.4), force_offline=True)
    permissive.reply("uncertain", "one", "Có lẽ mình đang ở Huế.")
    assert permissive._profile_dict("uncertain")["location"] == "Huế"


def test_memory_decay_depends_on_recency_and_repetition(tmp_path: Path) -> None:
    config = replace(make_config(tmp_path), confidence_threshold=0.4)
    single = AdvancedAgent(config, force_offline=True)
    single.profile_decay_after_turns = 2
    single.reply("single", "learn", "Có lẽ mình đang ở Huế.")
    assert single._active_profile("single").get("location") == "Huế"
    for index in range(2):
        single.reply("single", "later", f"Tin trao đổi thông thường số {index}.")
    assert single._profile_dict("single").get("location") == "Huế"  # persisted, but decayed from active recall
    assert "location" not in single._active_profile("single")

    repeated = AdvancedAgent(replace(config, state_dir=tmp_path / "repeated"), force_offline=True)
    repeated.profile_decay_after_turns = 2
    repeated.reply("repeated", "learn", "Có lẽ mình đang ở Huế.")
    repeated.reply("repeated", "learn", "Có lẽ mình đang ở Huế.")
    for index in range(3):
        repeated.reply("repeated", "later", f"Tin trao đổi thông thường số {index}.")
    assert repeated._active_profile("repeated").get("location") == "Huế"


def test_live_mode_can_be_exercised_with_fake_provider_without_network(tmp_path: Path) -> None:
    class FakeModel:
        def __init__(self):
            self.calls = []
        def invoke(self, messages):
            self.calls.append(messages)
            return type("FakeReply", (), {"content": "fake live reply"})()

    config = replace(make_config(tmp_path), live_mode=True, model=replace(make_config(tmp_path).model, provider="ollama"))
    baseline = BaselineAgent(config)
    baseline._chat_model = FakeModel()
    assert baseline.reply("u", "baseline", "hello")["mode"] == "live"
    assert baseline._chat_model.calls

    advanced = AdvancedAgent(config)
    advanced._chat_model = FakeModel()
    result = advanced.reply("u", "advanced", "hello")
    assert result["mode"] == "live" and advanced._chat_model.calls

    offline = BaselineAgent(config, force_offline=True)
    offline._chat_model = FakeModel()
    assert offline.reply("u", "offline", "hello")["mode"] == "offline"
    assert not offline._chat_model.calls


def test_profile_injection_ablation_preserves_recall_and_reduces_prompt(tmp_path: Path) -> None:
    class FullProfileEveryTurn(AdvancedAgent):
        def _profile_context(self, user_id, thread_id, message):
            facts = self._active_profile(user_id)
            return "\n".join(f"{key}: {value}" for key, value in facts.items()) or self.profile_store.read_text(user_id)

    base = make_config(tmp_path)
    conversations = load_conversations(base.data_dir / "conversations.json")
    selective = AdvancedAgent(base, force_offline=True)
    full_cfg = replace(base, state_dir=tmp_path / "full")
    full = FullProfileEveryTurn(full_cfg, force_offline=True)
    selective_row = run_agent_benchmark("selective", selective, conversations, base)
    full_row = run_agent_benchmark("full-profile", full, conversations, full_cfg)
    assert selective_row.recall_score == full_row.recall_score == 1.0
    assert selective_row.prompt_tokens_processed < full_row.prompt_tokens_processed


def test_compaction_threshold_ablation_is_monotonic_on_stress_suite(tmp_path: Path) -> None:
    base = make_config(tmp_path)
    conversations = load_conversations(base.data_dir / "advanced_long_context.json")
    rows = {}
    for threshold in (300, 600, 1200):
        cfg = replace(base, state_dir=tmp_path / f"threshold-{threshold}", compact_threshold_tokens=threshold)
        agent = AdvancedAgent(cfg, force_offline=True)
        rows[threshold] = run_agent_benchmark(str(threshold), agent, conversations, cfg)
    assert all(row.recall_score == 1.0 for row in rows.values())
    assert rows[300].prompt_tokens_processed < rows[600].prompt_tokens_processed < rows[1200].prompt_tokens_processed
    assert rows[300].compactions > rows[600].compactions > rows[1200].compactions
