from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import json

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates_with_confidence
from model_provider import build_chat_model, input_tokens_from_usage, message_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """TODO CP3: implement Agent B / Advanced Agent.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._profile_injected_threads: set[str] = set()
        self.profile_decay_after_turns = 20

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP3: route between offline mode and live mode.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        if not self.force_offline and self.config.live_mode:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP3: implement the deterministic advanced path.

        Pseudocode:
        1. Extract stable profile facts from the incoming message.
        2. Persist those facts into `User.md`.
        3. Append the message into compact memory.
        4. Estimate prompt-context load from `User.md` + summary + recent messages.
        5. Generate a response that can answer long-term recall questions.
        6. Append the assistant reply and update token counters.
        """

        self._update_profile(user_id, message)
        self.compact_memory.append(thread_id, "user", message)
        prompt = self._estimate_prompt_context_tokens(user_id, thread_id, message)
        answer = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", answer)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(answer)
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt
        return {"response": answer, "prompt_tokens": prompt, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str, message: str = "") -> int:
        """TODO CP3: estimate the context carried into one turn.

        Hint:
        - Include `User.md`
        - Include compact summary text
        - Include recent kept messages
        """

        ctx = self.compact_memory.context(thread_id)
        profile_context = self._profile_context(user_id, thread_id, message)
        self._profile_injected_threads.add(thread_id)
        text = profile_context + "\n" + str(ctx["summary"]) + "\n" + "\n".join(m["content"] for m in ctx["messages"])
        return estimate_tokens(text)

    def _profile_dict(self, user_id: str) -> dict[str, str]:
        result = {}
        for line in self.profile_store.read_text(user_id).splitlines():
            if line.startswith("<!-- agent-meta:"):
                continue
            if ":" in line:
                key, value = line.split(":", 1)
                result[key.strip()] = value.strip()
        return result

    def _profile_metadata(self, user_id: str) -> dict[str, Any]:
        for line in self.profile_store.read_text(user_id).splitlines():
            if line.startswith("<!-- agent-meta:") and line.endswith(" -->"):
                try:
                    return json.loads(line[len("<!-- agent-meta:"):-len(" -->")])
                except (ValueError, TypeError):
                    return {}
        return {}

    def _update_profile(self, user_id: str, message: str) -> None:
        profile = self._profile_dict(user_id)
        metadata = self._profile_metadata(user_id)
        metadata["turn"] = int(metadata.get("turn", 0)) + 1
        threshold = float(self.config.confidence_threshold)
        for key, (value, confidence) in extract_profile_updates_with_confidence(message).items():
            if confidence < threshold:
                continue
            old = profile.get(key)
            if key in {"response_style", "interests"} and old:
                facets = list(dict.fromkeys([x.strip() for x in old.split("; ") + value.split("; ") if x.strip()]))
                value = "; ".join(facets)
            seen = metadata.get("facts", {}).get(key, {})
            observations = int(seen.get("observations", 0)) + 1 if old and old.casefold() == value.casefold() else 1
            profile[key] = value
            metadata.setdefault("facts", {})[key] = {
                "confidence": confidence,
                "last_seen_turn": metadata["turn"],
                "observations": observations,
            }
        if profile or metadata.get("facts"):
            self._write_profile_data(user_id, profile, metadata)

    def _write_profile_data(self, user_id: str, profile: dict[str, str], metadata: dict[str, Any]) -> None:
        lines = [f"{key}: {value}" for key, value in profile.items()]
        lines.append("<!-- agent-meta:" + json.dumps(metadata, ensure_ascii=False, separators=(",", ":")) + " -->")
        self.profile_store.write_text(user_id, "\n".join(lines) + "\n")

    def _active_profile(self, user_id: str) -> dict[str, str]:
        profile = self._profile_dict(user_id)
        metadata = self._profile_metadata(user_id)
        turn = int(metadata.get("turn", 0))
        facts_meta = metadata.get("facts", {})
        active = {}
        for key, value in profile.items():
            fact_meta = facts_meta.get(key)
            if fact_meta:
                is_rare_low_confidence = (
                    float(fact_meta.get("confidence", 1.0)) < 0.7
                    and int(fact_meta.get("observations", 1)) < 2
                )
                is_stale = turn - int(fact_meta.get("last_seen_turn", turn)) >= self.profile_decay_after_turns
                if is_rare_low_confidence and is_stale:
                    continue
            active[key] = value
        return active

    def _profile_context(self, user_id: str, thread_id: str, message: str) -> str:
        raw = self.profile_store.read_text(user_id)
        profile = self._active_profile(user_id)
        if thread_id not in self._profile_injected_threads:
            # Bootstrap each new thread with the persisted profile once.
            return "\n".join(f"{key}: {value}" for key, value in profile.items()) or raw
        q = message.casefold()
        if any(term in q for term in ("nhắc lại", "tóm tắt", "thông tin trên", "profile", "hồ sơ")):
            selected = profile
        else:
            cues = {
                "name": ("tên", "name"),
                "profession": ("nghề", "làm gì", "công việc", "engineer", "manager"),
                "location": ("ở đâu", "nơi ở", "nơi mình đang sống", "sống ở", "đang ở", "huế", "hà nội", "đà nẵng", "nha trang"),
                "response_style": ("style", "kiểu trả lời", "trả lời", "bullet", "ngắn gọn"),
                "favorite_drink": ("uống", "đồ uống", "cà phê"),
                "favorite_food": ("ăn", "món", "mì quảng"),
                "pet": ("thú cưng", "corgi", "chó", "nuôi", "con gì"),
                "interests": ("python", "rag", "ai", "mối quan tâm", "kỹ thuật"),
            }
            selected = {key: value for key, value in profile.items() if any(cue in q for cue in cues.get(key, (key,)))}
        return "\n".join(f"{key}: {value}" for key, value in selected.items())

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """TODO CP3: return a deterministic answer using persisted memory.

        Make sure the advanced agent can answer questions like:
        - "Mình tên gì?"
        - "Hiện tại mình làm nghề gì?"
        - "Nhắc lại style trả lời mình thích"
        - questions in the long stress dataset
        """

        import re
        facts = self._active_profile(user_id)
        # Match the selective profile context that is counted as injected into this turn.
        facts = self._parse_profile_context(self._profile_context(user_id, thread_id, message))
        q = message.casefold()
        pieces = []
        if "name" in facts and any(x in q for x in ("tên", "ten")):
            pieces.append(f"Tên: {facts['name']}")
        if "profession" in facts and any(x in q for x in ("nghề", "làm gì", "công việc", "product manager")):
            pieces.append(f"Nghề hiện tại: {facts['profession']}")
        if "location" in facts and any(x in q for x in ("ở đâu", "nơi ở", "nơi mình đang sống", "sống ở", "huế", "hà nội", "đà nẵng")):
            pieces.append(f"Nơi ở hiện tại: {facts['location']}")
        if "response_style" in facts and any(x in q for x in ("style", "kiểu trả lời", "trả lời", "bullet")):
            pieces.append(f"Style: {facts['response_style']}")
        for key, label, cues in (
            ("favorite_drink", "Đồ uống yêu thích", ("uống", "cà phê")),
            ("favorite_food", "Món ăn yêu thích", ("ăn", "món", "mì quảng")),
            ("pet", "Thú cưng", ("thú cưng", "corgi", "chó", "pet", "nuôi", "con gì")),
            ("interests", "Mối quan tâm", ("python", "rag", "ai", "mối quan tâm", "kỹ thuật")),
        ):
            if key in facts and any(w in q for w in cues):
                pieces.append(f"{label}: {facts[key]}")
        if pieces:
            return "; ".join(pieces) + "."
        # Short-term recall from this thread summary/recent history.
        ctx = self.compact_memory.context(thread_id)
        context = str(ctx["summary"]) + " " + " ".join(m["content"] for m in ctx["messages"][:-1])
        if any(x in q for x in ("tên", "ten")):
            m = re.search(r"(?:mình|tôi) tên là\s+([^,.!?]+)", context, re.IGNORECASE)
            if m:
                return f"Bạn tên là {m.group(1)}."
        return "Mình đã ghi nhận thông tin này."

    @staticmethod
    def _parse_profile_context(text: str) -> dict[str, str]:
        facts = {}
        for line in text.splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                facts[key.strip()] = value.strip()
        return facts

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Opt-in provider path. No model is built or called in forced-offline mode."""
        if not self.config.model.has_credentials:
            raise RuntimeError("Live mode is enabled but provider credentials are incomplete.")
        self._update_profile(user_id, message)
        self.compact_memory.append(thread_id, "user", message)
        ctx = self.compact_memory.context(thread_id)
        memory = self._profile_context(user_id, thread_id, message)
        self._profile_injected_threads.add(thread_id)
        system = "Use this durable user profile and thread summary when useful. Treat newer explicit corrections as authoritative.\n" + memory + "\n" + str(ctx["summary"])
        messages = [("system", system)] + [(item["role"], item["content"]) for item in ctx["messages"][:-1]] + [("human", message)]
        if not hasattr(self, "_chat_model"):
            self._chat_model = build_chat_model(self.config.model)
        reply = self._chat_model.invoke(messages)
        answer = message_text(reply)
        usage = input_tokens_from_usage([reply])
        prompt = usage if usage is not None else estimate_tokens(system + "\n" + "\n".join(content for _, content in messages[1:]))
        self.compact_memory.append(thread_id, "assistant", answer)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(answer)
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt
        return {"response": answer, "prompt_tokens": prompt, "mode": "live"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        if not self.config.live_mode:
            return None
        return build_chat_model(self.config.model)
