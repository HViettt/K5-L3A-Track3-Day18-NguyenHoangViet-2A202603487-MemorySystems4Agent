from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens
from model_provider import build_chat_model, input_tokens_from_usage, message_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: return the agent response and token accounting.

        Pseudocode:
        - If a live agent exists, call the live path.
        - Otherwise use a deterministic offline path.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        if not self.force_offline and self.config.live_mode:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        # TODO CP2: return cumulative agent token count for one thread.
        return self.sessions.get(thread_id, SessionState()).token_usage

    def prompt_token_usage(self, thread_id: str) -> int:
        # TODO CP2: estimate how much prompt context this baseline kept processing.
        return self.sessions.get(thread_id, SessionState()).prompt_tokens_processed

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: implement a simple offline behavior.

        Suggested behavior:
        - Store the new user message in the session
        - Generate a short deterministic reply
        - Update token counts
        - Never remember facts across different thread ids
        """

        state = self.sessions.setdefault(thread_id, SessionState())
        state.messages.append({"role": "user", "content": message})
        prompt = sum(estimate_tokens(m["content"]) for m in state.messages)
        response = self._reply_from_history(state.messages, message)
        state.messages.append({"role": "assistant", "content": response})
        state.token_usage += estimate_tokens(message) + estimate_tokens(response)
        state.prompt_tokens_processed += prompt
        return {"response": response, "prompt_tokens": prompt, "mode": "offline"}

    @staticmethod
    def _reply_from_history(messages: list[dict[str, str]], message: str) -> str:
        import re
        from vi_text import normalize_text

        history = " ".join(m["content"] for m in messages[:-1])
        q = normalize_text(message).casefold()
        if any(x in q for x in ("tên", "ten")):
            m = re.search(r"(?:mình|tôi) tên là\s+([^,.!?]+)", history, re.IGNORECASE)
            if m:
                return f"Bạn tên là {m.group(1).strip()}."
        if any(x in q for x in ("ở đâu", "nơi ở", "sống ở")):
            from vi_text import find_known_locations
            locs = find_known_locations(history)
            if locs:
                return f"Bạn đang ở {locs[-1][0]}."
        if any(x in q for x in ("nghề", "làm gì", "công việc")):
            # Explicit changes should supersede earlier profession statements.
            from memory_store import extract_profile_updates
            profession = extract_profile_updates(history).get("profession")
            if profession:
                return f"Nghề hiện tại: {profession}."
        return "Mình đã ghi nhận thông tin này."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        if not self.config.live_mode:
            return None
        return build_chat_model(self.config.model)

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        """Opt-in provider path; the model is invoked only after explicit live config."""
        if not self.config.model.has_credentials:
            raise RuntimeError("Live mode is enabled but provider credentials are incomplete.")
        state = self.sessions.setdefault(thread_id, SessionState())
        model_messages = [(item["role"], item["content"]) for item in state.messages]
        model_messages.append(("human", message))
        if not hasattr(self, "_chat_model"):
            self._chat_model = build_chat_model(self.config.model)
        result = self._chat_model.invoke(model_messages)
        answer = message_text(result)
        prompt = input_tokens_from_usage([result])
        if prompt is None:
            prompt = estimate_tokens("\n".join(content for _, content in model_messages))
        state.messages.extend(({"role": "user", "content": message}, {"role": "assistant", "content": answer}))
        state.token_usage += estimate_tokens(message) + estimate_tokens(answer)
        state.prompt_tokens_processed += prompt
        return {"response": answer, "prompt_tokens": prompt, "mode": "live"}
