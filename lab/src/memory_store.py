from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import unicodedata

from vi_text import KNOWN_LOCATIONS, find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """TODO CP1: implement a simple token estimator.

    Example idea:
    - Strip whitespace
    - Return 0 for empty text
    - Approximate tokens from character count, e.g. len(text) / 4
    """

    text = (text or "").strip()
    return 0 if not text else max(1, (len(text) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    TODO CP1:
    - Map each user id to one markdown file
    - Support read / write / edit operations
    - Optionally expose helpers like `facts()` or `upsert_fact()`
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        user_id = str(user_id)
        if not user_id or user_id in {".", ".."} or re.search(r"[/\\:]", user_id) or ".." in user_id:
            raise ValueError("unsafe user id")
        root = self.root_dir.resolve()
        path = (root / user_id / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError("user path escapes profile root")
        return path

    def read_text(self, user_id: str) -> str:
        # TODO CP1: return file content or an empty default markdown profile.
        path = self.path_for(user_id)
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        # TODO CP1: write markdown to disk and return the file path.
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        # TODO CP1: replace one occurrence inside User.md and return whether it changed.
        text = self.read_text(user_id)
        if not search_text or search_text not in text:
            return False
        return bool(self.write_text(user_id, text.replace(search_text, replacement, 1)))

    def file_size(self, user_id: str) -> int:
        # TODO CP1: return the current file size in bytes.
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0


def extract_profile_updates(message: str) -> dict[str, str]:
    """TODO CP1: convert raw user text into stable profile facts.

    Field cần nhớ: xem `PROFILE_FIELDS` ở đầu file.

    Không cần viết regex cho mọi cách nói. Hai hướng đều hợp lệ:
    - đơn giản: giữ các câu khẳng định ổn định (bỏ câu hỏi) làm "ghi chú", recall bằng từ khoá
    - có cấu trúc (bonus): tách thành field theo `PROFILE_FIELDS`

    Có thể dùng helper cho sẵn trong `vi_text.py`: `normalize_text()`, `split_sentences()`,
    `find_known_locations()`.

    Pseudocode:
    1. Tách câu, bỏ câu hỏi.
    2. Lấy fact từ câu khẳng định; cẩn thận với đính chính ("không còn...", "giờ chuyển sang...")
       và nhiễu ("chỉ là câu đùa", "chỉ là nơi đi họp").
    3. Return only the facts that are confidently present in the message.
    """

    updates: dict[str, str] = {}
    for sentence in split_sentences(normalize_text(message)):
        low = sentence.casefold()
        if "?" in sentence or any(x in low for x in ("hãy nhắc", "nhắc lại", "tóm tắt")):
            continue
        fact_sentence = sentence
        noise = any(x in low for x in ("chỉ là câu đùa", "chỉ là nơi đi họp", "không sống ở"))
        if noise:
            # A sentence can reject a false claim and still explicitly restate the true fact.
            marker = low.find("nghề của mình vẫn là")
            if marker >= 0:
                fact_sentence = sentence[marker:]
                low = fact_sentence.casefold()
            else:
                continue
        location_names = "|".join(re.escape(name) for name in sorted(KNOWN_LOCATIONS, key=len, reverse=True))
        location_pattern = re.compile(
            rf"(?:mình|tôi)\s+(?:(?:hiện|đang|vẫn|không còn)\s+)*(?:sống\s+ở|ở)\s+(?:tại\s+)?({location_names})"
            rf"|(?:hiện|hiện tại)\s+(?:mình\s+)?(?:đang\s+)?(?:sống\s+ở|ở)\s+({location_names})"
            rf"|(?:chuyển sang\s+(?:sống\s+ở|ở)\s+)({location_names})"
            rf"|nơi ở hiện tại là\s+({location_names})",
            re.IGNORECASE,
        )
        historical = any(term in low for term in ("từng ở", "ngày xưa", "trước đây", "ví dụ cũ", "hồi trước"))
        current_cue = any(term in low for term in ("đang ở", "đang sống", "hiện ở", "hiện tại", "chuyển sang", "vẫn ở"))
        location_matches = list(location_pattern.finditer(sentence)) if not noise and (not historical or current_cue) else []
        if location_matches:
            # If the old place is negated before a transition, the last asserted place wins.
            groups = [next(g for g in match.groups() if g) for match in location_matches]
            canonical = {name.casefold(): name for name in KNOWN_LOCATIONS}
            updates["location"] = canonical.get(groups[-1].casefold(), groups[-1])
        patterns = {
            "name": r"(?:(?:mình|tôi) tên là|tên mình là|tên tôi là)\s+([^,.!?]+)",
            "profession": r"(?:đang làm(?: nghề)?|nghề của mình vẫn là|mình làm|chuyển sang(?: làm)?|giờ(?: mình)? (?:làm|là))\s+([^,.!?]+)",
            "favorite_drink": r"đồ uống yêu thích là\s+([^,.!?]+)",
            "favorite_food": r"món ăn yêu thích là\s+([^,.!?]+)",
            "pet": r"mình nuôi\s+([^,.!?]+)",
        }
        for key, pattern in patterns.items():
            match = re.search(pattern, fact_sentence, re.IGNORECASE)
            if match:
                value = match.group(1).strip()
                if key == "profession":
                    value = re.split(r"\s+(?:chứ không còn|nhưng|và)\b|,", value, maxsplit=1, flags=re.IGNORECASE)[0].strip()
                    value = re.sub(r"^nghề\s+", "", value, flags=re.IGNORECASE)
                    role_terms = ("engineer", "developer", "manager", "kỹ sư", "giáo viên", "bác sĩ", "designer", "analyst")
                    if not any(term in value.casefold() for term in role_terms):
                        continue
                updates[key] = value
        if "trả lời" in low and any(x in low for x in ("ngắn gọn", "ngắn", "gọn", "bullet", "ví dụ", "trade-off")):
            style = []
            if any(x in low for x in ("ngắn gọn", "ngắn", "gọn")):
                style.append("ngắn gọn")
            bullet = re.search(r"\b(\d+)\s*bullet\b", sentence, re.IGNORECASE)
            if bullet:
                style.append(f"{bullet.group(1)} bullet")
            elif "bullet" in low:
                style.append("bullet")
            if "ví dụ" in low:
                style.append("ví dụ thực tế" if "thực tế" in low else "ví dụ thực chiến")
            if "trade-off" in low:
                style.append("nhấn trade-off")
            if style:
                updates["response_style"] = "; ".join(dict.fromkeys(style))
        if "thích" in low and any(x in low for x in ("python", "rag", "ai", "mlops")):
            start = low.find("thích") + len("thích")
            interest = sentence[start:].strip(" :,-.")
            interest = re.split(r"\b(?:và cách giải thích|nhưng|tuy nhiên)\b", interest, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.")
            if interest:
                updates["interests"] = interest
    return updates


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Return extracted facts with a deterministic confidence estimate for B1."""
    updates = extract_profile_updates(message)
    hedges = ("có lẽ", "có thể", "chắc là", "đang cân nhắc", "định chuyển", "muốn chuyển", "nếu sau này")
    result = {}
    for key, value in updates.items():
        source = next((s for s in split_sentences(normalize_text(message)) if value.casefold() in s.casefold()), message)
        confidence = 0.45 if any(term in source.casefold() for term in hedges) else 0.95
        result[key] = (value, confidence)
    return result


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """TODO CP1: create a compact summary of older messages.

    This can be heuristic text concatenation first.
    Later, you can replace it with an LLM-based summary if desired.
    """

    # Keep representative sentences instead of repeatedly nesting the whole old summary.
    candidates = []
    for item in messages:
        content = normalize_text(item.get("content", ""))
        if content and content not in candidates:
            candidates.append(content)
    return "\n".join(f"- {text[:240]}" for text in candidates[-max_items:])


@dataclass
class CompactMemoryManager:
    """TODO CP1: implement compact memory for long threads.

    Goal:
    - Keep recent messages in full
    - When the thread grows too large, move older content into a summary
    - Track how many compactions happened for benchmarking
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        item = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages = item["messages"]
        messages.append({"role": role, "content": content})
        all_context = estimate_tokens(item["summary"] + "\n" + "\n".join(m["content"] for m in messages))
        keep = max(1, self.keep_messages)
        if all_context > self.threshold_tokens and len(messages) > keep:
            older, recent = messages[:-keep], messages[-keep:]
            prior = item["summary"]
            combined = ([{"content": prior}] if prior else []) + older
            item["summary"] = summarize_messages(combined)
            item["messages"] = recent
            item["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        # TODO CP1: return per-thread state with keys like messages, summary, compactions.
        item = self.state.get(thread_id, {"messages": [], "summary": "", "compactions": 0})
        return {"messages": [dict(m) for m in item["messages"]], "summary": item["summary"], "compactions": item["compactions"]}

    def compaction_count(self, thread_id: str) -> int:
        # TODO CP1: return number of compactions for this thread.
        return int(self.state.get(thread_id, {}).get("compactions", 0))
