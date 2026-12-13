"""Zero-download, lightweight Vietnamese NSFW text classifier (profanity & erotica)."""

from __future__ import annotations

import base64
import json
import re
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import Settings, settings

LEXICON_PATH = Path(__file__).resolve().parent / "data" / "vi_nsfw_lexicon.b64"
VALID_LEXICON_CATEGORIES: tuple[str, ...] = (
    "profanity_strong",
    "profanity_mild",
    "erotica_explicit",
    "erotica_context",
)

# Matches obfuscated separators between letters/digits inside a token, e.g. đ.m, l*n, v_c_l
_OBFUSCATION_RE = re.compile(r"(?<=\w)[.*_\-/\\|]+(?=\w)")
_WHITESPACE_RE = re.compile(r"\s+")
_COMBINING_MARKS_RE = re.compile(r"[\u0300-\u036f]")

# Single-word đ->d variants that collide with common Vietnamese words when accented
_AMBIGUOUS_D_VARIANTS: frozenset[str] = frozenset({"dụ", "dĩ"})

# Unaccented forms that collide with common innocent Vietnamese words/phrases
_AMBIGUOUS_UNACCENTED: frozenset[str] = frozenset(
    {
        "lon",
        "du",
        "dai",
        "deo",
        "pho",
        "vai",
        "bo may",
        "con cho",
        "do cho",
        "co be",
        "cau nho",
        "phan duoi",
        "tren giuong",
        "cua minh",
        "ban nang",
        "da thit",
        "cho kin",
        "hoa huyet",
        "am ho",
        "diem g",
        "mat day",
    }
)


class InvalidTextError(ValueError):
    """Raised when input text is empty or exceeds configured limits."""


class InvalidLexiconUpdateError(ValueError):
    """Raised when a text pool update request is invalid."""


@dataclass(frozen=True)
class _PatternEntry:
    category: str
    term_id: int
    canonical_term: str
    variant_type: str  # "exact" | "d_variant" | "unaccented"
    length: int


class _AhoCorasickAutomaton:
    """Pure-Python Aho-Corasick multi-pattern matcher with word-boundary validation."""

    def __init__(self) -> None:
        self._goto: list[dict[str, int]] = [{}]
        self._fail: list[int] = [0]
        self._out: list[list[_PatternEntry]] = [[]]
        self._built = False

    def add_pattern(self, pattern: str, entry: _PatternEntry) -> None:
        state = 0
        for ch in pattern:
            nxt = self._goto[state].get(ch)
            if nxt is None:
                nxt = len(self._goto)
                self._goto[state][ch] = nxt
                self._goto.append({})
                self._fail.append(0)
                self._out.append([])
            state = nxt
        self._out[state].append(entry)
        self._built = False

    def build(self) -> None:
        queue: deque[int] = deque()
        for nxt in self._goto[0].values():
            self._fail[nxt] = 0
            queue.append(nxt)

        while queue:
            state = queue.popleft()
            for ch, nxt in self._goto[state].items():
                queue.append(nxt)
                fail = self._fail[state]
                while fail != 0 and ch not in self._goto[fail]:
                    fail = self._fail[fail]
                self._fail[nxt] = self._goto[fail].get(ch, 0)
                if self._out[self._fail[nxt]]:
                    self._out[nxt].extend(self._out[self._fail[nxt]])

        self._built = True

    @staticmethod
    def _is_word_char(ch: str) -> bool:
        return ch.isalnum() or ch == "_"

    def search_boundary_hits(
        self, text: str, *, allowed_variants: frozenset[str]
    ) -> list[_PatternEntry]:
        if not self._built:
            self.build()
        hits: list[_PatternEntry] = []
        state = 0
        n = len(text)
        for idx, ch in enumerate(text):
            while state != 0 and ch not in self._goto[state]:
                state = self._fail[state]
            state = self._goto[state].get(ch, 0)
            if not self._out[state]:
                continue
            for entry in self._out[state]:
                if entry.variant_type not in allowed_variants:
                    continue
                start = idx - entry.length + 1
                end = idx + 1
                if start > 0 and self._is_word_char(text[start - 1]):
                    continue
                if end < n and self._is_word_char(text[end]):
                    continue
                hits.append(entry)
        return hits


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    stripped = _COMBINING_MARKS_RE.sub("", nfd)
    return unicodedata.normalize("NFC", stripped).replace("đ", "d")


def _build_automaton(raw: dict[str, list[str]]) -> _AhoCorasickAutomaton:
    automaton = _AhoCorasickAutomaton()
    term_id = 0
    for category in VALID_LEXICON_CATEGORIES:
        for raw_term in raw.get(category, []):
            term = unicodedata.normalize("NFC", raw_term).lower().strip()
            term = _OBFUSCATION_RE.sub("", term)
            if not term:
                continue

            term_id += 1
            automaton.add_pattern(
                term,
                _PatternEntry(category, term_id, term, "exact", len(term)),
            )

            d_term = term.replace("đ", "d")
            if d_term != term and d_term not in _AMBIGUOUS_D_VARIANTS:
                automaton.add_pattern(
                    d_term,
                    _PatternEntry(category, term_id, term, "d_variant", len(d_term)),
                )

            unacc_term = _strip_accents(term)
            if unacc_term not in _AMBIGUOUS_UNACCENTED:
                automaton.add_pattern(
                    unacc_term,
                    _PatternEntry(category, term_id, term, "unaccented", len(unacc_term)),
                )

    automaton.build()
    return automaton


class VietnameseTextNSFWClassifier:
    """Pure-Python, zero-download classifier using base64-encoded Vietnamese lexicon."""

    def __init__(
        self,
        config: Settings = settings,
        lexicon_path: Path = LEXICON_PATH,
    ) -> None:
        self.config = config
        self.lexicon_path = lexicon_path
        self._lock = threading.Lock()
        self._automaton = _AhoCorasickAutomaton()
        self.reload()
        self.is_loaded = True

    def _decode_lexicon(self) -> dict[str, list[str]]:
        encoded = self.lexicon_path.read_text(encoding="ascii").strip()
        decoded_bytes = base64.b64decode(encoded)
        return json.loads(decoded_bytes.decode("utf-8"))

    def _encode_lexicon(self, data: dict[str, list[str]]) -> None:
        raw_bytes = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        encoded = base64.b64encode(raw_bytes).decode("ascii")
        self.lexicon_path.write_text(encoded, encoding="ascii")

    def _apply_lexicon(self, raw: dict[str, list[str]]) -> None:
        self._automaton = _build_automaton(raw)

    def reload(self) -> None:
        """Decode base64 lexicon at runtime and recompile regex matchers."""
        with self._lock:
            raw = self._decode_lexicon()
            self._apply_lexicon(raw)

    def load(self) -> None:
        """Ensure runtime base64 lexicon is loaded into memory."""
        self.reload()
        self.is_loaded = True

    def add_terms(self, category: str, terms: list[str]) -> dict[str, Any]:
        """Add new terms to a category in the base64 lexicon and hot-reload matchers."""
        if category not in VALID_LEXICON_CATEGORIES:
            raise InvalidLexiconUpdateError(
                f"Category không hợp lệ '{category}'. Chọn một trong: {', '.join(VALID_LEXICON_CATEGORIES)}."
            )

        cleaned_terms = [
            unicodedata.normalize("NFC", t).lower().strip()
            for t in terms
            if t and t.strip()
        ]
        if not cleaned_terms:
            raise InvalidLexiconUpdateError("Danh sách từ khóa không được để trống.")

        with self._lock:
            raw = self._decode_lexicon()
            existing = raw.get(category, [])
            existing_set = {
                unicodedata.normalize("NFC", item).lower().strip()
                for item in existing
            }
            added: list[str] = []
            for term in cleaned_terms:
                if term not in existing_set:
                    existing.append(term)
                    existing_set.add(term)
                    added.append(term)

            raw[category] = existing
            if added:
                self._encode_lexicon(raw)
                self._apply_lexicon(raw)

        return {
            "ok": True,
            "category": category,
            "added": added,
            "added_count": len(added),
            "total_in_category": len(raw[category]),
        }

    @staticmethod
    def _normalize(text: str) -> str:
        normalized = unicodedata.normalize("NFC", text).lower()
        normalized = _OBFUSCATION_RE.sub("", normalized)
        return _WHITESPACE_RE.sub(" ", normalized).strip()

    @staticmethod
    def _chunk_words(text: str, chunk_size: int = 250) -> list[str]:
        words = text.split(" ")
        if len(words) <= chunk_size:
            return [text]
        return [
            " ".join(words[i : i + chunk_size])
            for i in range(0, len(words), chunk_size)
        ]

    def _score_chunk(self, chunk: str) -> tuple[float, float]:
        unaccented_chunk = _strip_accents(chunk)
        exact_hits = self._automaton.search_boundary_hits(
            chunk, allowed_variants=frozenset({"exact", "d_variant"})
        )
        unacc_hits = self._automaton.search_boundary_hits(
            unaccented_chunk, allowed_variants=frozenset({"unaccented"})
        )

        exact_counts: dict[tuple[str, int], int] = {}
        unacc_counts: dict[tuple[str, int], int] = {}
        for entry in exact_hits:
            key = (entry.category, entry.term_id)
            exact_counts[key] = exact_counts.get(key, 0) + 1
        for entry in unacc_hits:
            key = (entry.category, entry.term_id)
            unacc_counts[key] = unacc_counts.get(key, 0) + 1

        totals = {cat: 0 for cat in VALID_LEXICON_CATEGORIES}
        for key in set(exact_counts) | set(unacc_counts):
            totals[key[0]] += max(exact_counts.get(key, 0), unacc_counts.get(key, 0))

        strong_prof = totals["profanity_strong"]
        mild_prof = totals["profanity_mild"]
        explicit_ero = totals["erotica_explicit"]
        context_ero = totals["erotica_context"]

        profanity_raw = strong_prof * 0.85 + mild_prof * 0.35
        if explicit_ero > 0:
            erotica_raw = 0.75 + (explicit_ero - 1) * 0.15 + context_ero * 0.10
        elif context_ero >= 3:
            erotica_raw = 0.55 + (context_ero - 2) * 0.15
        else:
            erotica_raw = context_ero * 0.24

        profanity_score = round(min(0.99, profanity_raw), 4)
        erotica_score = round(min(0.99, erotica_raw), 4)
        return profanity_score, erotica_score

    def classify_text(self, text: str) -> dict[str, Any]:
        """Classify Vietnamese text for profanity and erotica without external downloads."""
        cleaned = text.strip()
        if not cleaned:
            raise InvalidTextError("Văn bản không được để trống.")
        if len(cleaned) > self.config.max_text_length:
            raise InvalidTextError(
                f"Văn bản vượt quá giới hạn {self.config.max_text_length} ký tự."
            )

        start = time.perf_counter()
        normalized = self._normalize(cleaned)
        chunks = self._chunk_words(normalized, chunk_size=250)

        max_profanity = 0.0
        max_erotica = 0.0
        for chunk in chunks:
            prof_score, ero_score = self._score_chunk(chunk)
            if prof_score > max_profanity:
                max_profanity = prof_score
            if ero_score > max_erotica:
                max_erotica = ero_score

        clean_score = round(max(0.01, 1.0 - max(max_profanity, max_erotica)), 4)
        scores = {
            "clean": clean_score,
            "profanity": max_profanity,
            "erotica": max_erotica,
        }
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        top_label = max(scores, key=scores.get)
        confidence = scores[top_label]
        is_nsfw = (
            max_profanity >= self.config.text_threshold
            or max_erotica >= self.config.text_threshold
        )

        return {
            "ok": True,
            "is_nsfw": is_nsfw,
            "top_label": top_label,
            "confidence": confidence,
            "scores": scores,
            "latency_ms": latency_ms,
        }
