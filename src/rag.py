from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class TranscriptChunk:
    text: str
    start: float
    end: float


class TranscriptIndex:
    def __init__(self, chunks: list[TranscriptChunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build a transcript index without any transcript chunks.")
        self.chunks = chunks
        chunk_texts = [chunk.text for chunk in chunks]
        self.word_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.word_matrix = self.word_vectorizer.fit_transform(chunk_texts)
        self.char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.char_matrix = self.char_vectorizer.fit_transform(chunk_texts)

    def search(self, query: str, k: int = 5) -> list[TranscriptChunk]:
        if not query.strip():
            return []

        query_variants = _build_query_variants(query)
        similarities = np.zeros(len(self.chunks))

        for index, variant in enumerate(query_variants):
            word_query_vector = self.word_vectorizer.transform([variant])
            char_query_vector = self.char_vectorizer.transform([variant])
            word_scores = cosine_similarity(word_query_vector, self.word_matrix)[0]
            char_scores = cosine_similarity(char_query_vector, self.char_matrix)[0]
            combined_scores = (0.75 * word_scores) + (0.25 * char_scores)
            weight = 1.0 if index == 0 else 0.65
            similarities = np.maximum(similarities, combined_scores * weight)

        ranked_indices = np.argsort(similarities)[::-1]

        results: list[TranscriptChunk] = []
        for index in ranked_indices:
            if similarities[index] <= 0:
                continue
            results.append(self.chunks[index])
            if len(results) >= k:
                break
        return results

    def search_with_neighbors(
        self,
        query: str,
        k: int = 5,
        neighbor_window: int = 1,
        max_chunks: int = 12,
    ) -> list[TranscriptChunk]:
        matches = self.search(query, k=k)
        if not matches:
            return []

        expanded: list[TranscriptChunk] = []
        seen: set[int] = set()
        chunk_positions = {id(chunk): index for index, chunk in enumerate(self.chunks)}

        for match in matches:
            position = chunk_positions[id(match)]
            start = max(0, position - neighbor_window)
            end = min(len(self.chunks), position + neighbor_window + 1)
            for index in range(start, end):
                if index in seen:
                    continue
                seen.add(index)
                expanded.append(self.chunks[index])
                if len(expanded) >= max_chunks:
                    return sorted(expanded, key=lambda chunk: chunk.start)

        return sorted(expanded, key=lambda chunk: chunk.start)

    def first_chunks(self, count: int = 2) -> list[TranscriptChunk]:
        return self.chunks[:count]


def chunk_transcript(
    entries: Iterable[dict[str, float | str]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[TranscriptChunk]:
    chunks: list[TranscriptChunk] = []
    current_entries: list[dict[str, float | str]] = []
    current_length = 0

    for entry in entries:
        text = str(entry["text"]).strip()
        if not text:
            continue

        entry_length = len(text)
        if current_entries and current_length + entry_length > chunk_size:
            chunks.append(_build_chunk(current_entries))
            current_entries = _overlap_entries(current_entries, chunk_overlap)
            current_length = sum(len(str(item["text"])) for item in current_entries)

        current_entries.append(entry)
        current_length += entry_length

    if current_entries:
        chunks.append(_build_chunk(current_entries))

    return chunks


def format_context(chunks: list[TranscriptChunk]) -> str:
    if not chunks:
        return "No relevant transcript context found."

    lines = []
    for chunk in chunks:
        lines.append(
            f"[{format_timestamp(chunk.start)} - {format_timestamp(chunk.end)}] {chunk.text}"
        )
    return "\n\n".join(lines)


def format_sources(chunks: list[TranscriptChunk], video_id: str) -> str:
    if not chunks:
        return "No close transcript moments found for this question."

    lines = []
    seen = set()
    for chunk in chunks:
        timestamp = format_timestamp(chunk.start)
        if timestamp in seen:
            continue
        seen.add(timestamp)
        snippet = _compact_snippet(chunk.text)
        lines.append(
            f"{timestamp} - https://www.youtube.com/watch?v={video_id}&t={int(chunk.start)}s\n"
            f"{snippet}"
        )
    return "\n".join(lines)


def format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _build_query_variants(query: str) -> list[str]:
    variants = [query]
    normalized = _normalize_query(query)
    if normalized and normalized != query:
        variants.append(normalized)

    keywords = _keyword_query(query)
    if keywords and keywords not in variants:
        variants.append(keywords)

    deduped: list[str] = []
    seen: set[str] = set()
    for variant in variants:
        cleaned = variant.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        deduped.append(cleaned)
    return deduped


def _normalize_query(query: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() or char.isspace() else " " for char in query)
    return " ".join(cleaned.split())


def _keyword_query(query: str) -> str:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }

    tokens = [token for token in _normalize_query(query).split() if token not in stopwords]
    if not tokens:
        return ""
    return " ".join(tokens)


def _compact_snippet(text: str, max_length: int = 220) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_length:
        return cleaned
    return f"{cleaned[: max_length - 3].rstrip()}..."


def _build_chunk(entries: list[dict[str, float | str]]) -> TranscriptChunk:
    start = float(entries[0]["start"])
    end = float(entries[-1]["start"]) + float(entries[-1].get("duration", 0.0))
    text = " ".join(str(item["text"]).strip() for item in entries if str(item["text"]).strip())
    return TranscriptChunk(text=text, start=start, end=end)


def _overlap_entries(
    entries: list[dict[str, float | str]],
    overlap_target: int,
) -> list[dict[str, float | str]]:
    if overlap_target <= 0:
        return []

    overlap_entries: list[dict[str, float | str]] = []
    overlap_length = 0
    for entry in reversed(entries):
        overlap_entries.insert(0, entry)
        overlap_length += len(str(entry["text"]))
        if overlap_length >= overlap_target:
            break
    return overlap_entries
