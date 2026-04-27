from dataclasses import dataclass
import re

from src.config import AppConfig
from src.deepseek_client import DeepSeekClient
from src.prompts import build_qa_messages, build_summary_messages, build_video_overview_messages
from src.rag import TranscriptIndex, chunk_transcript, format_context, format_sources
from src.transcript import TranscriptError, extract_video_id, fetch_transcript


@dataclass
class VideoSession:
    video_id: str
    transcript_text: str
    index: TranscriptIndex
    evidence_index: TranscriptIndex
    video_overview: str = ""


class VideoAssistantService:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.client = DeepSeekClient(config)
        self.available_models = ["deepseek-chat", "deepseek-reasoner"]
        self.default_model = (
            config.default_model if config.default_model in self.available_models else "deepseek-chat"
        )
        self._cache: dict[str, VideoSession] = {}

    def summarize_video(
        self,
        video_url: str,
        model_name: str,
        summary_style: str,
    ) -> tuple[str, str]:
        if not video_url.strip():
            return "", "Enter a YouTube video URL first."

        try:
            session = self._get_or_create_session(video_url)
            messages = build_summary_messages(session.transcript_text, summary_style)
            summary = self.client.complete(messages=messages, model=model_name, max_tokens=1400)
            summary = _sanitize_plain_text(summary)
            status = f"Transcript ready for video `{session.video_id}`. Summary generated with {model_name}."
            return summary, status
        except TranscriptError as error:
            return "", str(error)
        except Exception as error:
            return "", f"Something went wrong while generating the summary: {error}"

    def answer_question(
        self,
        video_url: str,
        question: str,
        model_name: str,
    ) -> tuple[str, str, str]:
        if not video_url.strip():
            return "", "", "Enter a YouTube video URL first."
        if not question.strip():
            return "", "", "Enter a question about the video."

        try:
            session = self._get_or_create_session(video_url)
            video_overview = self._get_or_create_video_overview(session, model_name)
            relevant_chunks = session.index.search_with_neighbors(
                question,
                k=max(self.config.retrieval_k, 6),
                neighbor_window=1,
                max_chunks=12,
            )
            if not relevant_chunks:
                normalized_question = re.sub(r"[^\w\s]", " ", question.lower())
                relevant_chunks = session.index.search_with_neighbors(
                    " ".join(normalized_question.split()),
                    k=max(self.config.retrieval_k, 6),
                    neighbor_window=1,
                    max_chunks=12,
                )
            relevant_chunks = _merge_chunks(
                session.index.first_chunks(count=2),
                relevant_chunks,
                limit=14,
            )
            evidence_chunks = session.evidence_index.search(question, k=5)
            context = format_context(relevant_chunks)
            messages = build_qa_messages(question, context, video_overview=video_overview)
            answer = self.client.complete(messages=messages, model=model_name, max_tokens=1200)
            answer = _sanitize_plain_text(answer)
            sources = format_sources(evidence_chunks, session.video_id)
            status = f"Answer generated with {model_name} using cached video overview and transcript retrieval."
            return answer, sources, status
        except TranscriptError as error:
            return "", "", str(error)
        except Exception as error:
            return "", "", f"Something went wrong while answering the question: {error}"

    def _get_or_create_session(self, video_url: str) -> VideoSession:
        normalized_url = video_url.strip()
        video_id = extract_video_id(normalized_url)
        if video_id in self._cache:
            return self._cache[video_id]

        fetched_video_id, entries = fetch_transcript(normalized_url)
        chunks = chunk_transcript(
            entries,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        evidence_chunks = chunk_transcript(
            entries,
            chunk_size=260,
            chunk_overlap=40,
        )
        if not chunks:
            raise TranscriptError("The transcript did not contain enough usable text to analyze.")
        transcript_text = "\n".join(
            f"[{_format_entry_time(entry['start'])}] {entry['text']}" for entry in entries
        )
        session = VideoSession(
            video_id=fetched_video_id,
            transcript_text=transcript_text,
            index=TranscriptIndex(chunks),
            evidence_index=TranscriptIndex(evidence_chunks or chunks),
        )
        self._cache[fetched_video_id] = session
        return session

    def _get_or_create_video_overview(self, session: VideoSession, model_name: str) -> str:
        if session.video_overview:
            return session.video_overview

        messages = build_video_overview_messages(session.transcript_text)
        overview = self.client.complete(messages=messages, model=model_name, max_tokens=1200)
        session.video_overview = _sanitize_plain_text(overview)
        return session.video_overview


def _format_entry_time(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    minutes, secs = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _sanitize_plain_text(text: str) -> str:
    cleaned = text.replace("**", "")
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s*", "", cleaned)
    cleaned = re.sub(r"\r\n?", "\n", cleaned)
    return cleaned.strip()


def _merge_chunks(
    primary: list,
    secondary: list,
    limit: int,
) -> list:
    merged = []
    seen: set[tuple[float, float, str]] = set()

    for chunk in primary + secondary:
        key = (chunk.start, chunk.end, chunk.text)
        if key in seen:
            continue
        seen.add(key)
        merged.append(chunk)
        if len(merged) >= limit:
            break

    return merged
