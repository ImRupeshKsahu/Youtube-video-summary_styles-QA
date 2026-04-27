from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi


class TranscriptError(RuntimeError):
    """Raised when a transcript cannot be fetched or parsed."""


def extract_video_id(url: str) -> str:
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    path = parsed.path.strip("/")

    if host in {"youtu.be", "www.youtu.be"} and path:
        return path.split("/")[0]

    if "youtube.com" in host:
        if path == "watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
            if video_id:
                return video_id
        if path.startswith("shorts/"):
            parts = path.split("/")
            if len(parts) >= 2 and parts[1]:
                return parts[1]
        if path.startswith("embed/"):
            parts = path.split("/")
            if len(parts) >= 2 and parts[1]:
                return parts[1]

    raise TranscriptError("Please provide a valid YouTube video URL.")


def fetch_transcript(video_url: str) -> tuple[str, list[dict[str, float | str]]]:
    video_id = extract_video_id(video_url)

    try:
        transcript_list = _list_transcripts(video_id)
        transcript = _select_transcript(transcript_list)
        fetched = transcript.fetch()
    except Exception as error:
        error_name = type(error).__name__
        error_message = str(error).strip()
        details = f"{error_name}: {error_message}" if error_message else error_name
        raise TranscriptError(
            "Unable to fetch a transcript for this video. "
            f"Underlying error: {details}"
        ) from error

    entries = [_normalize_entry(item) for item in fetched]
    entries = [entry for entry in entries if str(entry["text"]).strip()]
    transcript_text = "\n".join(
        f"[{_seconds_to_label(entry['start'])}] {entry['text']}" for entry in entries
    )

    if not transcript_text.strip():
        raise TranscriptError("The transcript was fetched, but it did not contain usable text.")

    return video_id, entries


def _list_transcripts(video_id: str):
    if hasattr(YouTubeTranscriptApi, "list_transcripts"):
        return YouTubeTranscriptApi.list_transcripts(video_id)

    api = YouTubeTranscriptApi()
    if hasattr(api, "list"):
        return api.list(video_id)

    raise TranscriptError(
        "Unsupported youtube-transcript-api version. Please install a newer compatible version."
    )


def _select_transcript(transcript_list):
    try:
        return transcript_list.find_manually_created_transcript(["en"])
    except Exception:
        pass

    try:
        return transcript_list.find_generated_transcript(["en"])
    except Exception:
        pass

    for transcript in transcript_list:
        if getattr(transcript, "is_translatable", False):
            try:
                return transcript.translate("en")
            except Exception:
                continue

    for transcript in transcript_list:
        return transcript

    raise TranscriptError("No transcript tracks were available for this video.")


def _normalize_entry(item) -> dict[str, float | str]:
    text = getattr(item, "text", None)
    start = getattr(item, "start", None)
    duration = getattr(item, "duration", 0.0)

    if text is None and isinstance(item, dict):
        text = item.get("text", "")
        start = item.get("start", 0.0)
        duration = item.get("duration", 0.0)

    clean_text = str(text or "").replace("\n", " ").strip()
    return {
        "text": clean_text,
        "start": float(start or 0.0),
        "duration": float(duration or 0.0),
    }


def _seconds_to_label(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
