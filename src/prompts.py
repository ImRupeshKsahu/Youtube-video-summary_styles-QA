def build_summary_messages(transcript: str, summary_style: str) -> list[dict[str, str]]:
    system_prompt = (
        "You summarize YouTube videos clearly and faithfully. "
        "Use only the transcript content. Ignore filler, repetition, sponsor lines, "
        "and transcript noise unless they matter to the meaning."
    )

    user_prompt = f"""
Create a {summary_style.lower()} summary of this YouTube transcript.

Requirements:
- Preserve the actual meaning of the speaker.
- Do not invent details that are not in the transcript.
- Ignore raw timestamp labels in the prose unless the format naturally calls for them.
- When the content is ambiguous or incomplete, say so briefly.
- Return plain text only.
- Do not use Markdown formatting.
- Do not use bold markers, asterisks, or hash-style headings.

Transcript:
{transcript}
""".strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_video_overview_messages(transcript: str) -> list[dict[str, str]]:
    system_prompt = (
        "You create compact factual notes from YouTube transcripts. "
        "Use only the transcript content and keep details that are useful for later Q&A."
    )

    user_prompt = f"""
Create a plain text video overview from this transcript.

Include:
- Main topic and the specific subject being discussed, if clear.
- Important entities, people, products, places, tools, or concepts mentioned.
- Key claims, conclusions, pros, cons, steps, numbers, dates, prices, or measurements when present.
- Any uncertainty caused by unclear or incomplete transcript text.

Requirements:
- Return plain text only.
- Do not use Markdown formatting.
- Keep it concise but information-dense.
- Do not invent details.

Transcript:
{transcript}
""".strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_qa_messages(question: str, context: str, video_overview: str = "") -> list[dict[str, str]]:
    system_prompt = (
        "You answer questions about a YouTube video using only the supplied context. "
        "Be direct, specific, and honest about uncertainty. "
        "Use the video overview for whole-video facts and the transcript excerpts for evidence. "
        "If neither source supports the answer, say that clearly."
    )

    user_prompt = f"""
Answer the question using only the video overview and transcript context below.

Requirements:
- Prefer a direct answer first.
- Mention approximate timestamps when the context includes them.
- Do not claim certainty beyond the provided transcript excerpts.
- If the context is insufficient, say what is missing.
- Return plain text only.
- Do not use Markdown formatting.
- Do not use bold markers, asterisks, or hash-style headings.

Question:
{question}

Video overview:
{video_overview or "No video overview available."}

Relevant transcript context:
{context}
""".strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
