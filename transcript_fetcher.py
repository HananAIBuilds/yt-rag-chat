"""
transcript_fetcher.py
----------------------
Everything related to getting a transcript out of a YouTube video.

Design note (read this before changing the retry/proxy logic):
No proxy service is used here on purpose. A rotating/free-tier proxy was tried
during development, but shared proxy IPs get rate-limited by YouTube just as
fast as a single server IP does - sometimes faster, since other users are
hammering the same proxy pool. Once this app is deployed, each visitor's
request effectively goes out under different conditions per session anyway,
and retrying a few times on the direct connection turned out to be more
reliable than routing through a free proxy. If this ever needs to scale to
heavy concurrent traffic, a paid proxy would be worth revisiting - but for a
portfolio-scale deployment it's unnecessary cost and complexity.

When the direct fetch does fail (disabled captions, or YouTube blocking the
server's IP), we don't crash - we ask the user to paste the transcript
manually. That keeps the tool usable no matter what YouTube does on a given
day, and it means the rest of the pipeline (chunking, embeddings, retrieval)
is tested and working either way.
"""

import re
import time

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound


class TranscriptUnavailable(Exception):
    """Raised when the transcript couldn't be fetched automatically and the
    caller should fall back to asking the user to paste it manually."""


def extract_video_id(user_input: str) -> str:
    """Accepts a full YouTube URL (watch?v=... or youtu.be/...) or a bare
    video ID, and always returns just the 11-character ID."""
    user_input = user_input.strip()

    match = re.search(r"(?:v=)([a-zA-Z0-9_-]{11})", user_input)
    if match:
        return match.group(1)

    match = re.search(r"youtu\.be/([a-zA-Z0-9_-]{11})", user_input)
    if match:
        return match.group(1)

    return user_input


def fetch_transcript(video_id: str, max_retries: int = 3):
    """
    Tries to fetch the transcript directly from YouTube, retrying on
    transient failures (rate limits) but failing fast when the video simply
    has no captions - retrying won't fix that.

    Returns: (language, full_text)
    Raises: TranscriptUnavailable if every attempt fails.
    """
    ytt_api = YouTubeTranscriptApi()
    last_error = None

    for attempt in range(max_retries):
        try:
            transcript_list = ytt_api.list(video_id)
            transcript_obj = next(iter(transcript_list))
            transcript = transcript_obj.fetch()
            full_text = " ".join(snippet.text for snippet in transcript)
            return transcript_obj.language, full_text

        except (TranscriptsDisabled, NoTranscriptFound) as e:
            raise TranscriptUnavailable(
                "This video doesn't have any captions available - "
                "paste the transcript manually to continue."
            ) from e

        except Exception as e:  # noqa: BLE001 - genuinely want to retry on anything transient
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))

    raise TranscriptUnavailable(
        f"Couldn't fetch the transcript automatically after {max_retries} attempts "
        f"(YouTube may be temporarily rate-limiting this server). "
        f"Paste the transcript manually below to continue."
    ) from last_error
