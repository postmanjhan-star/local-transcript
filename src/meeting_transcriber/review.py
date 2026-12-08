"""Local second-pass review; never silently replace spoken evidence."""
import math
import wave
from pathlib import Path
from typing import Any, Callable

from .config import Config


def review_reasons(segment: dict[str, Any], config: Config) -> list[str]:
    reasons = list(segment.get("suspicious_reasons", []))
    if segment.get("avg_logprob", 0) < config.review_logprob:
        reasons.append("low_segment_logprob")
    if any(w.get("probability", 1) < config.review_word_probability
           for w in segment.get("words", [])):
        reasons.append("low_word_probability")
    return list(dict.fromkeys(reasons))


def retry_segment(model: Any, path: Path, offset: float, segment: dict[str, Any],
                  config: Config, normalize: Callable[[str], str],
                  check_cancel: Callable[[], None]) -> dict[str, Any]:
    """Re-decode the exact time span independently, with no VAD or prior text.

    Retain alternatives for review rather than treating model scores as truth.
    Bound both audio duration and decoded segment count.
    """
    start, end = segment["start"] - offset, segment["end"] - offset
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end
            and 0.25 <= end - start <= 30):
        return {"status": "skipped_duration"}
    import numpy as np
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
            return {"status": "unsupported_audio"}
        first = min(audio.getnframes(), round(start * 16000))
        last = min(audio.getnframes(), round(end * 16000))
        if last <= first:
            return {"status": "empty_audio"}
        audio.setpos(first)
        samples = np.frombuffer(audio.readframes(last - first), dtype="<i2").astype(np.float32) / 32768.0
    check_cancel()
    iterator, _ = model.transcribe(
        samples, language=config.language, task="transcribe",
        beam_size=max(5, config.beam_size), temperature=0.0,
        initial_prompt=None, condition_on_previous_text=False,
        vad_filter=False, word_timestamps=False,
    )
    parts = []
    try:
        for candidate in iterator:
            check_cancel()
            if len(parts) >= 32:
                return {"status": "candidate_limit"}
            parts.append(candidate)
    finally:
        if hasattr(iterator, "close"):
            iterator.close()
    raw = "".join(p.text for p in parts).strip()
    text = normalize(raw)
    if not text:
        return {"status": "no_candidate"}
    return {"status": "agrees" if text == segment["text"] else "disagrees",
            "raw_text": raw, "text": text,
            "method": "independent_no_vad_no_context"}
