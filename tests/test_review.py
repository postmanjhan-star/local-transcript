from dataclasses import replace
from types import SimpleNamespace
import wave

from meeting_transcriber.config import Config
from meeting_transcriber.review import review_reasons, retry_segment
from meeting_transcriber.formatter import render_markdown


def test_low_confidence_independent_of_no_speech():
    segment = {"avg_logprob": -0.9, "words": [{"probability": 0.4}]}
    assert review_reasons(segment, Config()) == ["low_segment_logprob", "low_word_probability"]
    assert review_reasons({"avg_logprob": -0.1, "words": [{"probability": 0.9}]}, Config()) == []


def test_retry_exact_audio_and_no_context(tmp_path):
    path = tmp_path / "test.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(b"\x00\x00" * 32000)

    class FakeModel:
        def transcribe(self, samples, **kwargs):
            assert len(samples) == 16000
            assert not kwargs["vad_filter"]
            assert not kwargs["condition_on_previous_text"]
            assert kwargs["initial_prompt"] is None
            return iter([SimpleNamespace(text="工單")]), None

    segment = {"start": 10.5, "end": 11.5, "text": "工單號"}
    result = retry_segment(FakeModel(), path, 10, segment, Config(), str.strip, lambda: None)
    assert result["status"] == "disagrees"
    assert result["text"] == "工單"
    assert segment["text"] == "工單號"
    assert retry_segment(FakeModel(), path, 10, {"start": 10, "end": 41}, Config(),
                         str.strip, lambda: None)["status"] == "skipped_duration"


def test_review_appendix_deduplicates_speaker_splits():
    source = {"id": 0, "start": 1, "end": 4, "text": "原始內容"}
    first = {"id": 0, "start": 1, "end": 2, "text": "原始", "suspicious": True,
             "review_source": source, "review": {"status": "disagrees", "text": "候選"},
             "suspicious_reasons": ["low_segment_logprob"]}
    second = {**first, "id": 1, "start": 2, "end": 4, "text": "內容"}
    metadata = {"file": "sample.wav", "duration": 4, "model": "large-v3", "language": "zh"}
    result = render_markdown("sample", metadata, [first, second])
    assert result.count("第二次辨識候選（未採用）：候選") == 1
    assert "原始內容" in result


def test_review_settings_change_fingerprint():
    assert Config().fingerprint() != replace(Config(), hotwords="MES").fingerprint()
    assert Config().fingerprint() != replace(Config(), review_retry=True).fingerprint()
