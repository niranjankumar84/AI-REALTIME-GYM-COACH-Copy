import base64
import json
import logging
import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import streamlit as st

from services.coaching.llm import LLMCoach
from services.coaching.tts import TextToSpeech, is_valid_mp3_bytes
from services.coaching.voice_pipeline import (
    AudioEvent,
    AudioEventQueue,
    VoicePipeline,
    _VOICE_CONTROLS_HTML,
    build_audio_batch_html,
    build_audio_data_uri,
    flush_audio_queue_to_browser,
)
from services.tracking.metrics import sync_metrics_update

VALID_MP3_1 = b"\xff\xf3\x84\xc4" + b"\x11" * 128
VALID_MP3_2 = b"ID3\x03\x00\x00\x00\x00\x00\x10" + b"\x22" * 128
VALID_MP3_3 = b"\xff\xfb\x90\x00" + b"\x33" * 128


class _FakeContainer:
    def __init__(self):
        self.html_calls = []

    def html(self, body, **kwargs):
        self.html_calls.append((body, kwargs))


class _SessionStateMock(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value


@pytest.fixture(autouse=True)
def clean_streamlit_state(monkeypatch):
    state = _SessionStateMock()
    monkeypatch.setattr(st, "session_state", state)
    return state


def test_1_valid_tts_audio_generation(caplog):
    caplog.set_level(logging.INFO, logger="voice_coach")

    with patch("services.coaching.tts.gTTS") as mock_gtts:
        instance = mock_gtts.return_value
        instance.write_to_fp.side_effect = lambda fp: fp.write(VALID_MP3_1)

        tts = TextToSpeech()
        audio = tts.speak("Keep your focus: brace your core during the press.")

    assert audio == VALID_MP3_1
    assert is_valid_mp3_bytes(audio) is True
    data_uri = build_audio_data_uri(audio)
    assert data_uri.startswith("data:audio/mp3;base64,")
    decoded = base64.b64decode(data_uri.split(",", 1)[1])
    assert decoded == VALID_MP3_1
    assert any("TTS request started" in r.message for r in caplog.records)
    assert any("Audio bytes generated" in r.message for r in caplog.records)


def test_2_empty_or_invalid_audio_data(caplog):
    caplog.set_level(logging.INFO, logger="voice_coach")

    tts = TextToSpeech()
    assert tts.speak("") is None
    assert tts.speak("   ") is None

    with patch("services.coaching.tts.gTTS") as mock_gtts:
        mock_gtts.return_value.write_to_fp.side_effect = lambda fp: fp.write(b"")
        assert tts.speak("Hello") is None

    with patch("services.coaching.tts.gTTS") as mock_gtts:
        mock_gtts.return_value.write_to_fp.side_effect = lambda fp: fp.write(b"<html>bad gateway</html>")
        assert tts.speak("Hello") is None

    with patch("services.coaching.tts.gTTS", side_effect=RuntimeError("network down")):
        assert tts.speak("Hello") is None

    with pytest.raises(ValueError):
        build_audio_data_uri(b"")
    with pytest.raises(ValueError):
        build_audio_data_uri(b"not-mp3")

    queue = AudioEventQueue()
    valid = queue.enqueue("ongoing_form_check", "Good cue", VALID_MP3_1)
    assert valid is not None
    assert queue.enqueue("ongoing_form_check", "Empty", b"") is None
    assert queue.enqueue("ongoing_form_check", "Invalid", b"<html>nope</html>") is None
    assert queue.enqueue("ongoing_form_check", "None", None) is None
    assert len(queue) == 1
    assert queue.peek().event_id == valid.event_id


def test_3_queue_insertion_and_removal(caplog):
    caplog.set_level(logging.INFO, logger="voice_coach")
    queue = AudioEventQueue()

    e1 = queue.enqueue("workout_started", "Start!", VALID_MP3_1)
    e2 = queue.enqueue("ongoing_form_check", "Keep back flat", VALID_MP3_2)
    assert len(queue) == 2

    # Playback handoff fails -> events are NOT removed
    assert queue.deliver_next(lambda ev: False) is False
    assert len(queue) == 2
    assert queue.peek().event_id == e1.event_id

    def _boom(ev):
        raise RuntimeError("DOM render failed")

    assert queue.deliver_next(_boom) is False
    assert len(queue) == 2

    # Inject a corrupted head event and ensure deliver_next removes ONLY that bad event
    bad_ev = AudioEvent(event_id="bad-1", event_type="corrupt", text="bad", audio_bytes=b"bad")
    queue._queue.appendleft(bad_ev)
    assert len(queue) == 3
    assert queue.deliver_next(lambda ev: True) is False
    assert [ev.event_id for ev in queue.pending_events()] == [e1.event_id, e2.event_id]

    # Successful handoff removes only delivered head event in FIFO order
    delivered = []
    assert queue.deliver_next(lambda ev: delivered.append(ev.event_id) or True) is True
    assert delivered == [e1.event_id]
    assert [ev.event_id for ev in queue.pending_events()] == [e2.event_id]

    assert queue.deliver_next(lambda ev: delivered.append(ev.event_id) or True) is True
    assert delivered == [e1.event_id, e2.event_id]
    assert queue.is_empty()
    assert any("Audio event enqueued" in r.message for r in caplog.records)
    assert any("Audio event dequeued" in r.message for r in caplog.records)


def test_4_audio_delivery_during_active_workout(clean_streamlit_state, caplog):
    caplog.set_level(logging.INFO, logger="voice_coach")

    mock_llm = MagicMock()
    mock_llm.give_feedback.return_value = "Keep your focus: brace your core and stop arching your back."
    mock_tts = MagicMock()
    mock_tts.speak.return_value = VALID_MP3_1

    vp = VoicePipeline(mock_llm, mock_tts, cooldown_seconds=5)
    clean_streamlit_state.update(
        {
            "exercise_type": "Shoulder Press",
            "reps_per_set": 10,
            "target_sets": 3,
            "voice_pipeline": vp,
            "user_id": 1,
            "last_saved_sets_completed": 0,
            "last_notified_workout_complete": False,
        }
    )

    processor = MagicMock()
    processor.get_latest_metrics.return_value = {
        "reps": 2,
        "elbow_angle": 140,
        "extension_status": "NEARLY EXTENDED",
        "back_arch_status": "Excessive Arch",
        "pose_detected": True,
    }
    context = SimpleNamespace(
        state=SimpleNamespace(playing=True),
        video_processor=processor,
    )

    with patch("services.tracking.metrics.add_exercise"):
        sync_metrics_update(context)

    queue = clean_streamlit_state["audio_queue"]
    assert len(queue) == 1
    assert clean_streamlit_state["coach_feedback"] == "Keep your focus: brace your core and stop arching your back."

    container = _FakeContainer()
    delivered = flush_audio_queue_to_browser(queue, container=container)
    assert len(delivered) == 1
    assert delivered[0].event_type == "ongoing_form_check"
    assert queue.is_empty()
    assert len(container.html_calls) == 1
    rendered_html, kwargs = container.html_calls[0]
    assert kwargs.get("unsafe_allow_javascript") is True
    assert "data:audio/mp3;base64," in rendered_html
    assert any("Form issue detected" in r.message for r in caplog.records)
    assert any("HTML audio element rendered" in r.message for r in caplog.records)


def test_5_browser_playback_failure_handling(clean_streamlit_state):
    # Verify JS player explicitly handles NotAllowedError, re-queues item, surfaces error UI, and exposes Enable Voice unlock
    assert "NotAllowedError" in _VOICE_CONTROLS_HTML
    assert "this.queue.unshift(item)" in _VOICE_CONTROLS_HTML
    assert "apna-enable-voice-btn" in _VOICE_CONTROLS_HTML
    assert "apna-voice-error" in _VOICE_CONTROLS_HTML
    assert "Browser playback requested" in _VOICE_CONTROLS_HTML
    assert "Browser playback started" in _VOICE_CONTROLS_HTML
    assert "Browser playback error" in _VOICE_CONTROLS_HTML

    # Verify Python queue retains events when browser rendering raises
    queue = AudioEventQueue()
    queue.enqueue("ongoing_form_check", "Lower deeper", VALID_MP3_1)
    failing_container = MagicMock()
    failing_container.html.side_effect = RuntimeError("Streamlit frontend disconnected")
    delivered = flush_audio_queue_to_browser(queue, container=failing_container)
    assert delivered == []
    assert len(queue) == 1

    # Verify TTS failure preserves text feedback without crashing VoicePipeline
    mock_llm = MagicMock()
    mock_llm.give_feedback.return_value = "Squat deeper!"
    mock_tts = MagicMock()
    mock_tts.speak.return_value = None
    vp = VoicePipeline(mock_llm, mock_tts)
    voice, text = vp.process_event("ongoing_form_check", "Squats", {"depth_status": "TOO HIGH"})
    assert voice is None
    assert text == "Squat deeper!"


def test_6_streamlit_rerun_behavior(clean_streamlit_state):
    queue = AudioEventQueue()
    queue.enqueue("ongoing_form_check", "Keep chest up", VALID_MP3_1)
    container = _FakeContainer()

    # Rerun 1: delivers event and caches rendered HTML payload
    delivered_r1 = flush_audio_queue_to_browser(queue, container=container)
    assert len(delivered_r1) == 1
    assert queue.is_empty()
    html_r1 = container.html_calls[0][0]
    match = re.search(r'data-apna-batch-id="([^"]+)"', html_r1)
    assert match is not None
    batch_id_r1 = match.group(1)

    # Rerun 2 & 3 (simulating 0.25s st.rerun loop): no duplicate dequeue/playback; identical HTML preserves React stability
    delivered_r2 = flush_audio_queue_to_browser(queue, container=container)
    delivered_r3 = flush_audio_queue_to_browser(queue, container=container)
    assert delivered_r2 == []
    assert delivered_r3 == []
    assert container.html_calls[1][0] == html_r1
    assert container.html_calls[2][0] == html_r1
    assert f'data-apna-batch-id="{batch_id_r1}"' in container.html_calls[2][0]

    # JS side also maintains seenBatches & seenEvents + persistent document.body <audio> element outside React tree
    assert "this.seenBatches.has(batchId)" in _VOICE_CONTROLS_HTML
    assert "document.body.appendChild(el)" in _VOICE_CONTROLS_HTML


def test_7_multiple_consecutive_coaching_messages(clean_streamlit_state):
    # Queue preserves order for consecutive messages
    queue = AudioEventQueue()
    queue.enqueue("workout_started", "Begin!", VALID_MP3_1)
    queue.enqueue("ongoing_form_check", "Brace core!", VALID_MP3_2)
    queue.enqueue("set_completed", "Set done!", VALID_MP3_3)

    container = _FakeContainer()
    delivered = flush_audio_queue_to_browser(queue, container=container)
    assert [ev.event_type for ev in delivered] == [
        "workout_started",
        "ongoing_form_check",
        "set_completed",
    ]
    assert queue.is_empty()

    html = container.html_calls[0][0]
    payload_match = re.search(r"const payload=(\{.*?\});", html)
    assert payload_match is not None
    payload = json.loads(payload_match.group(1))
    assert [item["event"] for item in payload["items"]] == [
        "workout_started",
        "ongoing_form_check",
        "set_completed",
    ]

    # Cooldown prevents duplicate non-major spam within 5s, but allows after 5s and never blocks major events
    mock_llm = MagicMock()
    mock_llm.give_feedback.side_effect = lambda ev, iss: f"cue-{ev}"
    mock_tts = MagicMock()
    mock_tts.speak.return_value = VALID_MP3_1
    vp = VoicePipeline(mock_llm, mock_tts, cooldown_seconds=5)

    now_box = [100.0]
    with patch("services.coaching.voice_pipeline.time.time", side_effect=lambda: now_box[0]):
        r1 = vp.process_event("ongoing_form_check", "Squats", {"depth_status": "TOO HIGH"})
        now_box[0] = 102.0
        r2 = vp.process_event("ongoing_form_check", "Squats", {"depth_status": "TOO HIGH"})
        now_box[0] = 106.0
        r3 = vp.process_event("ongoing_form_check", "Squats", {"depth_status": "TOO HIGH"})
        now_box[0] = 106.5
        r4 = vp.process_event("set_completed", "Squats", {})

    assert r1 is not None
    assert r2 is None
    assert r3 is not None
    assert r4 is not None


def test_8_final_completion_announcement(clean_streamlit_state):
    mock_llm = MagicMock()
    mock_llm.give_feedback.side_effect = lambda ev, iss: f"Announcement for {ev}"
    mock_tts = MagicMock()
    mock_tts.speak.side_effect = [VALID_MP3_1, VALID_MP3_2]

    vp = VoicePipeline(mock_llm, mock_tts, cooldown_seconds=5)
    clean_streamlit_state.update(
        {
            "exercise_type": "Squats",
            "reps_per_set": 5,
            "target_sets": 2,
            "voice_pipeline": vp,
            "user_id": 1,
            "last_saved_sets_completed": 1,
            "last_notified_workout_complete": False,
        }
    )

    processor = MagicMock()
    processor.get_latest_metrics.return_value = {
        "reps": 10,
        "knee_angle": 170,
        "back_angle": 170,
        "depth_status": "STANDING",
        "pose_detected": True,
    }
    context = SimpleNamespace(
        state=SimpleNamespace(playing=True),
        video_processor=processor,
    )

    with patch("services.tracking.metrics.add_exercise") as mock_add:
        sync_metrics_update(context)

    mock_add.assert_called_once()
    queue = clean_streamlit_state["audio_queue"]
    events = [ev.event_type for ev in queue.pending_events()]
    # Both set_completed AND workout_completed are preserved in order instead of overwriting!
    assert events == ["set_completed", "workout_completed"]

    container = _FakeContainer()
    delivered = flush_audio_queue_to_browser(queue, container=container)
    assert [ev.event_type for ev in delivered] == ["set_completed", "workout_completed"]
    assert clean_streamlit_state["coach_feedback"] == "Announcement for workout_completed"


def test_llm_model_fallback_and_client_none_fallback(caplog):
    caplog.set_level(logging.INFO, logger="voice_coach")

    class _NotFoundError(Exception):
        pass

    mock_client = MagicMock()
    ok_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Tighten your core and stay flat."))]
    )

    def _create(**kwargs):
        if kwargs["model"] == "llama-3.3-70b-versatile":
            raise _NotFoundError("Error code: 404 - model_not_found")
        return ok_resp

    mock_client.chat.completions.create.side_effect = _create

    coach = LLMCoach(mock_client)
    text1 = coach.give_feedback("ongoing_form_check", "Arching lower back")
    assert text1 == "Tighten your core and stay flat."
    assert coach.model == "qwen/qwen3.8-27b"

    # Subsequent call goes directly to pinned working model
    text2 = coach.give_feedback("workout_completed", None)
    assert text2 == "Tighten your core and stay flat."
    assert mock_client.chat.completions.create.call_count == 3
    assert any("LLM request started" in r.message for r in caplog.records)
    assert any("LLM response received" in r.message for r in caplog.records)

    # None client gracefully falls back
    offline_coach = LLMCoach(None)
    fallback = offline_coach.give_feedback("ongoing_form_check", "You are arching your lower back.")
    assert "arching your lower back" in fallback.lower()
