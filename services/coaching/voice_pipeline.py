import base64
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
import json
import logging
import time
import uuid
import wave
import streamlit as st
from services.coaching.tts import is_valid_mp3_bytes

logger = logging.getLogger("voice_coach.pipeline")


def configure_voice_logger() -> logging.Logger:
    root_voice_logger = logging.getLogger("voice_coach")
    root_voice_logger.setLevel(logging.INFO)
    if not any(getattr(h, "_voice_coach_handler", False) for h in root_voice_logger.handlers):
        handler = logging.StreamHandler()
        handler._voice_coach_handler = True
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        root_voice_logger.addHandler(handler)
    return root_voice_logger


configure_voice_logger()


def _build_silent_wav_data_uri() -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(8000)
        wf.writeframes(b"\x80" * 400)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


SILENT_WAV_DATA_URI = _build_silent_wav_data_uri()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_audio_data_uri(audio_bytes: bytes | bytearray | None, mime_type: str = "audio/mp3") -> str:
    if not is_valid_mp3_bytes(audio_bytes):
        size = len(audio_bytes) if isinstance(audio_bytes, (bytes, bytearray)) else 0
        raise ValueError(f"Invalid or empty MP3 audio bytes (len={size})")
    encoded = base64.b64encode(bytes(audio_bytes)).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


@dataclass
class AudioEvent:
    event_id: str
    event_type: str
    text: str
    audio_bytes: bytes
    mime_type: str = "audio/mp3"
    created_at: str = field(default_factory=_now_iso)


class AudioEventQueue:
    def __init__(self, max_size: int = 25):
        self._queue: deque[AudioEvent] = deque()
        self._max_size = max_size
        self._seq = 0

    def __len__(self) -> int:
        return len(self._queue)

    def is_empty(self) -> bool:
        return len(self._queue) == 0

    def peek(self) -> AudioEvent | None:
        return self._queue[0] if self._queue else None

    def pending_events(self) -> list[AudioEvent]:
        return list(self._queue)

    def enqueue(
        self,
        event_type: str,
        text: str,
        audio_bytes: bytes | bytearray | None,
        mime_type: str = "audio/mp3",
    ) -> AudioEvent | None:
        if not is_valid_mp3_bytes(audio_bytes):
            size = len(audio_bytes) if isinstance(audio_bytes, (bytes, bytearray)) else 0
            logger.error(
                "Audio event rejected (empty or invalid audio bytes) | event=%s | bytes=%d | text=%r",
                event_type,
                size,
                text,
            )
            return None

        if len(self._queue) >= self._max_size:
            dropped = self._queue.popleft()
            logger.warning(
                "Audio queue full (%d); dropped oldest event id=%s event=%s",
                self._max_size,
                dropped.event_id,
                dropped.event_type,
            )

        self._seq += 1
        event_id = f"evt-{self._seq}-{uuid.uuid4().hex[:8]}"
        item = AudioEvent(
            event_id=event_id,
            event_type=event_type,
            text=text or "",
            audio_bytes=bytes(audio_bytes),
            mime_type=mime_type,
        )
        self._queue.append(item)
        logger.info(
            "Audio event enqueued | id=%s | event=%s | bytes=%d | queue_len=%d",
            item.event_id,
            item.event_type,
            len(item.audio_bytes),
            len(self._queue),
        )
        return item

    def deliver_next(self, playback_fn) -> bool:
        if not self._queue:
            return False

        head = self._queue[0]
        if not is_valid_mp3_bytes(head.audio_bytes):
            self._queue.popleft()
            logger.error(
                "Discarded invalid queued audio event without dropping remaining events | id=%s | event=%s | remaining=%d",
                head.event_id,
                head.event_type,
                len(self._queue),
            )
            return False

        try:
            delivered = bool(playback_fn(head))
        except Exception as exc:
            logger.error(
                "Playback handoff failed; retaining queued event | id=%s | event=%s | error=%s",
                head.event_id,
                head.event_type,
                exc,
            )
            return False

        if not delivered:
            logger.warning(
                "Playback handoff declined; retaining queued event | id=%s | event=%s",
                head.event_id,
                head.event_type,
            )
            return False

        self._queue.popleft()
        logger.info(
            "Audio event dequeued | id=%s | event=%s | remaining=%d",
            head.event_id,
            head.event_type,
            len(self._queue),
        )
        return True

    def deliver_all(self, playback_batch_fn) -> list[AudioEvent]:
        if not self._queue:
            return []

        valid_events: list[AudioEvent] = []
        invalid_ids: set[str] = set()

        for item in list(self._queue):
            if not is_valid_mp3_bytes(item.audio_bytes):
                invalid_ids.add(item.event_id)
                logger.error(
                    "Discarded invalid queued audio event | id=%s | event=%s",
                    item.event_id,
                    item.event_type,
                )
            else:
                valid_events.append(item)

        if invalid_ids:
            self._queue = deque(ev for ev in self._queue if ev.event_id not in invalid_ids)

        if not valid_events:
            return []

        try:
            handed_off = bool(playback_batch_fn(valid_events))
        except Exception as exc:
            logger.error(
                "Batch playback handoff failed; retaining %d queued events | error=%s",
                len(valid_events),
                exc,
            )
            return []

        if not handed_off:
            logger.warning(
                "Batch playback handoff declined; retaining %d queued events",
                len(valid_events),
            )
            return []

        delivered_ids = {ev.event_id for ev in valid_events}
        self._queue = deque(ev for ev in self._queue if ev.event_id not in delivered_ids)
        for ev in valid_events:
            logger.info(
                "Audio event dequeued | id=%s | event=%s | remaining=%d",
                ev.event_id,
                ev.event_type,
                len(self._queue),
            )
        return valid_events


class VoicePipeline:
    MAJOR_EVENTS = ("workout_started", "set_completed", "workout_completed")

    def __init__(self, llm, tts, cooldown_seconds: float = 5.0):
        self.llm = llm
        self.tts = tts
        self.cooldown_seconds = cooldown_seconds
        self.last_spoken_at = 0

    def _find_form_issue(self, exercise, metrics):
        if not metrics:
            return None

        if "issue" in metrics:
            return metrics["issue"]

        if exercise == "Squats":
            depth = metrics.get("depth_status", "")
            back_angle = metrics.get("back_angle", 180)

            if depth == "TOO HIGH":
                return "The user's squat is not deep enough — knees are not bending sufficiently."

            if isinstance(back_angle, (int, float)) and back_angle < 130:
                return "The user is leaning too far forward during the squat."

        elif exercise == "Push-ups":
            alignment = metrics.get("body_alignment", "")
            hip_status = metrics.get("hip_status", "")

            if alignment == "Poor Form":
                return "The user's body is not straight during the push-up."

            if hip_status == "SAGGING":
                return "The user's hips are sagging down during the push-up."

            if hip_status == "PIKED UP":
                return "The user's hips are too high — lower them to form a straight line."

        elif exercise == "Biceps Curls (Dumbbell)":
            swing = metrics.get("swing_status", "")
            shoulder = metrics.get("shoulder_status", "")

            if swing == "SWINGING":
                return "The user is swinging their torso during the curl — keep the body still."

            if shoulder == "ELBOW DRIFTING":
                return "The user's elbow is drifting away from their side during the curl."

        elif exercise == "Shoulder Press":
            back_arch = metrics.get("back_arch_status", "")

            if back_arch == "Excessive Arch":
                return "The user is arching their lower back excessively during the press."

            if back_arch == "Slight Arch":
                return "Slight back arch detected — encourage the user to brace their core."

        elif exercise == "Lunges":
            balance = metrics.get("balance_status", "")

            if balance == "OFF BALANCE":
                return "The user is losing balance during the lunge — feet should be hip-width apart."

        return None

    def process_event(self, event, exercise, metrics):
        issue = self._find_form_issue(exercise, metrics)

        now = time.time()

        is_major_issue = event in self.MAJOR_EVENTS

        if not is_major_issue:
            if not issue:
                return None

            if now - self.last_spoken_at < self.cooldown_seconds:
                return None

        if issue:
            logger.info(
                "Form issue detected | event=%s | exercise=%s | issue=%s",
                event,
                exercise,
                issue,
            )
        else:
            logger.info(
                "Coaching event triggered | event=%s | exercise=%s",
                event,
                exercise,
            )

        text = self.llm.give_feedback(event, issue)
        try:
            voice = self.tts.speak(text)
        except Exception as exc:
            logger.error("TTS speak raised unexpectedly | event=%s | error=%s", event, exc)
            voice = None

        self.last_spoken_at = now

        return voice, text


def get_audio_queue() -> AudioEventQueue:
    queue = st.session_state.get("audio_queue")
    if not isinstance(queue, AudioEventQueue):
        queue = AudioEventQueue()
        st.session_state.audio_queue = queue
    return queue


def enqueue_coaching_event(voice_pipeline, audio_queue, event: str, exercise: str, metrics: dict):
    if not voice_pipeline:
        return None

    result = voice_pipeline.process_event(
        event=event,
        exercise=exercise,
        metrics=metrics,
    )
    if not result:
        return None

    audio_bytes, text = result
    if text:
        st.session_state.coach_feedback = text

    if audio_bytes is not None:
        st.session_state.audio_to_play = audio_bytes
        if audio_queue is not None:
            audio_queue.enqueue(event_type=event, text=text or "", audio_bytes=audio_bytes)
    else:
        logger.warning("Audio bytes empty/None for event=%s; preserving text feedback", event)

    return result


_VOICE_CONTROLS_HTML = f"""
<div id="apna-voice-bar" style="
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    background-color: #181D2A;
    border: 1px solid rgba(255, 255, 255, 0.12);
    padding: 10px 14px;
    margin: 6px 0 8px 0;
    color: #ffffff;
    font-size: 0.92rem;
">
    <button id="apna-enable-voice-btn" type="button" style="
        background-color: #232A3B;
        color: #ffffff;
        border: 1px solid rgba(255, 255, 255, 0.25);
        padding: 6px 14px;
        cursor: pointer;
        font-size: 0.9rem;
    ">🔊 Enable Voice</button>
    <span id="apna-voice-status" style="color: #cbd5e1;">Voice ready — click Enable Voice to authorize browser audio</span>
    <div id="apna-voice-error" style="
        display: none;
        width: 100%;
        background-color: rgba(239, 68, 68, 0.16);
        border: 1px solid rgba(239, 68, 68, 0.55);
        color: #fecaca;
        padding: 8px 10px;
        font-size: 0.88rem;
    "></div>
</div>
<script>
(function initApnaCoachAudio() {{
    const SILENT_URI = {json.dumps(SILENT_WAV_DATA_URI)};
    const DATA_URI_RE = /^data:audio\\/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+$/;

    function ts() {{
        return new Date().toISOString();
    }}

    function ensureAudioEl() {{
        let el = document.getElementById("apna-coach-audio-el");
        if (!el) {{
            el = document.createElement("audio");
            el.id = "apna-coach-audio-el";
            el.preload = "auto";
            el.setAttribute("playsinline", "");
            el.style.position = "fixed";
            el.style.width = "1px";
            el.style.height = "1px";
            el.style.opacity = "0";
            el.style.pointerEvents = "none";
            document.body.appendChild(el);
        }}
        return el;
    }}

    if (!window.__apnaCoachAudioPlayer) {{
        const audioEl = ensureAudioEl();
        const player = {{
            audioEl,
            queue: [],
            seenBatches: new Set(),
            seenEvents: new Set(),
            logs: [],
            isPlaying: false,
            current: null,
            unlocked: false,
            autoplayBlocked: false,
            lastError: "",
            log(level, msg, extra) {{
                const entry = "[" + ts() + "] " + msg + (extra ? " | " + extra : "");
                this.logs.push({{ ts: ts(), level, msg: entry }});
                if (this.logs.length > 100) this.logs.shift();
                if (level === "error") console.error(entry);
                else console.info(entry);
            }},
            refreshUI() {{
                const btn = document.getElementById("apna-enable-voice-btn");
                const statusEl = document.getElementById("apna-voice-status");
                const errEl = document.getElementById("apna-voice-error");
                if (btn) {{
                    if (this.autoplayBlocked) {{
                        btn.textContent = "⚠️ Enable Voice (Click to Unblock)";
                        btn.style.backgroundColor = "#991b1b";
                        btn.style.borderColor = "#f87171";
                    }} else if (this.unlocked) {{
                        btn.textContent = "🔊 Voice Enabled";
                        btn.style.backgroundColor = "#14532d";
                        btn.style.borderColor = "#4ade80";
                    }} else {{
                        btn.textContent = "🔊 Enable Voice";
                        btn.style.backgroundColor = "#232A3B";
                        btn.style.borderColor = "rgba(255, 255, 255, 0.25)";
                    }}
                }}
                if (statusEl) {{
                    if (this.isPlaying && this.current) {{
                        statusEl.textContent = "🔊 Speaking (" + this.current.event + "): " + this.current.text;
                        statusEl.style.color = "#86efac";
                    }} else if (this.autoplayBlocked) {{
                        statusEl.textContent = "⏸️ Autoplay blocked (" + this.queue.length + " queued)";
                        statusEl.style.color = "#fca5a5";
                    }} else if (this.queue.length > 0) {{
                        statusEl.textContent = "⏳ Queued audio: " + this.queue.length;
                        statusEl.style.color = "#fde68a";
                    }} else if (this.unlocked) {{
                        statusEl.textContent = "🔊 Voice enabled — live coaching active";
                        statusEl.style.color = "#86efac";
                    }} else {{
                        statusEl.textContent = "Voice ready — click Enable Voice to authorize browser audio";
                        statusEl.style.color = "#cbd5e1";
                    }}
                }}
                if (errEl) {{
                    if (this.lastError) {{
                        errEl.style.display = "block";
                        errEl.textContent = this.lastError;
                    }} else {{
                        errEl.style.display = "none";
                        errEl.textContent = "";
                    }}
                }}
            }},
            unlock() {{
                this.log("info", "Voice unlock requested by user click");
                try {{
                    const AudioCtx = window.AudioContext || window.webkitAudioContext;
                    if (AudioCtx) {{
                        if (!this._ctx) this._ctx = new AudioCtx();
                        if (this._ctx.state === "suspended") this._ctx.resume().catch(() => {{}});
                    }}
                }} catch (_) {{}}

                this.unlocked = true;
                this.autoplayBlocked = false;
                this.lastError = "";

                if (!this.isPlaying && this.queue.length > 0) {{
                    this.refreshUI();
                    this.playNext();
                    return;
                }}

                if (!this.isPlaying) {{
                    try {{
                        this.audioEl.muted = false;
                        this.audioEl.volume = 1.0;
                        this.audioEl.src = SILENT_URI;
                        const p = this.audioEl.play();
                        if (p && typeof p.then === "function") {{
                            p.then(() => {{
                                this.log("info", "Browser audio element unlocked");
                                this.refreshUI();
                            }}).catch((err) => {{
                                this.unlocked = false;
                                if (err && err.name === "NotAllowedError") {{
                                    this.autoplayBlocked = true;
                                }}
                                this.log("error", "Browser playback error during unlock", err.name + ": " + err.message);
                                this.lastError = "Audio unlock failed (" + err.name + "): " + err.message;
                                this.refreshUI();
                            }});
                        }}
                    }} catch (err) {{
                        this.log("error", "Browser playback error during unlock", err.message);
                        this.lastError = "Audio unlock failed: " + err.message;
                    }}
                }}
                this.refreshUI();
            }},
            enqueueBatch(batchId, items) {{
                if (batchId && this.seenBatches.has(batchId)) {{
                    return;
                }}
                if (batchId) this.seenBatches.add(batchId);
                for (const item of (items || [])) {{
                    if (!item || (item.id && this.seenEvents.has(item.id))) continue;
                    if (item.id) this.seenEvents.add(item.id);
                    if (!item.dataUri || !DATA_URI_RE.test(item.dataUri)) {{
                        this.log("error", "Browser playback error", "Invalid audio data URI for id=" + (item && item.id));
                        this.lastError = "Invalid audio data received for coaching event.";
                        continue;
                    }}
                    this.queue.push(item);
                    this.log("info", "Browser audio queued", "id=" + item.id + ", event=" + item.event + ", qlen=" + this.queue.length);
                }}
                this.refreshUI();
                this.playNext();
            }},
            playNext() {{
                if (this.isPlaying || this.queue.length === 0) {{
                    this.refreshUI();
                    return;
                }}
                const item = this.queue.shift();
                if (!item || !item.dataUri || !DATA_URI_RE.test(item.dataUri)) {{
                    this.log("error", "Browser playback error", "Invalid data URI skipped");
                    this.playNext();
                    return;
                }}
                this.isPlaying = true;
                this.current = item;
                this.audioEl.muted = false;
                this.audioEl.volume = 1.0;
                this.audioEl.src = item.dataUri;
                this.log("info", "Browser playback requested", "id=" + item.id + ", event=" + item.event);
                this.refreshUI();

                let playPromise;
                try {{
                    playPromise = this.audioEl.play();
                }} catch (err) {{
                    this._handlePlayError(item, err);
                    return;
                }}

                if (playPromise && typeof playPromise.then === "function") {{
                    playPromise.then(() => {{
                        this.unlocked = true;
                        this.autoplayBlocked = false;
                        this.lastError = "";
                        this.refreshUI();
                    }}).catch((err) => {{
                        this._handlePlayError(item, err);
                    }});
                }}
            }},
            _handlePlayError(item, err) {{
                const errName = (err && err.name) ? err.name : "PlaybackError";
                const errMsg = (err && err.message) ? err.message : String(err || "Unknown playback error");
                this.isPlaying = false;
                this.current = null;
                this.log("error", "Browser playback error", errName + ": " + errMsg + " (id=" + item.id + ")");

                if (errName === "NotAllowedError") {{
                    this.queue.unshift(item);
                    this.autoplayBlocked = true;
                    this.lastError = "Audio autoplay blocked by browser (NotAllowedError). Click 'Enable Voice' above to authorize audio and play " + this.queue.length + " pending message(s).";
                    this.refreshUI();
                    return;
                }}

                this.lastError = "Browser audio playback error (" + errName + "): " + errMsg;
                this.refreshUI();
                this.playNext();
            }},
        }};

        audioEl.addEventListener("playing", () => {{
            const cur = player.current;
            if (cur && cur.dataUri !== SILENT_URI) {{
                player.log("info", "Browser playback started", "id=" + cur.id + ", event=" + cur.event);
            }}
            player.refreshUI();
        }});

        audioEl.addEventListener("ended", () => {{
            const finished = player.current;
            player.isPlaying = false;
            player.current = null;
            if (finished) {{
                player.log("info", "Browser playback ended", "id=" + finished.id + ", event=" + finished.event);
            }}
            player.refreshUI();
            player.playNext();
        }});

        audioEl.addEventListener("error", () => {{
            const cur = player.current;
            if (!cur) return;
            const mediaErr = audioEl.error;
            const code = mediaErr ? mediaErr.code : "unknown";
            const msg = mediaErr && mediaErr.message ? mediaErr.message : "MediaElement error";
            player.isPlaying = false;
            player.current = null;
            player.log("error", "Browser playback error", "MediaError code=" + code + " " + msg + " (id=" + cur.id + ")");
            player.lastError = "Browser audio error (code " + code + "): " + msg;
            player.refreshUI();
            player.playNext();
        }});

        window.__apnaCoachAudioPlayer = player;
    }}

    const player = window.__apnaCoachAudioPlayer;
    ensureAudioEl();

    const btn = document.getElementById("apna-enable-voice-btn");
    if (btn && !btn.dataset.apnaBound) {{
        btn.dataset.apnaBound = "1";
        btn.addEventListener("click", () => player.unlock());
    }}

    if (Array.isArray(window.__apnaPendingBatches) && window.__apnaPendingBatches.length > 0) {{
        const pending = window.__apnaPendingBatches.splice(0);
        for (const b of pending) {{
            player.enqueueBatch(b.batchId, b.items);
        }}
    }}

    player.refreshUI();
}})();
</script>
"""


def render_voice_controls(container=None) -> None:
    target = container if container is not None else st
    target.html(_VOICE_CONTROLS_HTML, unsafe_allow_javascript=True)


def build_audio_batch_html(events: list[AudioEvent], batch_id: str | None = None) -> tuple[str, str]:
    resolved_batch_id = batch_id or f"batch-{uuid.uuid4().hex[:12]}"
    payload_items = []
    for ev in events:
        data_uri = build_audio_data_uri(ev.audio_bytes, mime_type=ev.mime_type)
        payload_items.append(
            {
                "id": ev.event_id,
                "event": ev.event_type,
                "text": ev.text,
                "dataUri": data_uri,
            }
        )

    batch_json = json.dumps(
        {"batchId": resolved_batch_id, "items": payload_items}
    ).replace("</", "<\\/")

    html = (
        f'<div id="apna-audio-batch-{resolved_batch_id}" '
        f'data-apna-batch-id="{resolved_batch_id}" style="display:none"></div>'
        f"<script>(function(){{"
        f"const payload={batch_json};"
        f"if(window.__apnaCoachAudioPlayer){{"
        f"window.__apnaCoachAudioPlayer.enqueueBatch(payload.batchId,payload.items);"
        f"}}else{{"
        f"window.__apnaPendingBatches=window.__apnaPendingBatches||[];"
        f"window.__apnaPendingBatches.push(payload);"
        f"}}"
        f"}})();</script>"
    )
    return resolved_batch_id, html


def flush_audio_queue_to_browser(audio_queue: AudioEventQueue | None, container=None) -> list[AudioEvent]:
    target = container if container is not None else st

    if audio_queue is not None and not audio_queue.is_empty():
        def _deliver_batch(events: list[AudioEvent]) -> bool:
            batch_id, html = build_audio_batch_html(events)
            st.session_state.last_audio_batch_html = html
            target.html(html, unsafe_allow_javascript=True)
            logger.info(
                "HTML audio element rendered | batch_id=%s | count=%d | events=%s",
                batch_id,
                len(events),
                [ev.event_type for ev in events],
            )
            return True

        return audio_queue.deliver_all(_deliver_batch)

    cached_html = st.session_state.get("last_audio_batch_html")
    if cached_html:
        target.html(cached_html, unsafe_allow_javascript=True)

    return []


def autoplay_audio(audio_bytes, event_type: str = "coaching", text: str = ""):
    if not is_valid_mp3_bytes(audio_bytes):
        size = len(audio_bytes) if isinstance(audio_bytes, (bytes, bytearray)) else 0
        logger.error("autoplay_audio rejected empty or invalid audio bytes | bytes=%d", size)
        return False

    ev = AudioEvent(
        event_id=f"direct-{uuid.uuid4().hex[:10]}",
        event_type=event_type,
        text=text,
        audio_bytes=bytes(audio_bytes),
    )
    batch_id, html = build_audio_batch_html([ev])
    st.session_state.last_audio_batch_html = html
    st.html(html, unsafe_allow_javascript=True)
    logger.info("HTML audio element rendered | batch_id=%s | count=1 | events=%s", batch_id, [event_type])
    return True
