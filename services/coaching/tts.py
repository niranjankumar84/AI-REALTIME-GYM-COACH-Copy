from io import BytesIO
import logging
from gtts import gTTS

logger = logging.getLogger("voice_coach.tts")


def is_valid_mp3_bytes(audio_bytes) -> bool:
    if not isinstance(audio_bytes, (bytes, bytearray)) or len(audio_bytes) < 4:
        return False
    if audio_bytes[:3] == b"ID3":
        return True
    return audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0


class TextToSpeech:
    def speak(self, text, lang="en"):
        cleaned = (text or "").strip()

        if not cleaned:
            logger.warning("TTS skipped because text is empty")
            return None

        logger.info("TTS request started | chars=%d | lang=%s", len(cleaned), lang)
        try:
            buffer = BytesIO()
            gTTS(text=cleaned, lang=lang).write_to_fp(buffer)
            buffer.seek(0)
            audio_bytes = buffer.read()
        except Exception as exc:
            logger.error("TTS generation failed | error=%s", exc)
            return None

        if not is_valid_mp3_bytes(audio_bytes):
            size = len(audio_bytes) if isinstance(audio_bytes, (bytes, bytearray)) else 0
            logger.error("TTS produced empty or invalid MP3 audio | bytes=%d", size)
            return None

        logger.info("Audio bytes generated | bytes=%d | valid_mp3=True", len(audio_bytes))
        return audio_bytes
