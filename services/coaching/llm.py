import logging
import os
import re
from services.config.workout_config import PROMPT

logger = logging.getLogger("voice_coach.llm")

DEFAULT_MODELS = (
    "llama-3.3-70b-versatile",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
)


def _clean_llm_text(raw_text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL)
    return cleaned.strip()


def _is_model_not_found_error(exc: Exception) -> bool:
    name = type(exc).__name__
    msg = str(exc).lower()
    return name == "NotFoundError" or "model_not_found" in msg or "404" in msg


class LLMCoach:
    def __init__(self, groq_client, model: str | None = None):
        self.client = groq_client
        self.history = []
        self.system_prompt = PROMPT
        env_model = os.environ.get("GROQ_MODEL", "").strip()
        self.model = model or env_model or DEFAULT_MODELS[0]
        self._fallback_models = tuple(
            dict.fromkeys([self.model, *DEFAULT_MODELS])
        )

    def _fallback_feedback(self, event: str, issue: str | None) -> str:
        if issue:
            if event == "no_pose_detected":
                return "Step into the camera frame so I can see your full body."
            return f"Keep your focus: {issue}"
        if event == "workout_started":
            return "Let's get started! Focus on steady, controlled reps."
        if event == "set_completed":
            return "Great job finishing that set! Take a quick breath before the next one."
        if event == "workout_completed":
            return "Awesome work! You completed your workout. Remember to stretch and hydrate."
        return "Stay focused and keep your form tight."

    def give_feedback(self, event, issue):
        prompt = f"Event: {event}"
        if issue:
            prompt += f" Form Issue: {issue}"

        messages = [
            {"role": "system", "content": self.system_prompt},
            *self.history[-10:],
            {"role": "user", "content": prompt},
        ]

        if self.client is None:
            logger.warning("LLM client unavailable; using fallback coaching feedback | event=%s", event)
            text = self._fallback_feedback(event, issue)
            self.history.append({"role": "assistant", "content": text})
            return text

        start_idx = (
            self._fallback_models.index(self.model)
            if self.model in self._fallback_models
            else 0
        )
        models_to_try = self._fallback_models[start_idx:]

        last_error = None
        for idx, model_name in enumerate(models_to_try):
            logger.info("LLM request started | event=%s | model=%s | issue=%s", event, model_name, issue)
            try:
                response = self.client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=0.4,
                )
                raw_content = response.choices[0].message.content
                text = _clean_llm_text(raw_content)
                if not text:
                    raise ValueError("LLM returned empty response content")

                if model_name != self.model:
                    logger.info("LLM active model switched | old=%s | new=%s", self.model, model_name)
                    self.model = model_name

                logger.info("LLM response received | event=%s | model=%s | text=%r", event, model_name, text)
                self.history.append({"role": "assistant", "content": text})
                return text
            except Exception as exc:
                last_error = exc
                has_next = idx + 1 < len(models_to_try)
                if _is_model_not_found_error(exc) and has_next:
                    logger.warning(
                        "LLM model unavailable (%s); trying fallback model | error=%s",
                        model_name,
                        exc,
                    )
                    continue
                logger.error("LLM request failed | event=%s | model=%s | error=%s", event, model_name, exc)
                break

        fallback_text = self._fallback_feedback(event, issue)
        logger.warning(
            "Using fallback coaching text | event=%s | reason=%s | text=%r",
            event,
            last_error,
            fallback_text,
        )
        self.history.append({"role": "assistant", "content": fallback_text})
        return fallback_text
