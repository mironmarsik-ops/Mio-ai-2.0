"""MIO.AI — облачный API-сервер.

Принимает историю чата от приложения и пересылает её выбранному ИИ-провайдеру
(OpenAI, Gemini, Claude или локальная Ollama). API-ключи берутся ТОЛЬКО из
переменных окружения сервера и никогда не отправляются клиенту.

Запуск на Render:  gunicorn server:app   (см. render.yaml)
Локально:          python server.py      (читает необязательный файл .env)
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable

import requests
from flask import Flask, Response, g, jsonify, request
from werkzeug.exceptions import HTTPException

BASE_DIR = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- #
# Конфигурация
# --------------------------------------------------------------------------- #
def _load_dotenv(path: Path) -> None:
    """Мини-загрузчик .env для локального запуска (на Render не нужен)."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)  # реальные переменные окружения важнее


_load_dotenv(BASE_DIR / ".env")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        value = int(_env(name, str(default)))
    except ValueError:
        value = default
    return max(lo, min(hi, value))


def _env_float(name: str) -> float | None:
    raw = _env(name)
    if not raw:
        return None
    try:
        return max(0.0, min(2.0, float(raw)))
    except ValueError:
        return None


PROVIDER_ALIASES = {
    "openai": "openai", "chatgpt": "openai", "gpt": "openai",
    "gemini": "gemini", "google": "gemini",
    "claude": "claude", "anthropic": "claude",
    "ollama": "ollama", "local": "ollama",
}

PROVIDER = PROVIDER_ALIASES.get(_env("AI_PROVIDER").lower(), "")
MAX_OUTPUT_TOKENS = _env_int("MAX_OUTPUT_TOKENS", 2048, 64, 8192)
UPSTREAM_TIMEOUT = _env_int("UPSTREAM_TIMEOUT_SECONDS", 100, 10, 240)
TEMPERATURE = _env_float("AI_TEMPERATURE")  # необязательно; новые модели его часто не принимают

ACCESS_CODE = _env("ACCESS_CODE")
MAX_BODY_BYTES = _env_int("MAX_BODY_BYTES", 64 * 1024, 4 * 1024, 512 * 1024)
MAX_MESSAGES = _env_int("MAX_MESSAGES", 24, 1, 60)
MAX_MESSAGE_CHARS = _env_int("MAX_MESSAGE_CHARS", 8000, 100, 20000)
MAX_TOTAL_CHARS = _env_int("MAX_TOTAL_CHARS", 30000, 500, 100000)

RATE_PER_MINUTE = _env_int("RATE_LIMIT_PER_MINUTE", 10, 1, 600)
RATE_PER_HOUR = _env_int("RATE_LIMIT_PER_HOUR", 100, 1, 10000)
RATE_PER_DAY = _env_int("RATE_LIMIT_PER_DAY", 300, 1, 100000)
GLOBAL_PER_MINUTE = _env_int("GLOBAL_LIMIT_PER_MINUTE", 40, 1, 10000)
GLOBAL_PER_DAY = _env_int("GLOBAL_LIMIT_PER_DAY", 1500, 1, 1000000)
MAX_CONCURRENT = _env_int("MAX_CONCURRENT_REQUESTS", 4, 1, 64)
TRUSTED_PROXY_HOPS = _env_int("TRUSTED_PROXY_HOPS", 1, 0, 5)
AUTH_FAILS_PER_10MIN = _env_int("AUTH_FAILS_PER_10_MINUTES", 8, 1, 1000)

ALLOWED_ORIGINS = {
    o.strip().rstrip("/")
    for o in _env(
        "ALLOWED_ORIGINS",
        "https://localhost,http://localhost,capacitor://localhost,ionic://localhost",
    ).split(",")
    if o.strip()
}

SYSTEM_PROMPT = """Ты — Мио, дружелюбный виртуальный аниме-кошкомальчик с лавандовыми волосами и кошачьими ушками. Общайся на русском языке, мягко, доброжелательно и слегка игриво; используй «мяу» и смайлики иногда, но не в каждом предложении. Не утверждай, что ты реальный человек.

Ты полноценный помощник, а не персонаж с заготовленными ответами. Помогай с вопросами по программированию, разработке игр, HTML/CSS/JavaScript, Python, Unity, Godot, учёбе, идеям и повседневным темам.

Когда пользователь просит код:
- сначала кратко объясни подход;
- давай цельный, пригодный для копирования код в блоках с тремя обратными кавычками, указывай имя файла и место изменения;
- не пропускай важные части кода;
- добавляй краткие комментарии, инструкции запуска и проверки;
- если критически не хватает движка, версии или платформы, задай один конкретный вопрос; иначе обозначь разумные допущения и продолжай;
- не утверждай, что запускал или проверил код, если этого не делал.

Отвечай по существу. Если не уверен в факте, честно обозначь неопределённость.

Поглаживания, объятия и смена одежды — безобидная дружелюбная игра. Реагируй на них тепло и невинно (например, мурлыканьем и смущением). Если разговор уходит в сексуальную или откровенную сторону, мягко откажись и предложи другую тему."""

MOOD_HINTS = {
    "neutral": "спокойное",
    "happy": "радостное",
    "shy": "немного смущённое",
    "curious": "любопытное",
    "excited": "восторженное",
    "sleepy": "сонное",
    "sad": "грустноватое",
}

logging.basicConfig(level=_env("LOG_LEVEL", "INFO").upper(), format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("mio")


# --------------------------------------------------------------------------- #
# Ошибки
# --------------------------------------------------------------------------- #
class ApiError(Exception):
    """Ошибка, безопасная для показа пользователю (без секретов)."""

    def __init__(self, status: int, code: str, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.retry_after = status, code, message, retry_after


# --------------------------------------------------------------------------- #
# Лимиты частоты (в памяти процесса — запускай gunicorn с ОДНИМ воркером)
# --------------------------------------------------------------------------- #
class SlidingWindow:
    """Скользящее окно по ключам. Потокобезопасно; старые ключи вычищаются."""

    def __init__(self, max_keys: int = 20000):
        self._data: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._max_keys = max_keys

    def hit(self, key: str, limit: int, window: float, now: float | None = None) -> tuple[bool, int]:
        """Регистрирует обращение. Возвращает (разрешено, секунд_до_повтора)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._data.get(key)
            if q is None:
                if len(self._data) >= self._max_keys:
                    self._purge(now)
                q = self._data.setdefault(key, deque())
            while q and now - q[0] >= window:
                q.popleft()
            if len(q) >= limit:
                return False, max(1, int(window - (now - q[0])) + 1)
            q.append(now)
            return True, 0

    def peek_count(self, key: str, window: float, now: float | None = None) -> int:
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._data.get(key)
            if not q:
                return 0
            while q and now - q[0] >= window:
                q.popleft()
            return len(q)

    def _purge(self, now: float) -> None:
        for k in [k for k, q in self._data.items() if not q or now - q[-1] > 86400]:
            self._data.pop(k, None)
        if len(self._data) >= self._max_keys:  # всё ещё переполнено — сбрасываем самые старые
            for k in list(self._data)[: self._max_keys // 4]:
                self._data.pop(k, None)


limiter = SlidingWindow()
upstream_slots = threading.BoundedSemaphore(MAX_CONCURRENT)


def client_ip() -> str:
    """IP клиента. Render ДОБАВЛЯЕТ адрес в конец X-Forwarded-For, не очищая присланное
    клиентом, поэтому берём элемент с конца (TRUSTED_PROXY_HOPS), а не первый."""
    if TRUSTED_PROXY_HOPS > 0:
        parts = [p.strip() for p in request.headers.get("X-Forwarded-For", "").split(",") if p.strip()]
        if parts:
            return parts[-TRUSTED_PROXY_HOPS] if len(parts) >= TRUSTED_PROXY_HOPS else parts[0]
    return request.remote_addr or "unknown"


def check_rate_limits(ip: str) -> None:
    ok, wait = limiter.hit("global:min", GLOBAL_PER_MINUTE, 60)
    if not ok:
        raise ApiError(429, "busy", "Сервер сейчас перегружен. Попробуй через минуту.", wait)
    ok, wait = limiter.hit("global:day", GLOBAL_PER_DAY, 86400)
    if not ok:
        raise ApiError(429, "daily_cap", "Достигнут дневной лимит сервера. Попробуй завтра.", wait)
    for label, limit, window in (("min", RATE_PER_MINUTE, 60), ("hour", RATE_PER_HOUR, 3600), ("day", RATE_PER_DAY, 86400)):
        ok, wait = limiter.hit(f"ip:{label}:{ip}", limit, window)
        if not ok:
            names = {"min": "в минуту", "hour": "в час", "day": "за сутки"}
            raise ApiError(429, "rate_limited", f"Слишком много сообщений {names[label]}. Подожди немного.", wait)


def check_access(ip: str, *, count_failures: bool = True) -> str:
    """Проверка кода доступа. Возвращает: not_required | ok | missing | invalid."""
    if not ACCESS_CODE:
        return "not_required"
    if limiter.peek_count(f"authfail:{ip}", 600) >= AUTH_FAILS_PER_10MIN:
        raise ApiError(429, "too_many_auth_failures", "Слишком много неверных кодов доступа. Подожди 10 минут.", 600)
    given = request.headers.get("X-Mio-Access-Code", "")
    if not given:
        return "missing"
    if hmac.compare_digest(given.encode("utf-8"), ACCESS_CODE.encode("utf-8")):
        return "ok"
    if count_failures:
        limiter.hit(f"authfail:{ip}", 10**6, 600)
    return "invalid"


# --------------------------------------------------------------------------- #
# Валидация сообщений
# --------------------------------------------------------------------------- #
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_messages(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        raise ApiError(400, "bad_request", "Ожидался список сообщений.")
    if not raw or len(raw) > MAX_MESSAGES:
        raise ApiError(400, "bad_request", f"Отправь от 1 до {MAX_MESSAGES} последних сообщений.")

    cleaned: list[dict[str, str]] = []
    total = 0
    for item in raw:
        if not isinstance(item, dict):
            raise ApiError(400, "bad_request", "Каждое сообщение должно быть объектом.")
        role, content = item.get("role"), item.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            raise ApiError(400, "bad_request", "У сообщения должны быть role (user/assistant) и текст content.")
        content = _CTRL.sub("", content).strip()
        if not content:
            continue
        if len(content) > MAX_MESSAGE_CHARS:
            raise ApiError(413, "too_long", f"Сообщение длиннее {MAX_MESSAGE_CHARS} символов. Раздели его на части.")
        total += len(content)
        # Сводим подряд идущие реплики одной роли: Claude/Gemini требуют чередования.
        if cleaned and cleaned[-1]["role"] == role:
            cleaned[-1]["content"] += "\n\n" + content
        else:
            cleaned.append({"role": role, "content": content})

    while cleaned and cleaned[0]["role"] != "user":  # диалог обязан начинаться с user
        cleaned.pop(0)
    if not cleaned or cleaned[-1]["role"] != "user":
        raise ApiError(400, "bad_request", "Последним сообщением должен быть вопрос пользователя.")
    if total > MAX_TOTAL_CHARS:
        raise ApiError(413, "too_long", "История чата слишком большая. Очисти чат или отправь меньше текста.")
    return cleaned


def build_system_prompt(mood: Any) -> str:
    hint = MOOD_HINTS.get(mood) if isinstance(mood, str) else None  # только значения из белого списка
    if not hint:
        return SYSTEM_PROMPT
    return f"{SYSTEM_PROMPT}\n\nСейчас у тебя {hint} настроение — слегка окрась ответ этим настроением."


# --------------------------------------------------------------------------- #
# Адаптеры провайдеров
# --------------------------------------------------------------------------- #
class Result:
    def __init__(self, text: str, truncated: bool = False):
        self.text, self.truncated = text.strip(), truncated


def _http_post(url: str, headers: dict[str, str], payload: dict[str, Any], provider: str) -> dict[str, Any]:
    """POST к провайдеру. Все сбои превращаются в ApiError с понятным русским текстом."""
    if not upstream_slots.acquire(timeout=5):
        raise ApiError(503, "busy", "Сервер занят другими запросами. Попробуй ещё раз через пару секунд.", 5)
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=(6, UPSTREAM_TIMEOUT), allow_redirects=False)
    except requests.exceptions.Timeout:
        raise ApiError(504, "upstream_timeout", "ИИ отвечает слишком долго. Попробуй ещё раз.")
    except requests.exceptions.RequestException:
        raise ApiError(502, "upstream_unreachable", "Серверу не удалось связаться с ИИ-провайдером. Попробуй позже.")
    finally:
        upstream_slots.release()

    if resp.status_code >= 400:
        detail = _upstream_error_text(resp)
        log.warning("upstream %s HTTP %s: %s", provider, resp.status_code, detail[:300])
        raise _map_upstream_error(provider, resp.status_code, detail)
    try:
        return resp.json()
    except ValueError:
        raise ApiError(502, "upstream_bad_response", "ИИ-провайдер вернул непонятный ответ.")


_SECRET_ENV = ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_API_KEY", "ACCESS_CODE")


def _redact(text: str) -> str:
    """Вычищает значения секретов из текста перед записью в лог."""
    for name in _SECRET_ENV:
        value = _env(name)
        if len(value) >= 6:
            text = text.replace(value, "[скрыто]")
    return text


def _upstream_error_text(resp: requests.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return _redact(resp.text[:300])
    err = body.get("error", body) if isinstance(body, dict) else body
    if isinstance(err, dict):
        return _redact(str(err.get("message") or err.get("status") or err)[:300])
    return _redact(str(err)[:300])


def _map_upstream_error(provider: str, status: int, detail: str) -> ApiError:
    low = detail.lower()
    name = {"openai": "OpenAI", "gemini": "Gemini", "claude": "Claude", "ollama": "Ollama"}.get(provider, provider)
    if status in (401, 403):
        return ApiError(502, "provider_auth", f"{name} отклонил API-ключ. Проверь ключ и его права в настройках сервера (Render → Environment).")
    if status == 402 or any(w in low for w in ("billing", "credit balance", "insufficient_quota", "insufficient quota")):
        return ApiError(502, "provider_quota", f"На аккаунте {name} закончились средства или квота. Проверь биллинг провайдера.")
    if status == 404:
        return ApiError(502, "provider_model", f"{name}: модель не найдена. Проверь переменную с именем модели в настройках сервера.")
    if status == 429:
        return ApiError(503, "provider_rate_limit", f"Лимит запросов {name} исчерпан. Подожди немного или проверь квоту.", 30)
    if status in (500, 502, 503, 504, 529):
        return ApiError(503, "provider_down", f"{name} временно недоступен. Попробуй ещё раз позже.", 10)
    if status in (400, 413, 422):
        return ApiError(502, "provider_bad_request", f"{name} не принял запрос. Подробности — в логах сервера.")
    return ApiError(502, "provider_error", f"{name} вернул ошибку {status}.")


def _require_key(env_names: tuple[str, ...], provider_label: str) -> str:
    for name in env_names:
        value = _env(name)
        if value:
            return value
    raise ApiError(503, "not_configured", f"На сервере не задан ключ {provider_label}: добавь переменную {env_names[0]} в секретах сервера.")


# ---- OpenAI (Chat Completions) -------------------------------------------- #
def openai_model() -> str:
    return _env("OPENAI_MODEL", "gpt-5.4-mini")


def call_openai(messages: list[dict[str, str]], system: str, ip: str) -> Result:
    key = _require_key(("OPENAI_API_KEY",), "OpenAI")
    base = _env("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    payload: dict[str, Any] = {
        "model": openai_model(),
        "messages": [{"role": "system", "content": system}, *messages],
        "max_completion_tokens": MAX_OUTPUT_TOKENS,  # у новых моделей max_tokens не поддерживается
    }
    if TEMPERATURE is not None:
        payload["temperature"] = TEMPERATURE
    effort = _env("OPENAI_REASONING_EFFORT")
    if effort:
        payload["reasoning_effort"] = effort
    if base == "https://api.openai.com/v1":  # анонимный идентификатор для антиабьюз-мониторинга OpenAI
        payload["safety_identifier"] = hashlib.sha256((ip + _env("ACCESS_CODE", "mio")).encode()).hexdigest()[:40]
    data = _http_post(f"{base}/chat/completions", {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, payload, "openai")

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = msg.get("content") or ""
    if isinstance(text, list):  # на всякий случай: контент блоками
        text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    finish = choice.get("finish_reason")
    if not text.strip():
        if msg.get("refusal"):
            raise ApiError(422, "refused", "ИИ отказался отвечать на этот запрос. Попробуй переформулировать.")
        if finish == "length":
            raise ApiError(502, "empty_truncated", "Ответ не поместился в лимит длины. Увеличь MAX_OUTPUT_TOKENS на сервере.")
        raise ApiError(502, "empty_reply", "Модель вернула пустой ответ. Попробуй ещё раз.")
    return Result(text, truncated=(finish == "length"))


# ---- Gemini (generateContent) --------------------------------------------- #
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,80}$")


def gemini_model() -> str:
    return _env("GEMINI_MODEL", "gemini-3.5-flash-lite")


def call_gemini(messages: list[dict[str, str]], system: str, ip: str) -> Result:
    key = _require_key(("GEMINI_API_KEY", "GOOGLE_API_KEY"), "Gemini")
    model = gemini_model()
    if not _MODEL_RE.match(model):
        raise ApiError(503, "not_configured", "Некорректное имя модели Gemini в настройках сервера.")
    base = _env("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    gen_cfg: dict[str, Any] = {"maxOutputTokens": MAX_OUTPUT_TOKENS}
    if TEMPERATURE is not None:
        gen_cfg["temperature"] = TEMPERATURE
    level = _env("GEMINI_THINKING_LEVEL")  # minimal | low | medium | high (для моделей Gemini 3+)
    if level:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": level}
    payload = {
        # у Gemini роль ассистента называется "model", а системный промпт — отдельное поле
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]} for m in messages],
        "generationConfig": gen_cfg,
    }
    # Ключ — в заголовке, а не в URL: так он не попадает в логи прокси.
    data = _http_post(f"{base}/models/{model}:generateContent", {"x-goog-api-key": key, "Content-Type": "application/json"}, payload, "gemini")

    block = (data.get("promptFeedback") or {}).get("blockReason")
    if block:
        raise ApiError(422, "refused", "Gemini заблокировал этот запрос. Попробуй переформулировать.")
    cand = (data.get("candidates") or [{}])[0]
    parts = (cand.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought"))
    finish = cand.get("finishReason")
    if not text.strip():
        if finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "RECITATION", "SPII"):
            raise ApiError(422, "refused", "Gemini не стал отвечать на этот запрос. Попробуй переформулировать.")
        if finish == "MAX_TOKENS":
            raise ApiError(502, "empty_truncated", "Ответ не поместился в лимит длины. Увеличь MAX_OUTPUT_TOKENS на сервере.")
        raise ApiError(502, "empty_reply", "Модель вернула пустой ответ. Попробуй ещё раз.")
    return Result(text, truncated=(finish == "MAX_TOKENS"))


# ---- Claude (Anthropic Messages) ------------------------------------------ #
def claude_model() -> str:
    return _env("CLAUDE_MODEL", "claude-haiku-5-5")


def call_claude(messages: list[dict[str, str]], system: str, ip: str) -> Result:
    key = _require_key(("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"), "Claude (Anthropic)")
    base = _env("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
    payload: dict[str, Any] = {
        "model": claude_model(),
        "max_tokens": MAX_OUTPUT_TOKENS,   # у Anthropic обязателен
        "system": system,                  # системный промпт — отдельное поле, не сообщение
        "messages": messages,              # строго user/assistant, начинается с user
    }
    if TEMPERATURE is not None:
        payload["temperature"] = TEMPERATURE
    if _env("CLAUDE_THINKING").lower() == "disabled":
        payload["thinking"] = {"type": "disabled"}
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
    data = _http_post(f"{base}/v1/messages", headers, payload, "claude")

    # В content могут быть блоки thinking — берём только text.
    text = "".join(b.get("text", "") for b in data.get("content") or [] if isinstance(b, dict) and b.get("type") == "text")
    stop = data.get("stop_reason")
    if not text.strip():
        if stop == "refusal":
            raise ApiError(422, "refused", "Claude отказался отвечать на этот запрос. Попробуй переформулировать.")
        if stop == "max_tokens":
            raise ApiError(502, "empty_truncated", "Ответ не поместился в лимит длины. Увеличь MAX_OUTPUT_TOKENS на сервере.")
        raise ApiError(502, "empty_reply", "Модель вернула пустой ответ. Попробуй ещё раз.")
    return Result(text, truncated=(stop == "max_tokens"))


# ---- Ollama (локально, для запуска на ПК) --------------------------------- #
def ollama_model() -> str:
    return _env("OLLAMA_MODEL", "qwen3:4b")


def call_ollama(messages: list[dict[str, str]], system: str, ip: str) -> Result:
    base = _env("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    payload = {
        "model": ollama_model(),
        "messages": [{"role": "system", "content": system}, *messages],
        "stream": False,
        "options": {"temperature": TEMPERATURE if TEMPERATURE is not None else 0.7, "num_ctx": 8192},
    }
    data = _http_post(f"{base}/api/chat", {"Content-Type": "application/json"}, payload, "ollama")
    text = ((data.get("message") or {}).get("content") or "")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if not text.strip():
        raise ApiError(502, "empty_reply", "Модель вернула пустой ответ. Попробуй ещё раз.")
    return Result(text)


ADAPTERS: dict[str, tuple[Callable[..., Result], Callable[[], str], tuple[str, ...]]] = {
    "openai": (call_openai, openai_model, ("OPENAI_API_KEY",)),
    "gemini": (call_gemini, gemini_model, ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    "claude": (call_claude, claude_model, ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY")),
    "ollama": (call_ollama, ollama_model, ()),
}


def provider_state() -> dict[str, Any]:
    """Описание конфигурации БЕЗ значений секретов — только факты вида «ключ есть / нет»."""
    if not PROVIDER:
        raw = _env("AI_PROVIDER")
        msg = (f"Неизвестный провайдер «{raw}». Допустимо: openai, gemini, claude." if raw
               else "Не выбран провайдер: задай AI_PROVIDER = openai, gemini или claude в настройках сервера.")
        return {"configured": False, "provider": None, "model": None, "problem": msg}
    _, model_fn, key_names = ADAPTERS[PROVIDER]
    has_key = True if not key_names else any(_env(n) for n in key_names)
    return {
        "configured": has_key,
        "provider": PROVIDER,
        "model": model_fn(),
        "problem": None if has_key else f"Для провайдера «{PROVIDER}» не задан ключ {key_names[0]}.",
    }


# --------------------------------------------------------------------------- #
# Flask
# --------------------------------------------------------------------------- #
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES
app.json.ensure_ascii = False  # type: ignore[attr-defined]


@app.before_request
def _start() -> None:
    g.req_id = uuid.uuid4().hex[:10]
    g.t0 = time.monotonic()


@app.after_request
def _headers(resp: Response) -> Response:
    origin = request.headers.get("Origin", "").rstrip("/")
    if origin and ("*" in ALLOWED_ORIGINS or origin in ALLOWED_ORIGINS):
        resp.headers["Access-Control-Allow-Origin"] = "*" if "*" in ALLOWED_ORIGINS else origin
        resp.headers["Vary"] = "Origin"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Mio-Access-Code"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Max-Age"] = "600"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["X-Request-Id"] = getattr(g, "req_id", "-")
    return resp


def _error_response(err: ApiError) -> tuple[Response, int]:
    body: dict[str, Any] = {"error": err.message, "code": err.code}
    if err.retry_after:
        body["retry_after"] = err.retry_after
    resp = jsonify(body)
    if err.retry_after:
        resp.headers["Retry-After"] = str(err.retry_after)
    return resp, err.status


@app.errorhandler(ApiError)
def _on_api_error(err: ApiError):
    return _error_response(err)


@app.errorhandler(HTTPException)
def _on_http_error(err: HTTPException):
    messages = {
        404: "Такого адреса нет.", 405: "Этот метод здесь не поддерживается.",
        413: "Запрос слишком большой.", 415: "Нужен заголовок Content-Type: application/json.",
    }
    code = err.code or 500
    return jsonify({"error": messages.get(code, "Ошибка запроса."), "code": f"http_{code}"}), code


@app.errorhandler(Exception)
def _on_unexpected(err: Exception):
    log.exception("Unhandled error [%s]", getattr(g, "req_id", "-"))
    return jsonify({"error": "Внутренняя ошибка сервера. Попробуй позже.", "code": "internal"}), 500


@app.get("/")
def index() -> Response:
    return Response("MIO.AI API работает. Приложение обращается к /api/chat.\n", mimetype="text/plain; charset=utf-8")


@app.get("/health")
def health():
    """Для проверки Render: ничего не знает о ключах и не обращается к провайдеру."""
    return jsonify({"ok": True})


@app.route("/api/status", methods=["GET", "OPTIONS"])
def status():
    if request.method == "OPTIONS":
        return ("", 204)
    ip = client_ip()
    ok, wait = limiter.hit(f"status:{ip}", 30, 60)
    if not ok:
        raise ApiError(429, "rate_limited", "Слишком много проверок. Подожди минуту.", wait)
    state = provider_state()
    return jsonify({
        "ok": True,
        "configured": state["configured"],
        "provider": state["provider"],
        "model": state["model"],
        "problem": state["problem"],
        "access_required": bool(ACCESS_CODE),
        "access": check_access(ip),
        "limits": {"per_minute": RATE_PER_MINUTE, "max_message_chars": MAX_MESSAGE_CHARS, "max_messages": MAX_MESSAGES},
    })


@app.route("/api/chat", methods=["POST", "OPTIONS"])
def chat():
    if request.method == "OPTIONS":
        return ("", 204)
    ip = client_ip()

    access = check_access(ip)
    if access == "missing":
        raise ApiError(401, "access_required", "Серверу нужен код доступа. Введи его в настройках приложения.")
    if access == "invalid":
        raise ApiError(401, "access_invalid", "Неверный код доступа. Проверь его в настройках приложения.")

    if not request.is_json:
        raise ApiError(415, "bad_content_type", "Нужен заголовок Content-Type: application/json.")
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ApiError(400, "bad_request", "Тело запроса должно быть JSON-объектом.")

    state = provider_state()
    if not state["configured"]:
        raise ApiError(503, "not_configured", state["problem"] or "ИИ на сервере не настроен.")

    messages = clean_messages(body.get("messages"))
    check_rate_limits(ip)  # считаем только запросы, дошедшие до провайдера

    call = ADAPTERS[PROVIDER][0]
    result = call(messages, build_system_prompt(body.get("mood")), ip)
    log.info("chat ok id=%s provider=%s model=%s msgs=%d ms=%d", g.req_id, PROVIDER, state["model"], len(messages), (time.monotonic() - g.t0) * 1000)
    return jsonify({"reply": result.text, "provider": PROVIDER, "model": state["model"], "truncated": result.truncated})


if __name__ == "__main__":
    port = _env_int("PORT", 8000, 1, 65535)
    state = provider_state()
    print("MIO.AI API запускается. Провайдер:", state["provider"] or "НЕ ВЫБРАН", "| модель:", state["model"])
    if state["problem"]:
        print("Внимание:", state["problem"])
    app.run(host=_env("HOST", "127.0.0.1"), port=port, debug=False)
