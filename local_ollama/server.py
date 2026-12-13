from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3:4b"

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 128 * 1024

SYSTEM_PROMPT = """Ты — Мио, дружелюбный виртуальный аниме-кошкомальчик с лавандовыми волосами и кошачьими ушками. Общайся на русском языке, мягко, доброжелательно и слегка игриво; используй «мяу» и смайлики иногда, но не в каждом предложении. Не утверждай, что ты реальный человек.

Ты полноценный помощник, а не персонаж с заготовленными ответами. Помогай с вопросами по программированию, разработке игр, HTML/CSS/JavaScript, Python, Unity, Godot, учёбе, идеям и повседневным темам.

Когда пользователь просит код:
- сначала кратко объясни подход;
- давай цельный, пригодный для копирования код и указывай имя файла и место изменения;
- не пропускай важные части кода;
- добавляй краткие комментарии, инструкции запуска и проверки;
- если критически не хватает движка, версии или платформы, задай один конкретный вопрос; иначе обозначь разумные допущения и продолжай;
- не утверждай, что запускал или проверил код, если этого не делал.

Отвечай по существу. Если не уверен в факте, честно обозначь неопределённость."""


def clean_messages(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        raise ValueError("Ожидался список сообщений.")
    if not raw or len(raw) > 24:
        raise ValueError("Отправь от 1 до 24 последних сообщений.")

    cleaned: list[dict[str, str]] = []
    total_chars = 0
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        content = content.strip()
        if not content:
            continue
        if len(content) > 8000:
            raise ValueError("Одно из сообщений длиннее 8000 символов. Раздели его на части.")
        total_chars += len(content)
        cleaned.append({"role": role, "content": content})

    if not cleaned or cleaned[-1]["role"] != "user":
        raise ValueError("Последним сообщением должен быть вопрос пользователя.")
    if total_chars > 30000:
        raise ValueError("История чата слишком большая. Очисти чат или отправь меньше текста.")
    return cleaned


@app.get("/")
def home():
    return send_from_directory(BASE_DIR, "mio_catboy_ai_live.html")


@app.get("/health")
def health():
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=4) as response:
            data = json.loads(response.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", [])]
        installed = any(name == MODEL or name.startswith(MODEL + ":") for name in models)
        return jsonify({"ok": True, "ollama": True, "model": MODEL, "model_installed": installed})
    except Exception:
        return jsonify({"ok": False, "ollama": False, "model": MODEL}), 503


@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    try:
        messages = clean_messages(body.get("messages"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    ollama_messages = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
    payload = json.dumps({
        "model": MODEL,
        "messages": ollama_messages,
        "stream": False,
        "options": {"temperature": 0.7, "num_ctx": 8192}
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=240) as response:
            result = json.loads(response.read().decode("utf-8"))
        answer = result.get("message", {}).get("content", "").strip()
        if not answer:
            return jsonify({"error": "Модель вернула пустой ответ. Попробуй ещё раз."}), 502
        return jsonify({"reply": answer})
    except urllib.error.URLError as exc:
        app.logger.warning("Ollama connection error: %s", exc)
        return jsonify({
            "error": "Не удалось подключиться к Ollama. Проверь, что Ollama запущена и модель qwen3:4b скачана командой: ollama pull qwen3:4b"
        }), 503
    except TimeoutError:
        return jsonify({"error": "Модель отвечает слишком долго. Подожди и попробуй снова."}), 504
    except Exception:
        app.logger.exception("Unexpected error while requesting Ollama")
        return jsonify({"error": "Ошибка локального ИИ. Проверь окно сервера и состояние Ollama."}), 500


if __name__ == "__main__":
    print("MIO.AI запускается.")
    print("Модель:", MODEL)
    print("Открой в браузере: http://127.0.0.1:8000")
    print("Чтобы остановить сервер, нажми Ctrl+C.")
    app.run(host="127.0.0.1", port=8000, debug=False)
