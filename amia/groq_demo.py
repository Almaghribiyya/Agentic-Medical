import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .education import TOPICS


class DemoQuota:
    def __init__(self):
        self.lock = threading.Lock()
        self.day = None
        self.requests = 0
        self.blocked_until = 0
        self.ids = set()

    def reserve(self, request_id: str, limit: int):
        with self.lock:
            now = time.time()
            day = int(now // 86_400)
            if self.day != day:
                self.day, self.requests = day, 0
                self.ids.clear()
            if now < self.blocked_until or self.requests >= limit or request_id in self.ids:
                raise RuntimeError("Kuota demo sedang habis atau permintaan sudah diterima.")
            self.ids.add(request_id)
            self.requests += 1

    def pause(self, seconds: int):
        with self.lock:
            self.blocked_until = max(self.blocked_until, time.time() + seconds)


def generate_demo(topic, key, model, quota, request_id, limit):
    question, fact, _ = TOPICS[topic]
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Parafrase fakta publik dalam bahasa Indonesia. Jangan menambah klaim, sumber, diagnosis, dosis, atau terapi."},
            {"role": "user", "content": f"{question}\nFakta: {fact}"},
        ],
        "max_completion_tokens": 200,
        "temperature": 0.1,
    }
    quota.reserve(request_id, limit)
    request = Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=12) as response:
            answer = json.load(response)["choices"][0]["message"]["content"].strip()
        if answer:
            return answer
    except HTTPError as error:
        if error.code == 429:
            retry = error.headers.get("Retry-After", "")
            quota.pause(int(retry) if retry.isdecimal() else 60)
            raise RuntimeError("Kuota penyedia habis. Materi rujukan tetap tersedia.") from None
        if error.code in (401, 403, 404):
            raise RuntimeError("Konfigurasi demo perlu diperiksa oleh pengelola.") from None
    except (OSError, ValueError, KeyError, IndexError, AttributeError, TypeError):
        pass
    raise RuntimeError("Demo belum menghasilkan jawaban. Coba kembali secara manual.")
