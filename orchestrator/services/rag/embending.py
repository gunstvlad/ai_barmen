# yandex_api.py
import os
import logging
import requests
import json
import time
from typing import List, Optional, Dict, Any
from services.auth.auth import get_headers, BASE_URL
logger = logging.getLogger(__name__)

EMB_MODEL_URI = os.getenv("YAND_EMBEDDING_MODEL_URI")
TEXT_MODEL_URI = os.getenv("YAND_TEXT_MODEL_URI")
# надежная обёртка для прокси / yandex-like completion
import os
import requests
import logging
from typing import List, Optional, Dict, Any

logger = logging.getLogger(__name__)
BASE_URL = os.getenv("YANDEX_BASE_URL", "https://llm.api.cloud.yandex.net/foundationModels/v1")
PROXY_URL = os.getenv("PROXYAPI_URL", "").rstrip("/")  # если используешь proxyapi
PROXY_KEY = os.getenv("PROXYAPI_KEY", "")  # optional alternative header
TEXT_MODEL_URI = os.getenv("YAND_TEXT_MODEL_URI", None)

_COMPLETION_PATHS = [
    "/chat/completions",
    "/v1/chat/completions",
    "/completions",
    "/v1/completions",
    "/completion",         # your old single-path
    ""                     # fallback to BASE_URL raw if needed
]


def yandex_text_embedding(text: str, model_uri: Optional[str] = None, max_retries: int = 3, delay: float = 1.0) -> List[float]:
    """
    Получение эмбеддинга текста с повторными попытками при ошибках сервера
    """
    HEADERS = get_headers()
    if model_uri is None:
        model_uri = EMB_MODEL_URI
    url = f"{BASE_URL}/textEmbedding"
    print(model_uri + "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    payload = {"modelUri": model_uri, "text": text}

    for attempt in range(max_retries):
        try:
            r = requests.post(url, headers=HEADERS, json=payload, timeout=60)

            if r.status_code == 200:
                resp = r.json()
                embedding = resp.get("embedding")
                if embedding:
                    return [float(x) for x in embedding]
                else:
                    logger.warning("Пустой эмбеддинг в ответе, попытка %d", attempt + 1)
            elif r.status_code == 500:
                logger.warning("Ошибка 500 от Yandex API, попытка %d из %d", attempt + 1, max_retries)
                if attempt < max_retries - 1:
                    time.sleep(delay * (2 ** attempt))  # Экспоненциальная задержка
                    continue
            elif r.status_code == 429:
                logger.warning("Rate limit, ожидание %d секунд", delay * 2)
                time.sleep(delay * 2)
                if attempt < max_retries - 1:
                    continue
            else:
                logger.error("HTTP %d: %s", r.status_code, r.text)

        except Exception as e:
            logger.warning("Ошибка при получении эмбеддинга (попытка %d): %s", attempt + 1, e)
            if attempt < max_retries - 1:
                time.sleep(delay)
                continue

    raise RuntimeError(f"Embedding error: {r.status_code}")


def yandex_batch_embeddings(texts: List[str], model_uri: Optional[str] = None, batch_size: int = 5) -> List[List[float]]:
    """
    Пакетное получение эмбеддингов с обработкой ошибок и батчингом
    """
    out = []
    total = len(texts)
    # Обрабатываем по батчам для снижения нагрузки на API
    for i in range(0, total, batch_size):
        batch = texts[i:i + batch_size]
        logger.info("Обрабатываю батч %d-%d из %d текстов", i + 1, min(i + batch_size, total), total)

        for j, text in enumerate(batch):
            try:
                embedding = yandex_text_embedding(text, model_uri=model_uri)
                out.append(embedding)

                # Небольшая задержка между запросами
                if j < len(batch) - 1:
                    time.sleep(0.1)

            except Exception as e:
                logger.error("Не удалось получить эмбеддинг для текста %d: %s", i + j + 1, e)
                # Добавляем нулевой вектор как fallback
                out.append([0.0] * 256)  # Размер вектора Yandex

        # Задержка между батчами
        if i + batch_size < total:
            time.sleep(0.5)

    logger.info("Получено эмбеддингов: %d из %d", len([e for e in out if sum(e) != 0]), total)
    return out


def yandex_completion(messages: List[dict], model_uri: Optional[str] = None,
                      temperature: float = 0.2, max_tokens: int = 1024) -> dict:
    """
    Универсальный completion: пытается через PROXY_URL (OpenAI-like) или через BASE_URL (Yandex-style).
    Возвращает dict: { "error": bool, "raw": <json|text>, "text": <extracted string or None>, ... }
    """
    if model_uri is None:
        model_uri = TEXT_MODEL_URI

    def _extract_text_from_json(j: Any) -> Optional[str]:
        # 1) OpenAI-like: choices -> message -> content (str) OR choices[0].text
        try:
            if isinstance(j, dict):
                if "choices" in j and isinstance(j["choices"], list) and j["choices"]:
                    ch0 = j["choices"][0]
                    # chat format: message.content can be str or dict/list
                    if isinstance(ch0, dict):
                        # preferred: ch0["message"]["content"]
                        msg = ch0.get("message") or {}
                        if isinstance(msg, dict):
                            content = msg.get("content") or msg.get("text")
                            # content may be string
                            if isinstance(content, str) and content.strip():
                                return content.strip()
                            # content may be dict or list
                            if isinstance(content, dict):
                                # try known shapes
                                # sometimes {"content":[{"text":"..."}]}
                                if "text" in content and isinstance(content["text"], str):
                                    return content["text"].strip()
                                if "content" in content and isinstance(content["content"], list):
                                    parts = []
                                    for c in content["content"]:
                                        if isinstance(c, dict) and isinstance(c.get("text"), str):
                                            parts.append(c["text"])
                                    if parts:
                                        return "\n".join(parts).strip()
                            if isinstance(content, list):
                                parts = []
                                for c in content:
                                    if isinstance(c, str):
                                        parts.append(c)
                                    elif isinstance(c, dict) and isinstance(c.get("text"), str):
                                        parts.append(c["text"])
                                if parts:
                                    return "\n".join(parts).strip()
                        # fallback: choices[0].text
                        if "text" in ch0 and isinstance(ch0["text"], str) and ch0["text"].strip():
                            return ch0["text"].strip()
                # 2) Proxy/Yandex style: result -> alternatives -> message -> content/text
                if "result" in j and isinstance(j["result"], dict):
                    res = j["result"]
                    # alternatives path
                    alts = res.get("alternatives")
                    if isinstance(alts, list) and alts:
                        alt0 = alts[0]
                        if isinstance(alt0, dict):
                            # try alt0.message.content (list or str)
                            msg = alt0.get("message") or {}
                            if isinstance(msg, dict):
                                # content list of dicts
                                cnt = msg.get("content")
                                if isinstance(cnt, list):
                                    parts = []
                                    for c in cnt:
                                        if isinstance(c, dict) and isinstance(c.get("text"), str):
                                            parts.append(c["text"])
                                    if parts:
                                        return "\n".join(parts).strip()
                                if isinstance(cnt, str) and cnt.strip():
                                    return cnt.strip()
                                # try msg.text
                                if isinstance(msg.get("text"), str) and msg["text"].strip():
                                    return msg["text"].strip()
                    # sometimes result has "output" or "text"
                    if isinstance(res.get("output"), str) and res.get("output").strip():
                        return res["output"].strip()
                    if isinstance(res.get("text"), str) and res.get("text").strip():
                        return res["text"].strip()
                # 3) other common shapes: data[0].text or data[0].message.text
                if "data" in j and isinstance(j["data"], list) and j["data"]:
                    item = j["data"][0]
                    if isinstance(item, dict):
                        if isinstance(item.get("text"), str) and item["text"].strip():
                            return item["text"].strip()
                        if isinstance(item.get("embedding"), (list,)):
                            # embeddings response - no text
                            return None
                # nothing found
        except Exception:
            pass
        return None

    # helper to perform POST and parse json
    def _post_and_parse(url: str, headers: dict, payload: dict) -> dict:
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=30)
        except Exception as e:
            return {"error": True, "reason": "request_failed", "exception": str(e)}
        if r.status_code >= 400:
            return {"error": True, "status_code": r.status_code, "text": r.text}
        try:
            j = r.json()
        except Exception:
            # non-json response -> return raw text
            return {"error": False, "raw": r.text, "text": r.text.strip() if r.text else None}
        # try extract text
        extracted = _extract_text_from_json(j)
        return {"error": False, "raw": j, "text": extracted}

    # Build normalized messages
    norm_messages = []
    for m in messages:
        role = m.get("role") or m.get("role_name") or "user"
        if "content" in m:
            content = m.get("content")
        else:
            content = m.get("text", "")
        norm_messages.append({"role": role, "content": content})

    # Try proxy (OpenAI-like) if configured
    if PROXY_URL:
        headers = {}
        try:
            from services.auth.auth import get_headers
            HEADERS = get_headers()
            if "Authorization" in HEADERS:
                headers["Authorization"] = HEADERS["Authorization"]
            if "X-Folder-Id" in HEADERS and HEADERS["X-Folder-Id"]:
                headers["X-Folder-Id"] = HEADERS["X-Folder-Id"]
        except Exception:
            if PROXY_KEY:
                headers["X-API-KEY"] = PROXY_KEY

        body_chat = {"model": model_uri or "gpt-4.1", "messages": norm_messages, "temperature": temperature}
        body_prompt = {"model": model_uri or "gpt-4.1", "prompt": "\n".join(f"{m['role']}: {m['content']}" for m in norm_messages)}

        last_err = None
        for p in _COMPLETION_PATHS:
            url = f"{PROXY_URL}{p}"
            payload = body_chat if ("chat" in p or p.endswith("completions") or "chat" in p.lower()) else body_prompt
            logger.info("proxy_completion trying %s (model=%s)", url, model_uri)
            res = _post_and_parse(url, headers, payload)
            if res.get("error") and res.get("status_code") in (400, 404):
                last_err = res
                continue
            # if success but no text extracted, still return raw so caller can inspect
            return res
        return {"error": True, "last_error": last_err or {"reason": "no_candidate"}}

    # fallback: Yandex-style BASE_URL
    try:
        url = f"{BASE_URL}/completion"
        headers = {}
        try:
            from services.auth.auth import get_headers
            headers = get_headers()
        except Exception:
            pass
        payload = {
            "modelUri": model_uri,
            "completionOptions": {"stream": False, "temperature": temperature, "maxTokens": str(max_tokens)},
            "messages": messages
        }
        logger.info(">>> Yandex completion request BASE_URL=%s model_uri=%s", BASE_URL, model_uri)
        r = requests.post(url, headers=headers, json=payload, timeout=30)
        if r.status_code != 200:
            return {"error": True, "status_code": r.status_code, "text": r.text}
        j = r.json()
        text = _extract_text_from_json(j)
        return {"error": False, "raw": j, "text": text}
    except Exception as e:
        logger.exception("yandex_completion unexpected exception: %s", e)
        return {"error": True, "reason": "exception", "text": str(e)}


def yandex_classify(text: str, model_uri: Optional[str] = None, examples: Optional[List[dict]] = None) -> dict:
    """
    Используем TextClassification API (если нужно) для модерации/разметки.
    Док: TextClassification.Classify (REST).
    NOTE: в некоторых акках требуется gRPC; здесь — пример REST через endpoint /textClassification/classify — подстройте, если у вас иная схема.
    """
    HEADERS = get_headers()
    if model_uri is None:
        model_uri = os.getenv("YAND_CLASSIFY_MODEL_URI", "models/text-classification-??")  # TODO: замените
    # TextClassification REST path (примерное): https://llm.api.cloud.yandex.net/foundationModels/v1/textClassification/classify
    url = f"{BASE_URL}/textClassification/classify"
    payload: Dict[str, Any] = {"modelUri": model_uri, "text": text}
    if examples:
        payload["examples"] = examples
    resp = requests.post(url, headers=HEADERS, json=payload, timeout=15)
    if resp.status_code != 200:
        logger.error("yandex_classify error %s %s", resp.status_code, resp.text)
        return {"error": True, "status_code": resp.status_code, "text": resp.text}
    return resp.json()
