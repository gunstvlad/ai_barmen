# services/rag/proxy_api.py
import os
import requests
import logging
from typing import List, Dict, Any, Optional
from services.auth.auth import get_headers

logger = logging.getLogger(__name__)

# Убедитесь, что PROXYAPI_URL заканчивается на /openai/v1
PROXY_BASE = os.getenv("PROXYAPI_URL", "https://api.proxyapi.ru/openai/v1").rstrip("/")
DEFAULT_MODEL = os.getenv("TARGET_MODEL", "gpt-4.1")
DEFAULT_EMBED_MODEL = os.getenv("TARGET_EMBEDDING_MODEL", "text-embedding-3-large")
REQUEST_TIMEOUT = int(os.getenv("PROXY_REQUEST_TIMEOUT", "30"))

def _normalize_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Нормализация сообщений в OpenAI формат"""
    norm = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", m.get("text", ""))
        norm.append({"role": role, "content": content})
    return norm

def proxy_completion(messages: List[Dict[str, str]], model: Optional[str] = None, **kwargs) -> Dict[str, Any]:
    """
    Упрощенный вызов OpenAI через proxyapi
    """
    if not PROXY_BASE:
        return {"error": "PROXYAPI_URL not set"}

    headers = get_headers()
    model = model or DEFAULT_MODEL
    
    # Нормализуем сообщения
    normalized_messages = _normalize_messages(messages)
    
    # Стандартный OpenAI-совместимый payload
    body = {
        "model": model,
        "messages": normalized_messages,
        "temperature": kwargs.get("temperature", 0.7),
        "max_tokens": kwargs.get("max_tokens", 1000)
    }
    
    # Добавляем остальные параметры
    for key in ["temperature", "max_tokens", "top_p", "frequency_penalty", "presence_penalty"]:
        if key in kwargs:
            body[key] = kwargs[key]

    url = f"{PROXY_BASE}/chat/completions"
    
    try:
        logger.info(f"OpenAI proxy request to {url} model={model}")
        logger.info(f"Messages: {[msg['role'] for msg in normalized_messages]}")
        
        resp = requests.post(url, headers=headers, json=body, timeout=REQUEST_TIMEOUT)
        
        if resp.status_code == 200:
            data = resp.json()
            return {
                "error": False,
                "content": data["choices"][0]["message"]["content"],
                "usage": data.get("usage", {})
            }
        else:
            logger.error(f"OpenAI proxy error {resp.status_code}: {resp.text}")
            return {
                "error": True,
                "status_code": resp.status_code,
                "text": resp.text
            }
            
    except Exception as e:
        logger.exception(f"OpenAI proxy request failed: {str(e)}")
        return {
            "error": True,
            "status_code": 500,
            "text": str(e)
        }

def proxy_embeddings(texts: List[str], model: Optional[str] = None) -> List[List[float]]:
    """
    Получение эмбеддингов через proxyapi
    """
    if not PROXY_BASE:
        logger.error("PROXYAPI_URL not set")
        return []

    headers = get_headers()
    model = model or DEFAULT_EMBED_MODEL

    url = f"{PROXY_BASE}/embeddings"
    
    try:
        logger.info(f"Getting embeddings from {url} for {len(texts)} texts")
        
        resp = requests.post(
            url, 
            headers=headers, 
            json={
                "model": model,
                "input": texts
            }, 
            timeout=REQUEST_TIMEOUT
        )
        
        if resp.status_code == 200:
            data = resp.json()
            embeddings = [item["embedding"] for item in data["data"]]
            return embeddings
        else:
            logger.error(f"Embeddings error {resp.status_code}: {resp.text}")
            return []
            
    except Exception as e:
        logger.exception(f"Embeddings request failed: {str(e)}")
        return []