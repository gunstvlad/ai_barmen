# services/auth/auth.py
import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

PROXYAPI_URL = os.getenv("PROXYAPI_URL")
PROXYAPI_KEY = os.getenv("PROXYAPI_KEY")
VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR", "/app/vectorstore")

# Module-level variables for other modules
HEADERS: Optional[dict] = None
BASE_URL = PROXYAPI_URL  # used by other modules if they relied on BASE_URL

def start_auth() -> dict:
    """
    Устанавливает HEADERS для обращения к Proxy API.
    Возвращает HEADERS (и создаёт VECTORSTORE_DIR, если нужно).
    """
    global HEADERS, BASE_URL
    if not PROXYAPI_URL or not PROXYAPI_KEY:
        raise RuntimeError("PROXYAPI_URL / PROXYAPI_KEY not set. Cannot call LLM proxy.")

    HEADERS = {
        "Authorization": f"Bearer {PROXYAPI_KEY}",
        "Content-Type": "application/json",
    }
    # Optionally service may require model hint in headers:
    # model = os.getenv("TARGET_MODEL")
    # if model:
    #     HEADERS["X-Target-Model"] = model

    # ensure vectorstore dir exists
    try:
        os.makedirs(VECTORSTORE_DIR, exist_ok=True)
    except Exception as e:
        logger.warning("Failed to create VECTORSTORE_DIR: %s", e)

    logger.info("Proxy auth started, PROXYAPI_URL=%s", PROXYAPI_URL)
    return HEADERS

def get_headers(auto_start: bool = True) -> dict:
    global HEADERS
    if HEADERS is None:
        if auto_start:
            return start_auth()
        raise RuntimeError("Auth headers not set. Call start_auth() first.")
    return HEADERS
