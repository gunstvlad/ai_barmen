# services/faiss/faiss.py
import os
import faiss
import pickle
import numpy as np
import fitz
import csv
import json
import logging
import pathlib
from typing import List, Optional, Tuple, Dict, Any

from services.rag.proxy_api import proxy_embeddings as proxy_batch_embeddings

logger = logging.getLogger(__name__)

# Папки и файлы (грузятся внутри контейнера)
INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "/app/faiss_index_yandex")
VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR", "/app/vectorstore")

METADATA_FILE = os.path.join(VECTORSTORE_DIR, "meta.pkl")
VECTORS_FILE = os.path.join(VECTORSTORE_DIR, "vectors.npy")
IDX_FILE = os.path.join(INDEX_DIR, "index.faiss")

# ensure dirs exist
os.makedirs(INDEX_DIR, exist_ok=True)
os.makedirs(VECTORSTORE_DIR, exist_ok=True)


# ====== Extractors ======
def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    doc = fitz.Document(stream=pdf_bytes, filetype="pdf")
    text = "\n".join(page.get_text() for page in doc)
    doc.close()
    return text

def extract_text_from_csv_bytes(csv_bytes: bytes) -> str:
    try:
        csv_text = csv_bytes.decode('utf-8', errors='ignore')
        reader = csv.DictReader(csv_text.splitlines())
        lines = []
        if reader.fieldnames:
            lines.append(" | ".join(reader.fieldnames))
        for row in reader:
            lines.append(" | ".join(f"{k}: {v}" for k, v in row.items()))
        return "\n".join(lines)
    except Exception as e:
        logger.warning("Ошибка CSV: %s", e)
        return csv_bytes.decode('utf-8', errors='ignore')

def extract_text_from_txt_bytes(txt_bytes: bytes) -> str:
    return txt_bytes.decode('utf-8', errors='ignore')

def extract_text_from_json_bytes(json_bytes: bytes) -> str:
    try:
        data = json.loads(json_bytes.decode('utf-8', errors='ignore'))
        return json.dumps(data, ensure_ascii=False)
    except Exception as e:
        logger.warning("Ошибка JSON: %s", e)
        return json_bytes.decode('utf-8', errors='ignore')

def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    filename_lower = filename.lower()
    if filename_lower.endswith('.pdf'):
        return extract_text_from_pdf_bytes(file_bytes)
    elif filename_lower.endswith('.csv'):
        return extract_text_from_csv_bytes(file_bytes)
    elif filename_lower.endswith(('.txt', '.md', '.rst')):
        return extract_text_from_txt_bytes(file_bytes)
    elif filename_lower.endswith('.json'):
        return extract_text_from_json_bytes(file_bytes)
    else:
        logger.warning("Неизвестный тип файла %s, пробуем как текст", filename)
        return extract_text_from_txt_bytes(file_bytes)


# ====== Chunking ======
def chunk_text(text: str, max_chars: int = 1500) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + max_chars, L)
        cut_pos = text.rfind('\n', start, end)
        if cut_pos <= start:
            cut_pos = text.rfind(' ', start, end)
        if cut_pos <= start:
            cut_pos = end
        chunk = text[start:cut_pos].strip()
        if chunk:
            chunks.append(chunk)
        start = cut_pos if cut_pos > start else end
    return chunks


# ====== Build docs from local folder ======
def build_docs_from_folder(folder_path: str, max_chunk_chars: int = 1500) -> List[dict]:
    """
    Сканирует папку рекурсивно и собирает docs для индекса.
    Формат doc: {"id": "<filename>__<i>", "text": "...", "meta": {"source": "<relpath>", ...}}
    """
    docs: List[dict] = []
    p = pathlib.Path(folder_path)
    if not p.exists() or not p.is_dir():
        logger.warning("build_docs_from_folder: folder not found: %s", folder_path)
        return docs

    exts = {'.pdf', '.csv', '.txt', '.md', '.json', '.rst'}
    for file_path in sorted(p.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in exts:
            # skip unsupported extensions
            continue
        try:
            with open(file_path, "rb") as f:
                b = f.read()
            text = extract_text_from_file(b, file_path.name)
            # normalize whitespace and split
            chunks = chunk_text(" ".join(text.split()), max_chars=max_chunk_chars)
            for i, ch in enumerate(chunks):
                docs.append({
                    "id": f"{file_path.name}__{i+1}",
                    "text": ch,
                    "meta": {"source": str(file_path.relative_to(p)), "abs_path": str(file_path), "part": i+1, "file_type": file_path.suffix.lower()}
                })
        except Exception as e:
            logger.exception("build_docs_from_folder: failed to process %s: %s", file_path, e)

    logger.info("build_docs_from_folder: collected %d chunks from %s", len(docs), folder_path)
    return docs


# ====== FAISS builder / loader / search ======
def build_index(docs: List[dict], model: Optional[str] = None) -> int:
    """
    Построить FAISS индекс из переданного списка docs.
    Возвращает число чанков (documents) в индексе, либо 0 при ошибке.
    """
    try:
        texts = [d["text"] for d in docs]
        if not texts:
            logger.warning("build_index: no texts provided")
            return 0

        # Получаем эмбеддинги через proxy (ожидается proxy_batch_embeddings)
        embeddings_list = proxy_batch_embeddings(texts, model=model)
        if not embeddings_list:
            logger.error("build_index: embedding API returned empty result")
            return 0

        import numpy as np
        import faiss

        embeddings = np.array(embeddings_list, dtype='float32')
        if embeddings.ndim != 2:
            logger.error("build_index: embeddings have wrong shape %r", embeddings.shape)
            return 0

        n_docs, dim = embeddings.shape
        logger.info("build_index: embeddings computed n_docs=%d dim=%d", n_docs, dim)

        # Normalize and build index
        faiss.normalize_L2(embeddings)
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        # persist
        # ensure dirs exist
        os.makedirs(os.path.dirname(IDX_FILE), exist_ok=True)
        os.makedirs(os.path.dirname(VECTORS_FILE), exist_ok=True)

        faiss.write_index(index, IDX_FILE)
        np.save(VECTORS_FILE, embeddings)

        # save metadata
        with open(METADATA_FILE, "wb") as f:
            import pickle
            pickle.dump(docs, f)

        # also JSON copy (optional)
        try:
            metadata_json_path = os.path.join(VECTORSTORE_DIR, "metadata.json")
            with open(metadata_json_path, "w", encoding="utf-8") as jf:
                json.dump(docs, jf, ensure_ascii=False, indent=2)
        except Exception:
            logger.debug("build_index: failed to write metadata.json (non-fatal)")

        logger.info("build_index: saved index files (IDX=%s, VECTORS=%s, META=%s)", IDX_FILE, VECTORS_FILE, METADATA_FILE)
        return n_docs

    except Exception as e:
        logger.exception("build_index failed: %s", e)
        return 0


def load_index() -> Tuple["faiss.Index", "np.ndarray", List[dict]]:
    """
    Загружает индекс и метаданные. Если чего-то не хватает - бросает FileNotFoundError.
    """
    import faiss
    import numpy as np
    import pickle

    if not (os.path.exists(IDX_FILE) and os.path.exists(VECTORS_FILE) and os.path.exists(METADATA_FILE)):
        raise FileNotFoundError("FAISS индекс или данные не найдены")
    index = faiss.read_index(IDX_FILE)
    vectors = np.load(VECTORS_FILE)
    with open(METADATA_FILE, "rb") as f:
        docs = pickle.load(f)
    return index, vectors, docs


def semantic_search(query: str, k: int = 3, model: Optional[str] = None) -> List[dict]:
    """
    Semantic search with auto-build-on-missing-index logic.
    If index is missing, attempt to build it from LOCAL_DOCS_DIR and retry once.
    """
    import numpy as np
    # Try loading index first
    try:
        index, vectors, docs = load_index()
    except Exception as e:
        logger.warning("semantic_search: load_index failed: %s. Attempting to build index...", e)
        ok, n = ensure_index_exists(model=model)
        if not ok:
            raise FileNotFoundError("semantic_search: FAISS index not found and auto-build failed")
        # try load again
        index, vectors, docs = load_index()

    # Compute query embedding
    emb_list = proxy_batch_embeddings([query], model=model)
    if not emb_list:
        raise RuntimeError("semantic_search: embedding API returned empty result")
    query_emb = np.array(emb_list, dtype='float32')
    if query_emb.ndim == 1:
        query_emb = query_emb.reshape(1, -1)

    # If dim mismatch — try to rebuild index (likely changed embedding model)
    if query_emb.shape[1] != index.d:
        logger.warning("semantic_search: embedding dim %d != index dim %d -> rebuilding index", query_emb.shape[1], index.d)
        ok, n = ensure_index_exists(model=model)
        if not ok:
            raise RuntimeError(f"semantic_search: index dim mismatch and rebuild failed ({query_emb.shape[1]} != {index.d})")
        index, vectors, docs = load_index()
        # re-check
        if query_emb.shape[1] != index.d:
            raise RuntimeError(f"semantic_search: after rebuild embedding dim {query_emb.shape[1]} != index dim {index.d}")

    # Normalize & search
    faiss.normalize_L2(query_emb)
    scores, indices = index.search(query_emb, k)
    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
        if idx < len(docs):
            result = docs[idx].copy()
            result["score"] = float(score)
            result["rank"] = rank
            results.append(result)
    return results


def ensure_index_exists(model: Optional[str] = None, max_chunk_chars: int = 1500) -> Tuple[bool, int]:
    """
    Убедиться, что индекс существует и валиден. Если нет — попытаться построить из LOCAL_DOCS_DIR.
    Возвращает (success, docs_count).
    """
    # If already exists, just return True
    try:
        index, vectors, docs = load_index()
        logger.info("ensure_index_exists: found existing index with %d docs (dim=%d)", len(docs), index.d)
        return True, len(docs)
    except FileNotFoundError:
        logger.info("ensure_index_exists: index files not found, will try to build from LOCAL_DOCS_DIR")
    except Exception as e:
        logger.warning("ensure_index_exists: load_index raised: %s — will try to rebuild", e)

    # Try to build from local folder
    local_dir = os.getenv("LOCAL_DOCS_DIR", "/app/docs") or "/app/docs"
    if not os.path.isdir(local_dir):
        logger.error("ensure_index_exists: LOCAL_DOCS_DIR=%s not found or not a directory", local_dir)
        return False, 0

    # collect docs and build index
    try:
        docs = build_docs_from_folder(local_dir, max_chunk_chars=max_chunk_chars)
        if not docs:
            logger.warning("ensure_index_exists: no docs found in %s", local_dir)
            return False, 0
        n = build_index(docs, model=model)
        if n:
            logger.info("ensure_index_exists: built index from %s -> %d docs", local_dir, n)
            return True, n
        else:
            logger.error("ensure_index_exists: build_index returned 0")
            return False, 0
    except Exception as e:
        logger.exception("ensure_index_exists: failed to build index from local: %s", e)
        return False, 0
