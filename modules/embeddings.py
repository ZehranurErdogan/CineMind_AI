"""
Embedding modülü: metinleri Ollama'daki yerel embedding modeliyle vektöre çevirir.
nomic-embed-text, doküman ve sorgu için farklı ön ekler bekler (resmi kullanım önerisi).
"""
import config
from modules.llm import LLMError, get_client

BATCH_SIZE = 16  # 8 GB RAM için küçük gruplar


def _prefix(model, kind):
    if model.startswith("nomic-embed-text"):
        return "search_document: " if kind == "document" else "search_query: "
    return ""


def _embed_batch(client, model, texts):
    try:
        resp = client.embed(model=model, input=texts)  # ollama >= 0.3
        vecs = resp["embeddings"] if isinstance(resp, dict) else resp.embeddings
        return [list(v) for v in vecs]
    except AttributeError:
        # Eski kütüphane sürümü: tek tek embeddings çağrısı
        out = []
        for t in texts:
            r = client.embeddings(model=model, prompt=t)
            out.append(list(r["embedding"]))
        return out


def embed_texts(texts, kind="document", model=None, progress=None):
    """
    texts: str listesi, kind: 'document' veya 'query'.
    progress: isteğe bağlı fonksiyon(oran 0..1) — arayüzde ilerleme çubuğu için.
    """
    model = model or config.EMBED_MODEL
    client = get_client()
    prefix = _prefix(model, kind)
    vectors = []
    try:
        for i in range(0, len(texts), BATCH_SIZE):
            batch = [prefix + t for t in texts[i:i + BATCH_SIZE]]
            vectors.extend(_embed_batch(client, model, batch))
            if progress:
                progress(min(1.0, (i + len(batch)) / len(texts)))
    except LLMError:
        raise
    except Exception as e:
        if "not found" in str(e).lower():
            raise LLMError(f"Embedding modeli '{model}' bulunamadı. Komut: ollama pull {model}") from e
        raise LLMError(f"Embedding üretilemedi: {e}. Ollama açık mı?") from e
    return vectors


def embed_query(text, model=None):
    return embed_texts([text], kind="query", model=model)[0]
