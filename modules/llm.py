"""
LLM modülü: Ollama üzerinden yerel dil modeliyle konuşur.
RAG ON ve RAG OFF akışları aynı generate() fonksiyonunu ve aynı üretim ayarlarını kullanır.
"""
import time

import config

try:
    import ollama
except ImportError:  # Kütüphane kurulu değilse arayüz anlaşılır hata gösterir
    ollama = None


class LLMError(Exception):
    """Kullanıcıya gösterilecek anlaşılır hata."""


def get_client():
    if ollama is None:
        raise LLMError("'ollama' Python kütüphanesi kurulu değil. Komut: pip install ollama")
    return ollama.Client(host=config.OLLAMA_HOST)


def _model_names(list_response):
    """ollama.list() çıktısı sürüme göre değişir; iki biçimi de destekle."""
    models = getattr(list_response, "models", None)
    if models is None and isinstance(list_response, dict):
        models = list_response.get("models", [])
    names = []
    for m in models or []:
        name = getattr(m, "model", None) or (m.get("model") or m.get("name") if isinstance(m, dict) else None)
        if name:
            names.append(name)
    return names


def check_status():
    """Ollama çalışıyor mu, hangi modeller kurulu? -> (bool, [model adları], hata mesajı)"""
    try:
        names = _model_names(get_client().list())
        return True, names, ""
    except LLMError as e:
        return False, [], str(e)
    except Exception:
        return False, [], ("Ollama'ya bağlanılamadı. Ollama uygulamasının açık olduğundan emin olun "
                           "(Terminal: ollama serve).")


def model_available(model, installed):
    """'qwen2.5:3b' ile 'qwen2.5:3b' / 'nomic-embed-text' ile 'nomic-embed-text:latest' eşleşmesi."""
    if model in installed:
        return True
    return any(n.split(":")[0] == model and n.endswith(":latest") for n in installed)


def generate(messages, model=None, temperature=None, max_tokens=None):
    """
    Modeli çağırır. Dönüş: {'text', 'seconds', 'eval_count', 'model'}
    seconds = gerçek duvar saati süresi (ölçülen).
    """
    model = model or config.LLM_MODEL
    options = {
        "temperature": config.TEMPERATURE if temperature is None else temperature,
        "num_predict": max_tokens or config.MAX_TOKENS,
        "seed": config.SEED,
        "num_ctx": config.NUM_CTX,
    }
    start = time.perf_counter()
    try:
        resp = get_client().chat(model=model, messages=messages, options=options)
    except LLMError:
        raise
    except Exception as e:
        msg = str(e)
        if "not found" in msg.lower():
            raise LLMError(f"'{model}' modeli bulunamadı. Komut: ollama pull {model}") from e
        raise LLMError(f"Model çağrısı başarısız: {msg}. Ollama açık mı?") from e
    elapsed = time.perf_counter() - start

    message = resp["message"] if not hasattr(resp, "message") else resp.message
    text = message["content"] if isinstance(message, dict) else message.content
    eval_count = resp.get("eval_count") if isinstance(resp, dict) else getattr(resp, "eval_count", None)
    return {"text": (text or "").strip(), "seconds": elapsed, "eval_count": eval_count, "model": model}
