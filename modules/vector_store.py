"""
Vektör veritabanı modülü: Qdrant'ı Docker olmadan, yerel (persistent local mode) çalıştırır.
Ayrıca doküman kütüphanesi kaydını (data/documents.json) yönetir.

Not: Qdrant yerel modunda aynı klasörü yalnızca bir istemci açabilir.
Bu yüzden VectorStore, Streamlit'te st.cache_resource ile tek örnek olarak tutulur (views/common.py).
"""
import json
import re
import uuid
from datetime import datetime

import config

try:
    from qdrant_client import QdrantClient, models
except ImportError:
    QdrantClient = None
    models = None


class StoreError(Exception):
    """Kullanıcıya gösterilecek anlaşılır veritabanı hatası."""


def collection_name(embed_model):
    """Her embedding modeli için ayrı koleksiyon (vektör boyutları farklı olabilir)."""
    safe = re.sub(r"[^a-zA-Z0-9]+", "_", embed_model).strip("_")
    return f"{config.COLLECTION_PREFIX}_{safe}"


class VectorStore:
    def __init__(self, path=None):
        if QdrantClient is None:
            raise StoreError("'qdrant-client' kurulu değil. Komut: pip install qdrant-client")
        try:
            self.client = QdrantClient(path=str(path or config.QDRANT_DIR))
        except Exception as e:
            raise StoreError(
                "Qdrant yerel veritabanı açılamadı. Uygulamanın başka bir kopyası açık olabilir; "
                f"diğer Streamlit pencerelerini kapatıp tekrar deneyin. Ayrıntı: {e}") from e

    # ------------------------------------------------------------ koleksiyon
    def _ensure_collection(self, name, dim):
        if not self.client.collection_exists(name):
            self.client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    def count(self, embed_model):
        name = collection_name(embed_model)
        if not self.client.collection_exists(name):
            return 0
        return self.client.count(collection_name=name, exact=True).count

    # ------------------------------------------------------------ yazma
    def add_chunks(self, doc_hash, chunks, vectors, embed_model):
        if not chunks:
            return
        name = collection_name(embed_model)
        self._ensure_collection(name, len(vectors[0]))
        points = []
        for ch, vec in zip(chunks, vectors):
            pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_hash}-{ch['chunk_index']}"))
            payload = dict(ch)
            payload["doc_hash"] = doc_hash
            points.append(models.PointStruct(id=pid, vector=vec, payload=payload))
        for i in range(0, len(points), 128):
            self.client.upsert(collection_name=name, points=points[i:i + 128])

    def delete_document(self, doc_hash):
        """Dokümanın tüm chunk'larını tüm koleksiyonlardan siler."""
        flt = models.Filter(must=[models.FieldCondition(key="doc_hash", match=models.MatchValue(value=doc_hash))])
        for col in self.client.get_collections().collections:
            self.client.delete(collection_name=col.name, points_selector=models.FilterSelector(filter=flt))

    # ------------------------------------------------------------ arama
    def search(self, vector, top_k, embed_model):
        """Cosine similarity araması. Dönüş: skor sıralı dict listesi (skor = gerçek Qdrant skoru)."""
        name = collection_name(embed_model)
        if not self.client.collection_exists(name) or self.count(embed_model) == 0:
            raise StoreError("Vektör veritabanı boş. Önce 'Doküman Kütüphanesi' sayfasından doküman yükleyin.")
        if hasattr(self.client, "query_points"):
            hits = self.client.query_points(collection_name=name, query=vector, limit=top_k,
                                            with_payload=True).points
        else:  # eski qdrant-client sürümleri
            hits = self.client.search(collection_name=name, query_vector=vector, limit=top_k, with_payload=True)
        results = []
        for h in hits:
            p = h.payload or {}
            results.append({
                "score": float(h.score),
                "text": p.get("text", ""),
                "source": p.get("source", "?"),
                "page": p.get("page", "?"),
                "chunk_index": p.get("chunk_index"),
            })
        return results


# ---------------------------------------------------------------- doküman kaydı (registry)
def load_registry():
    if config.REGISTRY_FILE.exists():
        try:
            return json.loads(config.REGISTRY_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
    return []


def save_registry(entries):
    config.REGISTRY_FILE.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def upsert_registry(entry):
    entries = [e for e in load_registry() if e["hash"] != entry["hash"]]
    entry["indexed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    entries.append(entry)
    save_registry(entries)


def remove_from_registry(doc_hash):
    save_registry([e for e in load_registry() if e["hash"] != doc_hash])
