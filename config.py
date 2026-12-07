"""
CineMind AI - Merkezi ayar dosyası.
Tüm modüller ayarları buradan okur; model veya yol değiştirmek için yalnızca bu dosyayı düzenleyin.
"""
from pathlib import Path

# ---------------------------------------------------------------- Yollar
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"      # Yüklenen orijinal PDF/TXT dosyaları
QDRANT_DIR = DATA_DIR / "qdrant"            # Qdrant kalıcı yerel veritabanı
REGISTRY_FILE = DATA_DIR / "documents.json" # Doküman kütüphanesi kaydı (hash, sayfa, chunk)
QUESTIONS_FILE = DATA_DIR / "questions.json"
RESULTS_FILE = DATA_DIR / "results.csv"
ASSETS_DIR = BASE_DIR / "assets"

# ---------------------------------------------------------------- Ollama
OLLAMA_HOST = "http://localhost:11434"
LLM_MODEL = "qwen2.5:3b"            # 8 GB RAM için önerilen model
EMBED_MODEL = "nomic-embed-text"    # Türkçe soru + Türkçe doküman için alternatif: "bge-m3"

# Üretim ayarları (RAG ON ve OFF için AYNI kullanılır -> adil karşılaştırma)
TEMPERATURE = 0.1
MAX_TOKENS = 512
SEED = 42
NUM_CTX = 4096       # Bağlam penceresi; 8 GB RAM için 4096 güvenli

# ---------------------------------------------------------------- RAG
CHUNK_SIZE = 200     # kelime
CHUNK_OVERLAP = 40   # kelime
TOP_K = 5
COLLECTION_PREFIX = "cinemind"

NOT_FOUND_MESSAGE = "Bu bilgi sağlanan dokümanlarda bulunmamaktadır."

# ---------------------------------------------------------------- Tema
COLORS = {
    "bg": "#111318",
    "card": "#1C2028",
    "accent": "#D4B477",
    "text": "#F3EEE4",
    "muted": "#9A968E",
    "off": "#7C8494",   # RAG OFF serisi rengi
    "on": "#D4B477",    # RAG ON serisi rengi
}

# Klasörleri garanti altına al
for _d in (DATA_DIR, DOCUMENTS_DIR, QDRANT_DIR, ASSETS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
