"""
Doküman yükleyici: PDF (sayfa sayfa) ve TXT dosyalarından metin çıkarır,
kelime tabanlı örtüşmeli (overlap) parçalara böler ve her parçaya kaynak/sayfa bilgisi ekler.
"""
import hashlib
import re

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None


class DocumentError(Exception):
    """Kullanıcıya gösterilecek anlaşılır doküman hatası."""


def file_hash(data: bytes) -> str:
    """Yinelenen dosya tespiti için SHA-256 (içerik aynıysa ad farklı olsa da yakalanır)."""
    return hashlib.sha256(data).hexdigest()


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(\w)", r"\1", text)      # satır sonu tirelemesini birleştir
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pages(filename: str, data: bytes):
    """
    Dönüş: [{'page': gerçek sayfa no (1'den başlar), 'text': ...}, ...]
    TXT dosyaları tek 'sayfa' kabul edilir (page=1).
    """
    name = filename.lower()
    if name.endswith(".pdf"):
        if fitz is None:
            raise DocumentError("PyMuPDF kurulu değil. Komut: pip install pymupdf")
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as e:
            raise DocumentError(f"'{filename}' açılamadı (bozuk veya şifreli PDF): {e}") from e
        if doc.needs_pass:
            raise DocumentError(f"'{filename}' şifre korumalı; metin çıkarılamıyor.")
        pages = []
        for i, page in enumerate(doc):
            text = _clean(page.get_text("text"))
            if text:
                pages.append({"page": i + 1, "text": text})
        doc.close()
        if not pages:
            raise DocumentError(
                f"'{filename}' içinden metin çıkarılamadı. Dosya taranmış (görüntü) bir PDF olabilir; "
                "metin katmanı olan bir PDF veya TXT yükleyin.")
        return pages

    if name.endswith(".txt"):
        for enc in ("utf-8", "utf-8-sig", "cp1254", "latin-1"):
            try:
                text = data.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        text = _clean(text)
        if not text:
            raise DocumentError(f"'{filename}' boş görünüyor.")
        return [{"page": 1, "text": text}]

    raise DocumentError(f"'{filename}' desteklenmiyor. Yalnızca PDF ve TXT yükleyin.")


def chunk_pages(pages, source: str, chunk_size: int = 200, overlap: int = 40):
    """
    Her sayfayı kendi içinde parçalar; böylece her chunk'ın sayfa numarası kesin ve gerçektir.
    Kısa son parçalar (< overlap) bir önceki parçada zaten yer aldığı için atlanır.
    """
    if overlap >= chunk_size:
        raise ValueError("Overlap, chunk boyutundan küçük olmalıdır.")
    step = chunk_size - overlap
    chunks = []
    for p in pages:
        words = p["text"].split()
        start = 0
        while start < len(words):
            piece = words[start:start + chunk_size]
            if start > 0 and len(piece) <= overlap:
                break
            chunks.append({
                "text": " ".join(piece),
                "source": source,
                "page": p["page"],
                "chunk_index": len(chunks),
                "word_count": len(piece),
            })
            start += step
    return chunks
