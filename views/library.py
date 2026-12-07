"""Sayfa 3: Doküman Kütüphanesi — yükleme, parçalama, embedding, Qdrant indeksleme, silme."""
import pandas as pd
import streamlit as st

import config
from modules import document_loader, rag_engine
from modules.document_loader import DocumentError
from modules.llm import LLMError
from modules.vector_store import StoreError, load_registry, remove_from_registry, upsert_registry
from views.common import get_store, page_header, require_ollama, settings, stat_card


def _stored_name(filename, doc_hash):
    """Aynı adlı ama farklı içerikli dosyalar birbirinin üzerine yazılmasın."""
    path = config.DOCUMENTS_DIR / filename
    if path.exists() and document_loader.file_hash(path.read_bytes()) != doc_hash:
        return f"{doc_hash[:8]}_{filename}"
    return filename


def _index(store, filename, data, chunk_size, overlap, embed_model, label):
    bar = st.progress(0.0, text=f"{label}: embedding üretiliyor…")
    entry = rag_engine.index_document(store, filename, data, chunk_size, overlap, embed_model,
                                      progress=lambda r: bar.progress(r, text=f"{label}: embedding %{r * 100:.0f}"))
    bar.empty()
    return entry


def render():
    ss = settings()
    page_header("03 — Kaynaklar", "Doküman Kütüphanesi",
                "PDF ve TXT dokümanlarını yükleyin. Metinler sayfa bazında parçalanır, yerel olarak vektöre çevrilir ve Qdrant'ta saklanır.")

    store = get_store()
    registry = load_registry()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("Doküman", len(registry))
    with c2:
        stat_card("Chunk (kayıt)", sum(e["chunks"] for e in registry))
    with c3:
        stat_card("Qdrant vektör", store.count(ss.embed_model) if store else "—")
    with c4:
        stat_card("Embedding", ss.embed_model)

    st.markdown("### Yükleme ve indeksleme")
    p1, p2 = st.columns(2)
    chunk_size = p1.number_input("Chunk boyutu (kelime)", 50, 1000, ss.get("chunk_size", config.CHUNK_SIZE), step=10)
    overlap = p2.number_input("Overlap (kelime)", 0, 500, ss.get("overlap", config.CHUNK_OVERLAP), step=5)
    ss.chunk_size, ss.overlap = int(chunk_size), int(overlap)
    if overlap >= chunk_size:
        st.error("Overlap, chunk boyutundan küçük olmalıdır.")
        return

    # Önceki indeksleme denemesinin mesajları (st.rerun sonrası kaybolmasın diye saklanır)
    for kind, text in ss.pop("lib_msgs", []):
        getattr(st, kind)(text)
    msgs = []

    def try_index(filename, data, stored_name=None):
        try:
            entry = _index(store, filename, data, ss.chunk_size, ss.overlap, ss.embed_model, filename)
        except (DocumentError, LLMError, StoreError) as e:
            msgs.append(("error", str(e)))
            return False
        except Exception as e:  # beklenmeyen hata: ayrıntıyı göster
            msgs.append(("error", f"'{filename}' indekslenemedi ({type(e).__name__}): {e}"))
            return False
        if stored_name is None:
            stored_name = _stored_name(filename, entry["hash"])
            (config.DOCUMENTS_DIR / stored_name).write_bytes(data)
        entry["stored_name"] = stored_name
        upsert_registry(entry)
        msgs.append(("success", f"'{filename}' indekslendi: {entry['pages']} sayfa, {entry['chunks']} chunk."))
        return True

    ss.setdefault("uploader_key", 0)
    files = st.file_uploader("PDF veya TXT seçin (birden fazla)", type=["pdf", "txt"],
                             accept_multiple_files=True, key=f"uploader_{ss.uploader_key}")
    if st.button("Seçilenleri indeksle", type="primary", disabled=not files):
        if store is None or not require_ollama([ss.embed_model]):
            return
        known = {e["hash"]: e["filename"] for e in registry}
        for f in files:
            data = f.getvalue()
            h = document_loader.file_hash(data)
            if h in known:
                msgs.append(("warning", f"'{f.name}' zaten kütüphanede ('{known[h]}' ile aynı içerik). Atlandı."))
                continue
            if try_index(f.name, data):
                known[h] = f.name
        ss.lib_msgs = msgs
        ss.uploader_key += 1  # yükleme kutusunu temizle
        st.rerun()

    # Klasöre elle konmuş dosyaları bul
    registered = {e.get("stored_name", e["filename"]) for e in registry}
    loose = [p for p in sorted(config.DOCUMENTS_DIR.iterdir())
             if p.suffix.lower() in (".pdf", ".txt") and p.name not in registered]
    if loose:
        st.info(f"data/documents klasöründe henüz indekslenmemiş {len(loose)} dosya var: "
                + ", ".join(p.name for p in loose) + ". İndekslemek için aşağıdaki tuşa basın.")
        if st.button("Klasördeki dosyaları indeksle"):
            if store is None or not require_ollama([ss.embed_model]):
                return
            known = {e["hash"] for e in registry}
            for p in loose:
                data = p.read_bytes()
                h = document_loader.file_hash(data)
                if h in known:
                    msgs.append(("warning", f"'{p.name}' kütüphanedeki bir dosyayla aynı içerikte. Atlandı."))
                    continue
                if try_index(p.name, data, stored_name=p.name):
                    known.add(h)
            ss.lib_msgs = msgs
            st.rerun()

    st.markdown("### Kütüphane")
    if not registry:
        st.info("Henüz doküman yok. Yukarıdan PDF/TXT yükleyin.")
        return

    df = pd.DataFrame(registry)
    show = df[["filename", "type", "pages", "chunks", "chunk_size", "overlap", "embed_model", "indexed_at"]].rename(
        columns={"filename": "Dosya", "type": "Tür", "pages": "Sayfa", "chunks": "Chunk", "chunk_size": "Chunk boyutu",
                 "overlap": "Overlap", "embed_model": "Embedding modeli", "indexed_at": "İndekslenme"})
    st.dataframe(show, use_container_width=True, hide_index=True)

    if any(e["embed_model"] != ss.embed_model for e in registry):
        st.warning("Bazı dokümanlar farklı bir embedding modeliyle indekslenmiş. "
                   "Seçili modelle aramada görünmeleri için 'Tümünü yeniden indeksle' kullanın.")

    a1, a2 = st.columns(2)
    with a1:
        target = st.selectbox("Doküman seç", registry, format_func=lambda e: e["filename"])
        if st.button("Seçili dokümanı sil"):
            if store:
                store.delete_document(target["hash"])
            remove_from_registry(target["hash"])
            path = config.DOCUMENTS_DIR / target.get("stored_name", target["filename"])
            if path.exists():
                path.unlink()
            st.success(f"'{target['filename']}' silindi.")
            st.rerun()
    with a2:
        st.write("Tüm dokümanları yukarıdaki chunk ayarları ve seçili embedding modeliyle yeniden indeksler.")
        if st.button("Tümünü yeniden indeksle"):
            if store is None or not require_ollama([ss.embed_model]):
                return
            for e in registry:
                path = config.DOCUMENTS_DIR / e.get("stored_name", e["filename"])
                if not path.exists():
                    st.error(f"'{path.name}' bulunamadı; yeniden indekslenemedi.")
                    continue
                try:
                    new = _index(store, e["filename"], path.read_bytes(), ss.chunk_size, ss.overlap,
                                 ss.embed_model, e["filename"])
                    new["stored_name"] = path.name
                    upsert_registry(new)
                except (DocumentError, LLMError, StoreError) as err:
                    st.error(str(err))
            st.success("Yeniden indeksleme tamamlandı.")
            st.rerun()
