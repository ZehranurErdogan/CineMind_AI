"""Sayfa 1: AI Araştırma Asistanı — sohbet, RAG aç/kapat, kaynaklar ve süreler."""
import streamlit as st

from modules import rag_engine
from modules.llm import LLMError
from modules.vector_store import StoreError
from views.common import (get_store, page_header, render_sources, render_steps, require_ollama, settings)

EXAMPLES = [
    "Charlie Chaplin'in Modern Times filmi neyi eleştirir?",
    "Tramp (Şarlo) karakteri ilk kez hangi yıl ortaya çıktı?",
    "City Lights filmi sesli sinema dönemine rağmen neden sessiz çekildi?",
    "Chaplin United Artists şirketini kimlerle birlikte kurdu?",
]


def _render_meta(res):
    badge = "cm-badge" if res["mode"] == "RAG ON" else "cm-badge off"
    meta = (f'<span class="{badge}">{res["mode"]}</span><span class="cm-badge off">{res["model"]}</span>'
            f'<span class="cm-badge off">{res["total_seconds"]:.2f} sn</span>')
    st.markdown(meta, unsafe_allow_html=True)


def render():
    ss = settings()
    page_header("01 — Araştırma", "AI Araştırma Asistanı",
                "Charlie Chaplin ve sessiz sinema hakkında soru sorun. Cevaplar tamamen yerel modelle üretilir.")
    ss.setdefault("chat_history", [])

    c1, c2 = st.columns([3, 1])
    with c2:
        use_rag = st.toggle("RAG açık", value=True, help="Açıkken cevap, yüklenen dokümanlara dayanır.")
        if st.button("Sohbeti temizle", use_container_width=True):
            ss.chat_history = []
            st.rerun()
    with c1:
        st.caption("Örnek sorular")
        cols = st.columns(2)
        clicked = None
        for i, q in enumerate(EXAMPLES):
            if cols[i % 2].button(q, key=f"ex_{i}", use_container_width=True):
                clicked = q

    st.caption("Not: Her soru bağımsız yanıtlanır (önceki mesajlar modele gönderilmez); "
               "böylece RAG ON/OFF karşılaştırması adil kalır.")

    # Geçmiş
    for msg in ss.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("result"):
                _render_meta(msg["result"])
                render_sources(msg["result"])

    question = st.chat_input("Sorunuzu yazın…") or clicked
    if not question:
        return

    ss.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        needed = [ss.llm_model] + ([ss.embed_model] if use_rag else [])
        if not require_ollama(needed):
            ss.chat_history.pop()
            return
        store = get_store() if use_rag else None
        if use_rag and store is None:
            ss.chat_history.pop()
            return
        try:
            with st.status("Cevap hazırlanıyor…", expanded=False) as status:
                res = rag_engine.answer(question, use_rag, store=store, top_k=ss.top_k, model=ss.llm_model,
                                        embed_model=ss.embed_model, temperature=ss.temperature,
                                        max_tokens=ss.max_tokens)
                render_steps(res["steps"])
                status.update(label=f"Tamamlandı · {res['total_seconds']:.2f} sn", state="complete")
        except (LLMError, StoreError) as e:
            st.error(str(e))
            ss.chat_history.pop()
            return
        st.markdown(res["answer"])
        _render_meta(res)
        render_sources(res)
        ss.chat_history.append({"role": "assistant", "content": res["answer"], "result": res})
