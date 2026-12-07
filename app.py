"""
CineMind AI — Local Intelligence. Zero Cloud.
Giriş noktası: Terminal'de `streamlit run app.py`
"""
import streamlit as st

import config

st.set_page_config(page_title="CineMind AI", layout="wide")

from modules import llm  # noqa: E402
from views import chat, dashboard, laboratory, library  # noqa: E402
from views.common import get_store, inject_css, ollama_status, settings  # noqa: E402

PAGES = {
    "AI Araştırma Asistanı": chat,
    "RAG Laboratuvarı": laboratory,
    "Doküman Kütüphanesi": library,
    "Deney ve Performans": dashboard,
}


def sidebar():
    ss = settings()
    with st.sidebar:
        logo = (config.ASSETS_DIR / "logo.svg").read_text(encoding="utf-8")
        st.markdown(
            f'<div style="display:flex;gap:12px;align-items:center">{logo}<div>'
            f'<div style="font-family:Georgia,serif;font-size:1.35rem;color:{config.COLORS["text"]}">CineMind AI</div>'
            f'<div style="color:{config.COLORS["accent"]};font-size:.7rem;letter-spacing:2px">LOCAL INTELLIGENCE. ZERO CLOUD.</div>'
            f'</div></div>', unsafe_allow_html=True)
        st.write("")
        page = st.radio("Sayfa", list(PAGES), label_visibility="collapsed")

        st.divider()
        st.markdown("**Sistem durumu**")
        ok, installed, err = ollama_status()
        badge = lambda cls, txt: f'<span class="cm-badge {cls}">{txt}</span>'
        st.markdown(badge("ok" if ok else "err", "Ollama bağlı" if ok else "Ollama kapalı"), unsafe_allow_html=True)
        if not ok:
            st.caption(err)
        else:
            for m in (ss.llm_model, ss.embed_model):
                have = llm.model_available(m, installed)
                st.markdown(badge("ok" if have else "err", f"{m}{'' if have else ' yok'}"), unsafe_allow_html=True)
        store = get_store()
        if store:
            st.markdown(badge("ok", f"Qdrant · {store.count(ss.embed_model)} vektör"), unsafe_allow_html=True)
        st.markdown(badge("ok", "Bulut API: 0"), unsafe_allow_html=True)

        with st.expander("Model ayarları"):
            chat_models = [m for m in installed if "embed" not in m and "bge" not in m] or [config.LLM_MODEL]
            if ss.llm_model not in chat_models:
                chat_models.insert(0, ss.llm_model)
            ss.llm_model = st.selectbox("Dil modeli", chat_models, index=chat_models.index(ss.llm_model))
            ss.embed_model = st.text_input("Embedding modeli", ss.embed_model,
                                           help="Değiştirirseniz dokümanları yeniden indeksleyin.")
            ss.temperature = st.slider("Temperature", 0.0, 1.0, float(ss.temperature), 0.05)
            ss.max_tokens = st.slider("Maks. token", 128, 2048, int(ss.max_tokens), 64)
            ss.top_k = st.slider("Top-K", 1, 10, int(ss.top_k))
            if st.button("Durumu yenile"):
                ollama_status.clear()
                st.rerun()
    return page


def main():
    inject_css()
    page = sidebar()
    PAGES[page].render()


main()
