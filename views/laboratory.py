"""Sayfa 2: RAG Laboratuvarı — aynı soru, aynı model, iki akış, yan yana karşılaştırma."""
import plotly.graph_objects as go
import streamlit as st

import config
from modules import rag_engine
from modules.llm import LLMError
from modules.vector_store import StoreError
from views.common import (get_store, page_header, render_sources, render_steps, require_ollama, settings)


def _timing_chart(off, on):
    """Ölçülen sürelerin yığılmış çubuk grafiği (retrieval + generation)."""
    c = config.COLORS
    fig = go.Figure()
    fig.add_bar(name="Retrieval", y=["RAG OFF", "RAG ON"], x=[0, on["retrieval_seconds"]],
                orientation="h", marker_color="#8C7A52")
    fig.add_bar(name="Generation", y=["RAG OFF", "RAG ON"], x=[off["generation_seconds"], on["generation_seconds"]],
                orientation="h", marker_color=c["accent"])
    fig.update_layout(barmode="stack", height=200, margin=dict(l=10, r=10, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=c["text"]), xaxis_title="saniye (ölçülen)",
                      legend=dict(orientation="h", y=-0.35))
    fig.update_xaxes(gridcolor="#2A303B")
    return fig


def render():
    ss = settings()
    page_header("02 — Deney", "RAG Laboratuvarı",
                "Aynı soru aynı modele iki farklı akışla gönderilir: doküman bağlamı olmadan ve Qdrant'tan getirilen bağlamla.")

    question = st.text_area("Soru", value=ss.get("lab_q", "Charlie Chaplin'in Modern Times filmi neyi eleştirir?"),
                            height=80)
    c1, c2, c3 = st.columns(3)
    top_k = c1.slider("Top-K (getirilecek parça sayısı)", 1, 10, ss.top_k)
    c2.markdown(f"**Model:** `{ss.llm_model}`  \n**Embedding:** `{ss.embed_model}`")
    c3.markdown(f"**Temperature:** {ss.temperature}  \n**Token sınırı:** {ss.max_tokens} · **Seed:** {config.SEED}")
    st.caption("İki akışta da aynı model, temperature, token sınırı, seed ve bağlam penceresi kullanılır.")

    if st.button("Karşılaştırmayı çalıştır", type="primary"):
        ss.lab_q = question
        if not question.strip():
            st.warning("Bir soru yazın.")
            return
        if not require_ollama([ss.llm_model, ss.embed_model]):
            return
        store = get_store()
        if store is None:
            return
        kw = dict(model=ss.llm_model, embed_model=ss.embed_model, temperature=ss.temperature,
                  max_tokens=ss.max_tokens)
        try:
            with st.spinner("RAG OFF çalışıyor…"):
                off = rag_engine.answer(question, False, **kw)
            with st.spinner("RAG ON çalışıyor…"):
                on = rag_engine.answer(question, True, store=store, top_k=top_k, **kw)
        except (LLMError, StoreError) as e:
            st.error(str(e))
            return
        ss.lab_result = (question, off, on)

    if "lab_result" not in ss:
        return
    q, off, on = ss.lab_result
    st.divider()
    st.markdown(f"**Soru:** {q}")
    left, right = st.columns(2)
    with left:
        st.markdown('<span class="cm-badge off">RAG OFF</span> Modelin kendi bilgisi · kaynak desteği yok',
                    unsafe_allow_html=True)
        st.metric("Toplam süre", f"{off['total_seconds']:.2f} sn")
        with st.container(border=True):
            st.markdown(off["answer"])
        with st.expander("İşlem adımları", expanded=True):
            render_steps(off["steps"])
    with right:
        st.markdown('<span class="cm-badge">RAG ON</span> Doküman destekli cevap · kaynak ve sayfa referansları',
                    unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Toplam", f"{on['total_seconds']:.2f} sn")
        m2.metric("Retrieval", f"{on['retrieval_seconds'] * 1000:.0f} ms")
        m3.metric("Generation", f"{on['generation_seconds']:.2f} sn")
        with st.container(border=True):
            st.markdown(on["answer"])
            if on["refusal"]:
                st.caption("Model, bilginin dokümanlarda bulunmadığını belirtti.")
        with st.expander("İşlem adımları", expanded=True):
            render_steps(on["steps"])
        render_sources(on)

    st.markdown("#### Süre dağılımı")
    st.plotly_chart(_timing_chart(off, on), use_container_width=True)
