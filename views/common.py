"""
Sayfaların ortak kullandığı yardımcılar: tema CSS'i, tekil Qdrant bağlantısı,
Ollama durum kontrolü, kaynak/benzerlik kartları ve RAG adım görselleştirmesi.
"""
import html

import streamlit as st

import config
from modules import llm
from modules.vector_store import StoreError, VectorStore


# ---------------------------------------------------------------- kaynaklar (tekil)
@st.cache_resource(show_spinner=False)
def _store_singleton():
    """Qdrant yerel bağlantısı Streamlit rerun'larında yeniden açılmaz (tek örnek)."""
    return VectorStore()


def get_store():
    """Bağlantıyı döndürür; açılamazsa None döner ve hatayı ekrana yazar."""
    try:
        return _store_singleton()
    except StoreError as e:
        st.error(str(e))
        return None


@st.cache_data(ttl=10, show_spinner=False)
def ollama_status():
    return llm.check_status()


def settings():
    """Kenar çubuğunda seçilen ayarlar (session_state)."""
    ss = st.session_state
    ss.setdefault("llm_model", config.LLM_MODEL)
    ss.setdefault("embed_model", config.EMBED_MODEL)
    ss.setdefault("top_k", config.TOP_K)
    ss.setdefault("temperature", config.TEMPERATURE)
    ss.setdefault("max_tokens", config.MAX_TOKENS)
    return ss


def require_ollama(models_needed):
    """Gerekli modeller hazır değilse uyarı gösterir ve False döner."""
    ok, installed, err = ollama_status()
    if not ok:
        st.error(err)
        return False
    missing = [m for m in models_needed if not llm.model_available(m, installed)]
    if missing:
        st.error("Eksik model: " + ", ".join(missing) + ". Terminal: "
                 + " ; ".join(f"ollama pull {m}" for m in missing))
        return False
    return True


# ---------------------------------------------------------------- görünüm
def inject_css():
    c = config.COLORS
    st.markdown(f"""
<style>
html, body, [class*="css"] {{
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
}}
.stApp {{ background: {c['bg']}; color: {c['text']}; }}
[data-testid="stSidebar"] {{ background: #0C0E12; border-right: 1px solid #262B35; }}
h1, h2, h3 {{ color: {c['text']}; letter-spacing: .3px; }}
h1 {{ font-family: Georgia, "Times New Roman", serif; font-weight: 600; }}
.cm-eyebrow {{ color: {c['accent']}; text-transform: uppercase; letter-spacing: 3px; font-size: .75rem; }}
.cm-sub {{ color: {c['muted']}; margin-top: -8px; }}
.cm-card {{ background: {c['card']}; border: 1px solid #2A303B; border-radius: 10px; padding: 16px 18px; }}
.cm-card h4 {{ margin: 0 0 6px 0; color: {c['accent']}; font-size: .8rem; letter-spacing: 2px; text-transform: uppercase; }}
.cm-card .v {{ font-size: 1.6rem; font-weight: 600; color: {c['text']}; }}
.cm-badge {{ display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem;
  border: 1px solid {c['accent']}; color: {c['accent']}; margin-right: 6px; }}
.cm-badge.off {{ border-color: {c['off']}; color: {c['off']}; }}
.cm-badge.ok {{ border-color: #6FAF7A; color: #6FAF7A; }}
.cm-badge.err {{ border-color: #C46A5E; color: #C46A5E; }}
.cm-step {{ display:flex; gap:12px; align-items:flex-start; padding: 6px 0; border-left: 2px solid {c['accent']};
  padding-left: 12px; margin-left: 6px; }}
.cm-step .n {{ color: {c['accent']}; font-weight: 600; min-width: 18px; }}
.cm-step .t {{ color: {c['text']}; }}
.cm-step .d {{ color: {c['muted']}; font-size: .8rem; }}
.cm-step .s {{ margin-left:auto; color: {c['muted']}; font-variant-numeric: tabular-nums; font-size: .8rem; }}
.cm-score {{ background:#262B35; border-radius: 4px; height: 6px; overflow:hidden; margin-top:4px; }}
.cm-score > div {{ background: {c['accent']}; height: 6px; }}
.stButton > button, .stDownloadButton > button {{ border: 1px solid {c['accent']}; color: {c['accent']};
  background: transparent; border-radius: 6px; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ background: {c['accent']}; color: {c['bg']}; }}
[data-testid="stMetricValue"] {{ color: {c['text']}; }}
[data-testid="stMetricLabel"] {{ color: {c['muted']}; }}
</style>""", unsafe_allow_html=True)


def page_header(eyebrow, title, subtitle):
    st.markdown(f'<div class="cm-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.markdown(f"# {title}")
    st.markdown(f'<p class="cm-sub">{subtitle}</p>', unsafe_allow_html=True)


def stat_card(label, value):
    st.markdown(f'<div class="cm-card"><h4>{html.escape(label)}</h4><div class="v">{html.escape(str(value))}</div></div>',
                unsafe_allow_html=True)


def render_steps(steps):
    """RAG akışındaki gerçek işlem adımları ve ölçülen süreleri."""
    rows = []
    for i, s in enumerate(steps, start=1):
        sure = f"{s['sure'] * 1000:.0f} ms" if s["sure"] else ""
        rows.append(f'<div class="cm-step"><span class="n">{i}</span><div><div class="t">{html.escape(s["adim"])}</div>'
                    f'<div class="d">{html.escape(s["detay"])}</div></div><span class="s">{sure}</span></div>')
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_sources(result):
    """Getirilen parçalar: dosya adı, gerçek sayfa no, gerçek cosine skoru, atıf durumu."""
    chunks = result.get("chunks") or []
    if not chunks:
        return
    if result.get("invalid_citations"):
        st.warning("Model, getirilmeyen belge numaralarına atıf yaptı: "
                   + ", ".join(f"[{n}]" for n in result["invalid_citations"]) + " — bu atıflar geçersizdir.")
    st.caption("Getirilen doküman parçaları · Skor = Qdrant cosine benzerliği (cevabın doğruluk olasılığı değildir)")
    for i, ch in enumerate(chunks, start=1):
        cited = i in result.get("cited", [])
        label = f"[{i}] {ch['source']} — s. {ch['page']} · skor {ch['score']:.3f}" + ("  · atıf yapıldı" if cited else "")
        with st.expander(label):
            pct = max(0, min(100, ch["score"] * 100))
            st.markdown(f'<div class="cm-score"><div style="width:{pct:.0f}%"></div></div>', unsafe_allow_html=True)
            st.write(ch["text"])
