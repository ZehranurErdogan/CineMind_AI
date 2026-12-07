"""Sayfa 4: Deney ve Performans — 10 soruluk benchmark, insan değerlendirmesi, gerçek metrikler, CSV."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from modules import evaluator as ev
from modules import rag_engine
from modules.llm import LLMError
from modules.vector_store import StoreError
from views.common import get_store, ollama_status, page_header, require_ollama, settings, stat_card

QUESTION_COLS = ["id", "kategori", "soru", "beklenen_cevap", "alternatifler", "referans_kaynaklar"]


def _pct(v):
    return "—" if v is None else f"%{v * 100:.0f}"


def _chat_models(current):
    """Ollama'da kurulu sohbet modelleri (embedding modelleri hariç)."""
    _, installed, _ = ollama_status()
    models = [m for m in installed if "embed" not in m and "bge" not in m]
    if current not in models:
        models.insert(0, current)
    return models


def _layout(fig, height=320, yaxis_title=""):
    c = config.COLORS
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), barmode="group",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=c["text"]), legend=dict(orientation="h", y=1.12), yaxis_title=yaxis_title)
    fig.update_yaxes(gridcolor="#2A303B")
    return fig


# ---------------------------------------------------------------- sekmeler
def _tab_questions():
    st.caption("Sorular yüklediğiniz gerçek dokümanlara göre düzenlenmelidir. Önerilen dağılım: "
               "4 basit bilgi, 3 çoklu doküman, 3 tuzak (cevabı dokümanlarda olmayan) soru. "
               "Birden fazla alternatif veya referans dosyayı ';' ile ayırın. Referans kaynaklar: dosya adı (ör. chaplin.pdf).")
    qs = ev.load_questions()
    df = pd.DataFrame(qs, columns=QUESTION_COLS).fillna("").astype(str)
    edited = st.data_editor(
        df, num_rows="dynamic", use_container_width=True, hide_index=True, key="q_editor",
        column_config={
            "id": st.column_config.TextColumn("ID", width="small", required=True),
            "kategori": st.column_config.SelectboxColumn("Kategori", options=ev.CATEGORIES, required=True),
            "soru": st.column_config.TextColumn("Soru", width="large", required=True),
            "beklenen_cevap": st.column_config.TextColumn("Beklenen cevap", width="medium"),
            "alternatifler": st.column_config.TextColumn("Kabul edilen alternatifler"),
            "referans_kaynaklar": st.column_config.TextColumn("Referans kaynaklar"),
        })
    for w in ev.validate_questions(edited.to_dict("records")):
        st.warning(w)
    if st.button("Soru setini kaydet"):
        records = [r for r in edited.fillna("").astype(str).to_dict("records") if r["soru"].strip()]
        ids = [r["id"] for r in records]
        if len(ids) != len(set(ids)):
            st.error("Soru ID'leri benzersiz olmalı.")
        else:
            ev.save_questions(records)
            st.success(f"{len(records)} soru kaydedildi (data/questions.json).")


def _tab_run():
    ss = settings()
    qs = ev.load_questions()
    if not qs:
        st.info("Önce 'Soru seti' sekmesinde soruları kaydedin.")
        return
    models = st.multiselect("Dil modelleri", _chat_models(ss.llm_model), default=[ss.llm_model],
                            help="Birden fazla model seçerseniz aynı soru seti her modelde ayrı ayrı çalıştırılır; "
                                 "sonuçlar 'Model & PDF doğruluğu' sekmesinde karşılaştırılır.")
    selected = st.multiselect("Çalıştırılacak sorular", [q["id"] for q in qs], default=[q["id"] for q in qs])
    modes = st.multiselect("Modlar", ["RAG OFF", "RAG ON"], default=["RAG OFF", "RAG ON"])
    total = len(selected) * len(modes) * len(models)
    st.write(f"**{len(selected)} soru × {len(modes)} mod × {len(models)} model = {total} cevap** · Top-K: {ss.top_k}")
    st.caption("Aynı soru + mod + model yeniden çalıştırılırsa eski sonuç ve değerlendirmesi yenisiyle değiştirilir. "
               "Her cevap otomatik olarak da puanlanır (beklenen cevap ve alternatiflere göre).")

    if st.button("Deneyi başlat", type="primary", disabled=not selected or not modes or not models):
        if not require_ollama(models + ([ss.embed_model] if "RAG ON" in modes else [])):
            return
        store = get_store() if "RAG ON" in modes else None
        if "RAG ON" in modes and store is None:
            return
        todo = [(model, q, m) for model in models for q in qs if q["id"] in selected for m in modes]
        bar = st.progress(0.0)
        rows = []
        for i, (model, q, mode) in enumerate(todo, start=1):
            bar.progress(i / len(todo), text=f"{model} · {q['id']} · {mode} ({i}/{len(todo)})")
            try:
                res = rag_engine.answer(q["soru"], mode == "RAG ON", store=store, top_k=ss.top_k,
                                        model=model, embed_model=ss.embed_model,
                                        temperature=ss.temperature, max_tokens=ss.max_tokens)
            except (LLMError, StoreError) as e:
                st.error(f"{model} · {q['id']} · {mode}: {e}")
                break
            rows.append(ev.make_result_row(q, res, ss.top_k))
        if rows:
            ev.save_results(ev.upsert_results(ev.load_results(), rows))
            st.success(f"{len(rows)} cevap data/results.csv dosyasına kaydedildi. "
                       "Şimdi 'Değerlendirme' sekmesinde cevapları puanlayın.")


def _tab_evaluate():
    df = ev.load_results()
    if df.empty:
        st.info("Henüz deney sonucu yok.")
        return
    st.caption("Her cevabı beklenen cevapla karşılaştırarak puanlayın. 'Değerlendirilmedi' bırakılan alanlar "
               "metriklere dahil edilmez. Otomatik sütunlar (red tespiti, referans eşleşmesi) yalnızca yardımcıdır.")
    n_left = int((df["dogruluk"] == ev.NOT_EVALUATED).sum())
    st.write(f"Değerlendirilmeyi bekleyen: **{n_left} / {len(df)}**")
    editable = {"dogruluk", "desteklenmeyen_iddia", "kaynak_gecerliligi", "not"}
    edited = st.data_editor(
        df, use_container_width=True, hide_index=True, key="eval_editor",
        disabled=[c for c in df.columns if c not in editable],
        column_config={
            "dogruluk": st.column_config.SelectboxColumn("Doğruluk", options=ev.CORRECTNESS, required=True),
            "desteklenmeyen_iddia": st.column_config.SelectboxColumn("Desteklenmeyen iddia", options=ev.UNSUPPORTED,
                                                                     required=True),
            "kaynak_gecerliligi": st.column_config.SelectboxColumn("Kaynak geçerliliği", options=ev.SOURCE_VALIDITY,
                                                                   required=True),
            "model_cevabi": st.column_config.TextColumn("Model cevabı", width="large"),
            "soru": st.column_config.TextColumn("Soru", width="medium"),
            "oto_dogruluk": st.column_config.TextColumn("Oto doğruluk"),
            "oto_skor": st.column_config.TextColumn("Oto skor", help="Beklenen cevaptaki anahtar terim kapsama oranı"),
        })
    c1, c2, c3 = st.columns(3)
    if c1.button("Değerlendirmeleri kaydet", type="primary"):
        ev.save_results(edited.astype(str))
        st.success("Kaydedildi.")
    if c2.button("Otomatik puanları yeniden hesapla",
                 help="Soru setinde beklenen cevap/alternatifleri değiştirdiyseniz otomatik puanları günceller."):
        ev.save_results(ev.rescore_auto(edited.astype(str)))
        st.success("Otomatik puanlar güncellendi.")
        st.rerun()
    if c3.button("Boş doğrulukları otomatik puanla doldur",
                 help="Yalnızca 'Değerlendirilmedi' olan doğruluk hücrelerine otomatik puanı yazar; "
                      "elle verdiğiniz puanlara dokunmaz. Sonra kontrol edip düzeltebilirsiniz."):
        out = edited.astype(str).copy()
        mask = (out["dogruluk"] == ev.NOT_EVALUATED) & out["oto_dogruluk"].isin(ev.CORRECTNESS_SCORE.keys())
        out.loc[mask, "dogruluk"] = out.loc[mask, "oto_dogruluk"]
        ev.save_results(out)
        st.success(f"{int(mask.sum())} hücre dolduruldu.")
        st.rerun()
    with st.expander("Puanlama rehberi"):
        st.markdown(
            "- **Doğruluk:** Beklenen cevap veya kabul edilen alternatiflerle uyuşuyorsa *Doğru*. "
            "Tuzak sorularda doğru davranış, bilginin bulunmadığını söylemektir.\n"
            "- **Desteklenmeyen iddia:** Cevapta kaynaklarla/gerçekle desteklenmeyen uydurma bilgi varsa *Evet* (halüsinasyon).\n"
            "- **Kaynak geçerliliği:** Atıf yapılan parçalar cevabı gerçekten destekliyorsa *Geçerli*. "
            "RAG OFF için otomatik *Kaynak yok*. Doğru şekilde reddedilen tuzak sorularda *Uygulanamaz* seçilebilir.")


def _score_source_picker(key):
    label = st.radio("Doğruluk puan kaynağı", list(ev.SCORE_SOURCES), horizontal=True, key=key,
                     help="Birleşik: insan puanı varsa o, yoksa otomatik puan kullanılır.")
    return ev.SCORE_SOURCES[label]


def _tab_results():
    df = ev.load_results()
    if df.empty:
        st.info("Henüz deney sonucu yok.")
        return
    models = sorted(df["model"].unique())
    c1, c2 = st.columns([1, 2])
    with c1:
        model = st.selectbox("Model", models, key="res_model") if len(models) > 1 else models[0]
        if len(models) == 1:
            st.caption(f"Model: `{model}`")
    with c2:
        source = _score_source_picker("res_source")
    df = df[df["model"] == model]
    m = ev.compute_metrics(df, source)
    off, on = m.get("RAG OFF", {}), m.get("RAG ON", {})

    st.markdown("#### Özet")
    cols = st.columns(4)
    with cols[0]:
        stat_card("Toplam cevap", len(df))
    with cols[1]:
        stat_card("Değerlendirilen", int((df["dogruluk"] != ev.NOT_EVALUATED).sum()))
    with cols[2]:
        stat_card("Ort. süre OFF", "—" if not off.get("ort_sure") else f"{off['ort_sure']:.2f} sn")
    with cols[3]:
        stat_card("Ort. süre ON", "—" if not on.get("ort_sure") else f"{on['ort_sure']:.2f} sn")

    metric_defs = [("Cevap doğruluğu", "dogruluk", "degerlendirilen"),
                   ("Geçerli kaynak", "kaynak_gecerliligi", "kaynak_n"),
                   ("Halüsinasyon oranı", "halusinasyon_orani", "halusinasyon_n"),
                   ("Tuzak soru başarısı", "tuzak_basarisi", "tuzak_n")]
    fig = go.Figure()
    any_value = False
    for mode, color in [("RAG OFF", config.COLORS["off"]), ("RAG ON", config.COLORS["on"])]:
        d = m.get(mode, {})
        xs, ys, texts = [], [], []
        for label, key, nkey in metric_defs:
            v = d.get(key)
            if v is not None:
                any_value = True
                xs.append(label)
                ys.append(v * 100)
                texts.append(f"%{v * 100:.0f} (n={d.get(nkey, 0)})")
        fig.add_bar(name=mode, x=xs, y=ys, text=texts, textposition="outside", marker_color=color)
    st.markdown("#### RAG performans karşılaştırması")
    if any_value:
        fig.update_yaxes(range=[0, 115])
        st.plotly_chart(_layout(fig, yaxis_title="%"), use_container_width=True)
        st.caption("Doğruluk ve tuzak başarısı seçilen puan kaynağından; kaynak geçerliliği ve halüsinasyon "
                   "yalnızca insan değerlendirmesinden hesaplanır. n = puanlanan cevap sayısı.")
    else:
        st.info("Grafik için önce 'Değerlendirme' sekmesinde cevapları puanlayın.")

    # Süre grafiği (ölçülen, değerlendirme gerektirmez)
    t = df.copy()
    t["yanit_suresi_sn"] = pd.to_numeric(t["yanit_suresi_sn"], errors="coerce")
    tf = go.Figure()
    for mode, color in [("RAG OFF", config.COLORS["off"]), ("RAG ON", config.COLORS["on"])]:
        d = t[t["mod"] == mode]
        tf.add_bar(name=mode, x=d["soru_id"], y=d["yanit_suresi_sn"], marker_color=color)
    st.markdown("#### Soru bazında yanıt süresi (ölçülen)")
    st.plotly_chart(_layout(tf, 280, "saniye"), use_container_width=True)

    st.markdown("#### Soru bazında karşılaştırma")
    st.dataframe(ev.comparison_table(df), use_container_width=True, hide_index=True)

    st.download_button("Sonuçları CSV olarak indir", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="cinemind_results.csv", mime="text/csv")


def _tab_model_pdf():
    df = ev.load_results()
    if df.empty:
        st.info("Henüz deney sonucu yok.")
        return
    st.caption("Her modelin, her modda (RAG ON / OFF), her PDF'e ait sorulardaki doğruluk oranı. "
               "Puan: Doğru = 1, Kısmen = 0.5, Yanlış = 0. Soru → PDF eşlemesi önce soru setindeki "
               "'Referans kaynaklar' sütunundan, yoksa RAG ON cevaplarında atıf yapılan PDF'lerden yapılır.")
    source = _score_source_picker("mp_source")
    qs = ev.load_questions()
    table = ev.accuracy_breakdown(df, source, qs)
    if table["n"].sum() == 0:
        st.info("Seçilen puan kaynağında puanlanmış cevap yok.")
        return

    # Genel sıralama: model × mod
    overall = table[table["pdf"] == "TÜMÜ"].copy()
    st.markdown("#### Model bazında genel doğruluk")
    fig = go.Figure()
    for mode, color in [("RAG OFF", config.COLORS["off"]), ("RAG ON", config.COLORS["on"])]:
        d = overall[(overall["mod"] == mode) & overall["dogruluk"].notna()]
        if d.empty:
            continue
        fig.add_bar(name=mode, x=d["model"], y=d["dogruluk"] * 100, marker_color=color,
                    text=[f"%{v * 100:.0f} (n={n})" for v, n in zip(d["dogruluk"], d["n"])], textposition="outside")
    fig.update_yaxes(range=[0, 115])
    st.plotly_chart(_layout(fig, yaxis_title="%"), use_container_width=True)

    best = overall.dropna(subset=["dogruluk"]).sort_values(["dogruluk", "n"], ascending=False)
    if not best.empty:
        b = best.iloc[0]
        cols = st.columns(3)
        with cols[0]:
            stat_card("En iyi model + mod", f"{b['model']} · {b['mod']}")
        with cols[1]:
            stat_card("Doğruluk", _pct(b["dogruluk"]))
        agree, n_agree = ev.human_auto_agreement(df)
        with cols[2]:
            stat_card("İnsan–oto uyumu", "—" if agree is None else f"{_pct(agree)} (n={n_agree})")

    # Isı haritası: satır = model · mod, sütun = PDF
    per_pdf = table[table["pdf"] != "TÜMÜ"].copy()
    per_pdf["satir"] = per_pdf["model"] + " · " + per_pdf["mod"]
    pivot = per_pdf.pivot_table(index="satir", columns="pdf", values="dogruluk", aggfunc="first")
    npivot = per_pdf.pivot_table(index="satir", columns="pdf", values="n", aggfunc="first").reindex_like(pivot)
    if not pivot.empty:
        st.markdown("#### Model × Mod × PDF doğruluk ısı haritası")
        z = (pivot * 100).round(0)
        text = [[("—" if pd.isna(v) else f"%{v:.0f}<br>n={int(n)}") for v, n in zip(zr, nr)]
                for zr, nr in zip(z.values, npivot.fillna(0).values)]
        hm = go.Figure(go.Heatmap(z=z.values, x=list(z.columns), y=list(z.index), text=text,
                                  texttemplate="%{text}", zmin=0, zmax=100,
                                  colorscale=[[0, "#C46A5E"], [0.5, "#3A3F4B"], [1, "#6FAF7A"]],
                                  colorbar=dict(title="%")))
        st.plotly_chart(_layout(hm, height=120 + 45 * len(z.index)), use_container_width=True)

    st.markdown("#### Ayrıntılı tablo")
    show = table.copy()
    show["dogruluk"] = show["dogruluk"].map(_pct)
    show = show.rename(columns={"model": "Model", "mod": "Mod", "pdf": "PDF", "dogruluk": "Doğruluk",
                                "n": "Puanlanan", "dogru": "Doğru", "kismen": "Kısmen", "yanlis": "Yanlış",
                                "toplam": "Toplam cevap"})
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.download_button("Doğruluk tablosunu CSV olarak indir", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name="cinemind_model_pdf_dogruluk.csv", mime="text/csv")

    with st.expander("Soru → PDF eşlemesi"):
        pmap = ev.question_pdf_map(df, qs)
        st.dataframe(pd.DataFrame([{"Soru ID": k, "PDF": "; ".join(v[0]), "Eşleme kaynağı": v[1]}
                                   for k, v in sorted(pmap.items())]), use_container_width=True, hide_index=True)
        st.caption("'atıf' / 'getirilen' eşlemeleri tahminidir. Kesin sonuç için 'Soru seti' sekmesinde "
                   "'Referans kaynaklar' sütununa dosya adlarını (ör. 01_the_kid.pdf) yazın.")


def render():
    page_header("04 — Analiz", "Deney ve Performans Merkezi",
                "Benchmark'ı modeller ve modlar arasında çalıştırın, cevapları değerlendirin ve gerçek sonuçları raporlayın.")
    tabs = st.tabs(["Soru seti", "Deneyi çalıştır", "Değerlendirme", "Sonuçlar", "Model & PDF doğruluğu"])
    with tabs[0]:
        _tab_questions()
    with tabs[1]:
        _tab_run()
    with tabs[2]:
        _tab_evaluate()
    with tabs[3]:
        _tab_results()
    with tabs[4]:
        _tab_model_pdf()
