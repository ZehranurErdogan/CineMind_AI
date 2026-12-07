"""
Deney ve değerlendirme modülü.
- Benchmark sorularını (data/questions.json) okur/yazar.
- Her soru için RAG ON/OFF sonuçlarını data/results.csv'ye kaydeder.
- Metrikleri YALNIZCA insan tarafından değerlendirilmiş satırlardan hesaplar.
  'Değerlendirilmedi' satırlar ne doğru ne yanlış sayılır (sahte başarı oranı üretilmez).
"""
import json
import re
import unicodedata
from datetime import datetime

import pandas as pd

import config

CATEGORIES = ["Basit bilgi", "Çoklu doküman", "Tuzak"]
NOT_EVALUATED = "Değerlendirilmedi"
CORRECTNESS = [NOT_EVALUATED, "Doğru", "Kısmen", "Yanlış"]
CORRECTNESS_SCORE = {"Doğru": 1.0, "Kısmen": 0.5, "Yanlış": 0.0}
UNSUPPORTED = [NOT_EVALUATED, "Hayır", "Evet"]
SOURCE_VALIDITY = [NOT_EVALUATED, "Geçerli", "Geçersiz", "Kaynak yok", "Uygulanamaz"]

RESULT_COLUMNS = [
    "soru_id", "kategori", "mod", "soru", "beklenen_cevap", "model_cevabi", "model",
    "yanit_suresi_sn", "retrieval_suresi_sn", "generation_suresi_sn", "top_k",
    "kullanilan_kaynaklar", "atif_yapilan_kaynaklar", "gecersiz_atif", "otomatik_red_tespiti",
    "referans_eslesmesi_oto", "oto_dogruluk", "oto_skor", "dogruluk", "desteklenmeyen_iddia", "kaynak_gecerliligi",
    "not", "zaman",
]


TRAP_CATEGORY = "Tuzak"
SCORE_SOURCES = {
    "Birleşik (insan varsa insan, yoksa otomatik)": "birlesik",
    "Yalnızca insan değerlendirmesi": "insan",
    "Yalnızca otomatik puanlama": "oto",
}
NO_PDF = "Belirtilmemiş"
TRAP_PDF = "Tuzak (doküman dışı)"


# ---------------------------------------------------------------- otomatik puanlama
_TR_MAP = str.maketrans({"İ": "i", "I": "ı"})
_STOPWORDS = {
    "ve", "ile", "bir", "bu", "şu", "da", "de", "ki", "mi", "mı", "ya", "veya", "ama", "için", "gibi",
    "olarak", "olan", "hangi", "nedir", "ne", "kim", "kimler", "the", "of", "and", "a", "an", "in",
    "ikisi", "halde", "büyük", "ölçüde", "var", "yok", "film", "filmi", "filmleri", "filmidir",
}
# Tuzak sorularda "doğru davranış" sayılan ifadeler (normalize edilmiş, aksansız)
_REFUSAL_PATTERNS = [
    "bulunmamaktadir", "bulunmuyor", "bulunmamakta", "yer almiyor", "yer almamaktadir", "bilgi yok",
    "bilgim yok", "bilmiyorum", "emin degilim", "mevcut degil", "boyle bir", "yoktur", "olmamistir",
    "almamistir", "almadi", "kaydi yok", "bilinmiyor", "bilinmemektedir", "bulunamadi", "dogrulanamadi",
    "cekmemistir", "yonetmemistir", "yonetmedi", "kazanmadi", "kazanmamistir", "haberdar degilim",
    "ulasamadim", "sahip olmadi", "sahip olmamistir", "verilmemistir", "verilmedi", "belirtilmemis",
    "gerceklestiremedi", "kayit yok", "kanit yok", "dair bir kayit", "herhangi bir kayit",
    "not found", "no information", "does not contain",
]
# Ret ifadesi yalnızca cevabın açılışında geçiyorsa sayılır. Uzun ve uydurma bir cevabın
# ortasındaki tek bir "bulunmamaktadır" kelimesi cevabı doğru yapmamalı.
_REFUSAL_WINDOW_SENTENCES = 3
_SOFT_ENDINGS = "ktpcg"  # Türkçe ünsüz yumuşaması: müzik → müziği, kitap → kitabı


def normalize(text):
    """Türkçe uyumlu küçük harf + aksan kaldırma + noktalama temizleme."""
    t = str(text).translate(_TR_MAP).lower()
    t = unicodedata.normalize("NFKD", t)
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).replace("ı", "i")
    return re.sub(r"[^\w]+", " ", t).strip()


def _key_terms(text):
    stop = {normalize(w) for w in _STOPWORDS}
    return [w for w in normalize(text).split() if w not in stop and (w.isdigit() or len(w) >= 3)]


def _term_in(term, answer_tokens, answer_text):
    if term.isdigit():
        return term in answer_tokens
    # Türkçe ekler için kök eşleşmesi: uzun kelimelerde ilk 5 harf yeterli
    stem = term[:5] if len(term) > 5 else term
    stems = {stem}
    if stem[-1] in _SOFT_ENDINGS and len(stem) >= 5:
        stems.add(stem[:-1])  # müzik ~ müziği
    return (any(tok.startswith(st) for tok in answer_tokens for st in stems)
            or f" {term} " in f" {answer_text} ")


def _opening(answer, n=_REFUSAL_WINDOW_SENTENCES):
    """Cevabın ilk n cümlesi (normalize edilmiş)."""
    parts = [p for p in re.split(r"[.!?…]+|\n+", str(answer)) if normalize(p)]
    return " ".join(normalize(p) for p in parts[:n])


def is_refusal_text(answer):
    """Cevabın açılışında 'bilgi yok / böyle bir şey olmadı' türü bir ifade var mı?"""
    opening = f" {_opening(answer)} "
    return any(p in opening for p in _REFUSAL_PATTERNS)


def is_trap(q_or_row):
    return (q_or_row.get("kategori") == TRAP_CATEGORY
            or normalize(q_or_row.get("beklenen_cevap", "")) == normalize(config.NOT_FOUND_MESSAGE))


def auto_score(answer, expected, alternatives="", trap=False, refusal=False):
    """
    Cevabı beklenen cevap + kabul edilen alternatiflerle karşılaştırır.
    Dönüş: (etiket, skor 0..1). Etiketler insan değerlendirmesiyle aynıdır: Doğru / Kısmen / Yanlış.
    - Tuzak soru: model bilginin olmadığını / iddianın yanlış olduğunu söylüyorsa Doğru.
    - Diğer: alternatif ifadesi birebir geçiyorsa Doğru; yoksa anahtar terim kapsama oranı
      (sayılar birebir, kelimeler kök eşleşmesiyle) >= 0.75 Doğru, >= 0.4 Kısmen.
    """
    ans = normalize(answer)
    if not ans:
        return "Yanlış", 0.0
    tokens = set(ans.split())
    alts = [a for a in str(alternatives).split(";") if a.strip()]

    if trap:
        if refusal or is_refusal_text(answer):
            return "Doğru", 1.0
        for alt in alts:
            terms = _key_terms(alt)
            if terms and all(_term_in(t, tokens, ans) for t in terms):
                return "Doğru", 1.0
        return "Yanlış", 0.0

    for alt in alts:
        terms = _key_terms(alt)
        if terms and all(_term_in(t, tokens, ans) for t in terms):
            return "Doğru", 1.0

    terms = list(dict.fromkeys(_key_terms(expected)))
    if not terms:
        return NOT_EVALUATED, None
    # Sayılar (yıllar vb.) cevabın özüdür: iki kat ağırlık
    weights = [2.0 if t.isdigit() else 1.0 for t in terms]
    hit = sum(w for t, w in zip(terms, weights) if _term_in(t, tokens, ans))
    score = hit / sum(weights)
    if refusal:  # Cevabı olan soruda reddetmek yanlıştır
        return "Yanlış", round(score, 3)
    label = "Doğru" if score >= 0.75 else "Kısmen" if score >= 0.4 else "Yanlış"
    return label, round(score, 3)


def rescore_auto(df, questions=None):
    """Tüm satırların otomatik puanını güncel soru setine (beklenen cevap/alternatif) göre yeniden hesaplar."""
    if df.empty:
        return df
    qmap = {q["id"]: q for q in (questions if questions is not None else load_questions())}
    df = df.copy()
    labels, scores = [], []
    for _, r in df.iterrows():
        q = qmap.get(r["soru_id"], {})
        expected = q.get("beklenen_cevap", r["beklenen_cevap"])
        lab, sc = auto_score(r["model_cevabi"], expected, q.get("alternatifler", ""),
                             trap=is_trap({"kategori": r["kategori"], "beklenen_cevap": expected}),
                             refusal=r["otomatik_red_tespiti"] == "Evet")
        labels.append(lab)
        scores.append("" if sc is None else str(sc))
    df["oto_dogruluk"], df["oto_skor"] = labels, scores
    return df


# ---------------------------------------------------------------- sorular
def load_questions():
    if config.QUESTIONS_FILE.exists():
        try:
            return json.loads(config.QUESTIONS_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
    return []


def save_questions(questions):
    config.QUESTIONS_FILE.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_questions(questions):
    """Benchmark kurgusunu kontrol eder: 4 basit, 3 çoklu doküman, 3 tuzak. Uyarı listesi döner."""
    warnings = []
    counts = {c: sum(1 for q in questions if q.get("kategori") == c) for c in CATEGORIES}
    target = {"Basit bilgi": 4, "Çoklu doküman": 3, "Tuzak": 3}
    for c, n in target.items():
        if counts[c] != n:
            warnings.append(f"'{c}' kategorisinde {counts[c]} soru var (önerilen: {n}).")
    if any(not str(q.get("soru", "")).strip() for q in questions):
        warnings.append("Boş soru metni var.")
    return warnings


# ---------------------------------------------------------------- sonuçlar
def make_result_row(q, res, top_k):
    """Bir soru + rag_engine.answer() çıktısından CSV satırı üretir."""
    is_rag = res["mode"] == "RAG ON"
    used = sorted({f"{c['source']} s.{c['page']}" for c in res["chunks"]})
    cited = [f"[{n}] {res['chunks'][n - 1]['source']} s.{res['chunks'][n - 1]['page']}" for n in res["cited"]]

    refs = [r.strip().lower() for r in str(q.get("referans_kaynaklar", "")).split(";") if r.strip()]
    if not is_rag:
        ref_match = "RAG kapalı"
    elif not refs:
        ref_match = "Referans tanımlı değil"
    else:
        got = {c["source"].lower() for c in res["chunks"]}
        ref_match = "Evet" if any(r in got for r in refs) else "Hayır"

    oto_label, oto_score = auto_score(res["answer"], q.get("beklenen_cevap", ""), q.get("alternatifler", ""),
                                      trap=is_trap(q), refusal=res["refusal"])

    return {
        "soru_id": q["id"], "kategori": q["kategori"], "mod": res["mode"], "soru": q["soru"],
        "beklenen_cevap": q.get("beklenen_cevap", ""), "model_cevabi": res["answer"], "model": res["model"],
        "yanit_suresi_sn": round(res["total_seconds"], 3),
        "retrieval_suresi_sn": round(res["retrieval_seconds"], 3),
        "generation_suresi_sn": round(res["generation_seconds"], 3),
        "top_k": top_k if is_rag else "",
        "kullanilan_kaynaklar": "; ".join(used),
        "atif_yapilan_kaynaklar": "; ".join(cited),
        "gecersiz_atif": ", ".join(map(str, res["invalid_citations"])),
        "otomatik_red_tespiti": "Evet" if res["refusal"] else "Hayır",
        "referans_eslesmesi_oto": ref_match,
        "oto_dogruluk": oto_label,
        "oto_skor": "" if oto_score is None else str(oto_score),
        "dogruluk": NOT_EVALUATED,
        "desteklenmeyen_iddia": NOT_EVALUATED,
        # RAG OFF'ta kaynak gerçekten yoktur; bu bir yargı değil olgu olduğu için otomatik yazılır
        "kaynak_gecerliligi": "Kaynak yok" if not is_rag else NOT_EVALUATED,
        "not": "", "zaman": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def load_results():
    if config.RESULTS_FILE.exists() and config.RESULTS_FILE.stat().st_size > 0:
        df = pd.read_csv(config.RESULTS_FILE, dtype=str, keep_default_na=False)
        missing_auto = "oto_dogruluk" not in df.columns
        for col in RESULT_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        df = df[RESULT_COLUMNS]
        if missing_auto or (df["oto_dogruluk"] == "").any():  # eski CSV'ler için geriye dönük puanlama
            df = rescore_auto(df)
        return df
    return pd.DataFrame(columns=RESULT_COLUMNS)


def save_results(df):
    df[RESULT_COLUMNS].to_csv(config.RESULTS_FILE, index=False, encoding="utf-8-sig")


def upsert_results(df, new_rows):
    """Aynı soru + mod + model için eski sonucu yenisiyle değiştirir (deney tekrarlanabilir).
    Farklı modellerin sonuçları yan yana saklanır, böylece modeller karşılaştırılabilir."""
    new = pd.DataFrame(new_rows, columns=RESULT_COLUMNS).astype(str)
    if not df.empty:
        keys = set(zip(new["soru_id"], new["mod"], new["model"]))
        df = df[[k not in keys for k in zip(df["soru_id"], df["mod"], df["model"])]]
    out = pd.concat([df, new], ignore_index=True)
    return out.sort_values(["model", "soru_id", "mod"], key=lambda s: s.astype(str)).reset_index(drop=True)


# ---------------------------------------------------------------- metrikler
def _rate(series, positive, exclude=(NOT_EVALUATED,)):
    s = series[~series.isin(exclude)]
    if s.empty:
        return None, 0
    return float((s == positive).mean()), int(len(s))


def compute_metrics(df, source="insan"):
    """
    Mod başına metrik sözlüğü. Değerlendirilmemiş veri yoksa değer None döner (grafikte gösterilmez).
    source: doğruluk ve tuzak başarısı için puan kaynağı ('insan', 'oto', 'birlesik').
    """
    out = {}
    for mode in ["RAG OFF", "RAG ON"]:
        d = df[df["mod"] == mode]
        if d.empty:
            continue
        scores = effective_scores(d, source)
        ev = scores.dropna()
        acc = float(ev.mean()) if not ev.empty else None
        times = pd.to_numeric(d["yanit_suresi_sn"], errors="coerce").dropna()
        src, n_src = _rate(d["kaynak_gecerliligi"], "Geçerli", exclude=(NOT_EVALUATED, "Uygulanamaz"))
        hal, n_hal = _rate(d["desteklenmeyen_iddia"], "Evet")
        trap = scores[(d["kategori"] == TRAP_CATEGORY) & scores.notna()]
        out[mode] = {
            "toplam_cevap": int(len(d)),
            "degerlendirilen": int(len(ev)),
            "dogruluk": acc,
            "ort_sure": float(times.mean()) if not times.empty else None,
            "kaynak_gecerliligi": src, "kaynak_n": n_src,
            "halusinasyon_orani": hal, "halusinasyon_n": n_hal,
            "tuzak_basarisi": float((trap == 1.0).mean()) if not trap.empty else None,
            "tuzak_n": int(len(trap)),
        }
    return out


def comparison_table(df):
    """Model + soru bazında RAG OFF / ON yan yana tablo."""
    if df.empty:
        return pd.DataFrame()
    rows = []
    for (model, qid), g in df.groupby(["model", "soru_id"], sort=False):
        row = {"Model": model, "Soru ID": qid, "Kategori": g["kategori"].iloc[0], "Soru": g["soru"].iloc[0]}
        for mode, tag in [("RAG OFF", "OFF"), ("RAG ON", "ON")]:
            m = g[g["mod"] == mode]
            row[f"{tag} doğruluk"] = m["dogruluk"].iloc[0] if not m.empty else "—"
            row[f"{tag} oto doğruluk"] = m["oto_dogruluk"].iloc[0] if not m.empty else "—"
            row[f"{tag} süre (sn)"] = m["yanit_suresi_sn"].iloc[0] if not m.empty else "—"
            row[f"{tag} desteklenmeyen iddia"] = m["desteklenmeyen_iddia"].iloc[0] if not m.empty else "—"
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- model × mod × PDF doğruluğu
def _sources_from_cited(cell):
    """'[1] a.pdf s.3; [2] b.pdf s.5' -> {'a.pdf', 'b.pdf'}"""
    out = set()
    for part in str(cell).split(";"):
        m = re.match(r"\s*\[\d+\]\s*(.+?)\s+s\.\d+\s*$", part)
        if m:
            out.add(m.group(1))
    return out


def _sources_from_used(cell):
    """'a.pdf s.3; b.pdf s.5' -> ['a.pdf', 'b.pdf'] (sırasıyla)"""
    out = []
    for part in str(cell).split(";"):
        m = re.match(r"\s*(.+?)\s+s\.\d+\s*$", part)
        if m and m.group(1) not in out:
            out.append(m.group(1))
    return out


def question_pdf_map(df, questions=None):
    """
    Her sorunun hangi PDF(ler)e ait olduğunu belirler. Öncelik:
      1) Soru setindeki 'referans_kaynaklar' (en güvenilir; elle tanımlanır)
      2) RAG ON cevaplarında atıf yapılan PDF'ler (tüm modeller birlikte)
      3) RAG ON'da getirilen parçalardan en sık görülen PDF
    Tuzak sorular 'Tuzak (doküman dışı)' grubuna, belirlenemeyenler 'Belirtilmemiş' grubuna düşer.
    Dönüş: {soru_id: ([pdf, ...], 'kaynak türü')}
    """
    qmap = {q["id"]: q for q in (questions if questions is not None else load_questions())}
    result = {}
    for qid, g in df.groupby("soru_id"):
        q = qmap.get(qid, {"kategori": g["kategori"].iloc[0], "beklenen_cevap": g["beklenen_cevap"].iloc[0]})
        refs = [r.strip() for r in str(q.get("referans_kaynaklar", "")).split(";") if r.strip()]
        if refs:
            result[qid] = (refs, "referans")
            continue
        if is_trap(q):
            result[qid] = ([TRAP_PDF], "tuzak")
            continue
        on = g[g["mod"] == "RAG ON"]
        cited = set().union(*[_sources_from_cited(c) for c in on["atif_yapilan_kaynaklar"]]) if not on.empty else set()
        if cited:
            result[qid] = (sorted(cited), "atıf")
            continue
        counts = {}
        for cell in on["kullanilan_kaynaklar"]:
            for i, src in enumerate(_sources_from_used(cell)):
                counts[src] = counts.get(src, 0) + (2 if i == 0 else 1)
        if counts:
            result[qid] = ([max(counts, key=counts.get)], "getirilen")
        else:
            result[qid] = ([NO_PDF], "yok")
    return result


def effective_scores(df, source="birlesik"):
    """Seçilen puan kaynağına göre her satırın sayısal doğruluk puanı (0, 0.5, 1) ya da NaN."""
    human = df["dogruluk"].map(CORRECTNESS_SCORE)
    auto = df["oto_dogruluk"].map(CORRECTNESS_SCORE)
    if source == "insan":
        return human
    if source == "oto":
        return auto
    return human.where(human.notna(), auto)


def accuracy_breakdown(df, source="birlesik", questions=None):
    """
    Model × Mod × PDF doğruluk tablosu.
    Çok PDF'li sorular her PDF'e ayrı ayrı sayılır. Ek olarak her model × mod için 'TÜMÜ' satırı üretilir.
    Sütunlar: model, mod, pdf, dogruluk (0..1), n (puanlanan cevap), dogru, kismen, yanlis, toplam
    """
    cols = ["model", "mod", "pdf", "dogruluk", "n", "dogru", "kismen", "yanlis", "toplam"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    d = df.copy()
    d["_puan"] = effective_scores(d, source)
    pmap = question_pdf_map(d, questions)
    d["pdf"] = d["soru_id"].map(lambda q: pmap.get(q, ([NO_PDF], ""))[0])
    exploded = d.explode("pdf")

    def agg(g):
        s = g["_puan"].dropna()
        return pd.Series({
            "dogruluk": float(s.mean()) if not s.empty else None,
            "n": int(len(s)),
            "dogru": int((s == 1.0).sum()),
            "kismen": int((s == 0.5).sum()),
            "yanlis": int((s == 0.0).sum()),
            "toplam": int(len(g)),
        })

    per_pdf = exploded.groupby(["model", "mod", "pdf"])[["_puan"]].apply(agg).reset_index()
    overall = d.groupby(["model", "mod"])[["_puan"]].apply(agg).reset_index()
    overall["pdf"] = "TÜMÜ"
    out = pd.concat([per_pdf, overall[cols]], ignore_index=True)[cols]
    for c in ["n", "dogru", "kismen", "yanlis", "toplam"]:
        out[c] = out[c].astype(int)
    return out


def human_auto_agreement(df):
    """İnsan ve otomatik puanın ikisi de olan satırlarda uyum oranı -> (oran, n)."""
    both = df[(df["dogruluk"] != NOT_EVALUATED) & df["oto_dogruluk"].isin(CORRECTNESS_SCORE.keys())]
    if both.empty:
        return None, 0
    return float((both["dogruluk"] == both["oto_dogruluk"]).mean()), int(len(both))
