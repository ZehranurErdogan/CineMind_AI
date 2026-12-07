"""
Komut satırından deney çalıştırma (Streamlit arayüzü olmadan).

Kullanım (sanal ortam açıkken, proje klasöründe):
    python run_experiment.py                         # kurulu tüm sohbet modelleri, tüm sorular, iki mod
    python run_experiment.py --models qwen2.5:3b gemma3:4b
    python run_experiment.py --questions Q01 Q08 --modes "RAG ON"

Sonuçlar arayüzdeki deneyle aynı biçimde data/results.csv'ye yazılır (aynı soru + mod + model
için eski sonuç yenisiyle değiştirilir). Uygulama açıkken Qdrant veritabanı kilitli olduğundan
betik veritabanının geçici bir kopyasıyla çalışır (yalnızca okuma yapar).
"""
import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import config
from modules import evaluator as ev
from modules import llm, rag_engine
from modules.vector_store import StoreError, VectorStore

MODES = ["RAG OFF", "RAG ON"]


def open_store():
    """Qdrant'ı açar; başka bir süreç (ör. açık uygulama) kilitlediyse geçici kopyasını açar."""
    try:
        return VectorStore(), None
    except StoreError:
        tmp = Path(tempfile.mkdtemp(prefix="cinemind_qdrant_"))
        copy = tmp / "qdrant"
        shutil.copytree(config.QDRANT_DIR, copy, ignore=shutil.ignore_patterns(".lock"))
        print(f"Qdrant kilitli (uygulama açık olabilir); geçici kopya kullanılıyor: {copy}")
        return VectorStore(path=copy), tmp


def chat_models(installed):
    return [m for m in installed if "embed" not in m and "bge" not in m]


def main():
    ap = argparse.ArgumentParser(description="CineMind AI benchmark deneyi")
    ap.add_argument("--models", nargs="+", help="Dil modelleri (varsayılan: kurulu tüm sohbet modelleri)")
    ap.add_argument("--questions", nargs="+", help="Soru ID'leri (varsayılan: tümü)")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    ap.add_argument("--top-k", type=int, default=config.TOP_K)
    ap.add_argument("--embed-model", default=config.EMBED_MODEL)
    args = ap.parse_args()

    ok, installed, err = llm.check_status()
    if not ok:
        sys.exit(err)
    models = args.models or chat_models(installed)
    needed = models + ([args.embed_model] if "RAG ON" in args.modes else [])
    missing = [m for m in needed if not llm.model_available(m, installed)]
    if missing:
        sys.exit("Eksik model: " + ", ".join(missing) + " → ollama pull " + " ".join(missing))

    questions = ev.load_questions()
    if args.questions:
        questions = [q for q in questions if q["id"] in set(args.questions)]
    if not questions:
        sys.exit("Çalıştırılacak soru yok (data/questions.json).")

    store, tmp = open_store() if "RAG ON" in args.modes else (None, None)
    if store is not None and store.count(args.embed_model) == 0:
        sys.exit("Vektör veritabanı boş: önce uygulamada dokümanları indeksleyin.")

    todo = [(m, q, mode) for m in models for q in questions for mode in args.modes]
    print(f"{len(questions)} soru × {len(args.modes)} mod × {len(models)} model = {len(todo)} cevap")
    rows, t0 = [], time.perf_counter()
    try:
        for i, (model, q, mode) in enumerate(todo, start=1):
            res = rag_engine.answer(q["soru"], mode == "RAG ON", store=store, top_k=args.top_k,
                                    model=model, embed_model=args.embed_model)
            row = ev.make_result_row(q, res, args.top_k)
            rows.append(row)
            print(f"[{i:>3}/{len(todo)}] {model:<14} {q['id']} {mode:<7} {res['total_seconds']:5.1f} sn "
                  f"→ oto: {row['oto_dogruluk']}", flush=True)
    finally:
        if rows:  # yarıda kesilse bile tamamlanan cevaplar kaydedilir
            ev.save_results(ev.upsert_results(ev.load_results(), rows))
            print(f"{len(rows)} cevap {config.RESULTS_FILE} dosyasına kaydedildi "
                  f"({time.perf_counter() - t0:.0f} sn).")
        if tmp:
            store.client.close()
            shutil.rmtree(tmp, ignore_errors=True)

    table = ev.accuracy_breakdown(ev.load_results(), "oto", ev.load_questions())
    overall = table[table["pdf"] == "TÜMÜ"].pivot(index="model", columns="mod", values="dogruluk")
    print("\nOtomatik puanla genel doğruluk:")
    print((overall * 100).round(0).to_string())


if __name__ == "__main__":
    main()
