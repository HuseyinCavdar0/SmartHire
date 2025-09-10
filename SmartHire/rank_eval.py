# rank_eval.py
# Sıralama + Precision@K + MRR 

import os, re, argparse
from typing import List, Tuple, Dict, Set

import fitz  # PyMuPDF
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

import qa_scoring  # <-- yeni 
import report  # <-- en yeni


# ---------- PDF/TXT okuma ----------
def extract_text_from_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    return "\n".join(page.get_text() for page in doc)

def extract_text_from_file(path: str) -> str:
    if path.lower().endswith(".pdf"):
        return extract_text_from_pdf(path)
    elif path.lower().endswith(".txt"):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    else:
        raise ValueError(f"Sadece PDF/TXT destekleniyor: {path}")

# ---------- basit temizlik ----------
def basic_clean(t: str) -> str:
    t = t.replace("\x00", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()

# ---------- model & embedding ----------
def load_model(name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"):
    return SentenceTransformer(name)

def embed_texts(model, texts: List[str]) -> np.ndarray:
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

# ---------- sıralama ---------- (vektörler burada kullanımda)
def rank_cvs_against_job(job_text: str, cv_texts: List[Tuple[str, str]], model_name: str) -> List[Dict]:
    model = load_model(model_name)
    job_vec = embed_texts(model, [job_text])                       # (1, d)
    cv_vecs = embed_texts(model, [t for _, t in cv_texts])        # (N, d)
    sims = cosine_similarity(job_vec, cv_vecs)[0]
    rows = [{"cv_file": os.path.basename(p), "similarity": float(s)}
            for (p, _), s in zip(cv_texts, sims)]
    rows.sort(key=lambda r: r["similarity"], reverse=True)
    return rows

#         metriklerimiz 
def precision_at_k(sorted_rows: List[Dict], relevant: Set[str], k: int) -> float:
    k = min(k, len(sorted_rows))
    if k == 0: return 0.0
    hits = sum(1 for r in sorted_rows[:k] if r["cv_file"] in relevant)
    return hits / k

def mrr(sorted_rows: List[Dict], relevant: Set[str]) -> float:
    for idx, r in enumerate(sorted_rows, start=1):
        if r["cv_file"] in relevant:
            return 1.0 / idx
    return 0.0

# girişleri yükle ve metin çıkar
def load_inputs(job_path: str, cvs_dir: str) -> tuple[str, List[Tuple[str, str]]]:
    if not os.path.exists(job_path):
        raise FileNotFoundError(f"İlan dosyası bulunamadı: {job_path}")
    if not os.path.isdir(cvs_dir):
        raise NotADirectoryError(f"CV klasörü bulunamadı: {cvs_dir}")

    job_text = basic_clean(extract_text_from_file(job_path))
    cv_paths = [os.path.join(cvs_dir, f) for f in os.listdir(cvs_dir)
                if f.lower().endswith((".pdf", ".txt"))]
    if not cv_paths:
        raise FileNotFoundError("CV klasöründe .pdf veya .txt yok.")

    cv_texts: List[Tuple[str, str]] = []
    for p in cv_paths:
        try:
            cv_texts.append((p, basic_clean(extract_text_from_file(p))))
        except Exception as e:
            print(f"[Uyarı] {os.path.basename(p)} okunamadı ({e}). Atlandı.")
    return job_text, cv_texts

#  relevant.txt okuma 
def load_relevant_set(file_path: str, cvs_dir: str) -> Set[str]:
    names: Set[str] = set()
    if not os.path.exists(file_path):
        print(f"[Uyarı] {file_path} bulunamadı. Metrikler hesaplanmayacak.")
        return names

    with open(file_path, "r", encoding="utf-8") as f:
        raw = f.read()
    # virgülle veya satır satır 
    tokens = [x.strip() for x in raw.replace("\n", ",").split(",") if x.strip()]
    names |= set(tokens)

    # Sadece klasörde gerçek olan dosyalar kalsın
    existing = {f for f in os.listdir(cvs_dir) if f.lower().endswith((".pdf", ".txt"))}
    unknown = [n for n in names if n not in existing]
    if unknown:
        print(f"[Uyarı] Şu isimler cvs/ içinde bulunamadı ve dikkate alınmadı: {', '.join(unknown)}")

    return {n for n in names if n in existing}

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="İlan-CV benzerlik skoru (embedding + cosine) +Sıralama + Precision@K + MRR (relevant.txt)")
    ap.add_argument("--job", default="ilan.pdf", help="İş ilanı (PDF/TXT)")
    ap.add_argument("--cvs_dir", default="./cvs", help="CV klasörü (PDF/TXT)")
    ap.add_argument("--relevant_file", default="relevant.txt", help="Gerçek uygun CV listesi dosyası")
    ap.add_argument("--ks", default="1,3,5,10", help="Precision@K için K değerleri (virgülle)")
    ap.add_argument("--k_show", type=int, default=5, help="Ekranda gösterilecek Top-K")
    ap.add_argument("--model", default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
                    help="Sentence-Transformers model adı")
    ap.add_argument("--out_csv", default="ranked.csv", help="Sıralı CSV çıkışı")
    #q&a
    ap.add_argument("--qa", action="store_true", help="Q&A puanlama modülünü çalıştır")
    ap.add_argument("--qa_init", action="store_true", help="Boş answers.csv şablonu oluştur ve çık")
    ap.add_argument("--qa_answers", default="answers.csv", help="Aday yanıtları dosyası")
    ap.add_argument("--qa_k_show", type=int, default=5, help="Q&A tabloda gösterilecek Top-K")
    ap.add_argument("--qa_out", default="qa_scores.csv", help="Q&A skor çıktısı (CSV)")
    #rapor
    ap.add_argument("--report", action="store_true", help="raporlamayı çalıştır")
    ap.add_argument("--report_w_sim", type=float, default=0.5, help="similarity ağırlığı")
    ap.add_argument("--report_w_qa", type=float, default=0.5, help="Q&A ağırlığı")
    ap.add_argument("--report_topk", type=int, default=5, help="Top-K kısa liste")
    ap.add_argument("--report_threshold", type=float, default=None, help="final_score eşiği (örn. 0.55)")
    ap.add_argument("--report_xlsx", default="report.xlsx", help="Excel rapor adı")
    ap.add_argument("--report_png", default="topk.png", help="Top-K grafiği")


    args = ap.parse_args()

    job_text, cv_texts = load_inputs(args.job, args.cvs_dir)
    rows = rank_cvs_against_job(job_text, cv_texts, args.model)


    # Q&A — modül çağrısı 
    if args.qa:
        # answers.csv şablonu üretmek istersen:
        if args.qa_init:
            qa_scoring.run_qa_scoring(
                job_path=args.job,
                cvs_dir=args.cvs_dir,
                answers_path=args.qa_answers,
                init_answers=True, #
                k_show=args.qa_k_show,
                qa_out_path=args.qa_out
            )
            return  # şablon üretip çık

        # normal Q&A puanlama akışı:
        qa_df, _questions = qa_scoring.run_qa_scoring(
            job_path=args.job,
            cvs_dir=args.cvs_dir,
            answers_path=args.qa_answers,
            init_answers=False, #
            k_show=args.qa_k_show,
            qa_out_path=args.qa_out
        )

        # İstersek Q&A ortalama skoru ile benzerlik sıralamasını tek tabloda birleştiri
        try:
            ranked_df = pd.DataFrame(rows)
            merged = ranked_df.merge(qa_df[["cv_file","avg"]], on="cv_file", how="left")

            merged["final_score"] = 0.5 * merged["similarity"] + 0.5 * (merged["avg"] / 10.0)

            # final_score’a göre sırala
            merged = merged.sort_values("final_score", ascending=False)

            merged.to_csv("ranked_plus_qa.csv", index=False, encoding="utf-8")
            print("[CSV] Kaydedildi: ranked_plus_qa.csv (similarity + qa avg + final_score)")
        
        except Exception as e:
            print(f"[Uyarı] Q&A skorları birleştirilemedi: {e}")


    # raporlama 
    if args.report:
        qa_file = args.qa_out if getattr(args, "qa", False) else None
        try:
            report.run_report(
                ranked_csv=args.out_csv,
                qa_csv=qa_file,
                w_sim=args.report_w_sim,
                w_qa=args.report_w_qa,
                top_k=args.report_topk,
                threshold=args.report_threshold,
                out_xlsx=args.report_xlsx,
                out_png=args.report_png,
            )
        except Exception as e:
            print(f"[Uyarı] Raporlama çalıştırılamadı: {e}")


    # Top-K göster
    topn = rows[:min(args.k_show, len(rows))]
    print("\n=== Top-{} (İlan–CV Benzerlik) ===".format(len(topn)))
    for i, r in enumerate(topn, 1):
        print(f"{i:>2}. {r['cv_file']:30s} sim={r['similarity']:.4f}")

    # relevant.txt -> set
    relevant = load_relevant_set(args.relevant_file, args.cvs_dir)

    #  metrikler için
    if relevant:
        ks = [int(k.strip()) for k in args.ks.split(",") if k.strip().isdigit()]
        print("\n=== Metrikler ===")
        for k in ks:
            print(f"Precision@{k}: {precision_at_k(rows, relevant, k):.4f}")
        print(f"MRR: {mrr(rows, relevant):.4f}")
    else:
        print("\n[Not] relevant.txt boş veya eşleşen dosya adı yok. Metrikler atlandı.")

    # CSV’ye kaydet (tüm sıra)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"\n[CSV] Kaydedildi: {args.out_csv}")

if __name__ == "__main__":
    main()

# KOMUTLAR
#python rank_eval.py --job ilan.pdf --cvs_dir ./cvs --relevant_file relevant.txt --k_show 5 --ks "1,3,5" --out_csv ranked.csv
#python rank_eval.py --job ilan.pdf --cvs_dir . --qa --qa_init --qa_answers answers.csv
#python rank_eval.py --job ilan.pdf --cvs_dir ./cvs --relevant_file relevant.txt --qa --qa_answers answers.csv --qa_k_show 10 --qa_out qa_scores.csv
