# qa_scoring.py
# İlan metninden soru üret + answers.csv'den aday yanıtlarını kural tabanlı puanla (RAG/LLM yok)

import os, re, csv
import fitz  # PyMuPDF
import pandas as pd
from typing import List, Dict, Tuple

# PDF/TXT okuma 
def read_text(path: str) -> str:
    if path.lower().endswith(".pdf"):
        doc = fitz.open(path)
        return "\n".join(page.get_text() for page in doc)
    elif path.lower().endswith(".txt"):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    else:
        raise ValueError("Sadece PDF/TXT destekleniyor.")

def clean(t: str) -> str:
    t = t.replace("\x00", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()

# İlandan basit soru ürettim GPT yardımıyla
_BASE_SKILLS = [
    "python","pandas","numpy","scikit-learn","jupyter","sql",
    "git","api","rapor","model","ml","makine öğrenmesi"
]

_QUESTION_TEMPLATES = {
    "python":        "Python ile yaptığın bir projeyi ve sorunu nasıl çözdüğünü kısaca anlat.",
    "pandas":        "pandas ile veri ön işleme akışında tipik adımların neler? Kısaca yaz.",
    "numpy":         "NumPy'yi nerede tercih edersin? Küçük bir örnek ver.",
    "scikit-learn":  "scikit-learn ile kurduğun bir modelin eğitim/validasyon sürecini özetle.",
    "jupyter":       "Jupyter/Colab üzerinde deneyselliği nasıl yönetiyorsun?",
    "sql":           "SQL ile veri çekip özellik oluşturduğun bir senaryoyu anlat.",
    "git":           "Git akışında (branch/PR) nasıl çalışırsın? Kısaca anlat.",
    "api":           "Basit bir API'ye modeli nasıl sararsın? Adım adım yaz.",
    "rapor":         "Model sonuçlarını nasıl raporlarsın? Hangi metrikleri/grafikleri kullanırsın?",
    "ml":            "Bir sınıflandırma projesinde kullandığın metrikler ve nedenleri?"
}

def extract_skills_from_job(job_text: str, max_q: int = 8) -> List[str]:
    jl = job_text.lower()
    hits = [k for k in _BASE_SKILLS if k in jl]
    if not hits:
        hits = ["python","pandas","scikit-learn","sql","git","rapor","ml","numpy"]
    seen, out = set(), []
    for k in hits:
        if k not in seen:
            seen.add(k); out.append(k)
        if len(out) >= max_q:
                             break
    return out

def build_questions(skills: List[str]) -> List[Tuple[str,str]]:
    return [(s, _QUESTION_TEMPLATES.get(s, f"{s} ile ilgili kısa bir deneyimini anlat.")) for s in skills]

#  answers.csv üret/oku 
def write_answers_template(answers_path: str, cv_files: List[str], questions: List[Tuple[str,str]]) -> None:
    headers = ["cv_file"] +     [f"q{i+1}" for i in range(len(questions))]
    with open(answers_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(headers)
        for cv in cv_files:
            w.writerow([cv] + ["" for _ in questions])

def read_answers(answers_path: str) -> List[Dict[str,str]]:
    with open(answers_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

# Puanlama 
def score_answer(ans: str, skill: str) -> float:

    if not ans or not ans.strip():
        return 0.0
    
    a = ans.lower()
    score = 0.0

    # Anahtar kelime eşleşmesi 
    if re.search(rf"\b{re.escape(skill)}s?\b", a):
        score += 5.0
    # Uzunluk kontrolü : 20+ kelime
    if len(a.split()) >= 20:
        score += 2.0
    # Teknik iz : kod veya semboller
    if any(sym in a for sym in ["```", ";", "=", "()", "{}", "[]"]):
        score += 2.0
    #  Problem çözme sinyali 
    if any(k in a for k in ["hata","sorun","issue","bug","çöz","optimize","iyileştir"]):
        score += 1.0
    # Örnek/sayı verme bonusu 
    if any(word in a for word in ["örneğin","mesela","%","adım","örnek"]):
        score += 1.0
    #  İngilizce teknik jargon 
    if any(word in a for word in ["pipeline","dataset","training","accuracy","precision","recall"]):
        score += 1.0
    
    return min(score, 10.0)


def score_candidate(row: Dict[str,str], questions: List[Tuple[str,str]]) -> Dict[str, float]:
    total, scores = 0.0, {}
    for i, (skill, _q) in enumerate(questions, start=1):
        s = score_answer(row.get(f"q{i}", ""), skill)
        scores[f"s{i}"] = s;    total += s
    scores["avg"] = total / max(1, len(questions))
    return scores



def run_qa_scoring(job_path: str,
                   cvs_dir: str,
                   answers_path: str = "answers.csv",
                   init_answers: bool = False,
                   k_show: int = 5,
                   qa_out_path: str = "qa_scores.csv") -> Tuple[pd.DataFrame, List[Tuple[str,str]]]:
    """rank_eval.py tarafından çağrılacak. Şablon üretir veya cevapları puanlar.
       Dönen: (scores_df, questions). Şablon modunda scores_df boş DataFrame döner."""
    job_text = clean(read_text(job_path))
    skills = extract_skills_from_job(job_text, max_q=8)
    questions = build_questions(skills)
    cv_files = [f for f in os.listdir(cvs_dir) if f.lower().endswith((".pdf",".txt"))]

    if init_answers:
        write_answers_template(answers_path, cv_files, questions)
        print(f"[Şablon] Boş answers.csv oluşturuldu: {answers_path}")
        print("\n--- Soru Seti ---")
        for i, (_s, q) in enumerate(questions, start=1):
            print(f"Q{i}: {q}")
        return pd.DataFrame(), questions

    if not os.path.exists(answers_path):
        raise FileNotFoundError(f"{answers_path} bulunamadı. Önce şablon üretin (init_answers=True).")

    answers = read_answers(answers_path)
    rows_out = []
    for row in answers:
        cv = row.get("cv_file","(bilinmiyor)")
        scores = score_candidate(row, questions)
        rows_out.append({"cv_file": cv, **scores})

    df = pd.DataFrame(rows_out).sort_values("avg", ascending=False)
    print("\n=== Q&A Puanlama (Top-{}) ===".format(min(k_show, len(df))))
    print(df.head(k_show).to_string(index=False, float_format=lambda v: f"{v:0.2f}"))
    df.to_csv(qa_out_path, index=False, encoding="utf-8")
    print(f"[CSV] Kaydedildi: {qa_out_path}")

    print("\n--- Kullanılan Soru Seti ---")
    for i, (_s, q) in enumerate(questions, start=1):
        print(f"Q{i}: {q}")

    return df, questions
