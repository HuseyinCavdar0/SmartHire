# reporting.py
# Raporlama + görselleştirme + kısa liste 

import os
import pandas as pd
import matplotlib.pyplot as plt

def load_tables(ranked_csv: str, qa_csv: str | None) -> pd.DataFrame:
    if not os.path.exists(ranked_csv):
        raise FileNotFoundError(f"{ranked_csv} bulunamadı.")
    ranked = pd.read_csv(ranked_csv)

    if qa_csv and os.path.exists(qa_csv):
        qa = pd.read_csv(qa_csv)
        if "avg" not in qa.columns:
            raise ValueError(f"{qa_csv} içinde 'avg' kolonu yok.")
        df = ranked.merge(qa[["cv_file","avg"]], on="cv_file", how="left")
    else:
        df = ranked.copy()
        df["avg"] = None

    if "similarity" not in df.columns:
        raise ValueError("'similarity' kolonu yok (ranked_csv).")
    return df

def compute_final_score(df: pd.DataFrame, w_sim: float, w_qa: float) -> pd.DataFrame:
    df["qa_norm"] = (df["avg"].fillna(0) / 10.0)
    df["final_score"] = w_sim*df["similarity"] + w_qa*df["qa_norm"]
    return df.sort_values("final_score", ascending=False)

def shortlist(df: pd.DataFrame, top_k: int, threshold: float | None):
    top = df.head(top_k).copy()
    filt = df[df["final_score"] >= threshold].copy() if threshold is not None else df.copy()
    return top, filt

def save_excel(df_all: pd.DataFrame, df_top: pd.DataFrame, df_thresh: pd.DataFrame, out_xlsx: str):
    with pd.ExcelWriter(out_xlsx, engine="xlsxwriter") as w:
        df_all.to_excel(w, index=False, sheet_name="all")
        df_top.to_excel(w, index=False, sheet_name="topk")
        df_thresh.to_excel(w, index=False, sheet_name="threshold")
    print(f"[Excel] Kaydedildi: {out_xlsx}")

def plot_topk(df_top: pd.DataFrame, out_png: str):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8,4))
    plt.bar(df_top["cv_file"], df_top["final_score"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("final_score")
    plt.title("Top-K Adaylar (final_score)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"[PNG] Kaydedildi: {out_png}")

def run_report(
    ranked_csv: str = "ranked.csv",
    qa_csv: str | None = "qa_scores.csv",
    w_sim: float = 0.5,
    w_qa: float = 0.5,
    top_k: int = 5,
    threshold: float | None = None,
    out_xlsx: str = "report.xlsx",
    out_png: str = "topk.png",
                ) -> pd.DataFrame:
    """rank_eval.py tarafından çağrılır: birleşikk tabloyu üretir, sıralar, raporları kaydeder."""
    df = load_tables(ranked_csv, qa_csv)
    df = compute_final_score(df, w_sim, w_qa)
    df_top, df_thr = shortlist(df, top_k, threshold)

    # Konsol özeti
    show = df[["cv_file","similarity","avg","final_score"]].head(top_k)
    print("\n=== Top-{} (final_score) ===".format(top_k))
    print(show.to_string(index=False, float_format=lambda v: f"{v:0.4f}"))

    save_excel(df, df_top, df_thr, out_xlsx)
    plot_topk(df_top, out_png)
    return df
