"""Pipeline TERKOREKSI untuk studi tren data-leakage (pengganti notebook Colab).

Perbedaan utama terhadap DataLeakageAttackDataset.ipynb (alasannya ada di REVIEW.md):
  1. Data   : dedup DOI/judul, buang ekor hak cipta Scopus, buang tahun parsial (2026) dan
              tahun yang terlalu jarang; korpus mitigasi dibuat LEPAS dari korpus serangan.
  2. Teks   : spaCy dijalankan pada teks asli (bukan yang sudah di-lowercase), hanya token alfabet.
  3. k      : dipilih lewat sapuan koherensi multi-seed (bukan di-hardcode).
  4. Tren   : regresi di tingkat dokumen + CI bootstrap + koreksi Holm (bukan selisih titik ujung).
  5. RQ3/TDI: SATU model topik bersama untuk kedua korpus, lalu slope tiap topik dibandingkan
              antar-korpus:  TDI_k = beta_k(serangan) - beta_k(mitigasi), dengan CI 95%.
  6. BERTopic: UMAP diberi random_state, diulang beberapa seed, koherensi dihitung setara LDA.
  7. Semua tabel/gambar disimpan ke review/out_fixed/, versi pustaka dicatat.

Pakai:
  .venv/bin/python review/pipeline_fixed.py            # LDA saja (cepat)
  .venv/bin/python review/pipeline_fixed.py --bertopic # + BERTopic
"""
import argparse
import hashlib
import json
import os
import pickle
import platform
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress

from common import LAB, coherence, find_topic, fit_lda, match_topics, top_words, yearly_share

warnings.filterwarnings("ignore")
# Folder keluaran & tahun akhir bisa diganti lewat variabel lingkungan (untuk uji sensitivitas):
#   DL_OUT=out_2026_y2025 DL_YEAR_MAX=2025 .venv/bin/python review/pipeline_fixed.py
OUT = os.path.join(LAB, "review", os.environ.get("DL_OUT", "out_2026s"))
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 220)

CFG = dict(
    # Ekspor Scopus 4 Des 2026 (kueri diperluas, DOCTYPE ar/cp, bahasa Inggris). Data lama (217/2738)
    # dan hasilnya tetap ada di folder lab dan review/out_fixed/.
    attack_csv="data_2026/attack_2026-12-04.csv",
    mitigation_csv="data_2026/mitigation_2026-12-04.csv",
    year_min=2011, year_max=int(os.environ.get("DL_YEAR_MAX", 2026)),
    min_words=50,
    security_filter=True,
    k_grid=list(range(4, 10)),
    sweep_seeds=[0, 42],
    seeds=[0, 10, 42, 100, 123],
    n_boot=1000,
    bertopic_seeds=[0, 42, 123],
)


# ------------------------------------------------------------------ 1. DATA
# Penapisan relevansi: "data leakage" juga dipakai di luar keamanan siber (kebocoran data latih-uji
# pada machine learning). Dokumen dipertahankan hanya bila judul/abstrak/kata kunci memuat sedikitnya
# satu istilah keamanan. Setara dengan menambah "AND ( ... )" pada kueri TITLE-ABS-KEY.
SECURITY_TERMS = (r"data breach|security|cyber|privacy|attack|threat|exfiltrat|malware|ransomware|intrusion|encrypt"
                  r"|cryptograph|authenticat|access control|confidential|sensitive (?:data|information)|insider|vulnerab"
                  r"|data loss prevention|\bdlp\b|phishing|adversar|unauthori[sz]|credential|forensic|misconfigur")
# Penanda pemakaian "leakage" dalam arti evaluasi model ML (untuk uji sensitivitas, bukan penapisan utama)
ML_SENSE = (r"cross[- ]validation|overfit|train(?:ing)?[-/ ](?:and )?test|leakage[- ](?:free|aware|safe|controlled)"
            r"|target leak|preprocessing leak|data leakage (?:in|during|between|from) (?:the )?(?:train|test|model|preprocess|evaluat)")


def all_text(df):
    return (df.Title.fillna("") + " " + df.Abstract.fillna("") + " " + df["Author Keywords"].fillna("")
            + " " + df["Index Keywords"].fillna("")).str.lower()


VECTORS = {
    "insider": r"insider threat|insider attack|malicious insider|insider misuse",
    "credential": r"credential leak|credential theft|stolen credential|compromised credential|credential stuffing"
                  r"|credential compromise|password leak|leaked password",
    "misconfiguration": r"misconfigur|exposed bucket|excessive permission|overprivileged",
}


def tag_vectors(df):
    """Tandai vektor serangan tiap artikel dari judul + abstrak + kata kunci (istilah kueri)."""
    txt = (df.Title.fillna("") + " " + df.Abstract.fillna("") + " " + df["Author Keywords"].fillna("")
           + " " + df["Index Keywords"].fillna("")).str.lower()
    for v, pat in VECTORS.items():
        df["v_" + v] = txt.str.contains(pat, regex=True)
    return df


def norm_title(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def strip_copyright(s):
    """Scopus menempelkan '© 2024 IEEE.' / '© The Author(s) ...' di akhir abstrak."""
    return re.sub(r"\s*(©|\(c\)\s*(19|20)\d\d|copyright\s*(©|\(c\)|(19|20)\d\d)).*$", "", str(s),
                  flags=re.I | re.S).strip()


def load_clean(path, name, log):
    df = pd.read_csv(path)
    step = lambda lab: log.append({"korpus": name, "tahap": lab, "n": len(df)})
    step("ekspor Scopus")
    df = df[df.Abstract.notna() & ~df.Abstract.str.contains("No abstract available", case=False, na=False)]
    step("punya abstrak")
    df = df[~df.Title.str.contains(r"\bproceedings\b", case=False, na=False)]
    step("bukan ringkasan prosiding")
    if CFG["security_filter"]:
        df = df[all_text(df).str.contains(SECURITY_TERMS, regex=True)]
        step("memuat istilah keamanan (penapisan relevansi)")
    df = df.assign(key=df.Title.map(norm_title))
    if "EID" in df:
        df = df.drop_duplicates(subset="EID")
    doi = df.DOI.str.lower()
    df = df[~(doi.notna() & doi.duplicated())]
    df = df.drop_duplicates(subset="key")
    step("dedup DOI + judul ternormalisasi")
    df = df.assign(Abstract=df.Abstract.map(strip_copyright))
    df = df[df.Abstract.str.split().str.len() > CFG["min_words"]]
    step(f"abstrak > {CFG['min_words']} kata (tanpa ekor hak cipta)")
    df = df[(df.Year >= CFG["year_min"]) & (df.Year <= CFG["year_max"])]
    step(f"tahun {CFG['year_min']}-{CFG['year_max']}")
    keep = ["key", "Title", "Year", "Abstract", "DOI", "Source title", "Author Keywords", "Index Keywords",
            "Document Type", "EID"]
    return df[[c for c in keep if c in df]].reset_index(drop=True)


# ------------------------------------------------------------------ 2. TEKS
def preprocess(texts):
    """Lematisasi spaCy dengan cache per-dokumen (review/cache/lemma.pkl)."""
    cp = os.path.join(LAB, "review", "cache", "lemma.pkl")
    os.makedirs(os.path.dirname(cp), exist_ok=True)
    cache = pickle.load(open(cp, "rb")) if os.path.exists(cp) else {}
    hk = [hashlib.md5(t.encode()).hexdigest() for t in texts]
    todo = [(h, t) for h, t in dict(zip(hk, texts)).items() if h not in cache]
    if todo:
        import spacy
        nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
        for (h, _), doc in zip(todo, nlp.pipe([t for _, t in todo], batch_size=64)):
            cache[h] = " ".join(t.lemma_.lower() for t in doc
                                if t.is_alpha and not t.is_stop and len(t) > 2
                                and t.pos_ in ("NOUN", "PROPN", "VERB", "ADJ"))
        pickle.dump(cache, open(cp, "wb"))
    # spaCy: 'data' -> lemma 'datum'
    return [re.sub(r"\bdatum\b", "data", cache[h]) for h in hk]


# ------------------------------------------------------------------ 3. PEMILIHAN k
def sweep_k(texts, tag):
    rows = []
    for k in CFG["k_grid"]:
        cs = [coherence(top_words(*fit_lda(texts, k, s)[:2]), texts) for s in CFG["sweep_seeds"]]
        rows.append({"k": k, "c_v_mean": np.mean(cs), "c_v_sd": np.std(cs)})
        print(f"  [{tag}] k={k:2d}  c_v={np.mean(cs):.4f} ± {np.std(cs):.4f}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, f"k_sweep_{tag}.csv"), index=False)
    best = t.loc[t.c_v_mean.idxmax()]
    # aturan 1-SE: k terkecil yang koherensinya dalam 1 SD dari yang terbaik (lebih hemat & stabil)
    ok = t[t.c_v_mean >= best.c_v_mean - best.c_v_sd]
    k = int(ok.k.min())
    print(f"  [{tag}] k terbaik={int(best.k)} ; dipilih (aturan 1-SD) k={k}")
    return k, t


# ------------------------------------------------------------------ 4. TREN
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def trend_table(theta, years, labels, n_boot, seed=0):
    """Slope tingkat dokumen (pp/tahun) + CI bootstrap + p terkoreksi Holm."""
    theta, years = np.asarray(theta), np.asarray(years, float)
    rng = np.random.default_rng(seed)
    K = theta.shape[1]
    est = [linregress(years, theta[:, k]) for k in range(K)]
    yc = years - years.mean()
    boot = np.empty((n_boot, K))
    for b in range(n_boot):
        i = rng.integers(0, len(years), len(years))
        y = years[i] - years[i].mean()
        boot[b] = (y @ (theta[i] - theta[i].mean(0))) / (y @ y)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    t = pd.DataFrame({"topik": labels, "pangsa": theta.mean(0),
                      "slope_pp_per_thn": [100 * e.slope for e in est],
                      "CI95_lo": 100 * lo, "CI95_hi": 100 * hi,
                      "p": [e.pvalue for e in est]})
    t["p_holm"] = holm(t.p.values)
    return t, boot


def stability(texts, years, k, tag):
    runs = []
    for s in CFG["seeds"]:
        lda, vec, th = fit_lda(texts, k, s)
        tw = top_words(lda, vec)
        runs.append(dict(seed=s, tw=tw, cv=coherence(tw, texts),
                         sl=np.array([linregress(years, th[:, j]).slope for j in range(k)])))
    ref = runs[len(runs) // 2]
    rows = []
    for r in runs:
        perm, ov = match_topics(ref["tw"], r["tw"])
        rows.append({"seed": r["seed"], "c_v": r["cv"], "overlap_top10": ov.mean(), "overlap_min": ov.min(),
                     "tanda_slope_sama": int((np.sign(ref["sl"]) == np.sign(r["sl"][perm])).sum()), "k": k})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, f"stability_{tag}.csv"), index=False)
    return t


# ------------------------------------------------------------------ GAMBAR
def plot_evolution(theta, years, labels, title, fname, min_docs=5):
    df = pd.DataFrame(theta)
    df["Year"] = years
    g = df.groupby("Year")
    ym, n = g.mean(), g.size()
    ym = ym[n >= min_docs]
    plt.figure(figsize=(11, 5))
    for k, lab in enumerate(labels):
        plt.plot(ym.index, ym[k], marker="o", lw=2, label=lab)
    plt.title(title + f"  (tahun dengan ≥{min_docs} artikel)")
    plt.xlabel("Tahun"); plt.ylabel("Rata-rata proporsi topik"); plt.grid(alpha=.3)
    plt.legend(fontsize=8, ncol=2); plt.tight_layout()
    plt.savefig(os.path.join(OUT, fname), dpi=200); plt.close()


def plot_tdi(t, fname, title):
    t = t.sort_values("TDI_pp").reset_index(drop=True)
    plt.figure(figsize=(9, 0.5 * len(t) + 1.8))
    col = ["crimson" if (lo > 0 or hi < 0) else "gray" for lo, hi in zip(t.CI95_lo, t.CI95_hi)]
    for i, r in t.iterrows():
        plt.plot([r.CI95_lo, r.CI95_hi], [i, i], color=col[i], lw=2)
        plt.plot(r.TDI_pp, i, "o", color=col[i], zorder=3)
    plt.axvline(0, color="k", lw=1)
    plt.yticks(range(len(t)), t.topik, fontsize=8)
    plt.xlabel("TDI = slope(serangan) − slope(mitigasi), pp/tahun (CI 95% bootstrap)", fontsize=9)
    plt.title(title); plt.grid(axis="x", alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, fname), dpi=200); plt.close()


# ------------------------------------------------------------------ MAIN
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bertopic", action="store_true")
    args = ap.parse_args()

    print("=== 1. DATA ===")
    log = []
    A = load_clean(os.path.join(LAB, CFG["attack_csv"]), "serangan", log)
    M = load_clean(os.path.join(LAB, CFG["mitigation_csv"]), "mitigasi", log)
    inA = M.key.isin(set(A.key)) | (M.EID.isin(set(A.EID)) if "EID" in M and "EID" in A else False)
    n_overlap = int(inA.sum())
    M = M[~inA].reset_index(drop=True)
    if "Author Keywords" in A:
        A = tag_vectors(A)
        vc = A.groupby("Year")[["v_insider", "v_credential", "v_misconfiguration"]].sum()
        vc.loc["total"] = vc.sum()
        vc.to_csv(os.path.join(OUT, "attack_vectors_by_year.csv"))
        print("Vektor pada korpus serangan:", vc.loc["total"].to_dict(),
              "| tanpa label:", int((~A[["v_insider", "v_credential", "v_misconfiguration"]].any(axis=1)).sum()))
    log.append({"korpus": "mitigasi", "tahap": f"lepas dari korpus serangan (irisan {n_overlap})", "n": len(M)})
    flow = pd.DataFrame(log)
    flow.to_csv(os.path.join(OUT, "data_flow.csv"), index=False)
    print(flow.to_string(index=False))
    cnt = pd.DataFrame({"serangan": A.Year.value_counts(), "mitigasi": M.Year.value_counts()}).fillna(0).astype(int).sort_index()
    cnt.to_csv(os.path.join(OUT, "yearly_counts.csv"))
    print(cnt.T.to_string())

    print("\n=== 2. PRA-PEMROSESAN ===")
    A["clean"], M["clean"] = preprocess(A.Abstract.tolist()), preprocess(M.Abstract.tolist())
    U = pd.concat([A.assign(g="A"), M.assign(g="M")], ignore_index=True)
    corp = {"serangan": A, "mitigasi": M}

    print("\n=== 3-4. MODEL KORPUS SERANGAN (RQ1) ===")
    summary = {}
    for tag, df in [("serangan", A)]:
        texts, years = df.clean.tolist(), df.Year.values
        k, _ = sweep_k(texts, tag)
        lda, vec, th = fit_lda(texts, k, 42)
        tw = top_words(lda, vec)
        labels = [f"T{i}: " + ", ".join(w[:5]) for i, w in enumerate(tw)]
        tr, _ = trend_table(th, years, labels, CFG["n_boot"])
        tr.to_csv(os.path.join(OUT, f"trend_{tag}.csv"), index=False)
        stab = stability(texts, years, k, tag)
        print(f"\n[{tag}] k={k}  c_v antar-seed = {stab.c_v.mean():.4f} ± {stab.c_v.std():.4f} "
              f"(rentang {stab.c_v.max() - stab.c_v.min():.4f}); overlap top-10 rata-rata {stab.overlap_top10.mean():.0%}")
        print(tr.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        plot_evolution(th, years, labels, f"Evolusi topik LDA – korpus {tag}", f"evolution_{tag}.png")
        summary[tag] = dict(k=k, n=len(df), c_v_mean=float(stab.c_v.mean()), c_v_sd=float(stab.c_v.std()),
                            overlap=float(stab.overlap_top10.mean()))

    print("\n=== 5. MODEL BERSAMA: tren mitigasi (RQ2) & TDI (RQ3) ===")
    texts, years, isA = U.clean.tolist(), U.Year.values, (U.g == "A").values
    kU, _ = sweep_k(texts, "gabungan")
    lda, vec, th = fit_lda(texts, kU, 42)
    tw = top_words(lda, vec)
    labels = [f"T{i}: " + ", ".join(w[:5]) for i, w in enumerate(tw)]
    tA, bA = trend_table(th[isA], years[isA], labels, CFG["n_boot"], seed=1)
    tM, bM = trend_table(th[~isA], years[~isA], labels, CFG["n_boot"], seed=2)
    d = 100 * (bA - bM)
    tdi = pd.DataFrame({"topik": labels,
                        "pangsa_serangan": tA.pangsa, "pangsa_mitigasi": tM.pangsa,
                        "slope_serangan_pp": tA.slope_pp_per_thn, "slope_mitigasi_pp": tM.slope_pp_per_thn,
                        "TDI_pp": tA.slope_pp_per_thn - tM.slope_pp_per_thn,
                        "CI95_lo": np.percentile(d, 2.5, axis=0), "CI95_hi": np.percentile(d, 97.5, axis=0)})
    tdi["signifikan"] = (tdi.CI95_lo > 0) | (tdi.CI95_hi < 0)
    tdi.to_csv(os.path.join(OUT, "tdi_shared_topics.csv"), index=False)
    tM.to_csv(os.path.join(OUT, "trend_mitigasi_shared.csv"), index=False)
    tA.to_csv(os.path.join(OUT, "trend_serangan_shared.csv"), index=False)
    plot_evolution(th[~isA], years[~isA], labels, "Evolusi topik bersama – korpus mitigasi", "evolution_mitigasi_shared.png")
    plot_evolution(th[isA], years[isA], labels, "Evolusi topik bersama – korpus serangan", "evolution_serangan_shared.png")
    print(tdi.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    plot_tdi(tdi, "tdi_shared_topics.png", f"Trend Divergence Index per topik bersama (LDA k={kU})")
    stab = stability(texts, years, kU, "gabungan")
    summary["gabungan"] = dict(k=kU, n=len(U), c_v_mean=float(stab.c_v.mean()), c_v_sd=float(stab.c_v.std()),
                               overlap=float(stab.overlap_top10.mean()))

    # ketahanan TDI topik 'cloud' terhadap seed
    rows = []
    for s in CFG["seeds"]:
        l2, v2, t2 = fit_lda(texts, kU, s)
        ci = find_topic(top_words(l2, v2), "cloud")
        if ci is None:
            rows.append({"seed": s, "TDI_cloud_pp": np.nan}); continue
        sA = linregress(years[isA], t2[isA, ci]).slope
        sM = linregress(years[~isA], t2[~isA, ci]).slope
        rows.append({"seed": s, "slope_serangan_pp": 100 * sA, "slope_mitigasi_pp": 100 * sM, "TDI_cloud_pp": 100 * (sA - sM)})
    seed_tdi = pd.DataFrame(rows)
    seed_tdi.to_csv(os.path.join(OUT, "tdi_cloud_by_seed.csv"), index=False)
    print("\nTDI topik 'cloud' per seed:"); print(seed_tdi.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if args.bertopic:
        print("\n=== 6. BERTopic (seed UMAP tetap) ===")
        from bertopic import BERTopic
        from sentence_transformers import SentenceTransformer
        from sklearn.feature_extraction.text import CountVectorizer
        from umap import UMAP
        from common import STOP
        rows = []
        for tag, df, kk, cv in [("serangan", A, summary["serangan"]["k"], summary["serangan"]["c_v_mean"]),
                                ("gabungan", U, kU, summary["gabungan"]["c_v_mean"])]:
            tx, yr = df.clean.tolist(), df.Year.values
            emb = SentenceTransformer("all-MiniLM-L6-v2").encode(df.Abstract.tolist(), show_progress_bar=False)
            for s in CFG["bertopic_seeds"]:
                tm = BERTopic(umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=s),
                              vectorizer_model=CountVectorizer(stop_words=STOP), nr_topics=kk + 1)
                lab = np.asarray(tm.fit_transform(tx, emb)[0])
                twb = [[w for w, _ in tm.get_topic(t)] for t in sorted(tm.get_topics()) if t != -1]
                rows.append({"korpus": tag, "seed": s, "n_topik": len(twb), "outlier": float((lab == -1).mean()),
                             "c_v": coherence(twb, tx), "c_v_LDA": cv})
                print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "bertopic_seeds.csv"), index=False)

    import bertopic, gensim, sklearn, spacy
    summary["env"] = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                          sklearn=sklearn.__version__, gensim=gensim.__version__, spacy=spacy.__version__,
                          bertopic=bertopic.__version__)
    summary["cfg"] = CFG
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
    print(f"\nSelesai. Keluaran di {OUT}")


if __name__ == "__main__":
    main()
