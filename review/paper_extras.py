"""Pelengkap untuk naskah: angka & gambar yang dihitung pada korpus yang sama dengan
pipeline_fixed.py (jalankan SETELAH pipeline_fixed.py selesai).

Keluaran: tabel -> folder keluaran pipeline, gambar -> folder LaTeX (awalan fx_).
Pakai: .venv/bin/python review/paper_extras.py [--no-bertopic]
"""
import json
import os
import shutil
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import linregress

import pipeline_fixed as pf
from common import LAB, STOP, coherence, fit_lda, find_topic, top_words

warnings.filterwarnings("ignore")
OUT = pf.OUT
TEX = os.path.dirname(LAB)
pd.set_option("display.width", 220)
Y0, Y1 = pf.CFG["year_min"], pf.CFG["year_max"]

THEMES = {
    "cloud": r"\bcloud",
    "misconfiguration": r"misconfigur",
    "credential/password/phishing": r"credential|password|phishing",
    "insider": r"\binsider",
    "machine/deep learning, AI": r"machine learning|deep learning|neural network|artificial intelligence|\bai\b",
    "IoT": r"\biot\b|internet of things",
}


def lexicon_tdi(d):
    d = d.copy()
    d["yc"] = d.Year - d.Year.mean()
    rows = []
    for nm, pat in THEMES.items():
        d["y"] = d.txt.str.contains(pat, regex=True).astype(int)
        lp = smf.ols("y ~ yc * isA", d).fit(cov_type="HC1")
        try:
            p_logit = smf.logit("y ~ yc * isA", d).fit(disp=0).pvalues["yc:isA"]
        except Exception:
            p_logit = np.nan
        sh = d.groupby("isA").y.mean()
        ci = lp.conf_int().loc["yc:isA"]
        rows.append({"tema": nm, "pangsa_A": sh[1], "pangsa_M": sh[0],
                     "slope_A_pp": 100 * (lp.params["yc"] + lp.params["yc:isA"]),
                     "slope_M_pp": 100 * lp.params["yc"], "TDI_pp": 100 * lp.params["yc:isA"],
                     "CI95_lo": 100 * ci[0], "CI95_hi": 100 * ci[1],
                     "p_LPM": lp.pvalues["yc:isA"], "p_logit": p_logit})
    return pd.DataFrame(rows)


def main():
    res = {"year_min": Y0, "year_max": Y1}
    log = []
    A = pf.load_clean(os.path.join(LAB, pf.CFG["attack_csv"]), "serangan", log)
    M = pf.load_clean(os.path.join(LAB, pf.CFG["mitigation_csv"]), "mitigasi", log)
    inA = M.key.isin(set(A.key)) | M.EID.isin(set(A.EID))
    M = M[~inA].reset_index(drop=True)
    A = pf.tag_vectors(A)
    A["clean"], M["clean"] = pf.preprocess(A.Abstract.tolist()), pf.preprocess(M.Abstract.tolist())
    print(f"A={len(A)}  M={len(M)}")
    res["nA"], res["nM"] = len(A), len(M)

    # ---- komposisi vektor korpus serangan
    V = ["v_insider", "v_credential", "v_misconfiguration"]
    res["vektor"] = {v[2:]: int(A[v].sum()) for v in V}
    res["vektor"]["lebih_dari_satu"] = int((A[V].sum(axis=1) > 1).sum())
    res["vektor"]["tanpa_label"] = int((A[V].sum(axis=1) == 0).sum())
    A["periode"] = pd.cut(A.Year, [2010, 2015, 2019, 2022, Y1], labels=["2011-15", "2016-19", "2020-22", f"2023-{str(Y1)[2:]}"])
    vp = A.groupby("periode", observed=True)[V].agg(["sum", "mean"]).round(3)
    vp["n"] = A.groupby("periode", observed=True).size()
    print(vp.to_string())
    vp.to_csv(os.path.join(OUT, "vectors_by_period.csv"))
    rows = []
    for v in V:
        r = linregress(A.Year.values.astype(float), A[v].values.astype(float))
        rows.append({"vektor": v[2:], "pangsa": float(A[v].mean()), "slope_pp": 100 * r.slope, "p": r.pvalue})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "vector_share_trend.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    # ---- tipe dokumen
    for nm, d in [("A", A), ("M", M)]:
        res[f"konferensi_{nm}"] = float((d["Document Type"] == "Conference paper").mean())
    print("Pangsa makalah konferensi:", res["konferensi_A"], res["konferensi_M"])

    # ---- volume
    cnt = pd.DataFrame({"A": A.Year.value_counts(), "M": M.Year.value_counts()}).fillna(0).sort_index()
    for g in "AM":
        b = np.polyfit(cnt.index.values, np.log(cnt[g].values + 0.5), 1)[0]
        res[f"growth_{g}"] = float(np.exp(b) - 1)
    print("Pertumbuhan volume/tahun:", res["growth_A"], res["growth_M"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for a, g, lab, c in [(ax[0], "A", f"Korpus serangan (n={len(A)})", "tab:red"),
                         (ax[1], "M", f"Korpus mitigasi (n={len(M)})", "tab:blue")]:
        a.bar(cnt.index, cnt[g], color=c, alpha=.8)
        for x, y in zip(cnt.index, cnt[g]):
            a.text(x, y, str(int(y)), ha="center", va="bottom", fontsize=7)
        a.set_title(lab, fontsize=10); a.set_xlabel("Tahun"); a.set_ylabel("Jumlah publikasi")
        a.set_xticks(cnt.index); a.tick_params(axis="x", rotation=60, labelsize=7); a.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(TEX, "fx_year_distribution.png"), dpi=200); plt.close()

    # ---- word cloud
    from wordcloud import WordCloud
    for nm, d in [("attack", A), ("mitigation", M)]:
        WordCloud(width=1400, height=800, background_color="white", stopwords=set(STOP), collocations=False,
                  random_state=42, max_words=120).generate(" ".join(d.clean)).to_file(
            os.path.join(TEX, f"fx_wordcloud_{nm}.png"))

    # ---- TDI leksikon: utama + sensitivitas
    d = pd.concat([A.assign(isA=1), M.assign(isA=0)], ignore_index=True)
    d["txt"] = (d.Title.fillna("") + " " + d.Abstract.fillna("")).str.lower()
    d["ml"] = pf.all_text(d).str.contains(pf.ML_SENSE, regex=True)
    res["indikasi_ML"] = {"A": int(d[d.isA == 1].ml.sum()), "M": int(d[d.isA == 0].ml.sum())}
    variants = {"utama": d, "tanpa_tahun_terakhir": d[d.Year < Y1], "artikel_jurnal": d[d["Document Type"] == "Article"],
                "tanpa_indikasi_ML": d[~d.ml],
                "tanpa_insider_murni": d[(d.isA == 0) | d.v_credential.fillna(False).astype(bool)
                                         | d.v_misconfiguration.fillna(False).astype(bool)]}
    for nm, dd in variants.items():
        t = lexicon_tdi(dd)
        t.to_csv(os.path.join(OUT, f"tdi_lexicon_{nm}.csv"), index=False)
        print(f"\n--- TDI leksikon [{nm}]  nA={int(dd.isA.sum())} nM={int((1 - dd.isA).sum())}")
        print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    d["cloud"] = d.txt.str.contains(THEMES["cloud"], regex=True).astype(int)
    rows = []
    for lab, m in [(f"{Y0}-{Y1}", d.Year <= Y1), (f"{Y0}-{Y1 - 1}", d.Year < Y1)]:
        for g, nm in [(1, "A"), (0, "M")]:
            f = smf.ols("cloud ~ Year", d[m & (d.isA == g)]).fit(cov_type="HC1"); ci = f.conf_int().loc["Year"]
            rows.append({"jendela": lab, "korpus": nm, "slope_pp": 100 * f.params.Year, "lo": 100 * ci[0], "hi": 100 * ci[1], "p": f.pvalues.Year})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "cloud_lexicon_slopes.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    d["insider"] = d.txt.str.contains(THEMES["insider"], regex=True).astype(int)
    d["periode"] = pd.cut(d.Year, [2010, 2015, 2019, 2022, Y1], labels=["2011-15", "2016-19", "2020-22", f"2023-{str(Y1)[2:]}"])
    pv = d.pivot_table(index="periode", columns="isA", values=["cloud", "insider"], aggfunc="mean", observed=True).round(3)
    pv[("n", 0)] = d[d.isA == 0].groupby("periode", observed=True).size()
    pv[("n", 1)] = d[d.isA == 1].groupby("periode", observed=True).size()
    print(pv.to_string())
    pv.to_csv(os.path.join(OUT, "share_by_period.csv"))

    # ---- sapuan k (gambar)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for tag, lab, c in [("serangan", "Korpus serangan", "tab:red"), ("gabungan", "Korpus gabungan", "tab:blue")]:
        k = pd.read_csv(os.path.join(OUT, f"k_sweep_{tag}.csv"))
        ax.errorbar(k.k, k.c_v_mean, yerr=k.c_v_sd, marker="o", capsize=3, label=lab, color=c)
    ax.set_xlabel("Jumlah topik $k$"); ax.set_ylabel("Koherensi $C_V$ (rata-rata ± SD antar-seed)")
    ax.grid(alpha=.3); ax.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(TEX, "fx_k_sweep.png"), dpi=200); plt.close()

    # ---- TDI cloud antar-seed + sensitivitas model bersama tanpa tahun terakhir / artikel saja
    s = pd.read_csv(os.path.join(OUT, "tdi_cloud_by_seed.csv"))
    res["tdi_cloud_seed"] = [round(float(x), 3) for x in s.TDI_cloud_pp]
    res["tdi_cloud_seed_mean"] = float(s.TDI_cloud_pp.mean())
    res["tdi_cloud_seed_sd"] = float(s.TDI_cloud_pp.std())
    res["tdi_cloud_seed_pos"] = int((s.TDI_cloud_pp > 0).sum())
    kU = json.load(open(os.path.join(OUT, "summary.json")))["gabungan"]["k"]
    U = pd.concat([A.assign(isA=1), M.assign(isA=0)], ignore_index=True)
    lda, vec, th = fit_lda(U.clean.tolist(), kU, 42)
    tw = top_words(lda, vec)
    rows = []
    for nm, m in [("utama", np.ones(len(U), bool)), ("tanpa_tahun_terakhir", (U.Year < Y1).values),
                  ("artikel_jurnal", (U["Document Type"] == "Article").values),
                  ("tanpa_indikasi_ML", ~pf.all_text(U).str.contains(pf.ML_SENSE, regex=True).values)]:
        for k in range(kU):
            a, b = m & (U.isA == 1).values, m & (U.isA == 0).values
            ya, yb = U.Year.values[a].astype(float), U.Year.values[b].astype(float)
            ta, tb = th[a, k], th[b, k]
            sa, sm = linregress(ya, ta).slope, linregress(yb, tb).slope
            rng = np.random.default_rng(0)
            bs = []
            for _ in range(1000):
                i, j = rng.integers(0, len(ya), len(ya)), rng.integers(0, len(yb), len(yb))
                bs.append(np.polyfit(ya[i], ta[i], 1)[0] - np.polyfit(yb[j], tb[j], 1)[0])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append({"varian": nm, "n_A": int(a.sum()), "n_M": int(b.sum()),
                         "topik": f"T{k}: " + ", ".join(tw[k][:5]), "slope_A_pp": 100 * sa,
                         "slope_M_pp": 100 * sm, "TDI_pp": 100 * (sa - sm), "CI95_lo": 100 * lo, "CI95_hi": 100 * hi})
    sv = pd.DataFrame(rows)
    sv.to_csv(os.path.join(OUT, "tdi_shared_sensitivity.csv"), index=False)
    print(sv.pivot(index="topik", columns="varian", values="TDI_pp").round(3).to_string())
    print(sv.round(3).to_string(index=False))
    res["cloud_topic_idx"] = find_topic(tw, "cloud")

    # ---- BERTopic korpus serangan: apakah topik 'cloud' juga naik?
    if "--no-bertopic" not in sys.argv:
        from bertopic import BERTopic
        from sentence_transformers import SentenceTransformer
        from sklearn.feature_extraction.text import CountVectorizer
        from umap import UMAP
        tx, yr = A.clean.tolist(), A.Year.values.astype(float)
        emb = SentenceTransformer("all-MiniLM-L6-v2").encode(A.Abstract.tolist(), show_progress_bar=False)
        kA = json.load(open(os.path.join(OUT, "summary.json")))["serangan"]["k"]
        rows = []
        for seed in pf.CFG["seeds"]:
            tm = BERTopic(umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed),
                          vectorizer_model=CountVectorizer(stop_words=STOP), nr_topics=kA + 1)
            lab = np.asarray(tm.fit_transform(tx, emb)[0])
            tops = {t_: [w for w, _ in tm.get_topic(t_)] for t_ in tm.get_topics() if t_ != -1}
            cid = min((t_ for t_ in tops if "cloud" in tops[t_]), key=lambda t_: tops[t_].index("cloud"), default=None)
            keep = lab != -1
            row = {"seed": seed, "n_topik": len(tops), "outlier": float((~keep).mean()),
                   "c_v": coherence(list(tops.values()), tx)}
            if cid is not None:
                r = linregress(yr[keep], (lab[keep] == cid).astype(float))
                row.update(pangsa_cloud=float((lab[keep] == cid).mean()), slope_cloud_pp=100 * r.slope, p=r.pvalue,
                           kata=" ".join(tops[cid][:5]))
            rows.append(row); print(row, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "bertopic_attack_cloud.csv"), index=False)

    for src, dst in [("evolution_serangan.png", "fx_evolution_attack.png"),
                     ("evolution_mitigasi_shared.png", "fx_evolution_mitigation.png"),
                     ("evolution_serangan_shared.png", "fx_evolution_attack_shared.png"),
                     ("tdi_shared_topics.png", "fx_tdi.png")]:
        shutil.copy(os.path.join(OUT, src), os.path.join(TEX, dst))
    json.dump(res, open(os.path.join(OUT, "paper_extras.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
