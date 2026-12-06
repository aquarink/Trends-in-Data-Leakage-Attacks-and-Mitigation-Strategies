"""Fungsi bersama untuk skrip audit & pipeline terkoreksi."""
import os

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import linregress
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction import text as sktext
from sklearn.feature_extraction.text import CountVectorizer

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUSTOM_STOPWORDS = ["system", "security", "propose", "approach", "study", "model", "paper"]
STOP = sorted(sktext.ENGLISH_STOP_WORDS.union(CUSTOM_STOPWORDS))


def fit_lda(texts, k=6, seed=42, min_df=5, max_df=0.85, n_jobs=None):
    """Identik dengan run_lda() di notebook asli (n_jobs=None). Hasil di-cache di review/cache/."""
    import hashlib, pickle
    h = hashlib.md5(("\x00".join(texts) + f"|{k}|{seed}|{min_df}|{max_df}|{n_jobs}").encode()).hexdigest()[:16]
    cdir = os.path.join(LAB, "review", "cache")
    os.makedirs(cdir, exist_ok=True)
    cp = os.path.join(cdir, f"lda_{h}.pkl")
    if os.path.exists(cp):
        return pickle.load(open(cp, "rb"))
    vec = CountVectorizer(max_df=max_df, min_df=min_df, stop_words=STOP)
    X = vec.fit_transform(texts)
    lda = LatentDirichletAllocation(n_components=k, random_state=seed, n_jobs=n_jobs)
    theta = lda.fit_transform(X)
    pickle.dump((lda, vec, theta), open(cp, "wb"))
    return lda, vec, theta


def top_words(lda, vec, n=10):
    names = vec.get_feature_names_out()
    return [[names[i] for i in comp.argsort()[: -n - 1 : -1]] for comp in lda.components_]


def coherence(topics, texts, kind="c_v", processes=1):
    """Koherensi gensim; dokumen ditokenisasi dengan split() seperti notebook asli."""
    from gensim.corpora.dictionary import Dictionary
    from gensim.models.coherencemodel import CoherenceModel

    tok = [t.split() for t in texts]
    d = Dictionary(tok)
    topics = [[w for w in t if w in d.token2id] for t in topics]
    topics = [t for t in topics if len(t) >= 2]
    return CoherenceModel(topics=topics, texts=tok, dictionary=d, coherence=kind,
                          processes=processes).get_coherence()


def yearly_mean(theta, years):
    df = pd.DataFrame(np.asarray(theta))
    df["Year"] = np.asarray(years)
    return df.groupby("Year").mean()


def yearly_share(labels, years):
    """Proporsi dokumen per topik per tahun dari label keras (cara BERTopic di notebook)."""
    df = pd.DataFrame({"Year": np.asarray(years), "t": np.asarray(labels)})
    c = df.groupby(["Year", "t"]).size().unstack(fill_value=0)
    return c.div(c.sum(axis=1), axis=0)


def slopes(yearly):
    """Regresi OLS tak berbobot atas rata-rata tahunan (cara notebook asli)."""
    rows = []
    for c in yearly.columns:
        r = linregress(yearly.index.values.astype(float), yearly[c].values)
        rows.append({"Topic": c, "Slope": r.slope, "R2": r.rvalue ** 2, "p": r.pvalue})
    return pd.DataFrame(rows)


def doc_slopes(theta, years):
    """Regresi di tingkat dokumen: setiap artikel berbobot sama (bukan setiap tahun)."""
    theta = np.asarray(theta)
    y = np.asarray(years, dtype=float)
    rows = []
    for k in range(theta.shape[1]):
        r = linregress(y, theta[:, k])
        rows.append({"Topic": k, "Slope": r.slope, "R2": r.rvalue ** 2, "p": r.pvalue})
    return pd.DataFrame(rows)


def agr(yearly):
    """'AGR' notebook asli: (nilai tahun terakhir - nilai tahun pertama) / (jumlah tahun - 1)."""
    return (yearly.iloc[-1] - yearly.iloc[0]) / (len(yearly) - 1)


def match_topics(ref, other):
    """Pasangkan topik antar-run (Hungarian) berdasarkan irisan kata kunci top-N."""
    n = len(ref[0])
    M = np.array([[len(set(a) & set(b)) / n for b in other] for a in ref])
    r, c = linear_sum_assignment(-M)
    return c, M[r, c]


def find_topic(tops, word):
    """Indeks topik yang memuat `word` pada peringkat tertinggi; None bila tak ada."""
    best, rank = None, 10 ** 9
    for i, t in enumerate(tops):
        if word in t and t.index(word) < rank:
            best, rank = i, t.index(word)
    return best
