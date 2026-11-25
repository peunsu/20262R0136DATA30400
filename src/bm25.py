import os
from collections import Counter
from multiprocessing import Pool

import nltk
import numpy as np
import scipy.sparse as sp
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from tqdm import tqdm

_stop = None


def _init_worker():
    global _stop
    _stop = set(stopwords.words("english"))


def nltk_tokenize(text):
    return [t for t in word_tokenize(text.lower()) if t.isalnum() and t not in _stop]


def tokenize_all(texts):
    for resource in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(resource, quiet=True)
    with Pool(len(os.sched_getaffinity(0)), initializer=_init_worker) as pool:
        return pool.map(nltk_tokenize, texts, chunksize=256)


class BM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.vocab = {}
        rows, cols, vals = [], [], []
        for i, toks in enumerate(docs_tokens):
            for t, c in Counter(toks).items():
                rows.append(i)
                cols.append(self.vocab.setdefault(t, len(self.vocab)))
                vals.append(c)
        n_docs = len(docs_tokens)
        tf = sp.coo_matrix(
            (np.array(vals, dtype=np.float32), (rows, cols)), shape=(n_docs, len(self.vocab))
        )
        df = np.bincount(tf.col, minlength=len(self.vocab))
        idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        doc_len = np.array([len(t) for t in docs_tokens], dtype=np.float32)
        norm = k1 * (1 - b + b * doc_len / doc_len.mean())
        w = tf.data * (k1 + 1) / (tf.data + norm[tf.row]) * idf[tf.col]
        self.weights = sp.csr_matrix((w.astype(np.float32), (tf.col, tf.row)), shape=(len(self.vocab), n_docs))

    def query_matrix(self, queries_tokens):
        rows, cols, vals = [], [], []
        for i, toks in enumerate(queries_tokens):
            for t, c in Counter(t for t in toks if t in self.vocab).items():
                rows.append(i)
                cols.append(self.vocab[t])
                vals.append(c)
        return sp.csr_matrix(
            (np.array(vals, dtype=np.float32), (rows, cols)), shape=(len(queries_tokens), len(self.vocab))
        )

    def search(self, queries_tokens, k, batch_size=256):
        q = self.query_matrix(queries_tokens)
        top = []
        for s in tqdm(range(0, q.shape[0], batch_size), desc="BM25 search"):
            scores = (q[s : s + batch_size] @ self.weights).toarray()
            idx = np.argpartition(-scores, k, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(scores, idx, axis=1), axis=1, kind="stable")
            top.append(np.take_along_axis(idx, order, axis=1))
        return np.concatenate(top)
