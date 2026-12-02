# -*- coding: utf-8 -*-
"""FAQ 混合检索：BM25 + 字符 n-gram TF-IDF + 意图先验。"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocess import load_jsonl, normalize_text, tokenize

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


class FAQRetriever:
    def __init__(
        self,
        kb_path: Path | None = None,
        alpha: float = 0.5,
        beta: float = 0.2,
        char_ngram: tuple[int, int] = (1, 3),
    ):
        self.kb = load_jsonl(kb_path or (RAW / "faq_kb.jsonl"))
        self.alpha = alpha
        self.beta = beta
        self.questions = [r["question"] for r in self.kb]
        self.norm_questions = [normalize_text(q) for q in self.questions]
        self.tokens = [tokenize(q) for q in self.norm_questions]
        self.bm25 = BM25Okapi(self.tokens, k1=1.5, b=0.75)
        self.char_vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=char_ngram,
            min_df=1,
            sublinear_tf=True,
            lowercase=False,
        )
        self.char_matrix = self.char_vec.fit_transform(self.norm_questions)

    def score(
        self,
        query: str,
        intent_probs: dict[str, float] | None = None,
        alpha: float | None = None,
        beta: float | None = None,
    ) -> np.ndarray:
        alpha = self.alpha if alpha is None else alpha
        beta = self.beta if beta is None else beta
        qn = normalize_text(query)
        toks = tokenize(qn)
        bm25 = np.array(self.bm25.get_scores(toks), dtype=float)
        bm25_n = minmax(bm25)
        qv = self.char_vec.transform([qn])
        char_sim = cosine_similarity(qv, self.char_matrix).ravel()
        char_n = minmax(char_sim)
        hybrid = alpha * bm25_n + (1.0 - alpha) * char_n
        if intent_probs and beta > 0:
            prior = np.array(
                [float(intent_probs.get(r["intent"], 0.0)) for r in self.kb],
                dtype=float,
            )
            hybrid = hybrid + beta * prior
        return hybrid

    def search(
        self,
        query: str,
        top_k: int = 5,
        intent_probs: dict[str, float] | None = None,
        alpha: float | None = None,
        beta: float | None = None,
        diversify: bool = False,
    ) -> list[dict]:
        alpha = self.alpha if alpha is None else alpha
        beta = self.beta if beta is None else beta
        qn = normalize_text(query)
        toks = tokenize(qn)
        bm25 = np.array(self.bm25.get_scores(toks), dtype=float)
        bm25_n = minmax(bm25)
        qv = self.char_vec.transform([qn])
        char_sim = cosine_similarity(qv, self.char_matrix).ravel()
        char_n = minmax(char_sim)
        lexical = alpha * bm25_n + (1.0 - alpha) * char_n
        if intent_probs and beta > 0:
            prior = np.array(
                [float(intent_probs.get(r["intent"], 0.0)) for r in self.kb],
                dtype=float,
            )
        else:
            prior = np.zeros(len(self.kb), dtype=float)
        total = lexical + beta * prior

        order = list(np.argsort(-total))
        results = []
        seen_intents = set()
        for idx in order:
            row = dict(self.kb[int(idx)])
            if diversify and row["intent"] in seen_intents and len(seen_intents) < top_k:
                continue
            seen_intents.add(row["intent"])
            row["score"] = float(total[int(idx)])
            row["lexical_score"] = float(lexical[int(idx)])
            row["prior_score"] = float(prior[int(idx)])
            row["rank"] = len(results) + 1
            results.append(row)
            if len(results) >= top_k:
                break
        return results

    def evaluate(
        self,
        rows: Iterable[dict],
        alpha: float | None = None,
        beta: float | None = None,
        intent_probs_list: list[dict[str, float]] | None = None,
    ) -> dict:
        rows = list(rows)
        recall1 = recall3 = 0
        mrr = 0.0
        for i, row in enumerate(rows):
            probs = intent_probs_list[i] if intent_probs_list else None
            results = self.search(
                row["question"], top_k=3, intent_probs=probs, alpha=alpha, beta=beta
            )
            gold = row["intent"]
            hit_ranks = [r["rank"] for r in results if r["intent"] == gold]
            if hit_ranks and hit_ranks[0] == 1:
                recall1 += 1
            if hit_ranks:
                recall3 += 1
                mrr += 1.0 / hit_ranks[0]
        n = max(len(rows), 1)
        return {
            "n": len(rows),
            "recall@1": recall1 / n,
            "recall@3": recall3 / n,
            "mrr": mrr / n,
        }


def tune_retrieval(
    retriever: FAQRetriever,
    dev_rows: list[dict],
    intent_probs_list: list[dict[str, float]] | None = None,
) -> tuple[dict, list[dict]]:
    grid = []
    best = None
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        for beta in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
            m = retriever.evaluate(
                dev_rows,
                alpha=alpha,
                beta=beta,
                intent_probs_list=intent_probs_list,
            )
            item = {"alpha": alpha, "beta": beta, **m}
            grid.append(item)
            if best is None or (m["mrr"], m["recall@1"]) > (
                best["mrr"],
                best["recall@1"],
            ):
                best = item
    return best, grid


if __name__ == "__main__":
    r = FAQRetriever()
    test = load_jsonl(RAW / "test_queries.jsonl")
    print(r.evaluate(test))
    for q in ["我的订单到哪了？", "满多少包邮？", "怎么开发票？"]:
        print("\n", q)
        for hit in r.search(q, top_k=3):
            print(hit["rank"], hit["intent"], hit["question"], round(hit["score"], 3))
