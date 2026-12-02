# -*- coding: utf-8 -*-
"""端到端评估：检索调参、拒识阈值调参、测试集指标、OOD 与多轮案例。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from preprocess import label_list, load_jsonl
from qa_engine import QAEngine, IntentPredictor
from retrieval import FAQRetriever, tune_retrieval

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
METRICS = ROOT / "results" / "metrics"
METRICS.mkdir(parents=True, exist_ok=True)
LABELS = label_list()


def evaluate_engine(engine: QAEngine, rows: list[dict], name: str) -> dict:
    y_true, y_pred = [], []
    answered = 0
    answer_correct = 0
    latencies = []
    records = []
    for r in rows:
        t0 = time.perf_counter()
        out = engine.answer(r["question"], {})
        lat = (time.perf_counter() - t0) * 1000
        latencies.append(lat)
        gold = r["intent"]
        pred = out["intent"]
        y_true.append(LABELS.index(gold) if gold in LABELS else -1)
        y_pred.append(LABELS.index(pred) if pred in LABELS else -1)
        # 用户明确要求“转人工”时，正确转人工也算正确处理，而不是拒答
        is_answered = (
            (not out["need_human"] and not out["clarification"])
            or (gold == "human_service" and pred == "human_service")
        )
        if is_answered:
            answered += 1
            if pred == gold:
                answer_correct += 1
        records.append(
            {
                "query_id": r.get("query_id"),
                "question": r["question"],
                "gold": gold,
                "pred": pred,
                "intent_name": out["intent_name"],
                "confidence": out["confidence"],
                "lexical_score": out["lexical_score"],
                "need_human": out["need_human"],
                "clarification": out["clarification"],
                "reply": out["reply"],
                "sources": out["sources"],
                "latency_ms": round(lat, 3),
            }
        )

    valid = [(t, p) for t, p in zip(y_true, y_pred) if p >= 0]
    per_class_labels = list(range(len(LABELS)))
    metrics = {
        "n": len(rows),
        "intent_accuracy": float(accuracy_score(y_true, y_pred)),
        "intent_macro_f1": float(
            f1_score(y_true, y_pred, average="macro", labels=per_class_labels, zero_division=0)
        ),
        "coverage": answered / max(len(rows), 1),
        "answer_accuracy": answer_correct / max(len(rows), 1),
        "answer_accuracy_answered": answer_correct / max(answered, 1),
        "latency_ms_mean": float(np.mean(latencies)),
        "latency_ms_p95": float(np.percentile(latencies, 95)),
        "per_class": classification_report(
            y_true,
            y_pred,
            labels=per_class_labels,
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=per_class_labels
        ).tolist(),
    }
    (METRICS / f"predictions_{name}.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in records),
        encoding="utf-8",
    )
    return metrics, records


def tune_thresholds(
    engine: QAEngine, dev_rows: list[dict], ood_rows: list[dict]
) -> tuple[dict, list[dict]]:
    grid = []
    best = None
    for tau_i in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        for tau_l in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
            engine.tau_intent = tau_i
            engine.tau_lexical = tau_l
            cov = answered = 0
            for r in dev_rows:
                out = engine.answer(r["question"], {})
                if (
                    (not out["need_human"] and not out["clarification"])
                    or (r["intent"] == "human_service" and out["intent"] == "human_service")
                ):
                    answered += 1
            cov = answered / max(len(dev_rows), 1)
            rej = 0
            for r in ood_rows:
                out = engine.answer(r["question"], {})
                if out["need_human"]:
                    rej += 1
            rej = rej / max(len(ood_rows), 1)
            f1 = 2 * cov * rej / max(cov + rej, 1e-9)
            item = {
                "tau_intent": tau_i,
                "tau_lexical": tau_l,
                "dev_coverage": cov,
                "ood_dev_rejection": rej,
                "balanced_f1": f1,
            }
            grid.append(item)
            if best is None or (f1, cov) > (best["balanced_f1"], best["dev_coverage"]):
                best = item
    return best, grid


def evaluate_ood(engine: QAEngine, rows: list[dict], name: str) -> dict:
    rejected = 0
    false_accepts = []
    latencies = []
    for r in rows:
        t0 = time.perf_counter()
        out = engine.answer(r["question"], {})
        latencies.append((time.perf_counter() - t0) * 1000)
        if out["need_human"] or out["intent"] == "ood":
            rejected += 1
        else:
            false_accepts.append(
                {
                    "question": r["question"],
                    "pred": out["intent"],
                    "intent_name": out["intent_name"],
                    "confidence": out["confidence"],
                    "reply": out["reply"],
                }
            )
    return {
        "n": len(rows),
        "rejection_rate": rejected / max(len(rows), 1),
        "false_accepts": false_accepts,
        "latency_ms_mean": float(np.mean(latencies)),
    }


def run_multiturn(engine: QAEngine) -> list[dict]:
    turns = [
        "你好，我的订单 SX20261117001 到哪了？",
        "那什么时候能送到？",
        "我要退货，运费谁出？",
        "退货后多久退款？",
        "今天天气怎么样？",
        "转人工",
    ]
    ctx = {}
    out = []
    for q in turns:
        r = engine.answer(q, ctx)
        ctx = r["context"]
        out.append(
            {
                "user": q,
                "assistant": r["reply"],
                "intent": r["intent"],
                "intent_name": r["intent_name"],
                "confidence": r["confidence"],
                "need_human": r["need_human"],
                "used_context": r["used_context"],
            }
        )
    return out


def main():
    dev = load_jsonl(RAW / "dev_queries.jsonl")
    test = load_jsonl(RAW / "test_queries.jsonl")
    ood_dev = load_jsonl(RAW / "ood_dev_queries.jsonl")
    ood_test = load_jsonl(RAW / "ood_queries.jsonl")
    hard_ood_path = RAW / "hard_ood_queries.jsonl"
    hard_ood = load_jsonl(hard_ood_path) if hard_ood_path.exists() else []

    predictor = IntentPredictor()
    print("deploy model:", predictor.choice, flush=True)

    # 1) 检索调参：使用 dev 的模型概率 + gold 意图
    dev_probs = predictor.predict_proba([r["question"] for r in dev])
    probs_list = [
        {lab: float(p) for lab, p in zip(predictor.labels, row)} for row in dev_probs
    ]
    retriever = FAQRetriever()
    best_ret, grid = tune_retrieval(retriever, dev, intent_probs_list=probs_list)
    (METRICS / "retrieval_tuning.json").write_text(
        json.dumps({"best": best_ret, "grid": grid}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (METRICS / "retriever_config.json").write_text(
        json.dumps(
            {"alpha": best_ret["alpha"], "beta": best_ret["beta"]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("best retrieval:", best_ret, flush=True)

    # 2) 阈值调参：dev 覆盖 + OOD dev 拒识
    engine = QAEngine(
        predictor=predictor, alpha=best_ret["alpha"], beta=best_ret["beta"]
    )
    best_th, th_grid = tune_thresholds(engine, dev, ood_dev)
    (METRICS / "threshold_tuning.json").write_text(
        json.dumps({"best": best_th, "grid": th_grid}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (METRICS / "threshold_config.json").write_text(
        json.dumps(
            {
                "tau_intent": best_th["tau_intent"],
                "tau_lexical": best_th["tau_lexical"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("best threshold:", best_th, flush=True)

    # 3) 最终测试
    engine = QAEngine(
        predictor=predictor,
        alpha=best_ret["alpha"],
        beta=best_ret["beta"],
        tau_intent=best_th["tau_intent"],
        tau_lexical=best_th["tau_lexical"],
    )
    test_metrics, test_records = evaluate_engine(engine, test, "test")
    ood_metrics = evaluate_ood(engine, ood_test, "ood_test")
    hard_ood_metrics = (
        evaluate_ood(engine, hard_ood, "hard_ood_test") if hard_ood else None
    )

    # 4) 消融：关闭规则 / 关闭领域门控 / 关闭意图先验
    ablations = {}
    for name, kwargs in [
        ("full", {}),
        ("no_rules", {"use_rules": False}),
        ("no_domain_gate", {"use_domain_gate": False}),
    ]:
        eng = QAEngine(
            predictor=predictor,
            alpha=best_ret["alpha"],
            beta=best_ret["beta"],
            tau_intent=best_th["tau_intent"],
            tau_lexical=best_th["tau_lexical"],
            **kwargs,
        )
        m, _ = evaluate_engine(eng, test, f"ablation_{name}")
        o = evaluate_ood(eng, ood_test, f"ablation_{name}_ood")
        ablations[name] = {"test": m, "ood": o}

    # 5) 纯词面检索（无意图先验）作为检索消融
    lexical_only = retriever.evaluate(test, alpha=best_ret["alpha"], beta=0.0)
    hybrid_with_prior = retriever.evaluate(
        test,
        alpha=best_ret["alpha"],
        beta=best_ret["beta"],
        intent_probs_list=[
            {lab: float(p) for lab, p in zip(predictor.labels, row)}
            for row in predictor.predict_proba([r["question"] for r in test])
        ],
    )

    result = {
        "deploy_model": predictor.choice,
        "retriever": best_ret,
        "threshold": best_th,
        "test": test_metrics,
        "ood_test": ood_metrics,
        "hard_ood_test": hard_ood_metrics,
        "ablations": ablations,
        "retrieval_ablation": {
            "lexical_only": lexical_only,
            "hybrid_with_intent_prior": hybrid_with_prior,
        },
        "multiturn": run_multiturn(engine),
    }
    (METRICS / "e2e_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "deploy_model": predictor.choice["name"],
        "test_intent_accuracy": round(test_metrics["intent_accuracy"], 4),
        "test_macro_f1": round(test_metrics["intent_macro_f1"], 4),
        "test_coverage": round(test_metrics["coverage"], 4),
        "test_answer_accuracy": round(test_metrics["answer_accuracy"], 4),
        "ood_rejection_rate": round(ood_metrics["rejection_rate"], 4),
        "hard_ood_rejection_rate": (
            round(hard_ood_metrics["rejection_rate"], 4) if hard_ood_metrics else None
        ),
        "latency_ms_mean": round(test_metrics["latency_ms_mean"], 2),
        "latency_ms_p95": round(test_metrics["latency_ms_p95"], 2),
        "retrieval_lexical_only_recall@1": round(
            lexical_only["recall@1"], 4
        ),
        "retrieval_hybrid_recall@1": round(
            hybrid_with_prior["recall@1"], 4
        ),
        "threshold": best_th,
    }
    (METRICS / "e2e_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
