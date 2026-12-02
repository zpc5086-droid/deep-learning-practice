# -*- coding: utf-8 -*-
"""训练意图分类模型：TF-IDF+LR、TF-IDF+LinearSVC、TextCNN、BiLSTM-Attn、Transformer。

数据划分
--------
- 400 条训练问法 -> 340 训练 / 60 验证（分层，seed=42）
- 120 条测试问法只用于最终评估
- 30 条 OOD 测试 + 20 条 OOD 开发，开发集只用于阈值调参

运行：
    python code/train_intent.py
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset

from models import build_model
from preprocess import (
    build_char_vocab,
    encode_text,
    label_list,
    load_jsonl,
    normalize_text,
    tokenize_raw,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CKPT = ROOT / "results" / "checkpoints"
METRICS = ROOT / "results" / "metrics"
LOG_DIR = ROOT / "results" / "logs"
for d in (CKPT, METRICS, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
LABELS = label_list()
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
ID2LABEL = {i: lab for lab, i in LABEL2ID.items()}
MAX_LEN = 48
BATCH_SIZE = 32


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": classification_report(
            y_true,
            y_pred,
            labels=list(range(len(labels))),
            target_names=labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(labels)))
        ).tolist(),
    }


def load_data():
    train = load_jsonl(RAW / "train_queries.jsonl")
    test = load_jsonl(RAW / "test_queries.jsonl")
    ood_dev = load_jsonl(RAW / "ood_dev_queries.jsonl")
    ood_test = load_jsonl(RAW / "ood_queries.jsonl")
    return train, test, ood_dev, ood_test


def split_train_val(train: list[dict]):
    texts = [r["question"] for r in train]
    ys = np.array([LABEL2ID[r["intent"]] for r in train])
    X_tr, X_val, y_tr, y_val = train_test_split(
        texts, ys, test_size=0.15, random_state=SEED, stratify=ys
    )
    return X_tr, X_val, y_tr, y_val


def build_vectorizer() -> FeatureUnion:
    word = TfidfVectorizer(
        tokenizer=tokenize_raw,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
        lowercase=False,
    )
    char = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        min_df=1,
        max_df=0.98,
        sublinear_tf=True,
        lowercase=False,
    )
    return FeatureUnion([("word", word), ("char", char)])


def predict_proba_safe(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    # 兜底：LinearSVC 的 decision_function -> softmax
    scores = model.decision_function(X)
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def train_classical(
    X_tr, y_tr, X_val, y_val, X_test, y_test, X_ood_dev, X_ood_test
) -> dict[str, Any]:
    results = {}
    vectorizer = build_vectorizer()

    configs = [
        (
            "tfidf_lr",
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=SEED,
            ),
            {"clf__C": [0.1, 1.0, 10.0, 100.0]},
        ),
        (
            "tfidf_svm",
            LinearSVC(class_weight="balanced", max_iter=5000, random_state=SEED),
            {"clf__C": [0.1, 1.0, 10.0]},
        ),
    ]

    for name, clf, grid in configs:
        print(f"\n[classical] {name} ...", flush=True)
        pipe = Pipeline([("features", vectorizer), ("clf", clf)])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        gs = GridSearchCV(
            pipe,
            param_grid=grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=1,
            refit=True,
            verbose=0,
        )
        t0 = time.time()
        gs.fit(X_tr, y_tr)
        best_params = {k: v for k, v in gs.best_params_.items()}
        best_cv = float(gs.best_score_)
        print(f"  best {best_params}, cv macro-F1={best_cv:.4f}", flush=True)

        if name == "tfidf_svm":
            # 校准成概率输出，便于置信度/拒识
            best_c = best_params["clf__C"]
            best_model = Pipeline(
                [
                    ("features", build_vectorizer()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            LinearSVC(
                                C=best_c,
                                class_weight="balanced",
                                max_iter=5000,
                                random_state=SEED,
                            ),
                            cv=3,
                            method="sigmoid",
                        ),
                    ),
                ]
            )
            best_model.fit(X_tr, y_tr)
        else:
            best_model = gs.best_estimator_

        train_time = time.time() - t0
        val_probs = predict_proba_safe(best_model, X_val)
        test_probs = predict_proba_safe(best_model, X_test)
        ood_dev_probs = predict_proba_safe(best_model, X_ood_dev)
        ood_test_probs = predict_proba_safe(best_model, X_ood_test)

        val_pred = val_probs.argmax(1)
        test_pred = test_probs.argmax(1)
        val_metrics = compute_metrics(y_val, val_pred, LABELS)
        test_metrics = compute_metrics(y_test, test_pred, LABELS)

        joblib.dump(
            {"pipeline": best_model, "labels": LABELS, "name": name},
            CKPT / f"{name}.joblib",
        )
        np.savez_compressed(
            CKPT / f"{name}_probs.npz",
            val_probs=val_probs,
            test_probs=test_probs,
            ood_dev_probs=ood_dev_probs,
            ood_test_probs=ood_test_probs,
            val_true=y_val,
            test_true=y_test,
        )
        (METRICS / f"{name}_test_predictions.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "labels": LABELS,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "test": test_metrics,
                    "best_params": best_params,
                    "best_cv_macro_f1": best_cv,
                    "train_time_sec": round(train_time, 2),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        results[name] = {
            "name": name,
            "best_params": best_params,
            "cv_macro_f1": best_cv,
            "val": val_metrics,
            "test": test_metrics,
            "train_time_sec": round(train_time, 2),
            "checkpoint": str((CKPT / f"{name}.joblib").relative_to(ROOT)),
            "probs": str((CKPT / f"{name}_probs.npz").relative_to(ROOT)),
        }
        print(
            f"  val acc/F1={val_metrics['accuracy']:.4f}/{val_metrics['macro_f1']:.4f} | "
            f"test acc/F1={test_metrics['accuracy']:.4f}/{test_metrics['macro_f1']:.4f}",
            flush=True,
        )
    return results


class CharDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=MAX_LEN):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids = encode_text(self.texts[idx], self.vocab, self.max_len)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(
            int(self.labels[idx]), dtype=torch.long
        )


@torch.no_grad()
def predict_deep(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probs, all_true = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_true.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(all_true)


def train_one_deep(
    model_name: str,
    X_tr,
    y_tr,
    X_val,
    y_val,
    X_test,
    y_test,
    X_ood_dev,
    X_ood_test,
    vocab,
    seed: int,
    device,
    epochs: int = 45,
) -> dict:
    set_seed(seed)
    train_ds = CharDataset(X_tr, y_tr, vocab)
    val_ds = CharDataset(X_val, y_val, vocab)
    test_ds = CharDataset(X_test, y_test, vocab)
    ood_dev_ds = CharDataset(X_ood_dev, np.zeros(len(X_ood_dev), dtype=int), vocab)
    ood_test_ds = CharDataset(X_ood_test, np.zeros(len(X_ood_test), dtype=int), vocab)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    ood_dev_loader = DataLoader(ood_dev_ds, batch_size=BATCH_SIZE, shuffle=False)
    ood_test_loader = DataLoader(ood_test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = build_model(model_name, len(vocab), len(LABELS)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val_f1 = -1.0
    best_epoch = 0
    patience = 0
    history = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        train_loss = total_loss / len(train_ds)

        val_probs, val_true = predict_deep(model, val_loader, device)
        val_pred = val_probs.argmax(1)
        val_loss = float(
            -np.log(np.clip(val_probs[np.arange(len(val_true)), val_true], 1e-12, 1.0)).mean()
        )
        val_acc = float(accuracy_score(val_true, val_pred))
        val_f1 = float(f1_score(val_true, val_pred, average="macro", zero_division=0))
        scheduler.step(val_loss)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
                "val_macro_f1": round(val_f1, 6),
                "lr": round(optimizer.param_groups[0]["lr"], 8),
            }
        )

        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
        if patience >= 8:
            break

    model.load_state_dict(best_state)
    train_time = time.time() - t0

    def probs_for(X, loader):
        return predict_deep(model, loader, device)[0]

    val_probs = probs_for(X_val, val_loader)
    test_probs = probs_for(X_test, test_loader)
    ood_dev_probs = probs_for(X_ood_dev, ood_dev_loader)
    ood_test_probs = probs_for(X_ood_test, ood_test_loader)

    val_pred = val_probs.argmax(1)
    test_pred = test_probs.argmax(1)
    val_metrics = compute_metrics(y_val, val_pred, LABELS)
    test_metrics = compute_metrics(y_test, test_pred, LABELS)

    config = {
        "model_name": model_name,
        "vocab_size": len(vocab),
        "num_classes": len(LABELS),
        "max_len": MAX_LEN,
        "embed_dim": 128,
    }
    ckpt = {
        "model_state": best_state,
        "vocab": vocab,
        "labels": LABELS,
        "config": config,
        "model_name": model_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "max_len": MAX_LEN,
    }
    torch.save(ckpt, CKPT / f"{model_name}_seed{seed}.pt")

    np.savez_compressed(
        CKPT / f"{model_name}_seed{seed}_probs.npz",
        val_probs=val_probs,
        test_probs=test_probs,
        ood_dev_probs=ood_dev_probs,
        ood_test_probs=ood_test_probs,
        val_true=y_val,
        test_true=y_test,
    )

    return {
        "model": model_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_val_f1),
        "val": val_metrics,
        "test": test_metrics,
        "train_time_sec": round(train_time, 2),
        "history": history,
        "config": config,
        "checkpoint": str((CKPT / f"{model_name}_seed{seed}.pt").relative_to(ROOT)),
        "probs": str(
            (CKPT / f"{model_name}_seed{seed}_probs.npz").relative_to(ROOT)
        ),
    }


def train_deep(
    X_tr, y_tr, X_val, y_val, X_test, y_test, X_ood_dev, X_ood_test
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[deep] device={device}", flush=True)
    vocab = build_char_vocab(X_tr, min_freq=1)
    print(f"[deep] char vocab size={len(vocab)}", flush=True)
    (CKPT / "char_vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False), encoding="utf-8"
    )

    model_names = ["textcnn", "bilstm", "transformer"]
    seeds = [42, 43, 44, 45, 46]
    results = {}
    for model_name in model_names:
        runs = []
        print(f"\n[deep] {model_name}", flush=True)
        for seed in seeds:
            run = train_one_deep(
                model_name,
                X_tr,
                y_tr,
                X_val,
                y_val,
                X_test,
                y_test,
                X_ood_dev,
                X_ood_test,
                vocab,
                seed,
                device,
            )
            runs.append(run)
            print(
                f"  seed={seed} best_ep={run['best_epoch']} "
                f"val_F1={run['val']['macro_f1']:.4f} test_F1={run['test']['macro_f1']:.4f} "
                f"({run['train_time_sec']}s)",
                flush=True,
            )
        val_f1s = [r["val"]["macro_f1"] for r in runs]
        test_f1s = [r["test"]["macro_f1"] for r in runs]
        test_accs = [r["test"]["accuracy"] for r in runs]
        results[model_name] = {
            "runs": runs,
            "val_macro_f1_mean": float(np.mean(val_f1s)),
            "val_macro_f1_std": float(np.std(val_f1s, ddof=1)),
            "test_macro_f1_mean": float(np.mean(test_f1s)),
            "test_macro_f1_std": float(np.std(test_f1s, ddof=1)),
            "test_accuracy_mean": float(np.mean(test_accs)),
            "test_accuracy_std": float(np.std(test_accs, ddof=1)),
        }
        # 选验证集最好的 seed 作为该模型代表
        best_run = max(runs, key=lambda r: r["val"]["macro_f1"])
        best_ckpt = torch.load(
            CKPT / f"{model_name}_seed{best_run['seed']}.pt",
            map_location="cpu",
            weights_only=False,
        )
        torch.save(best_ckpt, CKPT / f"{model_name}_best.pt")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-deep", action="store_true")
    parser.add_argument("--skip-classical", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    train, test, ood_dev, ood_test = load_data()
    X_tr, X_val, y_tr, y_val = split_train_val(train)
    X_test = [r["question"] for r in test]
    y_test = np.array([LABEL2ID[r["intent"]] for r in test])
    X_ood_dev = [r["question"] for r in ood_dev]
    X_ood_test = [r["question"] for r in ood_test]

    print(
        f"train={len(X_tr)} val={len(X_val)} test={len(X_test)} "
        f"ood_dev={len(X_ood_dev)} ood_test={len(X_ood_test)}",
        flush=True,
    )

    all_results = {
        "seed": SEED,
        "labels": LABELS,
        "split": {
            "train": len(X_tr),
            "val": len(X_val),
            "test": len(X_test),
            "ood_dev": len(X_ood_dev),
            "ood_test": len(X_ood_test),
        },
        "classical": {},
        "deep": {},
    }

    if not args.skip_classical:
        all_results["classical"] = train_classical(
            X_tr, y_tr, X_val, y_val, X_test, y_test, X_ood_dev, X_ood_test
        )

    if not args.skip_deep:
        all_results["deep"] = train_deep(
            X_tr, y_tr, X_val, y_val, X_test, y_test, X_ood_dev, X_ood_test
        )

    # 选验证集 macro-F1 最高的模型作为部署模型
    candidates = []
    for name, res in all_results["classical"].items():
        candidates.append(
            {
                "name": name,
                "kind": "classical",
                "val_macro_f1": res["val"]["macro_f1"],
                "checkpoint": res["checkpoint"],
            }
        )
    for name, res in all_results["deep"].items():
        best_run = max(res["runs"], key=lambda r: r["val"]["macro_f1"])
        candidates.append(
            {
                "name": name,
                "kind": "deep",
                "val_macro_f1": best_run["val"]["macro_f1"],
                "checkpoint": str(
                    (CKPT / f"{name}_best.pt").relative_to(ROOT)
                ),
            }
        )
    # 验证集差异在 0.005 以内视为并列，优先更轻量/更易部署的 TextCNN
    tie_order = {"textcnn": 0, "bilstm": 1, "transformer": 2, "tfidf_lr": 3, "tfidf_svm": 4}
    best_val = max(c["val_macro_f1"] for c in candidates)
    near = [c for c in candidates if best_val - c["val_macro_f1"] <= 0.005]
    best = min(near, key=lambda c: tie_order.get(c["name"], 9))
    all_results["model_choice"] = best
    all_results["elapsed_sec"] = round(time.time() - t_start, 1)

    (METRICS / "intent_results.json").write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (METRICS / "model_choice.json").write_text(
        json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== model choice ===", flush=True)
    print(json.dumps(best, ensure_ascii=False, indent=2), flush=True)
    print(f"total elapsed {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
