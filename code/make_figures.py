# -*- coding: utf-8 -*-
"""生成报告所需图表：数据概览、模型对比、训练曲线、混淆矩阵、检索/拒识消融、架构图。"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from preprocess import load_jsonl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
METRICS = ROOT / "results" / "metrics"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

COLORS = ["#2E5E8C", "#D9822B", "#4C956C", "#B23A48", "#7B6D8D", "#4D9DE0"]
INTENT_SHORT = {
    "shipping_time": "物流时效",
    "shipping_fee": "运费规则",
    "dispatch_time": "发货时间",
    "order_tracking": "订单查询",
    "address_change": "修改地址",
    "order_cancel": "取消订单",
    "refund": "退款",
    "return": "退货",
    "exchange": "换货",
    "quality_issue": "质量问题",
    "invoice": "发票",
    "payment": "支付方式",
    "coupon": "优惠券",
    "points": "积分会员",
    "product_info": "商品咨询",
    "warranty": "保修售后",
    "human_service": "转人工",
    "complaint": "投诉建议",
    "promotion": "促销活动",
    "delivery_area": "配送范围",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fig_dataset_overview():
    stats = load_json(ROOT / "data" / "processed" / "dataset_stats.json")
    train = load_jsonl(RAW / "train_queries.jsonl")
    dev = load_jsonl(RAW / "dev_queries.jsonl")
    test = load_jsonl(RAW / "test_queries.jsonl")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    splits = ["知识库", "训练", "开发", "测试"]
    nums = [stats["num_kb"], stats["num_train"], stats["num_dev"], stats["num_test"]]
    bars = axes[0].bar(splits, nums, color=COLORS[:4], width=0.62)
    for b, n in zip(bars, nums):
        axes[0].text(b.get_x() + b.get_width() / 2, n + 6, str(n), ha="center", fontsize=9)
    axes[0].set_title("数据规模", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("问法条数")
    axes[0].set_ylim(0, max(nums) * 1.18)

    lengths = {
        "训练": [len(r["question"]) for r in train],
        "开发": [len(r["question"]) for r in dev],
        "测试": [len(r["question"]) for r in test],
    }
    bins = np.arange(0, 36, 2)
    for i, (k, v) in enumerate(lengths.items()):
        axes[1].hist(v, bins=bins, alpha=0.55, label=k, color=COLORS[i])
    axes[1].set_title("问法长度分布", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("字符数")
    axes[1].set_ylabel("频数")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig01_dataset_overview.png", bbox_inches="tight")
    plt.close(fig)


def fig_intent_distribution():
    train = load_jsonl(RAW / "train_queries.jsonl")
    test = load_jsonl(RAW / "test_queries.jsonl")
    labels = list(INTENT_SHORT.keys())
    tr = Counter(r["intent"] for r in train)
    te = Counter(r["intent"] for r in test)
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.barh(y - 0.2, [tr.get(k, 0) for k in labels], height=0.38, label="训练", color=COLORS[0])
    ax.barh(y + 0.2, [te.get(k, 0) for k in labels], height=0.38, label="测试", color=COLORS[1])
    ax.set_yticks(y)
    ax.set_yticklabels([INTENT_SHORT[k] for k in labels], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("问法条数")
    ax.set_title("20 类意图的训练/测试分布（每类训练 21 条、测试 6 条）", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig02_intent_distribution.png", bbox_inches="tight")
    plt.close(fig)


def fig_model_comparison():
    res = load_json(ROOT / "results" / "metrics" / "intent_results.json")
    names, f1s, f1err, accs, accerr = [], [], [], [], []
    for key, label in [
        ("tfidf_lr", "TF-IDF+LR"),
        ("tfidf_svm", "TF-IDF+SVM"),
    ]:
        r = res["classical"][key]
        names.append(label)
        f1s.append(r["test"]["macro_f1"])
        f1err.append(0.0)
        accs.append(r["test"]["accuracy"])
        accerr.append(0.0)
    for key, label in [
        ("textcnn", "TextCNN"),
        ("bilstm", "BiLSTM-Attn"),
        ("transformer", "Transformer"),
    ]:
        r = res["deep"][key]
        names.append(label)
        f1s.append(r["test_macro_f1_mean"])
        f1err.append(r["test_macro_f1_std"])
        accs.append(r["test_accuracy_mean"])
        accerr.append(r["test_accuracy_std"])

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10.4, 4.4))
    w = 0.36
    b1 = ax.bar(x - w / 2, accs, w, yerr=accerr, capsize=3, label="Accuracy", color=COLORS[0])
    b2 = ax.bar(x + w / 2, f1s, w, yerr=f1err, capsize=3, label="Macro-F1", color=COLORS[1])
    for bars, errs in ((b1, accerr), (b2, f1err)):
        for b, e in zip(bars, errs):
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + e + 0.012,
                f"{h:.3f}",
                ha="center",
                fontsize=7.5,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0.78, 1.06)
    ax.set_ylabel("测试集指标")
    ax.set_title("意图分类模型对比（深度模型为 5 个随机种子的 mean±std）", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig03_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_training_curves():
    res = load_json(ROOT / "results" / "metrics" / "intent_results.json")
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    for i, key in enumerate(["textcnn", "bilstm", "transformer"]):
        runs = res["deep"][key]["runs"]
        max_ep = max(len(r["history"]) for r in runs)
        vals = np.full((len(runs), max_ep), np.nan)
        for j, r in enumerate(runs):
            for h in r["history"]:
                vals[j, h["epoch"] - 1] = h["val_macro_f1"]
        mean = np.nanmean(vals, axis=0)
        std = np.nanstd(vals, axis=0)
        ep = np.arange(1, max_ep + 1)
        ax.plot(ep, mean, marker="o", ms=3, label=key.upper(), color=COLORS[i])
        ax.fill_between(ep, mean - std, mean + std, alpha=0.16, color=COLORS[i])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("验证集 Macro-F1")
    ax.set_title("深度模型训练过程（5 个种子的均值±标准差）", fontsize=12, fontweight="bold")
    ax.set_ylim(0.55, 1.0)
    ax.grid(linestyle="--", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig04_training_curves.png", bbox_inches="tight")
    plt.close(fig)


def fig_confusion_matrix():
    d = load_json(METRICS / "e2e_results.json")
    cm = np.array(d["test"]["confusion_matrix"], dtype=int)
    labels = [INTENT_SHORT[k] for k in INTENT_SHORT]
    fig, ax = plt.subplots(figsize=(9.8, 8.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7.5)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("预测意图")
    ax.set_ylabel("真实意图")
    ax.set_title("端到端测试集混淆矩阵（120 条，准确率 98.3%）", fontsize=12, fontweight="bold")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6.5,
                        color="white" if cm[i, j] > 2 else "#1f1f1f")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig05_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)


def fig_per_class_f1():
    d = load_json(METRICS / "e2e_results.json")
    per = d["test"]["per_class"]
    labels = list(INTENT_SHORT.keys())
    vals = [per[k]["f1-score"] for k in labels]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    bars = ax.barh(y, vals, color=[COLORS[0] if v >= 0.99 else COLORS[1] for v in vals], height=0.62)
    for b, v in zip(bars, vals):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels([INTENT_SHORT[k] for k in labels], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0.9, 1.03)
    ax.set_xlabel("测试集 F1")
    ax.set_title("各意图 F1（端到端）", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig06_per_class_f1.png", bbox_inches="tight")
    plt.close(fig)


def fig_retrieval_ablation():
    d = load_json(METRICS / "e2e_results.json")
    lex = d["retrieval_ablation"]["lexical_only"]
    hyb = d["retrieval_ablation"]["hybrid_with_intent_prior"]
    metrics = ["recall@1", "recall@3", "mrr"]
    names = ["Recall@1", "Recall@3", "MRR"]
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    b1 = ax.bar(x - 0.18, [lex[m] for m in metrics], 0.34, label="纯词面检索", color=COLORS[3])
    b2 = ax.bar(x + 0.18, [hyb[m] for m in metrics], 0.34, label="+意图先验", color=COLORS[2])
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}",
                    ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("分数")
    ax.set_title("检索消融：纯词面 vs 融合意图先验", fontsize=12, fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig07_retrieval_ablation.png", bbox_inches="tight")
    plt.close(fig)


def fig_ood():
    d = load_json(METRICS / "e2e_results.json")
    labels = ["明显域外\n(30条)", "含领域词边界\n(15条)"]
    vals = [d["ood_test"]["rejection_rate"], (d.get("hard_ood_test") or {}).get("rejection_rate", 0)]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    bars = ax.bar(labels, vals, color=[COLORS[2], COLORS[1]], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.1%}", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("拒识率")
    ax.set_title("域外拒识：关键词门控的收益与边界", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig08_ood_rejection.png", bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="#EAF1F8", ec="#2E5E8C", fs=9):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       linewidth=1.2, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#1f1f1f")


def arrow(ax, x1, y1, x2, y2, color="#555555"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                 linewidth=1.1, color=color, shrinkA=1, shrinkB=1))


def fig_system_architecture():
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes = [
        (0.02, 0.40, 0.14, 0.20, "用户问法\n(Web Demo)"),
        (0.20, 0.40, 0.14, 0.20, "文本预处理\n归一化/去礼貌前缀\n槽位抽取"),
        (0.38, 0.62, 0.16, 0.20, "意图分类\nTextCNN\n(20 类)"),
        (0.38, 0.20, 0.16, 0.20, "混合检索\nBM25 + 字符 TF-IDF\n+ 意图先验"),
        (0.60, 0.41, 0.16, 0.20, "融合与门控\n置信度/领域词/检索分\n多轮上下文"),
        (0.82, 0.62, 0.16, 0.20, "答案生成\nFAQ 答案 + 订单/商品槽位"),
        (0.82, 0.20, 0.16, 0.20, "拒识/转人工\n低置信度/域外"),
    ]
    for b in boxes:
        box(ax, *b, fs=8.5)
    arrow(ax, 0.16, 0.50, 0.20, 0.50)
    arrow(ax, 0.34, 0.53, 0.38, 0.68)
    arrow(ax, 0.34, 0.47, 0.38, 0.30)
    arrow(ax, 0.54, 0.70, 0.60, 0.56)
    arrow(ax, 0.54, 0.30, 0.60, 0.44)
    arrow(ax, 0.76, 0.56, 0.82, 0.68)
    arrow(ax, 0.76, 0.44, 0.82, 0.30)
    # KB and context side boxes
    box(ax, 0.20, 0.08, 0.32, 0.09, "FAQ 知识库 300 条 / 20 类意图", fc="#FFF4E6", ec="#D9822B", fs=8)
    arrow(ax, 0.36, 0.17, 0.44, 0.20)
    box(ax, 0.60, 0.08, 0.32, 0.09, "多轮上下文：last_order / last_intent", fc="#FFF4E6", ec="#D9822B", fs=8)
    arrow(ax, 0.68, 0.17, 0.68, 0.41)
    ax.set_title("电商客服 FAQ 自动问答系统总体架构", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig09_system_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig_textcnn_architecture():
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.02, 0.35, 0.12, 0.28, "输入\n字符序列\nmax_len=48", fs=8)
    box(ax, 0.17, 0.35, 0.12, 0.28, "Embedding\n128 维", fs=8.5)
    for i, (y, k) in enumerate([(0.62, 2), (0.38, 3), (0.14, 4)]):
        box(ax, 0.33, y, 0.15, 0.18, f"Conv2D\n{k}×128 / 100", fs=7.5)
        box(ax, 0.52, y, 0.12, 0.18, "MaxPool\n+ ReLU", fs=7.5)
        arrow(ax, 0.45, y + 0.09, 0.52, y + 0.09)
    arrow(ax, 0.14, 0.49, 0.17, 0.49)
    arrow(ax, 0.29, 0.49, 0.33, 0.71)
    arrow(ax, 0.29, 0.49, 0.33, 0.47)
    arrow(ax, 0.29, 0.49, 0.33, 0.23)
    box(ax, 0.68, 0.38, 0.12, 0.24, "Concat\n300 维", fs=8)
    box(ax, 0.83, 0.38, 0.14, 0.24, "Dropout 0.5\nFC → 20 类", fs=8)
    arrow(ax, 0.64, 0.71, 0.68, 0.54)
    arrow(ax, 0.64, 0.47, 0.68, 0.50)
    arrow(ax, 0.64, 0.23, 0.68, 0.46)
    arrow(ax, 0.80, 0.50, 0.83, 0.50)
    ax.set_title("TextCNN 意图分类网络结构", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig10_textcnn_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig_threshold():
    data = load_json(METRICS / "threshold_tuning.json")
    grid = data["grid"]
    # 固定 tau_lexical=0 时，观察覆盖/拒识随 tau_intent 的变化
    rows = [g for g in grid if abs(g["tau_lexical"]) < 1e-9]
    rows.sort(key=lambda x: x["tau_intent"])
    x = [r["tau_intent"] for r in rows]
    cov = [r["dev_coverage"] for r in rows]
    rej = [r["ood_dev_rejection"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(x, cov, marker="o", label="开发集覆盖率", color=COLORS[0])
    ax.plot(x, rej, marker="s", label="OOD 开发集拒识率", color=COLORS[3])
    ax.set_xlabel("意图置信度阈值 τ")
    ax.set_ylabel("比例")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("置信度阈值与覆盖率/拒识率的权衡", fontsize=12, fontweight="bold")
    ax.grid(linestyle="--", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig11_threshold_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def main():
    fig_dataset_overview()
    fig_intent_distribution()
    fig_model_comparison()
    fig_training_curves()
    fig_confusion_matrix()
    fig_per_class_f1()
    fig_retrieval_ablation()
    fig_ood()
    fig_system_architecture()
    fig_textcnn_architecture()
    fig_threshold()
    print("figures written to", FIG)
    for p in sorted(FIG.glob("*.png")):
        print(p.name, p.stat().st_size)


if __name__ == "__main__":
    main()
