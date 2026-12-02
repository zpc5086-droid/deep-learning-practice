# -*- coding: utf-8 -*-
"""中文客服问法的预处理、分词与字符级编码。"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable

import jieba

jieba.setLogLevel(20)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# 领域词，避免“七天无理由”“价保”等被切碎
DOMAIN_WORDS = [
    "七天无理由",
    "7天无理由",
    "增值税专用发票",
    "电子发票",
    "纸质发票",
    "发票抬头",
    "订单号",
    "订单状态",
    "物流轨迹",
    "配送范围",
    "偏远地区",
    "满减",
    "价保",
    "包邮",
    "运费",
    "发货",
    "发货时间",
    "退款",
    "退货",
    "换货",
    "售后",
    "保修",
    "维修",
    "优惠券",
    "新人券",
    "积分",
    "会员",
    "转人工",
    "人工客服",
    "货到付款",
    "分期",
    "云闪付",
    "花呗",
    "信用卡",
    "顺丰",
    "中通",
    "京东物流",
    "圆通",
    "驿站",
    "拒收",
    "签收",
    "补发",
    "差价",
    "赠品",
    "保价",
    "预售",
    "现货",
    "大促",
    "质量问题",
    "人为损坏",
    "过保",
]
for _w in DOMAIN_WORDS:
    jieba.add_word(_w)

COURTESY_PREFIXES = [
    "麻烦问一下，",
    "我想咨询一下，",
    "我想问一下，",
    "请问一下，",
    "麻烦问下，",
    "请问，",
    "你好，",
    "您好，",
    "你好",
    "您好",
    "麻烦问一下",
    "我想咨询一下",
    "我想问一下",
    "请问一下",
]

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
ORDER_RE = re.compile(r"SX\d{6,}", re.I)
PHONE_RE = re.compile(r"1[3-9]\d{9}")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
PUNCT_RE = re.compile(r"[^\w\u4e00-\u9fff]+", re.U)
SPACE_RE = re.compile(r"\s+", re.U)


def strip_courtesy(text: str) -> str:
    """去掉与意图无关的礼貌前缀。"""
    s = text.strip()
    changed = True
    while changed:
        changed = False
        for p in COURTESY_PREFIXES:
            if s.startswith(p):
                s = s[len(p) :].lstrip("，,。.！!？? ")
                changed = True
                break
    return s


def normalize_text(text: str, keep_punct: bool = False) -> str:
    """归一化问法，供分类/检索使用。

    - NFKC、转小写
    - 去除礼貌前缀
    - URL/邮箱/订单号/手机号/数字替换为占位符，提升泛化
    - 去除标点（可选保留）
    """
    s = unicodedata.normalize("NFKC", str(text)).strip().lower()
    s = strip_courtesy(s)
    s = URL_RE.sub(" 链接 ", s)
    s = EMAIL_RE.sub(" 邮箱 ", s)
    s = ORDER_RE.sub(" 订单号 ", s)
    s = PHONE_RE.sub(" 电话 ", s)
    s = NUM_RE.sub(" 数字 ", s)
    if not keep_punct:
        s = PUNCT_RE.sub(" ", s)
    s = SPACE_RE.sub(" ", s).strip()
    return s


def tokenize(text: str) -> list[str]:
    """jieba 分词，输入应为 normalize_text 后的文本。"""
    return [t for t in jieba.lcut(text) if t.strip()]


def tokenize_raw(text: str) -> list[str]:
    """先归一化再分词，便于 TfidfVectorizer 直接调用。"""
    return tokenize(normalize_text(text))


def build_char_vocab(texts: Iterable[str], min_freq: int = 1) -> dict[str, int]:
    """字符级词表；0 pad，1 unk，2 cls。"""
    counter = Counter()
    for t in texts:
        counter.update(list(normalize_text(t)))
    vocab = {"<pad>": 0, "<unk>": 1, "<cls>": 2}
    for ch, freq in counter.most_common():
        if freq >= min_freq and ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int = 48) -> list[int]:
    chars = list(normalize_text(text))
    ids = [vocab.get(ch, 1) for ch in chars[:max_len]]
    if len(ids) < max_len:
        ids += [0] * (max_len - len(ids))
    return ids


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_intents() -> list[dict]:
    return json.loads((RAW / "intents.json").read_text(encoding="utf-8"))


def label_list() -> list[str]:
    return [it["id"] for it in load_intents()]


if __name__ == "__main__":
    samples = [
        "你好，我想问一下，订单 SX20261117001 到哪了？",
        "麻烦问一下，满 99 元包邮吗？",
        "增值税专用发票怎么开？",
    ]
    for s in samples:
        print(s)
        print("  normalized:", normalize_text(s))
        print("  tokens:", tokenize_raw(s))
