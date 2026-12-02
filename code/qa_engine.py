# -*- coding: utf-8 -*-
"""端到端 FAQ 问答引擎：意图识别 + 混合检索 + 槽位 + 置信度拒识 + 多轮上下文。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from models import build_model
from preprocess import encode_text, normalize_text
from retrieval import FAQRetriever
from slots import (
    ORDER_INTENTS,
    ORDER_RE,
    asks_for_order_id,
    extract_slots,
    format_order_reply,
    has_domain_keyword,
    is_followup,
    product_reply,
    rule_intent_override,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "results" / "checkpoints"
METRICS = ROOT / "results" / "metrics"

FALLBACK_REPLY = (
    "抱歉，我主要处理本店的物流、退换货、发票、支付、优惠券、商品咨询等售后问题，"
    "这个问题暂时超出了我的服务范围。您可以换个说法，或回复“转人工”联系人工客服。"
)


class IntentPredictor:
    """统一封装传统模型和深度模型。"""

    def __init__(self, choice_path: Path | None = None):
        choice_path = choice_path or (METRICS / "model_choice.json")
        self.choice = json.loads(choice_path.read_text(encoding="utf-8"))
        self.kind = self.choice["kind"]
        self.name = self.choice["name"]
        ckpt_path = ROOT / self.choice["checkpoint"]
        if self.kind == "classical":
            bundle = joblib.load(ckpt_path)
            self.pipeline = bundle["pipeline"]
            self.labels = bundle["labels"]
            self.model = None
            self.vocab = None
            self.max_len = 48
        else:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.labels = ckpt["labels"]
            self.vocab = ckpt["vocab"]
            self.max_len = ckpt.get("max_len", 48)
            self.model_name = ckpt["model_name"]
            self.model = build_model(self.model_name, len(self.vocab), len(self.labels))
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()
            self.pipeline = None

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if self.kind == "classical":
            return self.pipeline.predict_proba(texts)
        batch = torch.tensor(
            [encode_text(t, self.vocab, self.max_len) for t in texts],
            dtype=torch.long,
        )
        with torch.no_grad():
            logits = self.model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    def predict_one(self, text: str) -> tuple[str, float, dict[str, float]]:
        probs = self.predict_proba([text])[0]
        idx = int(probs.argmax())
        intent = self.labels[idx]
        conf = float(probs[idx])
        return intent, conf, {lab: float(p) for lab, p in zip(self.labels, probs)}


class QAEngine:
    def __init__(
        self,
        predictor: IntentPredictor | None = None,
        alpha: float | None = None,
        beta: float | None = None,
        tau_intent: float | None = None,
        tau_lexical: float | None = None,
        use_rules: bool = True,
        use_domain_gate: bool = True,
    ):
        self.predictor = predictor or IntentPredictor()
        self.use_rules = use_rules
        self.use_domain_gate = use_domain_gate
        cfg_path = METRICS / "retriever_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        self.alpha = alpha if alpha is not None else float(cfg.get("alpha", 0.5))
        self.beta = beta if beta is not None else float(cfg.get("beta", 2.0))
        self.retriever = FAQRetriever(alpha=self.alpha, beta=self.beta)
        th_path = METRICS / "threshold_config.json"
        th = json.loads(th_path.read_text(encoding="utf-8")) if th_path.exists() else {}
        self.tau_intent = (
            tau_intent if tau_intent is not None else float(th.get("tau_intent", 0.55))
        )
        self.tau_lexical = (
            tau_lexical if tau_lexical is not None else float(th.get("tau_lexical", 0.05))
        )

    def answer(self, query: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
        context = dict(context or {})
        query = (query or "").strip()
        if not query:
            return self._response(
                "请输入您想咨询的问题，例如“我的订单到哪了”“怎么退货”“能开发票吗”。",
                intent="unknown",
                intent_name="空输入",
                confidence=0.0,
                lexical_score=0.0,
                sources=[],
                need_human=False,
                context=context,
            )

        slots = extract_slots(query)
        # 直接输入订单号：按订单查询处理
        if ORDER_RE.fullmatch(query.strip()):
            slots["order_id"] = query.strip().upper()
            intent, confidence, intent_probs = "order_tracking", 1.0, {"order_tracking": 1.0}
            used_context = False
        else:
            intent, confidence, intent_probs = self.predictor.predict_one(query)
            used_context = False
            # 领域规则后处理：处理“退货+运费”“积分+优惠券”等多意图问法
            rule_intent = rule_intent_override(query) if self.use_rules else None
            if rule_intent:
                if rule_intent != intent:
                    intent_probs = dict(intent_probs)
                    intent_probs[rule_intent] = max(
                        float(intent_probs.get(rule_intent, 0.0)), 0.65
                    )
                    confidence = max(confidence, 0.65)
                intent = rule_intent

        # 多轮追问：低置信度时继承上一轮意图
        if (
            is_followup(query)
            and confidence < 0.55
            and context.get("last_intent")
            and intent != "human_service"
        ):
            intent = context["last_intent"]
            confidence = max(confidence, 0.56)
            used_context = True

        # 检索：优先取预测意图内的条目
        results = self.retriever.search(
            query,
            top_k=5,
            intent_probs=intent_probs,
            alpha=self.alpha,
            beta=self.beta,
            diversify=False,
        )
        same = [r for r in results if r["intent"] == intent]
        # 多轮追问时模型可能把“那什么时候到”判成物流时效；
        # 为了答案与右侧来源一致，若预测意图内没有命中，按意图强制召回几条。
        if not same and intent not in {"ood", "human_service"}:
            forced = self.retriever.search(
                query,
                top_k=5,
                intent_probs={intent: 1.0},
                alpha=0.0,
                beta=3.0,
            )
            same = [r for r in forced if r["intent"] == intent]
            if same:
                results = same + [r for r in results if r not in same]
        best = same[0] if same else (results[0] if results else None)
        lexical_score = float(best["lexical_score"]) if best else 0.0
        # 展示时优先列出预测意图内的命中，避免右侧来源与左侧答案不一致
        source_rows = same + [r for r in results if r not in same]
        sources = [
            {
                "faq_id": r["faq_id"],
                "intent": r["intent"],
                "intent_name": r.get("intent_name", r["intent"]),
                "question": r["question"],
                "answer": r["answer"],
                "score": round(float(r["score"]), 4),
                "lexical_score": round(float(r["lexical_score"]), 4),
            }
            for r in source_rows[:3]
        ]

        # 转人工
        if intent == "human_service":
            reply = (
                "已为您记录问题，正在转接人工客服。人工在线时间为 9:00-22:00，"
                "高峰期可能需要排队 1-5 分钟；您也可以留下订单号和问题描述，客服会尽快回复。"
            )
            return self._response(
                reply,
                intent=intent,
                intent_name=self._intent_name(intent),
                confidence=round(confidence, 4),
                lexical_score=round(lexical_score, 4),
                sources=sources,
                need_human=True,
                context=self._update_context(context, intent, slots, query),
                used_context=used_context,
            )

        # 三重拒识：领域门控 + 意图置信度 + 检索词面分数
        domain_ok = (
            has_domain_keyword(query)
            or (is_followup(query) and used_context)
            or (not self.use_domain_gate)
        )
        if not domain_ok:
            return self._response(
                FALLBACK_REPLY,
                intent="ood",
                intent_name="域外/低置信度",
                confidence=round(confidence, 4),
                lexical_score=round(lexical_score, 4),
                sources=sources,
                need_human=True,
                context=self._update_context(context, intent, slots, query),
                used_context=used_context,
            )
        if confidence < self.tau_intent or lexical_score < self.tau_lexical:
            return self._response(
                FALLBACK_REPLY,
                intent="ood",
                intent_name="域外/低置信度",
                confidence=round(confidence, 4),
                lexical_score=round(lexical_score, 4),
                sources=sources,
                need_human=True,
                context=self._update_context(context, intent, slots, query),
                used_context=used_context,
            )

        # 订单类槽位处理
        order_id = slots.get("order_id") or context.get("last_order")
        if intent in ORDER_INTENTS and slots.get("order_id"):
            order_text = format_order_reply(str(slots["order_id"]))
            base = best["answer"] if best else ""
            reply = f"{order_text}\n\n{base}" if base else order_text
            return self._response(
                reply,
                intent=intent,
                intent_name=self._intent_name(intent),
                confidence=round(confidence, 4),
                lexical_score=round(lexical_score, 4),
                sources=sources,
                need_human=False,
                context=self._update_context(context, intent, slots, query),
                used_context=used_context,
                slots=slots,
            )

        # 订单查询但没给订单号：只有明确问“我的订单/查订单”时才追问
        if intent == "order_tracking" and not slots.get("order_id") and asks_for_order_id(query):
            return self._response(
                "可以的，请提供订单号（SX 开头，例如 SX20261117001），我帮您查询物流状态；"
                "也可以直接在“我的订单-查看物流”中查看。",
                intent=intent,
                intent_name=self._intent_name(intent),
                confidence=round(confidence, 4),
                lexical_score=round(lexical_score, 4),
                sources=sources,
                need_human=False,
                context=self._update_context(context, intent, slots, query),
                used_context=used_context,
                slots=slots,
                clarification=True,
            )

        if intent == "order_tracking" and context.get("last_order") and is_followup(query):
            order_text = format_order_reply(str(context["last_order"]))
            return self._response(
                order_text,
                intent=intent,
                intent_name=self._intent_name(intent),
                confidence=round(confidence, 4),
                lexical_score=round(lexical_score, 4),
                sources=sources,
                need_human=False,
                context=self._update_context(context, intent, slots, query),
                used_context=True,
                slots=slots,
            )

        # 商品咨询附加库存/价格
        reply = best["answer"] if best else FALLBACK_REPLY
        if intent == "product_info" and slots.get("product"):
            extra = product_reply(str(slots["product"]))
            if extra:
                reply = f"{reply}\n\n【商品信息】{extra}"

        return self._response(
            reply,
            intent=intent,
            intent_name=self._intent_name(intent),
            confidence=round(confidence, 4),
            lexical_score=round(lexical_score, 4),
            sources=sources,
            need_human=False,
            context=self._update_context(context, intent, slots, query),
            used_context=used_context,
            slots=slots,
        )

    def _intent_name(self, intent: str) -> str:
        for it in json.loads((ROOT / "data" / "raw" / "intents.json").read_text(encoding="utf-8")):
            if it["id"] == intent:
                return it["name"]
        return intent

    def _update_context(
        self, context: dict, intent: str, slots: dict[str, Any], query: str
    ) -> dict:
        ctx = dict(context)
        if intent and intent != "ood":
            ctx["last_intent"] = intent
        if slots.get("order_id"):
            ctx["last_order"] = slots["order_id"]
        elif ORDER_RE.search(query):
            ctx["last_order"] = ORDER_RE.search(query).group(0).upper()
        if slots.get("product"):
            ctx["last_product"] = slots["product"]
        ctx["turn"] = int(ctx.get("turn", 0)) + 1
        return ctx

    def _response(
        self,
        reply: str,
        intent: str,
        intent_name: str,
        confidence: float,
        lexical_score: float,
        sources: list[dict],
        need_human: bool,
        context: dict,
        used_context: bool = False,
        slots: dict | None = None,
        clarification: bool = False,
    ) -> dict[str, Any]:
        return {
            "reply": reply,
            "intent": intent,
            "intent_name": intent_name,
            "confidence": confidence,
            "lexical_score": lexical_score,
            "sources": sources,
            "need_human": need_human,
            "clarification": clarification,
            "used_context": used_context,
            "slots": slots or {},
            "context": context,
        }


if __name__ == "__main__":
    engine = QAEngine()
    ctx = {}
    for q in [
        "你好，我的订单 SX20261117001 到哪了？",
        "那什么时候能送到？",
        "我要退货，运费谁出？",
        "今天天气怎么样？",
    ]:
        r = engine.answer(q, ctx)
        ctx = r["context"]
        print("\nQ:", q)
        print("A:", r["reply"])
        print(
            "intent:", r["intent"],
            "conf:", r["confidence"],
            "lexical:", r["lexical_score"],
            "human:", r["need_human"],
        )
