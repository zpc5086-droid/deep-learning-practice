# -*- coding: utf-8 -*-
"""Flask Web Demo：星选商城智能客服。

启动：
    python code/app.py
然后访问 http://127.0.0.1:7860
"""
from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from qa_engine import QAEngine

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"

app = Flask(
    __name__,
    template_folder=str(DEMO / "templates"),
    static_folder=str(DEMO / "static"),
)
app.config["JSON_AS_ASCII"] = False

# 启动时加载一次模型/索引，避免每次请求重复加载
engine = QAEngine()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model": engine.predictor.choice,
            "kb_size": len(engine.retriever.kb),
            "threshold": {
                "tau_intent": engine.tau_intent,
                "tau_lexical": engine.tau_lexical,
            },
            "retrieval": {"alpha": engine.alpha, "beta": engine.beta},
        }
    )


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    context = payload.get("context") or {}
    if not isinstance(context, dict):
        context = {}
    if len(message) > 500:
        message = message[:500]
    result = engine.answer(message, context)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True)
