(() => {
  const messagesEl = document.getElementById("messages");
  const form = document.getElementById("chat-form");
  const input = document.getElementById("input");
  const resetBtn = document.getElementById("reset");
  const intentEl = document.getElementById("intent");
  const confidenceEl = document.getElementById("confidence");
  const confidenceFill = document.getElementById("confidence-fill");
  const lexicalEl = document.getElementById("lexical");
  const contextEl = document.getElementById("context");
  const sourcesEl = document.getElementById("sources");
  const sourceCountEl = document.getElementById("source-count");

  const state = { context: {}, busy: false };
  const WELCOME =
    "您好，我是星选商城客服小星。我可以帮您查询订单物流、处理退换货、解释运费/发票/优惠券规则。\n" +
    "您可以直接输入问题，或点击下方的快捷问题。";

  function tag(text, cls = "") {
    const span = document.createElement("span");
    span.className = "tag " + cls;
    span.textContent = text;
    return span;
  }

  function addMessage(role, text, meta = {}) {
    const wrap = document.createElement("div");
    wrap.className = "msg " + role;

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.textContent = role === "user" ? "我" : "星";

    const bubbleWrap = document.createElement("div");
    bubbleWrap.className = "bubble-wrap";

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    bubbleWrap.appendChild(bubble);

    const metaEl = document.createElement("div");
    metaEl.className = "meta";
    if (meta.intentName) {
      metaEl.appendChild(tag(meta.intentName + (meta.confidence != null ? ` · ${(meta.confidence * 100).toFixed(1)}%` : "")));
    }
    if (meta.usedContext) metaEl.appendChild(tag("多轮上下文", "context"));
    if (meta.clarification) metaEl.appendChild(tag("需补充订单号", "context"));
    if (meta.needHuman) metaEl.appendChild(tag(meta.intent === "human_service" ? "转人工" : "拒识 / 转人工", "human"));
    if (metaEl.children.length) bubbleWrap.appendChild(metaEl);

    wrap.appendChild(avatar);
    wrap.appendChild(bubbleWrap);
    messagesEl.appendChild(wrap);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return wrap;
  }

  function showTyping() {
    const wrap = document.createElement("div");
    wrap.className = "msg assistant";
    wrap.innerHTML =
      '<div class="msg-avatar">星</div>' +
      '<div class="bubble-wrap"><div class="bubble typing">' +
      '<span class="dot"></span><span class="dot"></span><span class="dot"></span>' +
      "</div></div>";
    messagesEl.appendChild(wrap);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return wrap;
  }

  function updatePanel(data) {
    const intent = data.intent_name || "—";
    intentEl.textContent = intent;

    const conf = Number(data.confidence || 0);
    confidenceEl.textContent = (conf * 100).toFixed(1) + "%";
    confidenceFill.style.width = Math.min(100, Math.max(2, conf * 100)) + "%";
    lexicalEl.textContent = Number(data.lexical_score || 0).toFixed(3);

    const ctx = data.context || {};
    const parts = [];
    if (ctx.last_order) parts.push("订单 " + ctx.last_order);
    if (ctx.turn) parts.push("第 " + ctx.turn + " 轮");
    contextEl.textContent = parts.length ? parts.join(" · ") : "—";

    const sources = data.sources || [];
    sourceCountEl.textContent = sources.length ? `${sources.length} 条` : "Top-3";
    if (!sources.length) {
      sourcesEl.innerHTML = '<div class="empty">发送问题后显示召回来源</div>';
      return;
    }
    sourcesEl.innerHTML = "";
    sources.forEach((s) => {
      const card = document.createElement("div");
      card.className = "source";

      const top = document.createElement("div");
      top.className = "source-top";
      const rank = document.createElement("span");
      rank.className = "rank";
      rank.textContent = s.rank || "·";
      const intentTag = document.createElement("span");
      intentTag.className = "source-intent";
      intentTag.textContent = s.intent_name || s.intent;
      const score = document.createElement("span");
      score.className = "source-score";
      score.textContent = Number(s.score || 0).toFixed(3);
      top.appendChild(rank);
      top.appendChild(intentTag);
      top.appendChild(score);

      const q = document.createElement("div");
      q.className = "source-q";
      q.textContent = s.question;

      card.appendChild(top);
      card.appendChild(q);
      sourcesEl.appendChild(card);
    });
  }

  function addWelcomePanel() {
    const grid = document.createElement("div");
    grid.className = "welcome-grid";
    const items = [
      ["订单物流", "输入订单号，实时查询轨迹", "我的订单 SX20261117001 到哪了？"],
      ["退换货", "7 天无理由 / 退款时效", "怎么退货？"],
      ["发票优惠", "发票、优惠券、积分规则", "能开发票吗？"],
    ];
    items.forEach(([title, sub, q], idx) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "feature";
      card.innerHTML = `<span class="feature-no">0${idx + 1}</span><b>${title}</b><span>${sub}</span>`;
      card.addEventListener("click", () => send(q));
      grid.appendChild(card);
    });
    messagesEl.appendChild(grid);
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function resetUI() {
    state.context = {};
    messagesEl.innerHTML = "";
    addMessage("assistant", WELCOME);
    addWelcomePanel();
    updatePanel({ intent_name: "—", confidence: 0, lexical_score: 0, context: {}, sources: [] });
    input.value = "";
    input.focus();
  }

  async function send(text) {
    const msg = (text || "").trim();
    if (!msg || state.busy) return;
    state.busy = true;
    input.value = "";
    addMessage("user", msg);
    const typing = showTyping();
    const minDelay = new Promise((resolve) => setTimeout(resolve, 260));

    try {
      const [res] = await Promise.all([
        fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: msg, context: state.context }),
        }),
        minDelay,
      ]);
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      typing.remove();
      state.context = data.context || {};
      addMessage("assistant", data.reply, {
        intent: data.intent,
        intentName: data.intent_name,
        confidence: data.confidence,
        usedContext: data.used_context,
        clarification: data.clarification,
        needHuman: data.need_human,
      });
      updatePanel(data);
    } catch (err) {
      typing.remove();
      addMessage("assistant", "服务暂时不可用，请确认后端已启动后重试。");
      console.error(err);
    } finally {
      state.busy = false;
      input.focus();
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    send(input.value);
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => send(chip.dataset.q || chip.textContent));
  });

  resetBtn.addEventListener("click", resetUI);

  resetUI();
})();
