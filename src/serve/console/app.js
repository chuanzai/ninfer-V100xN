(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));

  // 同一份前端支持两种部署：内嵌在 ninfer-serve:8080 的 /console/ 下时直连原生
  // API；独立开发服务器 :8081 下仍走 Python 聚合层的 /api/*。
  const EMBEDDED = location.pathname.indexOf("/console") === 0;
  const API = EMBEDDED
    ? {
        overview: "/console/api/overview",
        log: "/console/api/log",
        chat: "/v1/chat/completions",
        model: (action) => "/ninfer/model/" + action,
      }
    : {
        overview: "/api/overview",
        log: "/api/log",
        chat: "/api/chat",
        model: (action) => "/api/model/" + action,
      };

  const state = {
    view: "chat",
    overview: null,
    chats: [],
    activeId: null,
    streaming: false,
    pendingImages: [],
    poll: null,
    reqShowAll: false,
    lastBubblePaint: 0,
    settings: {
      apiKey: "", temperature: 0.6, topP: 0.8, topK: 20,
      maxTokens: 4096, effort: "none", stream: true,
    },
  };

  // ---------------------------------------------------------------- storage
  function load(key, fallback) {
    try {
      const raw = localStorage.getItem("ninfer." + key);
      return raw ? JSON.parse(raw) : fallback;
    } catch (e) { return fallback; }
  }
  function save(key, value) {
    try { localStorage.setItem("ninfer." + key, JSON.stringify(value)); } catch (e) {}
  }
  function uid() { return Math.random().toString(36).slice(2, 10); }

  // ------------------------------------------------------------------ chat
  function activeChat() {
    let chat = state.chats.find((c) => c.id === state.activeId);
    if (!chat) {
      chat = { id: uid(), title: "新对话", messages: [], ts: Date.now() };
      state.chats.unshift(chat);
      state.activeId = chat.id;
      persistChats();
    }
    return chat;
  }
  function persistChats() { save("chats", state.chats); save("active", state.activeId); }

  function contentText(content) {
    if (typeof content === "string") return content;
    if (Array.isArray(content)) {
      return content.filter((p) => p && p.type === "text").map((p) => p.text || "").join("\n");
    }
    return "";
  }
  function inlineMarkup(text) {
    return esc(text)
      .replace(/`([^`\n]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
      .replace(/\n/g, "<br>");
  }
  function renderText(content) {
    const text = contentText(content);
    const images = Array.isArray(content)
      ? content.filter((p) => p && p.type === "image_url").map((p) => p.image_url?.url || "")
      : [];
    let html = String(text).split("```").map((part, i) =>
      i % 2 ? `<pre><code>${esc(part)}</code></pre>` : inlineMarkup(part)
    ).join("");
    for (const url of images) {
      html += `<div><img src="${esc(url)}" alt="附件" style="max-height:220px;border-radius:6px;margin-top:6px"></div>`;
    }
    return html;
  }

  function renderChatList() {
    const list = $("chatList");
    if (!state.chats.length) {
      list.innerHTML = '<div class="hint" style="padding:10px">还没有会话</div>';
      return;
    }
    list.innerHTML = state.chats.map((c) => `
      <div class="chat-item ${c.id === state.activeId ? "active" : ""}" data-id="${esc(c.id)}">
        <span>${esc(c.title || "新对话")}</span>
        <button class="del-chat" data-id="${esc(c.id)}" title="删除">×</button>
      </div>`).join("");
  }

  function renderMessages() {
    const box = $("messages");
    const chat = state.chats.find((c) => c.id === state.activeId);
    if (!chat || !chat.messages.length) {
      box.innerHTML = `<div class="empty-state">
        <h2>ninfer 控制台</h2>
        <p>本地推理服务的对话与监控面板。<br>数据全部来自 ${esc(state.overview?.machine?.host || "显卡主机")} 上运行的服务。</p>
      </div>`;
      return;
    }
    box.innerHTML = chat.messages.map((m) => {
      const reasoning = m.reasoning
        ? `<details class="reasoning" ${state.streaming && m === chat.messages[chat.messages.length - 1] ? "open" : ""}>
             <summary>思考过程</summary><div>${renderText(m.reasoning)}</div></details>`
        : "";
      return `<div class="msg ${m.role === "user" ? "user" : "assistant"}" id="msg-${esc(m.id || "")}">
        <div class="msg-head"><strong>${m.role === "user" ? "你" : "ninfer"}</strong>
          <span>${m.ts ? new Date(m.ts).toLocaleTimeString("zh-CN", { hour12: false }) : ""}</span></div>
        <div class="msg-body">${reasoning}<div class="msg-content">${renderText(m.content)}</div></div>
      </div>`;
    }).join("");
    box.scrollTop = box.scrollHeight;
  }

  function paintBubble(msg) {
    const node = document.querySelector(`#msg-${CSS.escape(msg.id)} .msg-body`);
    if (!node) return;
    const reasoning = msg.reasoning
      ? `<details class="reasoning" open><summary>思考过程</summary><div>${renderText(msg.reasoning)}</div></details>` : "";
    node.innerHTML = reasoning + `<div class="msg-content">${renderText(msg.content)}</div>`;
    const box = $("messages");
    box.scrollTop = box.scrollHeight;
  }

  function syncSettings() {
    const s = state.settings;
    $("apiKey").value = s.apiKey;
    if ($("aboutApiKey")) $("aboutApiKey").value = s.apiKey;
    $("effort").value = s.effort;
    $("temperature").value = s.temperature;
    $("topP").value = s.topP;
    $("topK").value = s.topK;
    $("maxTokens").value = s.maxTokens;
    $("streamChk").checked = s.stream;
    $("temperatureOut").textContent = Number(s.temperature).toFixed(2);
    $("topPOut").textContent = Number(s.topP).toFixed(2);
    $("topKOut").textContent = s.topK;
  }
  function persistSettings() { save("settings", state.settings); }

  function buildPayload(chat) {
    const s = state.settings;
    const messages = chat.messages.slice(0, -1).map((m) => {
      const item = { role: m.role, content: m.content };
      if (m.role === "assistant" && m.reasoning) item.reasoning_content = m.reasoning;
      return item;
    });
    const payload = {
      messages,
      stream: s.stream,
      temperature: Number(s.temperature),
      top_p: Number(s.topP),
      max_tokens: Number(s.maxTokens),
    };
    if (Number(s.topK) > 0) payload.top_k = Number(s.topK);
    // Qwen3.8 只有 none / low / medium / xhigh 四档；high、max 会被服务端归一为 xhigh，
    // 这里直接发送真实档位，避免界面上出现模型并不支持的选项。
    payload.reasoning_effort = s.effort || "none";
    const model = state.overview?.health?.model;
    if (model) payload.model = model;
    return payload;
  }

  async function sendMessage() {
    if (state.streaming) return;
    const text = $("prompt").value.trim();
    if (!text && !state.pendingImages.length) return;

    const chat = activeChat();
    let content = text;
    if (state.pendingImages.length) {
      content = [];
      if (text) content.push({ type: "text", text });
      for (const url of state.pendingImages) content.push({ type: "image_url", image_url: { url } });
    }
    chat.messages.push({ id: uid(), role: "user", content, ts: Date.now() });
    if (chat.messages.length === 1) chat.title = (text || "图片会话").slice(0, 26);
    const reply = { id: uid(), role: "assistant", content: "", reasoning: "", ts: Date.now() };
    chat.messages.push(reply);

    $("prompt").value = "";
    state.pendingImages = [];
    state.streaming = true;
    $("sendBtn").disabled = true;
    $("sendBtn").textContent = "生成中";
    persistChats();
    renderChatList();
    renderMessages();

    try {
      const headers = { "Content-Type": "application/json" };
      if (EMBEDDED) {
        // 同源直连原生端点：服务端按 Authorization: Bearer 校验。
        if (state.settings.apiKey) {
          headers.Authorization = "Bearer " + state.settings.apiKey;
        }
      } else {
        headers["X-Ninfer-Key"] = state.settings.apiKey;
      }
      const response = await fetch(API.chat, {
        method: "POST",
        headers,
        body: JSON.stringify(buildPayload(chat)),
      });
      if (!response.ok) {
        let detail = "";
        try { detail = (await response.json()).error || ""; } catch (e) {}
        throw new Error(`HTTP ${response.status} ${detail}`.trim());
      }

      if (!state.settings.stream) {
        const data = await response.json();
        const choice = data.choices?.[0]?.message || {};
        reply.content = choice.content || "";
        reply.reasoning = choice.reasoning_content || "";
      } else {
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        const handleBlock = (block) => {
          for (const line of block.split("\n")) {
            if (!line.startsWith("data:")) continue;
            const raw = line.slice(5).trim();
            if (!raw || raw === "[DONE]") continue;
            let obj;
            try { obj = JSON.parse(raw); } catch (e) { continue; }
            if (obj.error) throw new Error(obj.error.message || JSON.stringify(obj.error));
            const delta = obj.choices?.[0]?.delta || {};
            if (delta.content) reply.content += delta.content;
            if (delta.reasoning_content) reply.reasoning += delta.reasoning_content;
          }
        };
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          let index;
          while ((index = buffer.indexOf("\n\n")) >= 0) {
            handleBlock(buffer.slice(0, index));
            buffer = buffer.slice(index + 2);
          }
          const now = performance.now();
          if (now - state.lastBubblePaint > 60) {
            state.lastBubblePaint = now;
            paintBubble(reply);
          }
        }
        if (buffer.trim()) handleBlock(buffer);
      }
      paintBubble(reply);
      refreshOverview();
    } catch (err) {
      reply.content += `\n\n[请求失败] ${err.message}`;
      paintBubble(reply);
    } finally {
      state.streaming = false;
      $("sendBtn").disabled = false;
      $("sendBtn").textContent = "发送";
      persistChats();
    }
  }

  // --------------------------------------------------------------- monitor
  function lastNonZero(values) {
    if (!Array.isArray(values)) return 0;
    for (let i = values.length - 1; i >= 0; i--) if (values[i] > 0) return values[i];
    return 0;
  }
  const fmtNum = (v, digits = 0) => v == null || !isFinite(v)
    ? "—"
    : Number(v).toLocaleString("zh-CN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const kfmt = (v) => {
    if (v == null || !isFinite(v)) return "—";
    const n = Number(v);
    if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M`;
    if (n >= 1e3) return `${(n / 1e3).toFixed(n >= 1e4 ? 0 : 1)}k`;
    return fmtNum(n);
  };
  const gb = (mib, digits = 1) => mib == null ? "—" : fmtNum(mib / 1024, digits);

  function sparkline(id, values, max) {
    const node = $(id);
    if (!node) return;
    const v = (values || []).slice(-60).map((x) => (x == null ? 0 : Number(x) || 0));
    const line = node.querySelector(".line");
    const area = node.querySelector(".area");
    if (!line || !area) return;
    if (v.length < 2) {
      line.setAttribute("d", "");
      area.setAttribute("d", "");
      return;
    }
    const top = Math.max(max || 0, ...v, 1);
    const d = v.map((x, i) => `${i ? "L" : "M"}${(i / (v.length - 1) * 100).toFixed(2)},${(30 - x / top * 26).toFixed(2)}`).join(" ");
    line.setAttribute("d", d);
    area.setAttribute("d", `${d} L100,32 L0,32 Z`);
  }

  function setMetric(key, value, unit, sub, tone = "") {
    const node = $("mv-" + key);
    if (!node) return;
    node.innerHTML = value == null || value === "" ? "—"
      : `${esc(value)}${unit ? `<small>${esc(unit)}</small>` : ""}`;
    const subNode = $("ms-" + key);
    if (subNode) subNode.textContent = sub || "";
    const card = $("metric-" + key);
    if (card) {
      card.classList.toggle("warn", tone === "warn");
      card.classList.toggle("bad", tone === "bad");
    }
  }

  function metricCard(key, label, extra = "") {
    return `<div class="metric" id="metric-${key}">
      <div class="metric-label">${esc(label)}</div>
      <div class="metric-value" id="mv-${key}">—</div>
      <div class="metric-sub" id="ms-${key}"></div>
      ${extra || `<svg class="metric-spark" id="sp-${key}" viewBox="0 0 100 32" preserveAspectRatio="none">
        <path class="area" opacity=".12"></path><path class="line" fill="none" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"></path></svg>`}
    </div>`;
  }

  function renderMetrics(ov) {
    $("metricGrid").innerHTML = [
      `<div class="metric model" id="metric-model">
        <div class="metric-label">模型</div>
        <div class="metric-value" id="mv-model">—</div>
        <div class="metric-sub" id="ms-model"></div>
        <dl class="model-facts" id="modelFacts"></dl>
      </div>`,
      metricCard("speed", "解码速度"),
      metricCard("gpu", "显卡利用率"),
      metricCard("vram", "显存"),
      metricCard("temp", "显卡温度"),
      metricCard("power", "功耗"),
      metricCard("pcie", "PCIe"),
      metricCard("cpu", "CPU"),
      metricCard("disk", "磁盘 I/O"),
    ].join("");

    const gpus = ov.machine?.gpus || [];
    const hist = ov.history || {};
    const totals = ov.totals || {};
    const live = ov.live || {};
    const last = ov.requests?.[0] || {};
    // 手机上指标卡只占两列，多卡场景把 "GPU 0" 缩成 "G0"，避免说明文字折成三行。
    const narrow = window.matchMedia("(max-width: 700px)").matches;
    const per = (fn) => gpus.map((g) => `${narrow ? "G" : "GPU "}${g.index} ${fn(g)}`).join(" · ");
    const readTokens = Math.max(0, (totals.prompt_tokens || 0) - (totals.reused || 0));
    const avgDecode = totals.decode_ms > 0 && totals.output_tokens > 0
      ? totals.output_tokens / (totals.decode_ms / 1000) : null;
    const avgPrefill = totals.prompt_ms > 0 && readTokens > 0
      ? readTokens / (totals.prompt_ms / 1000) : null;
    const maxConc = live.max_concurrency || ov.engine?.max_concurrency || ov.health?.max_concurrency || 1;
    const isLiveDecode = live.tok_s != null && (live.decode_lanes ?? 1) > 0;
    const speed = isLiveDecode ? live.tok_s : avgDecode != null ? avgDecode : last.decode_tps;
    const prefill = live.prefill_tok_s_mean != null ? live.prefill_tok_s_mean
      : avgPrefill != null ? avgPrefill : last.prefill_tps;

    $("mv-model").textContent = ov.engine?.model || ov.health?.model || "—";
    $("ms-model").textContent = [
      ov.engine?.max_context ? `${kfmt(ov.engine.max_context)} 上下文` : "",
      ov.engine?.tp ? `TP ${ov.engine.tp}` : "",
      maxConc > 1 ? `并发 ${maxConc}` : "",
    ].filter(Boolean).join(" · ");
    // 模型卡只留身份信息；平均值放到「解码速度」和「吞吐量」卡，避免重复。
    const facts = [];
    if (totals.requests) {
      facts.push(["每请求", `${kfmt(totals.prompt_tokens / totals.requests)} in · ${fmtNum(totals.output_tokens / totals.requests, 1)} out`]);
      facts.push(["提示复用", totals.prompt_tokens ? `${fmtNum(totals.reused / totals.prompt_tokens * 100, 1)}%` : "—"]);
      facts.push(["统计起点", `${totals.since ? new Date(totals.since * 1000).toLocaleTimeString("zh-CN", { hour12: false }) : "—"} · ${fmtNum(totals.requests)} 次`]);
    } else {
      facts.push(["提示", "首个请求完成后开始统计"]);
    }
    $("modelFacts").innerHTML = facts.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");

    // 解码速度卡：活跃时显示所有在途请求的实时聚合吞吐，空闲时回落到单请求全程均值。
    const speedSub = isLiveDecode
      ? [`实时聚合 · ${live.decode_lanes} 路解码`, live.batch_size != null ? `批均 ${Number(live.batch_size).toFixed(2)}` : ""].filter(Boolean).join(" · ")
      : avgDecode != null ? `单请求均值（全程）${last.decode_tps ? ` · 最近 ${fmtNum(last.decode_tps, 1)}` : ""}` : "首个请求完成后统计";
    setMetric("speed", speed == null ? null : fmtNum(speed, 1), "tok/s", speedSub);
    sparkline("sp-speed", hist.tok_s || ov.series?.decode);

    // 吞吐量卡顶部的当前值（下方曲线是同一组数据的历史）。
    updateThroughputHead(live, speed, prefill, avgDecode, avgPrefill);

    const used = gpus.reduce((a, g) => a + g.vram_used_mib, 0);
    const total = gpus.reduce((a, g) => a + g.vram_total_mib, 0);
    const util = gpus.length ? Math.max(...gpus.map((g) => g.util_pct)) : null;
    setMetric("gpu", util == null ? null : fmtNum(util, 0), "%",
      gpus.length > 1 ? per((g) => `${fmtNum(g.util_pct, 0)}%`) : (ov.hardware_static?.gpu_name || ""),
      util > 95 ? "warn" : "");
    sparkline("sp-gpu", hist.gpu_util, 100);
    setMetric("vram", total ? gb(used) : null, "GB", total ? `/ ${gb(total, 0)} GB · ${per((g) => `${gb(g.vram_used_mib)} GB`)}` : "");
    sparkline("sp-vram", hist.gpu_mem_used, total);
    const temp = gpus.length ? Math.max(...gpus.map((g) => g.temp_c)) : null;
    setMetric("temp", temp == null ? null : fmtNum(temp, 0), "°C",
      gpus.length > 1 ? per((g) => `${fmtNum(g.temp_c, 0)}°`) : "", temp > 80 ? "warn" : "");
    sparkline("sp-temp", hist.gpu_temp, 90);
    const power = gpus.reduce((a, g) => a + g.power_w, 0);
    setMetric("power", gpus.length ? fmtNum(power, 0) : null, "W",
      gpus.length > 1 ? per((g) => `${fmtNum(g.power_w, 0)} W`) : (ov.machine?.gpu_power_limit ? `上限 ${fmtNum(ov.machine.gpu_power_limit, 0)} W` : ""));
    sparkline("sp-power", hist.gpu_power, ov.machine?.gpu_power_limit);
    const gen = ov.machine?.gpu_pcie_gen_max || ov.machine?.gpu_pcie_gen;
    const width = ov.machine?.gpu_pcie_width;
    const rx = ov.machine?.gpu_pcie_rx_mb, tx = ov.machine?.gpu_pcie_tx_mb;
    const bw = (rx || tx) ? `读 ${fmtNum(rx || 0, 1)} / 写 ${fmtNum(tx || 0, 1)} MB/s` : "";
    const pcieSub = [
      gpus.length > 1 && !narrow
        ? per((g) => `Gen${g.pcie_gen_max || g.pcie_gen || "—"} x${g.pcie_width || "—"}`) : "",
      bw,
    ].filter(Boolean).join(" · ");
    setMetric("pcie", gen ? `Gen${gen}` : null,
      width ? `x${width}` : "",
      pcieSub,
      "info");
    sparkline("sp-pcie", hist.pcie_rx_mb || []);
    const cpu = lastNonZero(hist.cpu_pct) || ov.machine?.cpu_pct;
    setMetric("cpu", cpu ? fmtNum(cpu, 0) : null, "%",
      ov.hardware_static?.threads ? `${ov.hardware_static.threads} 线程` : "");
    sparkline("sp-cpu", hist.cpu_pct, 100);
    // 磁盘空闲时读数就是 0，这是有效数据而不是缺失；只有一次采样都没有才显示「—」。
    // 空闲磁盘的量级在 KB/s，MB 保留一位会把读数抹成 0.0，所以小于 1 MB/s 给两位。
    const diskRead = Array.isArray(hist.disk_read_mb) ? hist.disk_read_mb : [];
    const diskWrite = Array.isArray(hist.disk_write_mb) ? hist.disk_write_mb : [];
    const rate = (v) => fmtNum(v, v < 1 ? 2 : v < 10 ? 1 : 0);
    const read = diskRead.length ? (Number(diskRead[diskRead.length - 1]) || 0) : null;
    const write = diskWrite.length ? (Number(diskWrite[diskWrite.length - 1]) || 0) : null;
    setMetric("disk", read == null ? null : rate(read), "MB/s",
      read == null ? "" : read === 0 && write === 0 ? "空闲" : `写入 ${rate(write)} MB/s`,
      "info");
    sparkline("sp-disk", diskRead.map((v, i) => Math.max(Number(v) || 0, Number(diskWrite[i]) || 0)));
  }

  function updateThroughputHead(live, decode, prefill, avgDecode, avgPrefill) {
    const state = live.state || "idle";
    const active = state === "generating" || state === "reading" || (live.active_lanes || 0) > 0;
    const show = (id, value, fallback) => {
      const node = $(id);
      if (!node) return;
      node.textContent = value != null ? fmtNum(value, value < 10 ? 1 : 0) : (fallback != null ? fmtNum(fallback, 0) : "—");
    };
    show("throughputDecode", live.tok_s, live.tok_s == null && !active ? (decode ?? avgDecode) : avgDecode);
    show("throughputPrefill", live.prefill_tok_s_mean, prefill ?? avgPrefill);
    const batchNode = $("throughputBatch");
    if (batchNode) batchNode.textContent = live.batch_size != null ? Number(live.batch_size).toFixed(2) : "—";
    const note = $("throughputNote");
    if (note) {
      note.textContent = active
        ? `实时聚合吞吐（${live.active_lanes || 0} 路在途合计）`
        : "空闲 · 解码/预填显示单请求均值";
    }
  }

  function renderChart(series) {
    const prefill = (series?.prefill || []).slice(-30);
    const decode = (series?.decode || []).slice(-30);
    // 双 Y 轴：解码与预填充量级差一个数量级（~150 vs ~1300 tok/s），
    // 共用一条轴会把解码压成直线。各自按自己的峰值归一化，轴标签标在两侧。
    const peakDecode = Math.max(1, ...decode) * 1.15;
    const peakPrefill = Math.max(1, ...prefill) * 1.15;
    const X0 = 0, X1 = 600; // 曲线铺满整幅；刻度徽章浮在角落，不占绘图空间
    const points = (arr, peak) => arr.map((v, i) => {
      const x = arr.length === 1 ? X0 : X0 + (i / (arr.length - 1)) * (X1 - X0);
      const y = 145 - Math.min(1, v / peak) * 125;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    const axisLabel = (v) => v >= 1000 ? `${(v / 1000).toFixed(1)}k` : fmtNum(v, 0);
    $("throughputChart").innerHTML = `
      <line class="grid" x1="${X0}" y1="145" x2="${X1}" y2="145" />
      <line class="grid" x1="${X0}" y1="82" x2="${X1}" y2="82" stroke-dasharray="3 5" />
      <line class="grid" x1="${X0}" y1="20" x2="${X1}" y2="20" stroke-dasharray="3 5" />
      <polyline class="series decode" points="${points(decode, peakDecode)}" />
      <polyline class="series prefill" points="${points(prefill, peakPrefill)}" />`;
    $("tpTickDecodeMax").textContent = axisLabel(peakDecode);
    $("tpTickPrefillMax").textContent = axisLabel(peakPrefill);
  }

  const PROTOCOL_NAMES = {
    openai_chat_completions: "OpenAI 对话",
    openai_responses: "OpenAI 响应",
    anthropic_messages: "Anthropic 消息",
  };
  const FINISH_NAMES = {
    stop: "正常结束", stop_token: "正常结束", length: "达到长度上限", output_limit: "达到输出上限",
    tool_calls: "调用工具", cancelled: "已取消", error: "出错",
  };
  const protocolName = (p) => PROTOCOL_NAMES[p] || p || "—";
  const finishName = (f) => FINISH_NAMES[f] || f || "—";

  function renderRequestTotals(t, live) {
    if (!t || !t.requests) {
      const n = (live?.active_requests || []).length;
      $("requestTotals").textContent = n ? `当前在途 ${n} 个请求；首个请求完成后开始统计均值` : "";
      return;
    }
    const since = t.since ? new Date(t.since * 1000).toLocaleString("zh-CN", { hour12: false }) : "—";
    const read = (t.prompt_tokens || 0) - (t.reused || 0);
    const pSpeed = t.prompt_ms > 0 && read > 0 ? `，${fmtNum(read / (t.prompt_ms / 1000))} tok/s` : "";
    const oSpeed = t.decode_ms > 0 && t.output_tokens > 0 ? `（单请求均速 ${fmtNum(t.output_tokens / (t.decode_ms / 1000), 1)} tok/s）` : "";
    $("requestTotals").textContent =
      `自 ${since} 起：完成 ${fmtNum(t.requests)} 次 · 新读提示 ${fmtNum(read)} tokens${pSpeed}（复用 ${fmtNum(t.reused || 0)}）· ` +
      `输出 ${fmtNum(t.output_tokens || 0)} tokens${oSpeed}`;
  }

  function renderRequests(list, totals, live) {
    const all = list || [];
    const inflight = (live?.active_requests || []).slice().sort((a, b) => (b.at || 0) - (a.at || 0));
    const liveRows = inflight.map((r) => {
      const time = r.at ? new Date(r.at * 1000).toLocaleTimeString("zh-CN", { hour12: false }) : "—";
      const elapsed = r.at ? Math.max(0, Date.now() / 1000 - r.at) : (r.elapsed_s || 0);
      const limit = r.max_output_tokens ? ` · 输出上限 ${kfmt(r.max_output_tokens)}` : "";
      return `<tr class="is-live" title="请求 #${esc(r.id)} 进行中${esc(limit)}">
        <td data-label="时间">${esc(time)}</td>
        <td data-label="状态"><span class="tag run">进行中</span></td>
        <td data-label="通道">${r.lane ? `<span class="lane-tag">L${esc(r.lane)}</span>` : '<span class="hint" title="已提交，尚未分配到通道">排队</span>'}</td>
        <td data-label="提示词" class="num">—</td>
        <td data-label="复用" class="num">—</td>
        <td data-label="输出" class="num">—</td>
        <td data-label="预填充 t/s" class="num">—</td>
        <td data-label="解码 t/s" class="num">—</td>
        <td data-label="首字延迟" class="num">—</td>
        <td data-label="耗时" class="num">${fmtNum(elapsed, 1)} s</td>
      </tr>`;
    }).join("");
    const doneRows = (state.reqShowAll ? all : all.slice(0, Math.max(0, 12 - inflight.length))).map((r) => {
      const time = r.at ? new Date(r.at * 1000).toLocaleTimeString("zh-CN", { hour12: false }) : "—";
      const fresh = Math.max(0, (r.prompt_tokens || 0) - (r.reused_tokens || 0));
      const prefill = fresh > 0 && r.prefill_ms > 0 ? fmtNum(fresh / (r.prefill_ms / 1000)) : "—";
      const decode = r.decode_tps != null ? fmtNum(r.decode_tps, 1) : "—";
      const ttft = r.ttft_ms != null && r.ttft_ms > 0 ? `${fmtNum(r.ttft_ms, 0)} ms` : "—";
      const duration = r.total_s != null ? `${fmtNum(r.total_s, 1)} s` : "—";
      return `<tr>
        <td data-label="时间">${esc(time)}</td>
        <td data-label="状态"><span class="tag ${r.finish ? "ok" : ""}">${esc(finishName(r.finish))}</span></td>
        <td data-label="通道">${r.lane ? `<span class="lane-tag">L${esc(r.lane)}</span>` : "—"}</td>
        <td data-label="提示词" class="num">${fmtNum(r.prompt_tokens || 0)}</td>
        <td data-label="复用" class="num">${fmtNum(r.reused_tokens || 0)}</td>
        <td data-label="输出" class="num">${fmtNum(r.output_tokens || 0)}</td>
        <td data-label="预填充 t/s" class="num">${esc(prefill)}</td>
        <td data-label="解码 t/s" class="num">${esc(decode)}</td>
        <td data-label="首字延迟" class="num">${esc(ttft)}</td>
        <td data-label="耗时" class="num">${esc(duration)}</td>
      </tr>`;
    }).join("");
    $("requestRows").innerHTML = liveRows + doneRows || '<tr><td colspan="10" class="hint">日志中暂无请求记录</td></tr>';
    $("reqLiveHint").textContent = inflight.length ? `在途 ${inflight.length} 个` : "";
    const totalShown = all.length + inflight.length;
    const btn = $("reqAllBtn");
    btn.hidden = totalShown <= 12;
    btn.textContent = state.reqShowAll ? "收起" : `显示全部 (${totalShown})`;
    $("reqWrap").classList.toggle("all", state.reqShowAll);
    renderRequestTotals(totals, live);
  }

  async function refreshLog() {
    try {
      const data = await (await fetch(API.log)).json();
      const lines = data.lines || [];
      $("logTail").textContent = lines.length
        ? lines.map((line) => {
            try {
              const o = JSON.parse(line);
              const eventNames = {
                throughput: "吞吐", request_done: "请求完成", request_start: "请求开始",
                request_error: "请求出错", request_rejected: "请求被拒", server_start: "服务启动",
              };
              const parts = [eventNames[o.event] || o.event, o.request?.request_id ?? "", o.throughput_tokens_per_second
                ? `预填充=${(o.throughput_tokens_per_second.prefill || 0).toFixed(0)} 解码=${(o.throughput_tokens_per_second.decode || 0).toFixed(0)}`
                : ""];
              return `${new Date(o.timestamp_unix_ms || 0).toLocaleTimeString("zh-CN", { hour12: false })} ${parts.filter(Boolean).join(" ")}`;
            } catch (e) { return line.slice(0, 240); }
          }).join("\n")
        : "日志为空";
    } catch (err) { $("logTail").textContent = String(err); }
  }

  function renderAbout(ov) {
    const h = ov.health || {};
    const m = ov.machine || {};
    const pairs = (obj) => Object.entries(obj)
      .filter(([, v]) => v != null && v !== "")
      .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
    $("aboutModel").innerHTML = pairs({
      "模型": h.model || ov.engine?.model || "—",
      "上下文": h.max_context ? `${fmtNum(h.max_context)} tokens` : "—",
      "KV 量化": ov.engine?.kv || "—",
      "推测解码": ov.engine?.spec === "mtp" ? `MTP · 最多 ${Math.max(0, (ov.engine.draft_tokens || 4) - 1)} tokens` : "未启用",
      "图片输入": h.images ? "开启" : "关闭",
      "张量并行": h.tp != null ? `TP ${h.tp}` : "—",
      "最大并发": h.max_concurrency ?? "—",
      "GPU 驻留窗口": ov.engine?.ram_kv_window ? `${fmtNum(ov.engine.ram_kv_window)} tokens（超出溢至 RAM-KV）` : null,
      "排队上限": ov.engine?.max_pending ?? null,
      "模型驻留": (ov.residency || {}).state || "—",
      "接口密钥": h.api_key ? "已设置" : "未设置",
    });
    const cpuThreads = String(m.threads || ov.hardware_static?.threads || "").trim();
    const cpuCores = Number(m.cores || ov.hardware_static?.cores || 0);
    const cpuModel = m.cpu_model || ov.hardware_static?.cpu_model || "";
    $("aboutMachine").innerHTML = pairs({
      "主机": m.host || "—",
      "显卡": (m.gpus || []).map((g) => `${g.name}${g.vram_total_mib ? ` · ${fmtNum(g.vram_total_mib / 1024, 0)} GB` : ""}`).join(" / ") || "—",
      "CPU": [cpuModel, cpuCores ? `${cpuCores} 核` : "", cpuThreads ? `${cpuThreads} 线程` : ""].filter(Boolean).join(" · ") || "—",
      "内存": m.ram?.total_bytes ? `${fmtNum(m.ram.total_bytes / 2 ** 30, 0)} GB` : "—",
    });

    // 版本由服务端在编译期写入 /console/api/overview，显示的是正在运行的二进制版本。
    // 独立开发预览没有这个字段，保持占位而不是报错。
    const v = ov.version || {};
    const built = v.built ? new Date(v.built) : null;
    const builtText = built && !Number.isNaN(built.getTime())
      ? built.toLocaleString("zh-CN", { hour12: false })
      : (v.built || "—");
    if ($("aboutVersion")) {
      $("aboutVersion").innerHTML = pairs({
        "服务版本": v.string || "—",
        "Git 提交": v.commit || "—",
        "构建时间": builtText,
      });
    }

    const base = location.origin.replace(/:\d+$/, ":8080");
    const modelName = h.model || ov.engine?.model || "—";
    $("openaiEndpoint").textContent = base + "/v1";
    $("anthropicEndpoint").textContent = base;
    $("aboutModelName").textContent = modelName;
  }

  function renderPill(ov) {
    const pill = $("statusPill");
    const residency = ov.residency?.state || "";
    const offloaded = /host|ram|offload|unloaded/i.test(residency);
    const liveState = ov.live?.state || "";
    let mode = "idle", text = "空闲";
    if (!ov.upstream_ok || liveState === "error") { mode = "offline"; text = "服务不可达"; }
    else if (offloaded || liveState === "unloaded") { mode = "offloaded"; text = "模型已卸载"; }
    else if (liveState === "reading") { mode = "reading"; text = "读取提示"; }
    else if (liveState === "generating") {
      mode = "generating";
      const mc = ov.live?.max_concurrency || 1;
      text = mc > 1 && (ov.live?.active_lanes || 0) >= 2 ? "双路运行" : "生成中";
    }
    else if ((ov.live?.queued || 0) > 0) { mode = "queued"; text = "排队中"; }
    pill.dataset.state = mode;
    $("statusText").textContent = text;

    $("unloadBtn").disabled = !ov.upstream_ok;
    const unloadText = offloaded || liveState === "unloaded" ? "加载模型" : "卸载模型";
    $("unloadLabel").textContent = unloadText;
    $("unloadBtn").title = unloadText;
    $("unloadBtn").setAttribute("aria-label", unloadText);
  }

  const REUSE_PATH_NAMES = {
    append_frontier: "原通道续写",
    restore_prefix_checkpoint: "前缀检查点恢复",
    restore_turn_checkpoint: "轮次检查点恢复",
    restore_response_checkpoint: "回复检查点恢复",
    full_reset: "全量重算",
  };

  function renderContext(ov) {
    const c = ov.context || {};
    const live = ov.live || {};
    const maxConc = live.max_concurrency || ov.engine?.max_concurrency || ov.health?.max_concurrency || 1;
    const multi = maxConc > 1;
    const ARC = 235.6;
    const drawArcs = (values, denom) => {
      const scale = denom > 0 ? 1 : 0;
      let at = 0;
      [["ctxSegCached", values[0]], ["ctxSegRead", values[1]], ["ctxSegAnswer", values[2]]].forEach(([id, val], i) => {
        const node = $(id);
        const len = scale && val > 0 ? Math.min(ARC, ARC * val / denom) : 0;
        node.setAttribute("stroke-dasharray", `${len.toFixed(1)} 314.2`);
        node.setAttribute("stroke-dashoffset", `${(-at).toFixed(1)}`);
        node.style.opacity = len >= 0.5 ? "1" : "0";
        at += len;
      });
    };

    if (multi) {
      const activeL  = live.active_lanes ?? live.running ?? 0;
      const prefillL = live.prefill_lanes ?? Math.min(activeL, live.prefilling || 0);
      const decodeL  = live.decode_lanes ?? Math.max(0, activeL - prefillL);
      const freeL    = live.free_lanes ?? Math.max(0, maxConc - activeL);
      const queued   = live.queued || 0;
      $("ctxCardTitle").textContent = "并发通道占用";
      $("ctxCardHint").textContent = `最大并发 ${maxConc}`;
      drawArcs([decodeL, prefillL, 0], maxConc);
      $("ctxPct").textContent = `${activeL}/${maxConc}`;
      $("ctxSub").textContent = "通道占用";

      $("ctxKeyCached").className = "ctx-key cached";
      $("ctxLabelCached").textContent = "解码中";
      $("ctxLegCached").textContent = `${decodeL} 路`;
      $("ctxKeyRead").className = "ctx-key reading";
      $("ctxLabelRead").textContent = "预填充中";
      $("ctxLegRead").textContent = `${prefillL} 路`;
      $("ctxKeyAnswer").className = "ctx-key queued";
      $("ctxLabelAnswer").textContent = "排队等待";
      $("ctxLegAnswer").textContent = `${fmtNum(queued)} 个`;
      $("ctxLabelFree").textContent = "空闲通道";
      $("ctxLegFree").textContent = `${freeL} 路`;
      $("ctxRowCached").classList.toggle("is-now", decodeL > 0);
      $("ctxRowRead").classList.toggle("is-now", prefillL > 0);
      $("ctxRowAnswer").classList.toggle("is-now", queued > 0);

      const maxPending = ov.engine?.max_pending;
      const ramKvGb = ov.engine?.ram_kv_budget_bytes ? Math.round(ov.engine.ram_kv_budget_bytes / 1e9) : 0;
      $("ctxNote").textContent = queued > 0
        ? `排队 ${queued} 个${maxPending ? `（上限 ${maxPending}）` : ""}。同会话优先回原通道复用前缀，因此有空闲通道时也可能排队。`
        : `圆环按 ${maxConc} 路调度槽位汇总，各路实时进度见上方通道卡。超出 GPU 驻留窗口的部分由 RAM-KV${ramKvGb ? `（预算 ${ramKvGb} GB）` : ""}承载。`;
      return;
    }

    $("ctxCardTitle").textContent = "上下文填充";
    $("ctxCardHint").textContent = "最近一次请求";
    const ctx = c.max_tokens || 0;
    const parts = { cached: c.cached || 0, reading: c.reading || 0, answer: c.answering || 0 };
    const used = parts.cached + parts.reading + parts.answer;
    const scale = ctx > 0 && used > ctx ? ctx / used : 1;
    drawArcs([parts.cached * scale, parts.reading * scale, parts.answer * scale], ctx);
    $("ctxPct").textContent = c.pct != null ? `${Number(c.pct).toFixed(1)}%` : "—";
    $("ctxSub").textContent = ctx ? `${kfmt(used)} / ${kfmt(ctx)}` : "—";
    $("ctxKeyCached").className = "ctx-key cached";
    $("ctxLabelCached").textContent = "已缓存";
    $("ctxKeyRead").className = "ctx-key reading";
    $("ctxLabelRead").textContent = "读取中";
    $("ctxKeyAnswer").className = "ctx-key answer";
    $("ctxLabelAnswer").textContent = "回答";
    $("ctxLabelFree").textContent = "空闲";
    $("ctxLegCached").textContent = kfmt(parts.cached);
    $("ctxLegRead").textContent = kfmt(parts.reading);
    $("ctxLegAnswer").textContent = kfmt(parts.answer);
    $("ctxLegFree").textContent = c.free != null ? kfmt(c.free) : "—";
    $("ctxRowCached").classList.remove("is-now");
    $("ctxRowRead").classList.toggle("is-now", live.state === "reading");
    $("ctxRowAnswer").classList.toggle("is-now", false);
    $("ctxNote").textContent = (live.queued || 0) > 0
      ? `排队 ${fmtNum(live.queued)} 个请求；分段显示的是最近一次完成请求。`
      : "按最近一次完成请求的提示 / 回答长度与上下文上限计算。";
  }

  function renderResourceBars(ov) {
    const m = ov.machine || {};
    const ramWin = ov.engine?.ram_kv_window || 0;
    const maxCtx = ov.engine?.max_context || 0;
    $("kvWinGroup").hidden = !(ramWin > 0 && maxCtx > 0);
    if (ramWin > 0 && maxCtx > 0) {
      $("kvWinText").textContent = `${kfmt(ramWin)} / 上限 ${kfmt(maxCtx)}`;
      $("kvWinBar").style.width = `${Math.min(100, ramWin / maxCtx * 100)}%`;
    }
    // 前缀缓存预算：ninfer 用 host KV 预算缓存提示前缀，进度条显示累计复用占比。
    const cache = ov.conversation_cache || {};
    const budget = cache.budget_tokens || 0;
    const reusedPct = cache.prompt_tokens
      ? Math.min(100, (cache.reused_tokens || 0) / cache.prompt_tokens * 100) : 0;
    $("slotsLabel").textContent = "主机前缀缓存";
    $("slotsText").textContent = budget
      ? `${kfmt(budget)} tok · 复用 ${fmtNum(reusedPct, 1)}%`
      : "未启用";
    $("slotsBar").style.width = `${reusedPct}%`;
    const ram = m.ram || {};
    const ramPct = ram.total_bytes ? ram.used_bytes / ram.total_bytes * 100 : null;
    $("ramText").textContent = ram.total_bytes
      ? `${fmtNum(ram.used_bytes / 2 ** 30, 1)} / ${fmtNum(ram.total_bytes / 2 ** 30, 1)} GiB`
      : "—";
    $("ramBar").style.width = `${ramPct || 0}%`;
    $("ramBar").parentElement.dataset.tone = ramPct > 92 ? "bad" : "";
    $("tempText").textContent = m.gpu_temp == null ? "—" : `${fmtNum(m.gpu_temp, 0)} °C`;
    $("tempBar").style.width = `${m.gpu_temp == null ? 0 : Math.min(100, m.gpu_temp)}%`;
  }

  function renderConversationCache(ov) {
    const c = ov.conversation_cache || {};
    $("ccCard").hidden = false;
    $("ccSummary").textContent = c.requests
      ? `${fmtNum(c.requests_reused || 0)} / ${fmtNum(c.requests)} 次请求复用了提示`
      : "";
    const rows = [
      ["最近请求", c.last_prompt != null ? `${fmtNum(c.last_reused || 0)} / ${fmtNum(c.last_prompt)} tokens 复用` : null],
      ["累计复用", c.requests ? `${fmtNum(c.reused_tokens || 0)} tokens（${fmtNum(c.prompt_tokens ? c.reused_tokens / c.prompt_tokens * 100 : 0, 1)}%）` : null],
      ["前缀缓存预算", c.budget_tokens ? `${fmtNum(c.budget_tokens)} tokens` : null],
      ["磁盘归档", c.archive ? `${c.archive}${c.archive_max_mib ? ` · ${fmtNum(c.archive_max_mib)} MiB` : ""}` : "未启用"],
      ["统计起点", c.since ? new Date(c.since * 1000).toLocaleString("zh-CN", { hour12: false }) : null],
    ].filter(([, v]) => v != null);
    $("ccFacts").innerHTML = rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")
      || '<dt>提示</dt><dd>首个请求完成后开始统计</dd>';
    $("ccNote").textContent = c.note || "";
  }

  function renderMcp(ov) {
    const servers = ov.mcp?.servers || [];
    $("mcpCard").hidden = !servers.length;
    if (!servers.length) return;
    $("mcpSummary").textContent = `${fmtNum(ov.mcp.tools || 0)} 个工具`;
    $("mcpList").innerHTML = servers.map((s) =>
      `<span class="flag"><b>${esc(s.name || "未命名")}</b> ${esc(s.status || "")}</span>`).join("");
  }

  function renderLaneGrid(ov) {
    const live = ov.live || {};
    const maxConc = live.max_concurrency || ov.engine?.max_concurrency || ov.health?.max_concurrency || 1;
    const maxCtx = ov.engine?.max_context || ov.health?.max_context || 0;
    const lanes = ov.lanes || [];
    const grid = $("laneGrid");
    grid.classList.toggle("cols-1", maxConc === 1);

    const cards = [];
    for (let i = 0; i < maxConc; ++i) {
      const ln = lanes[i] || {};
      const occupied = ln.occupied === true;
      const prefilling = occupied && ln.prefilling === true;
      const st = !occupied ? "idle" : prefilling ? "prefilling" : "generating";
      const stName = !occupied ? "空闲" : prefilling ? "预填充中" : "生成中";
      const promptTok = ln.prompt_tokens || 0;
      const genTok = ln.generated_tokens || 0;
      const ctxTok = promptTok + genTok;
      const retained = ln.retained_tokens || 0;
      let valueHtml, subText, barPct, barClass, barLeft, barRight, footLeft, footRight;

      if (prefilling) {
        valueHtml = `<span class="is-prefill is-text">正在预填充提示词</span>`;
        subText = promptTok ? `提示 ${kfmt(promptTok)} tok` : "提示词载入中";
        barPct = maxCtx ? Math.min(100, promptTok / maxCtx * 100) : 0;
        barClass = "is-prefill";
        barLeft = "提示上下文规模";
        barRight = maxCtx ? `${kfmt(promptTok)} / ${kfmt(maxCtx)}` : kfmt(promptTok);
        footLeft = "预填充分片推进中，完成后进入解码";
        footRight = ov.engine?.kv ? `KV ${esc(ov.engine.kv)}` : "";
      } else if (occupied) {
        const ts = ln.tok_s;
        valueHtml = ts != null ? `${fmtNum(ts, 1)}<small>tok/s</small>` : `<span class="is-text">生成中</span>`;
        subText = ts != null ? "本路实时解码速度" : "速度采样中…";
        barPct = maxCtx ? Math.min(100, ctxTok / maxCtx * 100) : 0;
        barClass = "";
        barLeft = "本路上下文";
        barRight = maxCtx ? `${kfmt(ctxTok)} / ${kfmt(maxCtx)}` : kfmt(ctxTok);
        footLeft = `提示 ${kfmt(promptTok)} · 已输出 ${fmtNum(genTok)} tok`;
        footRight = ln.decode_ready ? "解码循环中" : "";
      } else {
        valueHtml = `<span class="is-idle is-text">空闲</span>`;
        subText = retained > 0 ? "驻留前缀可被后续请求复用" : "当前无保留前缀";
        barPct = maxCtx && retained > 0 ? Math.min(100, retained / maxCtx * 100) : 0;
        barClass = "is-retained";
        barLeft = "通道保留前缀";
        barRight = retained > 0 ? `${kfmt(retained)} tok` : "—";
        if (ln.known && ln.last_at) {
          const agoSec = Math.max(0, Date.now() / 1000 - ln.last_at);
          const agoText = agoSec < 60 ? `${Math.round(agoSec)} 秒前`
            : agoSec < 3600 ? `${Math.round(agoSec / 60)} 分钟前` : `${(agoSec / 3600).toFixed(1)} 小时前`;
          const reuse = REUSE_PATH_NAMES[ln.reuse_path] || "";
          footLeft = `上次上下文 ${kfmt((ln.last_prompt_tokens || 0) + (ln.last_output_tokens || 0))} tok`;
          footRight = `${reuse ? `${reuse} · ` : ""}${agoText}完成`;
        } else {
          footLeft = "尚无完成请求记录";
          footRight = "";
        }
      }
      cards.push(`<div class="card lane-card" data-state="${st}">
        <div class="lane-card__head">
          <span class="lane-tag">L${i + 1}</span><span class="lane-card__title">通道 ${i + 1}</span>
          <div class="lane-card__state"><span class="badge st-${st}">${stName}</span></div>
        </div>
        <div class="lane-card__main"><div class="lane-card__value">${valueHtml}</div><div class="lane-card__sub">${esc(subText)}</div></div>
        <div class="lane-card__bar-label"><span>${esc(barLeft)}</span><b>${esc(barRight)}</b></div>
        <div class="state-progress lane-card__bar ${barClass}"><i style="width:${barPct.toFixed(1)}%"></i></div>
        <div class="lane-card__foot"><span>${esc(footLeft)}</span><span>${esc(footRight)}</span></div>
      </div>`);
    }
    grid.innerHTML = cards.join("");

    const queued = live.queued || 0;
    const qs = $("queueStrip");
    qs.hidden = queued <= 0;
    if (queued > 0) {
      const maxP = ov.engine?.max_pending || 0;
      $("queueStripText").textContent = `排队 ${fmtNum(queued)} 个请求${maxP ? ` / 上限 ${maxP}` : ""}`;
      $("queueStripNote").textContent = "同会话优先回原通道复用前缀，可能有空闲通道仍在等原通道";
      $("queueStripBar").style.width = `${maxP ? Math.min(100, queued / maxP * 100) : 100}%`;
    }
  }

  function renderMonitor(ov) {
    renderLaneGrid(ov);
    renderMetrics(ov);
    renderChart(ov.series);
    renderRequests(ov.requests, ov.totals, ov.live);
    renderContext(ov);
    renderResourceBars(ov);
    renderConversationCache(ov);
    renderMcp(ov);
    renderAbout(ov);
  }

  async function refreshOverview() {
    try {
      const ov = await (await fetch(API.overview)).json();
      state.overview = ov;
      renderPill(ov);
      if (state.view === "monitor") renderMonitor(ov);
      if (state.view === "about") renderAbout(ov);
    } catch (err) {
      $("statusPill").dataset.state = "offline";
      $("statusText").textContent = "面板连接失败";
    }
  }

  function startPolling() {
    if (state.poll) clearInterval(state.poll);
    state.poll = setInterval(refreshOverview, 3000);
  }

  function viewFromHash() {
    const value = location.hash.replace(/^#/, "");
    return ["chat", "monitor", "about"].includes(value) ? value : "chat";
  }

  const NARROW = window.matchMedia("(max-width: 1100px)");

  // 窄屏的会话列表 / 生成设置以抽屉呈现，切换视图或点击遮罩时收起。
  function closeDrawers() {
    document.body.classList.remove("settings-open", "sidebar-open");
  }

  function switchView(view, updateHash = true) {
    // 与 Strata 一致：视图写进 URL 的 hash，刷新或分享链接都停在同一个标签页。
    if (updateHash && location.hash !== "#" + view) {
      location.hash = view;
      return; // hashchange 事件会再进来，保证前进/后退也能切换
    }
    state.view = view;
    document.body.dataset.view = view;
    closeDrawers();
    for (const name of ["chat", "monitor", "about"]) {
      const node = $("view-" + name);
      if (node) node.hidden = name !== view;
      const tab = document.querySelector(`.tab[data-view="${name}"]`);
      if (tab) {
        tab.classList.toggle("active", name === view);
        tab.setAttribute("aria-selected", name === view ? "true" : "false");
      }
    }
    if (view === "monitor") {
      refreshOverview();
      refreshLog();
      startPolling();
    } else if (view === "chat") {
      if (state.poll) { clearInterval(state.poll); state.poll = null; }
    } else {
      refreshOverview();
      if (state.poll) { clearInterval(state.poll); state.poll = null; }
    }
  }

  // ------------------------------------------------------------------ init
  function bind() {
    document.querySelectorAll(".tab").forEach((btn) =>
      btn.addEventListener("click", () => switchView(btn.dataset.view)));
    window.addEventListener("hashchange", () => {
      const view = viewFromHash();
      if (location.hash !== "#" + view) { location.hash = view; return; }
      switchView(view, false);
    });

    $("themeBtn").addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      save("theme", next);
    });
    document.documentElement.dataset.theme = load("theme", "dark");

    $("newChatBtn").addEventListener("click", () => {
      state.activeId = null;
      activeChat();
      persistChats();
      renderChatList();
      renderMessages();
      $("prompt").focus();
    });
    $("chatList").addEventListener("click", (e) => {
      const del = e.target.closest(".del-chat");
      if (del) {
        state.chats = state.chats.filter((c) => c.id !== del.dataset.id);
        if (state.activeId === del.dataset.id) state.activeId = null;
        persistChats();
        renderChatList();
        renderMessages();
        return;
      }
      const item = e.target.closest(".chat-item");
      if (item) {
        state.activeId = item.dataset.id;
        persistChats();
        renderChatList();
        renderMessages();
      }
    });
    $("clearChatBtn").addEventListener("click", () => {
      const chat = activeChat();
      chat.messages = [];
      persistChats();
      renderMessages();
    });
    $("closeSettingsBtn").addEventListener("click", () => {
      if (NARROW.matches) { closeDrawers(); return; }
      $("settings").style.display = "none";
    });
    $("settingsBtn").addEventListener("click", () => {
      $("settings").style.display = "";
      document.body.classList.remove("sidebar-open");
      document.body.classList.toggle("settings-open");
    });
    $("sidebarBtn").addEventListener("click", () => {
      document.body.classList.remove("settings-open");
      document.body.classList.toggle("sidebar-open");
    });
    $("drawerBackdrop").addEventListener("click", closeDrawers);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeDrawers();
    });

    const fields = [
      ["apiKey", "apiKey"], ["effort", "effort"], ["temperature", "temperature"],
      ["topP", "topP"], ["topK", "topK"], ["maxTokens", "maxTokens"], ["streamChk", "stream"],
    ];
    for (const [id, key] of fields) {
      const node = $(id);
      const event = node.type === "checkbox" || node.tagName === "SELECT" || node.type === "range" ? "change" : "input";
      node.addEventListener(event, () => {
        state.settings[key] = node.type === "checkbox" ? node.checked
          : node.type === "range" || node.type === "number" ? Number(node.value) : node.value;
        if (id === "temperature") $("temperatureOut").textContent = Number(node.value).toFixed(2);
        if (id === "topP") $("topPOut").textContent = Number(node.value).toFixed(2);
        if (id === "topK") $("topKOut").textContent = node.value;
        persistSettings();
      });
    }

    $("prompt").addEventListener("input", () => {
      $("prompt").style.height = "auto";
      $("prompt").style.height = Math.min(160, $("prompt").scrollHeight) + "px";
    });
    $("prompt").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("composer").requestSubmit(); }
    });
    $("composer").addEventListener("submit", (e) => { e.preventDefault(); sendMessage(); });

    $("attachBtn").addEventListener("click", () => $("imageInput").click());
    $("imageInput").addEventListener("change", () => {
      for (const file of $("imageInput").files) {
        const reader = new FileReader();
        reader.onload = () => {
          state.pendingImages.push(reader.result);
          $("composerNote").textContent = `已附加 ${state.pendingImages.length} 张图片 · Enter 发送`;
        };
        reader.readAsDataURL(file);
      }
      $("imageInput").value = "";
    });

    $("unloadBtn").addEventListener("click", async () => {
      const label = $("unloadLabel").textContent;
      if (!confirm(`确认${label}？正在进行的请求可能受影响。`)) return;
      const target = label === "加载模型" ? "load" : "offload";
      try {
        const headers = { "Content-Type": "application/json" };
        if (EMBEDDED && state.settings.apiKey) {
          headers.Authorization = "Bearer " + state.settings.apiKey;
        } else if (!EMBEDDED) {
          headers["X-Admin-Token"] = "";
        }
        const res = await fetch(API.model(target), { method: "POST", headers });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || res.status);
      } catch (err) { alert("操作失败：" + err.message); }
      refreshOverview();
    });

    $("reqAllBtn").addEventListener("click", () => {
      state.reqShowAll = !state.reqShowAll;
      if (state.overview) renderRequests(state.overview.requests, state.overview.totals, state.overview.live);
    });
    $("aboutApiKey").addEventListener("input", () => {
      state.settings.apiKey = $("aboutApiKey").value;
      $("apiKey").value = state.settings.apiKey;
      persistSettings();
    });
    $("refreshLogBtn").addEventListener("click", refreshLog);
    document.querySelectorAll("[data-copy]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        const text = $(btn.dataset.copy).textContent;
        const isIcon = btn.classList.contains("copy-icon");
        const original = isIcon ? "⧉" : "复制";
        try {
          await navigator.clipboard.writeText(text);
          btn.textContent = isIcon ? "✓" : "已复制";
        } catch (e) {
          btn.textContent = isIcon ? "×" : "复制失败";
        }
        setTimeout(() => { btn.textContent = original; }, 1200);
      }));
  }

  function init() {
    state.settings = Object.assign(state.settings, load("settings", {}));
    // 旧版本保存过 off / high：迁移到 Qwen3.8 真正支持的四档。
    if (state.settings.effort === "off") state.settings.effort = "none";
    if (state.settings.effort === "high" || state.settings.effort === "max") state.settings.effort = "xhigh";
    if (!["none", "low", "medium", "xhigh"].includes(state.settings.effort)) state.settings.effort = "none";
    state.chats = load("chats", []);
    state.activeId = load("active", state.chats[0]?.id || null);
    syncSettings();
    bind();
    renderChatList();
    renderMessages();
    refreshOverview();
    switchView(viewFromHash(), false); // 支持 /#monitor 直接打开监控页，刷新后保持
    setInterval(refreshOverview, 15000);
  }

  init();
})();
