const state = {
  sessionId: crypto.randomUUID(),
  busy: false,
};

const els = {
  messages: document.getElementById("messages"),
  emptyState: document.getElementById("empty-state"),
  form: document.getElementById("chat-form"),
  input: document.getElementById("message-input"),
  send: document.getElementById("send-button"),
  sessionId: document.getElementById("session-id"),
  newSession: document.getElementById("new-session"),
  scenarios: document.getElementById("scenario-list"),
  health: document.getElementById("health-text"),
  traceEmpty: document.getElementById("trace-empty"),
  traceContent: document.getElementById("trace-content"),
  traceLatency: document.getElementById("trace-latency"),
  traceIntent: document.getElementById("trace-intent"),
  traceQuery: document.getElementById("trace-query"),
  traceMissing: document.getElementById("trace-missing"),
  traceTools: document.getElementById("trace-tools"),
  traceSources: document.getElementById("trace-sources"),
  traceState: document.getElementById("trace-state"),
};

const intentLabels = {
  single_query: "单产品 / 公司查询",
  compare: "多产品对比",
  recommend: "产品推荐",
  sales_talk: "销售话术",
  clarify: "需要澄清",
  other: "非投资问题",
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function inline(text) {
  return escapeHtml(text)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`(.+?)`/g, "<code>$1</code>");
}

function splitRow(line) {
  return line.replace(/^\||\|$/g, "").split("|").map((cell) => cell.trim());
}

function renderMarkdown(markdown) {
  const lines = String(markdown || "").split(/\r?\n/);
  const output = [];
  let index = 0;
  let listOpen = false;

  const closeList = () => {
    if (listOpen) {
      output.push("</ul>");
      listOpen = false;
    }
  };

  while (index < lines.length) {
    const line = lines[index];
    if (/^\|/.test(line) && /^\|?[\s:|-]+\|?$/.test(lines[index + 1] || "")) {
      closeList();
      const headers = splitRow(line);
      index += 2;
      const rows = [];
      while (index < lines.length && /^\|/.test(lines[index])) {
        rows.push(splitRow(lines[index]));
        index += 1;
      }
      output.push("<table><thead><tr>");
      headers.forEach((header) => output.push(`<th>${inline(header)}</th>`));
      output.push("</tr></thead><tbody>");
      rows.forEach((row) => {
        output.push("<tr>");
        row.forEach((cell) => output.push(`<td>${inline(cell)}</td>`));
        output.push("</tr>");
      });
      output.push("</tbody></table>");
      continue;
    }

    if (/^#{1,3}\s/.test(line)) {
      closeList();
      const level = line.match(/^#+/)[0].length;
      output.push(`<h${level}>${inline(line.replace(/^#+\s*/, ""))}</h${level}>`);
      index += 1;
      continue;
    }

    if (/^\s*-\s+/.test(line)) {
      if (!listOpen) {
        output.push("<ul>");
        listOpen = true;
      }
      output.push(`<li>${inline(line.replace(/^\s*-\s+/, ""))}</li>`);
      index += 1;
      continue;
    }

    closeList();
    if (line.trim() === "---") {
      output.push("<hr>");
    } else if (line.trim() === "") {
      output.push('<div style="height:5px"></div>');
    } else {
      output.push(`<p>${inline(line)}</p>`);
    }
    index += 1;
  }
  closeList();
  return output.join("");
}

function appendMessage(role, content) {
  els.emptyState.hidden = true;
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;
  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "assistant" ? "方" : "你";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (role === "assistant") {
    bubble.innerHTML = renderMarkdown(content);
  } else {
    bubble.textContent = content;
  }
  wrapper.append(avatar, bubble);
  els.messages.append(wrapper);
  els.messages.scrollTop = els.messages.scrollHeight;
  return bubble;
}

function showTyping() {
  const wrapper = document.createElement("div");
  wrapper.className = "message assistant";
  wrapper.id = "typing-message";
  wrapper.innerHTML =
    '<div class="avatar">方</div><div class="bubble typing"><i></i><i></i><i></i></div>';
  els.messages.append(wrapper);
  els.messages.scrollTop = els.messages.scrollHeight;
}

function hideTyping() {
  document.getElementById("typing-message")?.remove();
}

function chip(text) {
  const span = document.createElement("span");
  span.className = "chip";
  span.textContent = text;
  return span;
}

function renderTrace(data) {
  els.traceEmpty.hidden = true;
  els.traceContent.hidden = false;
  els.traceLatency.textContent = `${data.latency_ms ?? 0} ms`;
  els.traceIntent.textContent = intentLabels[data.intent] || data.intent;
  els.traceQuery.textContent = data.trace?.rewritten_query || "—";

  els.traceMissing.innerHTML = "";
  const missing = data.trace?.missing_fields || [];
  if (!missing.length) els.traceMissing.append(chip("无"));
  missing.forEach((item) => els.traceMissing.append(chip(item)));

  els.traceTools.innerHTML = "";
  const tools = data.trace?.tool_events || [];
  if (!tools.length) {
    els.traceTools.append(chip("本轮未调用工具"));
  } else {
    tools.forEach((event) => {
      const item = document.createElement("div");
      item.className = "tool-item";
      const title = document.createElement("strong");
      title.textContent = event.tool || "tool";
      const code = document.createElement("code");
      code.textContent = JSON.stringify(event.args ?? event, null, 2);
      item.append(title, code);
      els.traceTools.append(item);
    });
  }

  els.traceSources.innerHTML = "";
  const sources = data.trace?.sources || [];
  if (!sources.length) els.traceSources.append(chip("无"));
  sources.forEach((source) =>
    els.traceSources.append(chip(`${source.title} · ${source.source_type}`)),
  );

  els.traceState.textContent = JSON.stringify(
    {
      intent: data.state?.current_intent,
      clarification_pending: data.state?.clarification_pending,
      client_profile: data.state?.current_client_profile,
      session_id: state.sessionId,
    },
    null,
    2,
  );
}

async function sendMessage(message) {
  const text = String(message || "").trim();
  if (!text || state.busy) return;
  state.busy = true;
  els.send.disabled = true;
  els.input.value = "";
  appendMessage("user", text);
  showTyping();
  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId, message: text }),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    hideTyping();
    appendMessage("assistant", data.answer);
    renderTrace(data);
  } catch (error) {
    hideTyping();
    appendMessage("assistant", `调用失败：${error.message}`);
  } finally {
    state.busy = false;
    els.send.disabled = false;
    els.input.focus();
  }
}

async function checkHealth() {
  try {
    const response = await fetch("/health");
    const data = await response.json();
    els.health.textContent =
      `服务正常 · ${data.checkpointer || "memory"} · ${data.data_source || "csv"}`;
  } catch {
    els.health.textContent = "服务未连接";
  }
}

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(els.input.value);
});

els.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendMessage(els.input.value);
  }
});

els.scenarios.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-message]");
  if (button) sendMessage(button.dataset.message);
});

els.newSession.addEventListener("click", () => {
  state.sessionId = crypto.randomUUID();
  els.sessionId.textContent = state.sessionId;
  els.messages.innerHTML = "";
  els.messages.append(els.emptyState);
  els.emptyState.hidden = false;
  els.traceContent.hidden = true;
  els.traceEmpty.hidden = false;
  els.traceLatency.textContent = "—";
});

els.sessionId.textContent = state.sessionId;
checkHealth();
