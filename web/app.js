const $ = (id) => document.getElementById(id);

const FEATURE_LABELS = {
  llm_exact: "LLM 完整链",
  llm_action: "LLM 动作分",
  lexical: "词面匹配",
  retrieval_pos: "检索正支持",
  retrieval_contrast: "对比检索差",
  log_support: "路径支持度",
};

function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function initExamples() {
  fetch("/api/examples")
    .then((r) => r.json())
    .then((data) => {
      const select = $("example-select");
      select.innerHTML = "";
      for (const ex of data.examples) {
        const opt = document.createElement("option");
        opt.value = ex.id;
        opt.textContent = `${ex.tag}  ·  ${ex.question}`;
        select.appendChild(opt);
      }
      if (data.examples.length) {
        $("question-input").value = data.examples[0].question;
      }
      const preset = new URLSearchParams(window.location.search).get("example");
      if (preset) {
        select.value = preset;
        const opt = select.selectedOptions[0];
        if (opt) {
          $("question-input").value = opt.textContent.split("  ·  ").slice(1).join("  ·  ");
          runQuery(null, { scroll: false });
        }
      }
    })
    .catch(() => {
      $("form-error").textContent = "无法连接本地后端，请确认 python -m kgqa.webapp 已启动。";
      $("form-error").hidden = false;
    });
}

function renderSteps(steps) {
  return steps
    .map(
      (s, i) => `
      <div class="step">
        <div class="step-top"><span class="step-code">${esc(s.action)}</span><span class="step-num">STEP ${i + 1}</span></div>
        <div class="step-label">${esc(s.label)}</div>
        <div class="step-gloss">${esc(s.gloss)}</div>
      </div>
      ${i < steps.length - 1 ? '<div class="step-arrow">→</div>' : ""}`
    )
    .join("");
}

function renderTriples(paths) {
  if (!paths || !paths.length) return '<div class="empty-note">暂无图谱三元组。</div>';
  const rows = [];
  paths.forEach((p, idx) => {
    p.triples.forEach((t, j) => {
      rows.push(`
        <div class="triple">
          <span class="step-num">${idx + 1}.${j + 1}</span>
          <span class="ent">${esc(t.subject)}</span>
          <span class="arrowmini">—</span>
          <span class="rel">${esc(t.relation)}</span>
          <span class="arrowmini">→</span>
          <span class="ent">${esc(t.object)}</span>
        </div>`);
    });
  });
  return rows.join("");
}

function renderCandidates(candidates) {
  return candidates
    .map((c) => {
      const more = c.n_answers > c.answers.length ? ` 等 ${c.n_answers} 个` : "";
      return `
        <div class="candidate ${c.selected ? "selected" : ""}">
          <div class="candidate-head">
            <div class="seq-flow"><span>${esc(c.sequence[0])}</span><span class="seq-arrow">→</span><span>${esc(c.sequence[1])}</span>
              ${c.selected ? '<span class="status-tag">选中</span>' : ""}
            </div>
            <span class="cand-score">综合分 ${c.score.toFixed(3)}</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.max(2, c.score_norm * 100).toFixed(1)}%"></div></div>
          <div class="cand-answers">${esc(c.answers.join("、"))}${more}</div>
        </div>`;
    })
    .join("");
}

function renderFeatures(features) {
  return Object.entries(FEATURE_LABELS)
    .map(([key, label]) => {
      const v = features[key] ?? 0;
      return `<div class="feature"><span>${label}</span><strong>${Number(v).toFixed(2)}</strong></div>`;
    })
    .join("");
}

function renderEvidence(items, kind) {
  if (!items.length) return `<div class="empty-note">${kind === "positive" ? "没有邻居支持该关系链。" : "没有邻居作为对照。"}</div>`;
  return items
    .map(
      (n) => `
        <div class="evidence-item ${kind}">
          <div class="evidence-q">${esc(n.question)}</div>
          <div class="evidence-meta">TF-IDF 相似度 ${Number(n.similarity).toFixed(2)}</div>
        </div>`
    )
    .join("");
}

function renderLLM(chains) {
  if (!chains || !chains.length) return '<span class="empty-note">本次没有可展示的候选链。</span>';
  return chains
    .map((c) => `<span class="llm-chain">${esc(c[0])} → ${esc(c[1])} <b>${(Number(c[2]) * 10).toFixed(0)}</b>/10</span>`)
    .join("");
}

function renderResult(d, scroll = true) {
  $("form-error").hidden = true;
  $("results").hidden = false;
  $("answer-banner").classList.toggle("abstain", d.abstain);
  $("question-echo").textContent = d.question;
  $("answer-label").textContent = d.abstain ? "证据不足 · 暂不作答" : "最终答案";
  $("answer-text").textContent = d.abstain ? "置信度低于拒答阈值" : d.answer_text;
  $("answer-note").textContent = d.abstain
    ? `候选答案：${d.answer_text}（${d.answer_total || d.answer.length} 个）· 已校准置信度 ${d.confidence.toFixed(3)} < 阈值 ${d.threshold}`
    : `共 ${d.answer_total || d.answer.length} 个答案 · 知识图谱实体 · 可逐跳回溯`;
  $("confidence-value").textContent = (d.confidence * 100).toFixed(1) + "%";
  $("confidence-ring").style.setProperty("--p", (d.confidence * 100).toFixed(1));
  $("confidence-caption").textContent = d.abstain ? "低于阈值" : "已校准置信度";
  $("metric-chain").textContent = d.sequence_text;
  $("metric-paths").textContent = d.stats.examined_paths.toLocaleString();
  $("metric-bfs").textContent = d.stats.bfs_paths.toLocaleString();
  const saved = Math.max(0, d.stats.search_saved_ratio) * 100;
  $("metric-saved").textContent = d.stats.search_saved_ratio < 0 ? "—" : `${saved.toFixed(0)}%`;
  $("path-status").textContent = `${d.sequence.length} hops · ${d.sequence_text}`;
  $("topic-chip").textContent = d.topic;
  $("steps").innerHTML = renderSteps(d.steps);
  $("triple-list").innerHTML = renderTriples(d.paths);
  $("candidate-list").innerHTML = renderCandidates(d.candidates);
  $("feature-grid").innerHTML = renderFeatures(d.features);
  $("positive-evidence").innerHTML = renderEvidence(d.positive_evidence, "positive");
  $("negative-evidence").innerHTML = renderEvidence(d.negative_evidence, "negative");
  $("llm-chains").innerHTML = renderLLM(d.llm_chains);
  $("guidance-source").textContent = d.guidance_source === "cache" ? "（本地缓存）" : "（本次在线调用）";
  $("t-all").textContent = d.stats.all_sequences;
  $("t-astar").textContent = d.stats.astar_sequences;
  $("t-mcts").textContent = d.stats.mcts_sequences;
  $("t-pool").textContent = d.stats.pool_sequences;
  $("t-visits").textContent = d.stats.mcts_visits;
  $("t-temp").textContent = d.temperature.toFixed(1);
  $("threshold-text").textContent = d.threshold.toFixed(2);
  $("grounded-tag").textContent = d.verified_grounded ? "100% KG grounded" : "存在未落地实体";
  $("grounded-tag").classList.toggle("grounded", d.verified_grounded);
  $("result-foot").textContent =
    `结果由 A*、MCTS、遗传算法权重、对比检索特征与温度缩放共同产生；` +
    `本次实例化 ${d.stats.examined_paths.toLocaleString()} 条路径（BFS ${d.stats.bfs_paths.toLocaleString()} 条）。`;
  if (scroll) $("results").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function runQuery(event, options = {}) {
  if (event) event.preventDefault();
  const q = $("question-input").value.trim();
  const err = $("form-error");
  err.hidden = true;
  if (!q) {
    err.textContent = "请先选择示例或输入一个问题。";
    err.hidden = false;
    return;
  }
  const btn = $("run-btn");
  const old = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = "推理中 …";
  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q }),
    });
    const payload = await res.json();
    if (!payload.ok) throw new Error(payload.error || "后端返回错误");
    renderResult(payload.data, options.scroll !== false);
  } catch (e) {
    err.textContent = `没有完成本次推理：${e.message}`;
    err.hidden = false;
  } finally {
    btn.disabled = false;
    btn.innerHTML = old;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initExamples();
  $("example-select").addEventListener("change", (e) => {
    const opt = e.target.selectedOptions[0];
    if (opt) {
      const parts = opt.textContent.split("  ·  ");
      $("question-input").value = parts.slice(1).join("  ·  ") || opt.textContent;
    }
  });
  $("query-form").addEventListener("submit", runQuery);
});
