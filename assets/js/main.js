/* ============================================================
   作品集交互脚本
   读取各项目 output/metrics.json，动态渲染"数据成果"与卡片指标。
   带兜底数据：即使通过 file:// 打开（fetch 受 CORS 限制）也能正常展示。
   ============================================================ */

// 兜底数据：与脚本真实运行结果一致（若无法 fetch 则使用）
const FALLBACK = {
  "01": {
    metrics: { total_events: 25971, total_users: 1000, gmv: 111753.33, conversion_rate: 19.34 }
  },
  "02": {
    best_model: "逻辑回归",
    model_comparison: {
      "逻辑回归": { roc_auc: 0.8585 },
      "随机森林": { roc_auc: 0.8382 },
      "梯度提升树": { roc_auc: 0.852 },
      "XGBoost": { roc_auc: 0.8508 }
    },
    churn_rate: 0.265
  },
  "03": { pv: 50000, uv: 5334, sessions: 48203, error_rate: 7.09, bot_rate: 0.0 },
  "04": {
    best_model: "逻辑回归",
    data_source: "真实 THUCNews 子集",
    model_comparison: {
      "朴素贝叶斯": { accuracy: 0.9033 },
      "逻辑回归": { accuracy: 0.9317 },
      "线性SVM": { accuracy: 0.93 }
    },
    total_samples: 6000
  }
};

const PATHS = {
  "01": "projects/01-ecommerce-user-behavior/output/metrics.json",
  "02": "projects/02-customer-churn/output/metrics.json",
  "03": "projects/03-spark-log-pipeline/output/metrics.json",
  "04": "projects/04-news-classification/output/real_metrics.json"
};

function fmt(n) {
  if (n >= 1e8) return (n / 1e8).toFixed(2) + "亿";
  if (n >= 1e4) return (n / 1e4).toFixed(1) + "万";
  return Number(n).toLocaleString();
}

async function loadJSON(path) {
  try {
    const res = await fetch(path);
    if (!res.ok) throw new Error("HTTP " + res.status);
    return await res.json();
  } catch (e) {
    return null;
  }
}

function applyProfile() {
  const p = (typeof window !== "undefined" && window.PROFILE) || null;
  if (!p) return;
  const set = (id, text) => { const el = document.getElementById(id); if (el) el.textContent = text; };
  set("logoText", p.name + " · 数据科学作品集");
  set("logoMark", p.name || "DS");              // 显示完整名字，不再截断
  set("heroBadge", "🎓 " + (p.targetRole || "数据科学"));
  set("aboutName", p.name);
  set("aboutEdu", p.education || "");
  set("aboutRole", p.targetRole || "");
  set("footerName", p.name + " · 数据科学作品集");

  // 联系方式：完全由配置生成，没填的项不显示（避免残留占位符）
  const c = p.contacts || {};
  const parts = [];
  if (c.email) parts.push(`<a href="mailto:${c.email}">📧 ${c.email}</a>`);
  if (c.github) parts.push(`<a href="${c.github}" target="_blank" rel="noopener">💻 GitHub</a>`);
  if (c.phone) parts.push(`<span>📱 ${c.phone}</span>`);
  const contactsEl = document.getElementById("footerContacts");
  if (contactsEl && parts.length) contactsEl.innerHTML = parts.join(" &nbsp;·&nbsp; ");
}

async function init() {
  applyProfile();
  const results = {};
  for (const key of Object.keys(PATHS)) {
    results[key] = await loadJSON(PATHS[key]) || FALLBACK[key];
  }

  // ---- 数据成果区 ----
  const hl = results;
  const p1 = hl["01"].metrics || {};
  const p2cmp = hl["02"].model_comparison || {};
  const p2best = hl["02"].best_model || "模型";
  const p2auc = Math.max(...Object.values(p2cmp).map(m => m.roc_auc || 0));
  const p3 = hl["03"];
  const p4cmp = hl["04"].model_comparison || {};
  const p4best = Math.max(...Object.values(p4cmp).map(m => m.accuracy || 0));

  const highlights = [
    { value: fmt(p1.total_events || 0), label: "电商行为事件", note: "数据分析 · 项目一" },
    { value: (p2auc * 100).toFixed(1) + "%", label: "流失预测 AUC", note: `${p2best} · 项目二` },
    { value: fmt(p3.pv || 0), label: "日志请求处理量", note: "Spark 管道 · 项目三" },
    { value: (p4best * 100).toFixed(1) + "%", label: "新闻分类准确率", note: "真实THUCNews · 项目四" },
  ];

  const grid = document.getElementById("highlightGrid");
  if (grid) {
    grid.innerHTML = highlights.map(h => `
      <div class="highlight-card">
        <div class="hl-value">${h.value}</div>
        <div class="hl-label">${h.label}</div>
        <div class="hl-note">${h.note}</div>
      </div>`).join("");
  }

  // ---- 卡片指标 ----
  const cardMetrics = {
    "01": [
      { k: "行为数", v: fmt(p1.total_events || 0) },
      { k: "GMV", v: "¥" + fmt(p1.gmv || 0) },
    ],
    "02": [
      { k: "最佳AUC", v: (p2auc * 100).toFixed(1) + "%" },
      { k: "可解释性", v: "SHAP" },
    ],
    "03": [
      { k: "PV", v: fmt(p3.pv || 0) },
      { k: "UV", v: fmt(p3.uv || 0) },
    ],
    "04": [
      { k: "样本数", v: fmt(hl["04"].total_samples || 1500) },
      { k: "准确率", v: (p4best * 100).toFixed(1) + "%" },
    ],
  };

  document.querySelectorAll("[data-metric]").forEach(el => {
    const key = el.getAttribute("data-metric");
    const items = cardMetrics[key] || [];
    el.innerHTML = items.map(i => `<span class="metric-pill">${i.k} <b>${i.v}</b></span>`).join("");
  });
}

document.addEventListener("DOMContentLoaded", init);
