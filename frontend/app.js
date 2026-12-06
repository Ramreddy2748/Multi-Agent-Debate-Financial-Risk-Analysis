const api = {
  companies: "/api/companies",
  monitoring: (ticker = "") => `/api/monitoring${ticker ? `?ticker=${encodeURIComponent(ticker)}` : ""}`,
  verdict: (ticker) => `/api/verdicts/${ticker}`,
  prices: (ticker) => `/api/companies/${ticker}/prices`,
  featurePriority: (ticker) => `/api/companies/${encodeURIComponent(ticker)}/feature-priority`,
  generateVerdict: "/api/verdict",
  chat: "/api/chat",
  chatFeedback: "/api/chat/feedback",
  compare: (tickers) => `/api/compare?tickers=${encodeURIComponent(tickers.join(","))}`,
  pdf: (ticker) => `/api/artifacts/${ticker}/pdf`,
  modelTraining: "/api/models/training",
  selfImprovingCompare: "/api/self-improving/compare",
  selfImprovingScores: "/api/self-improving/scores",
  selfImprovingPromote: "/api/self-improving/promote",
  selfImprovingOverview: "/api/self-improving/overview",
};

const state = {
  rows: [],
  filteredRows: [],
  selectedTicker: "AAPL",
  activeFilter: "ALL",
  current: null,
  monitoring: [],
  comparePair: null,
  comparePayload: null,
  modelTraining: null,
  featurePriority: null,
  generating: false,
  lastChatPayload: null,
  lastGeneration: null,
  reportCategory: "pipeline",
  renderedCount: 60,
};

const REPORT_CATEGORIES = [
  {
    id: "pipeline",
    label: "Data & Pipeline",
    files: [
      "01_price_trends.png", "02_volatility.png", "03_return_distributions.png",
      "04_correlation_matrix.png", "05_risk_scores.png", "08_class_balance.png",
      "09_sector_distribution.png", "10_data_statistics_summary.png",
    ],
  },
  {
    id: "macro",
    label: "Macro Agent",
    files: [
      "macro_01_score_distribution.png", "macro_02_label_distribution.png",
      "macro_03_score_by_sector.png", "macro_04_confidence_distribution.png",
      "macro_05_score_vs_confidence.png", "macro_06_avg_score_by_sector.png",
      "macro_07_fred_timeseries.png", "macro_08_evaluation_summary.png",
      "06_macro_overlay_AAPL.png", "06_macro_overlay_EXE.png",
    ],
  },
  {
    id: "llm",
    label: "Multi-LLM Comparison",
    files: [
      "fundamental_llm_01_scores_by_ticker.png", "fundamental_llm_02_judge_overall.png",
      "fundamental_llm_03_judge_subscores.png", "market_sentiment_llm_01_scores_by_ticker.png",
      "market_sentiment_llm_02_judge_overall.png", "market_sentiment_llm_03_judge_subscores.png",
      "macro_llm_01_scores_by_ticker.png", "macro_llm_02_judge_overall.png",
      "macro_llm_03_judge_subscores.png",
    ],
  },
];

const AGENT_STYLES = {
  "Fundamental Agent": { tag: "FD", color: "#2563eb" },
  "fundamental_analysis_agent": { tag: "FD", color: "#2563eb" },
  "Market + Volatility Agent": { tag: "MV", color: "#7c5cff" },
  "market_agent": { tag: "MV", color: "#7c5cff" },
  "Sentiment Agent": { tag: "SA", color: "#db2777" },
  "Macro-Economic Agent": { tag: "MC", color: "#0ea5a0" },
  "Critic / Orchestrator Agent": { tag: "CR", color: "#111827" },
  "Critic Agent": { tag: "CR", color: "#111827" },
  "LLM-Based Critic Agent": { tag: "CR", color: "#111827" },
};

// Verdicts saved before the rename still carry the old internal name.
function criticName(type) {
  return type === "llm_based_critic_with_local_fallback" ? "Critic Agent" : type;
}

function agentStyle(name) {
  return AGENT_STYLES[name] || { tag: String(name || "A").slice(0, 2).toUpperCase(), color: "#6b7686" };
}

function riskColor(label) {
  if (label === "HIGH") return "#e5484d";
  if (label === "LOW") return "#18a862";
  return "#e2910f";
}

let priceChartInstance = null;
const trainingChartInstances = {};

const $ = (id) => document.getElementById(id);

function number(value, fallback = null) {
  // Number(null) and Number("") are 0, which would show an abstaining agent as score 0.00.
  if (value === null || value === undefined || value === "") return fallback;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function fmt(value, digits = 2) {
  const parsed = number(value);
  return parsed === null ? "-" : parsed.toFixed(digits);
}

function pct(value, digits = 1) {
  const parsed = number(value);
  return parsed === null ? "-" : `${parsed.toFixed(digits)}%`;
}

function riskClass(label) {
  return `risk-${String(label || "").toLowerCase()}`;
}

function normalizeText(value) {
  return String(value || "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function editDistance(a, b) {
  const left = String(a || "");
  const right = String(b || "");
  if (!left) return right.length;
  if (!right) return left.length;
  const dp = Array.from({ length: left.length + 1 }, (_, i) => [i]);
  for (let j = 1; j <= right.length; j += 1) dp[0][j] = j;
  for (let i = 1; i <= left.length; i += 1) {
    for (let j = 1; j <= right.length; j += 1) {
      const cost = left[i - 1] === right[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(
        dp[i - 1][j] + 1,
        dp[i][j - 1] + 1,
        dp[i - 1][j - 1] + cost,
      );
    }
  }
  return dp[left.length][right.length];
}

const COMPANY_STOP_WORDS = new Set([
  "a", "an", "and", "are", "buy", "can", "class", "co", "company", "corp", "corporation",
  "for", "group", "holdings", "i", "in", "inc", "incorporated", "invest", "is", "limited",
  "llc", "lp", "ltd", "me", "my", "of", "on", "plc", "sa", "should", "stock", "the",
  "risk", "risky", "safe", "safest", "low", "high", "which", "what", "now", "best", "top",
  "stocks", "companies", "investing", "investment", "today", "good", "worst", "least", "most",
]);

// English words that are also tickers (LOW, NOW, CAT, ALL, KEY, ...). Typed in lowercase
// they are read as words; typed in capitals ("NOW") or with "$" they are read as tickers.
const COMMON_QUESTION_WORDS = new Set([
  "a", "all", "am", "an", "any", "are", "at", "be", "best", "big", "buy", "by", "c", "can", "cat", "cost",
  "d", "dash", "de", "do", "does", "doc", "ed", "el", "es", "f", "fast", "fix", "for", "gen", "get", "go",
  "good", "has", "have", "high", "how", "i", "ice", "in", "is", "it", "j", "key", "l", "list", "low", "ma",
  "man", "mar", "me", "met", "mo", "most", "my", "new", "now", "o", "of", "on", "or", "p", "q", "risk",
  "safe", "sell", "should", "so", "t", "team", "tech", "the", "to", "top", "v", "was", "wat", "way", "well",
  "what", "when", "which", "who", "why", "will", "with", "you",
]);

function meaningfulWords(value) {
  return normalizeText(value)
    .split(" ")
    .filter((word) => word.length >= 3 && !COMPANY_STOP_WORDS.has(word));
}

async function fetchJson(path) {
  const response = await fetch(path, { cache: "no-store" });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || data.error || `${path} returned ${response.status}`);
  return data;
}

async function postJson(path, payload) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || data.error || `${path} returned ${response.status}`);
  return data;
}

function renderCounts() {
  $("companyCount").textContent = state.rows.length;
  $("highCount").textContent = state.rows.filter((row) => row.risk_label === "HIGH").length;
}

const TICKER_PAGE_SIZE = 60;
let tickerObserver = null;

function applyFilters() {
  const query = $("searchInput").value.trim().toLowerCase();
  state.filteredRows = state.rows
    .filter((row) => state.activeFilter === "ALL" || row.risk_label === state.activeFilter)
    .filter((row) => {
      if (!query) return true;
      return [row.ticker, row.company, row.sector, row.risk_label].some((value) => String(value || "").toLowerCase().includes(query));
    })
    .sort((a, b) => number(b.composite_risk, 0) - number(a.composite_risk, 0));
  state.renderedCount = TICKER_PAGE_SIZE;
  renderTickerList();
}

function buildTickerItem(row) {
  const template = $("tickerItemTemplate");
  const item = template.content.firstElementChild.cloneNode(true);
  item.dataset.ticker = row.ticker;
  item.dataset.risk = row.risk_label || "";
  item.classList.toggle("active", row.ticker === state.selectedTicker);
  item.querySelector(".ticker-symbol").textContent = row.ticker;
  item.querySelector(".ticker-sector").textContent = row.company && row.company !== row.ticker
    ? `${row.company} · ${row.sector || "Unknown sector"}`
    : row.sector || "Unknown sector";
  item.title = row.company && row.company !== row.ticker ? `${row.company} (${row.ticker})` : row.ticker;
  fillTickerScore(item.querySelector(".ticker-score"), row);
  item.addEventListener("click", () => selectTicker(row.ticker));
  return item;
}

// Raw score with the self-improving score under it, once that company has been scored.
function fillTickerScore(cell, row) {
  // Only the company being viewed shows raw -> self-improving; the rest keep the Gold score.
  const s = row.ticker === state.selectedTicker ? state.siScores?.[row.ticker] : null;
  if (!s) {
    cell.textContent = fmt(row.composite_risk, 1);
    cell.title = "Gold-table score. Open the company to run the critic and the self-improving critic.";
    return;
  }
  const dir = Math.abs(s.delta) < 0.05 ? "flat" : s.delta < 0 ? "down" : "up";
  const saved = s.source === "saved";
  const when = s.as_of ? new Date(s.as_of).toLocaleString() : "unknown time";
  cell.innerHTML = `<span class="ts-raw">${fmt(s.raw, 1)}</span><span class="ts-learned ${saved ? "saved" : dir}">→ ${fmt(s.learned, 1)}${saved ? "*" : ""}</span>`;
  cell.title = `Raw ${fmt(s.raw, 2)} ${s.raw_label || ""} → self-improving ${fmt(s.learned, 2)} ${s.learned_label || ""} (${s.delta >= 0 ? "+" : ""}${fmt(s.delta, 2)})\n`
    + (saved ? `* Saved: computed from agent scores in the saved verdict file (${when}). Open the company for a live run.`
             : `Live: fresh agent run at ${when}.`);
}

function updateTickerScore(ticker) {
  const row = state.rows.find((r) => r.ticker === ticker);
  const cell = document.querySelector(`.ticker-item[data-ticker="${ticker}"] .ticker-score`);
  if (row && cell) fillTickerScore(cell, row);
}

async function loadSelfImprovingScores() {
  try {
    const payload = await fetchJson(api.selfImprovingScores);
    state.siScores = { ...(payload.scores || {}), ...(state.siScores || {}) };
    renderTickerList();
  } catch (error) {
    // Sidebar keeps the Gold-table scores.
  }
}

function renderTickerList() {
  const list = $("tickerList");
  list.textContent = "";

  if (tickerObserver) {
    tickerObserver.disconnect();
    tickerObserver = null;
  }

  if (!state.filteredRows.length) {
    list.innerHTML = `<div class="empty">No tickers match the current filter.</div>`;
    return;
  }

  const visible = state.filteredRows.slice(0, state.renderedCount || TICKER_PAGE_SIZE);
  const fragment = document.createDocumentFragment();
  visible.forEach((row) => fragment.appendChild(buildTickerItem(row)));
  list.appendChild(fragment);

  if (visible.length < state.filteredRows.length) {
    const sentinel = document.createElement("div");
    sentinel.className = "ticker-sentinel";
    sentinel.textContent = `Loading more (${visible.length}/${state.filteredRows.length})...`;
    list.appendChild(sentinel);

    tickerObserver = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) {
        state.renderedCount = (state.renderedCount || TICKER_PAGE_SIZE) + TICKER_PAGE_SIZE;
        renderTickerList();
      }
    }, { root: list, rootMargin: "120px" });
    tickerObserver.observe(sentinel);
  }
}

function findCompanyFromQuestion(question) {
  const normalized = normalizeText(question);
  if (!normalized) return null;
  const words = normalized.split(" ").filter(Boolean);
  const meaningful = meaningfulWords(question);
  // Tickers: "NOW", "$low" or "aapl" match; plain English words ("now", "low", "can") do not.
  const rawTokens = String(question).split(/[^A-Za-z0-9$.]+/).filter(Boolean);
  const byTicker = new Map(state.rows.map((row) => [String(row.ticker).toUpperCase(), row]));
  for (const raw of rawTokens) {
    const token = raw.replace(/\.$/, "");
    const explicit = token.startsWith("$") || (token.length >= 2 && token === token.toUpperCase() && /[A-Z]/.test(token));
    const key = token.replace(/^\$/, "").toUpperCase();
    if (!byTicker.has(key)) continue;
    if (explicit || !COMMON_QUESTION_WORDS.has(key.toLowerCase())) return byTicker.get(key);
  }

  const aliases = {
    adm: "ADM",
    apple: "AAPL",
    microsoft: "MSFT",
    nvidia: "NVDA",
    tesla: "TSLA",
    google: "GOOGL",
    alphabet: "GOOGL",
    amazon: "AMZN",
    jpmorgan: "JPM",
    "jp morgan": "JPM",
  };

  for (const [name, ticker] of Object.entries(aliases)) {
    if (normalized.includes(name)) {
      return state.rows.find((row) => row.ticker === ticker) || null;
    }
  }

  const companyMatch = state.rows.find((row) => {
    const company = normalizeText(row.company || "");
    return company && (normalized.includes(company) || company.includes(normalized));
  });
  if (companyMatch) return companyMatch;

  let bestCompany = null;
  state.rows.forEach((row) => {
    const companyWords = meaningfulWords(row.company || "");
    if (!companyWords.length) return;
    const matchedWords = companyWords.filter((word) => meaningful.includes(word));
    const hasPrefixMatch = companyWords.some((companyWord) =>
      meaningful.some((queryWord) =>
        (queryWord.length >= 4 && companyWord.startsWith(queryWord))
        || (companyWord.length >= 4 && queryWord.startsWith(companyWord))
      )
    );
    const score = matchedWords.length * 3 + (hasPrefixMatch ? 2 : 0);
    if (score > 0 && (!bestCompany || score > bestCompany.score)) {
      bestCompany = { row, score };
    }
  });
  if (bestCompany) return bestCompany.row;

  // Typo tolerance (e.g. "nvdia"): only for words that are not ordinary question words,
  // otherwise "can" -> CAT and "what" -> WAT.
  const tickerWords = words.filter((word) => word.length >= 3 && /[a-z]/.test(word) && !COMMON_QUESTION_WORDS.has(word) && !COMPANY_STOP_WORDS.has(word));
  let best = null;
  tickerWords.forEach((word) => {
    state.rows.forEach((row) => {
      const ticker = String(row.ticker || "").toLowerCase();
      const distance = editDistance(word, ticker);
      if (distance <= (word.length <= 4 ? 1 : 2) && (!best || distance < best.distance)) {
        best = { row, distance };
      }
    });
  });
  return best?.row || null;
}

function renderCompanyNotFound(query) {
  renderAdvisorAnswer({
    stance: "Company not found",
    className: "risk-moderate",
    body: `I could not match "${query}" to a ticker in the current 519-company universe. Try a ticker such as GOOGL, GOOG, AAPL, or MSFT.`,
    bullets: ["No verdict was generated because using the currently selected ticker would answer the wrong company."],
    drivers: [],
    offsets: [],
  });
}

function resolveActionRowFromQuestion(question) {
  const trimmed = String(question || "").trim();
  const matched = findCompanyFromQuestion(trimmed);
  if (matched) return matched;
  if (trimmed) return null;
  return state.current?.company || state.rows.find((item) => item.ticker === state.selectedTicker) || null;
}

function recommendationFrom(finalOutput, fallback) {
  const score = number(finalOutput.final_risk_score, 5);
  const label = finalOutput.final_risk_label || "MODERATE";
  const confidence = number(finalOutput.confidence, null);
  const disagreement = Boolean(finalOutput.disagreement_detected);
  const humanReview = Boolean(finalOutput.requires_human_review);

  if (confidence !== null && confidence < 0.55) {
    return {
      stance: "Insufficient confidence",
      className: "risk-moderate",
      action: "Do not make an investment decision from this run alone.",
    };
  }

  if (label === "HIGH" || score > 7.3 || humanReview) {
    return {
      stance: "Require review",
      className: "risk-high",
      action: fallback ? "Generate a full agent verdict before any investment consideration." : "Require senior review before investment consideration.",
    };
  }

  if (label === "LOW" && score <= 3.7 && !disagreement) {
    return {
      stance: "Research candidate",
      className: "risk-low",
      action: "Suitable for deeper investment research under this project model.",
    };
  }

  return {
    stance: "Watchlist",
    className: "risk-moderate",
    action: "Continue research and compare against alternatives before investment consideration.",
  };
}

function buildInvestmentAnswer(row, finalOutput, question, fallback) {
  const rec = recommendationFrom(finalOutput, fallback);
  const drivers = finalOutput.main_risk_drivers || [];
  const offsets = finalOutput.risk_offsets || [];
  return {
    ...rec,
    body: `For "${question || `Can I invest in ${row.ticker}?`}", ${row.ticker} is classified as ${finalOutput.final_risk_label} risk with score ${fmt(finalOutput.final_risk_score, 2)}/10. ${rec.action}`,
    bullets: [
      finalOutput.confidence === null || finalOutput.confidence === undefined ? "Confidence unavailable in fallback mode." : `Confidence: ${fmt(finalOutput.confidence, 2)}.`,
      fallback ? "Fallback mode: using Gold risk table until a generated verdict exists." : "Full mode: using generated agent verdict JSON.",
      finalOutput.disagreement_detected ? "Agents disagree; inspect the contradiction panel." : "No material disagreement flag in the final verdict.",
      ...(drivers.slice(0, 2).map((item) => `Risk driver: ${cleanEvidence(item)}`)),
      ...(offsets.slice(0, 1).map((item) => `Offset: ${item}`)),
    ],
    drivers,
    offsets,
  };
}

function renderAdvisorAnswer(answer) {
  const box = $("advisorAnswer");
  box.className = `advisor-answer ${answer.className || ""}`;
  box.innerHTML = `
    <div class="answer-title">
      <strong>${answer.stance}</strong>
      <span>Research guidance, not personal financial advice</span>
    </div>
    <p>${answer.companyPrefix ? `<strong>${escapeHtml(answer.companyPrefix)}:</strong> ` : ""}${answer.body}</p>
    <ul class="answer-bullets"></ul>
  `;
  const list = box.querySelector(".answer-bullets");
  answer.bullets.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    list.appendChild(li);
  });
}

function renderRunError(error) {
  hideFeedbackPanel();
  renderAdvisorAnswer({
    stance: "Run failed",
    className: "risk-high",
    body: "The backend could not generate the verdict. Check the message below, then retry after fixing the server issue.",
    bullets: [error?.message || String(error || "Unknown error")],
    drivers: [],
    offsets: [],
  });
}

function hideFeedbackPanel() {
  const panel = $("feedbackPanel");
  if (!panel) return;
  panel.hidden = true;
  $("feedbackStatus").textContent = "";
}

function showFeedbackPanel() {
  const panel = $("feedbackPanel");
  if (!panel || !state.lastChatPayload?.feedback_id) return;
  panel.hidden = false;
  $("feedbackStatus").textContent = "Saved as training candidate.";
  ["feedbackGoodButton", "feedbackReviewButton"].forEach((id) => {
    const button = $(id);
    if (button) button.disabled = false;
  });
}

async function submitChatFeedback(rating) {
  const payload = state.lastChatPayload;
  if (!payload?.feedback_id) return;
  const buttons = ["feedbackGoodButton", "feedbackReviewButton"].map((id) => $(id)).filter(Boolean);
  buttons.forEach((button) => { button.disabled = true; });
  $("feedbackStatus").textContent = "Saving feedback...";
  try {
    await postJson(api.chatFeedback, {
      feedback_id: payload.feedback_id,
      ticker: payload.ticker,
      query: payload.query,
      rating,
      correction: "",
    });
    $("feedbackStatus").textContent = rating === "good"
      ? "Feedback saved: good answer."
      : "Feedback saved: needs review.";
  } catch (error) {
    buttons.forEach((button) => { button.disabled = false; });
    $("feedbackStatus").textContent = `Feedback failed: ${error.message}`;
  }
}

function setGenerateBusy(isBusy, mode = "critic") {
  state.generating = isBusy;
  const generateButton = $("generateVerdictButton");
  const debateButton = $("runDebateButton");
  const askButton = $("askButton");
  if (askButton) {
    askButton.disabled = isBusy;
    askButton.textContent = isBusy ? "Running..." : "Ask";
  }
  if (generateButton) {
    generateButton.disabled = isBusy;
    generateButton.textContent = isBusy && mode !== "debate" ? "Running analysis..." : "Run full analysis";
  }
  if (debateButton) {
    debateButton.disabled = isBusy;
    debateButton.textContent = isBusy && mode === "debate" ? "Running debate..." : "Run debate review";
  }
}

function setTextList(id, items, emptyText) {
  const list = $(id);
  list.textContent = "";
  const visibleItems = cleanList(items).slice(0, 3);
  if (!visibleItems.length) {
    const li = document.createElement("li");
    li.textContent = emptyText;
    list.appendChild(li);
    return;
  }
  visibleItems.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    list.appendChild(li);
  });
}

function renderDecisionHero(row, finalOutput, verdictPayload, answer) {
  const score = finalOutput.final_risk_score ?? row.composite_risk;
  const label = finalOutput.final_risk_label ?? row.risk_label ?? "-";
  // An Ask ("chat") answer runs the agents and the critic, so it is a critic verdict, not a Gold fallback.
  const type = verdictPayload.active_verdict_type;
  const mode = type === "debate" ? "debate verdict" : (type === "critic" || type === "chat") ? "critic verdict" : "gold fallback";
  const report = verdictPayload.active_verdict_type === "debate" ? verdictPayload.debate : verdictPayload.verdict;
  const executionMode = report?.execution_mode || "baseline";
  const confidence = finalOutput.confidence === null || finalOutput.confidence === undefined ? "-" : fmt(finalOutput.confidence, 2);
  const reviewState = finalOutput.requires_human_review ? "Human review" : finalOutput.disagreement_detected ? "Review disagreement" : "Auto review";

  $("recommendationBadge").textContent = answer.stance;
  $("recommendationBadge").className = `recommendation-badge ${answer.className || ""}`;
  $("heroSummary").textContent = `${row.ticker} is ${label} risk under the current ${mode}.`;
  $("heroRationale").textContent = answer.companyPrefix ? `${answer.companyPrefix}: ${answer.body}` : answer.body;
  $("heroScore").textContent = fmt(score, 2);
  $("heroConfidence").textContent = confidence;
  $("heroReview").textContent = reviewState;
  setTextList("heroDrivers", finalOutput.main_risk_drivers, "No generated risk drivers yet.");
  setTextList("heroOffsets", finalOutput.risk_offsets, "No material offsets captured.");
  const recentlyCached = state.lastGeneration?.ticker === row.ticker && state.lastGeneration.cached;
  $("artifactStatus").textContent = verdictPayload.fallback
    ? "Gold fallback active - generate verdict for full audit package"
    : recentlyCached
      ? `${mode} reused a cached result · inputs unchanged`
    : `${mode} loaded in ${executionMode} mode with ${finalOutput.policy_evidence_trail?.length || 0} policy checks`;
  drawRiskGauge(score, label);
}

// ---------- "Why this score?" — plain-language explanation for non-experts ----------

const WHY_MIDPOINT = 5.5;  // middle of the 1-10 scale
const WHY_PARTS = {
  "Fundamental Agent": { name: "Company finances", what: "profits, cash and debt from the latest annual report", gold: "fundamental_risk" },
  "Market + Volatility Agent": { name: "Price swings", what: "how much the stock price moves", gold: "volatility_risk" },
  "Sentiment Agent": { name: "News", what: "the tone of recent news headlines", gold: "sentiment_risk" },
  "Macro-Economic Agent": { name: "Economy", what: "the economic outlook for the company's sector", gold: "macro_risk" },
};
// The Gold baseline table combines its four parts with fixed weights (data_preprocessing/eda.py).
const GOLD_WEIGHTS = { "Fundamental Agent": 0.30, "Market + Volatility Agent": 0.30, "Sentiment Agent": 0.20, "Macro-Economic Agent": 0.20 };

function whyAgentList(outputs) {
  if (Array.isArray(outputs)) return outputs;
  return outputs && typeof outputs === "object" ? Object.values(outputs) : [];
}

function whyLower(text) {
  const t = String(text || "").trim().replace(/\.$/, "");
  return t ? t.charAt(0).toLowerCase() + t.slice(1) : "";
}

function whyReason(agentName, a, row) {
  const m = (a && a.metrics) || {};
  const label = a?.risk_label;
  if (agentName === "Market + Volatility Agent") {
    const vol = number(m.annualized_volatility_pct, number(row.ann_volatility_pct_num, null));
    const beta = number(m.beta, number(row.beta, null));
    const dd = number(m.max_drawdown_pct, number(row.max_drawdown_pct_num, null));
    const parts = [];
    if (vol !== null) {
      const rank = String(a?.overall_assessment || "").match(/at the (\d+)% percentile/);
      parts.push(`The price swings about ${fmt(vol, 0)}% a year${rank ? `, more than ${rank[1]}% of companies` : ""}`);
    }
    if (beta !== null) {
      if (beta >= 1.2) parts.push(`it moves ${fmt(beta, 1)}× as much as the overall market`);
      else if (beta <= 0.8) parts.push(`it moves less than the overall market (${fmt(beta, 1)}×)`);
      else parts.push("it moves about as much as the overall market");
    }
    if (dd !== null) parts.push(`at its worst it fell ${fmt(Math.abs(dd), 0)}% from a high`);
    return parts.length ? `${parts.join("; ")}.` : (a?.overall_assessment || "");
  }
  if (agentName === "Fundamental Agent") {
    const looks = { LOW: "looks healthy", MODERATE: "looks average", HIGH: "looks weak" }[label] || "was checked";
    let text = `Its latest annual report (profits, cash, debt) ${looks}.`;
    const concern = (a?.negative_signals || []).find((s) => !/fallback|LoRA/i.test(s));
    const strength = (a?.positive_signals || []).find((s) => !/fallback|LoRA/i.test(s));
    if (label === "LOW" && strength) text += ` Strength: ${whyLower(strength)}.`;
    else if (concern) text += ` Main concern: ${whyLower(concern)}.`;
    else if (strength) text += ` Strength: ${whyLower(strength)}.`;
    if (number(a?.confidence, 1) < 0.5) text += " The model is not very sure about this one.";
    return text;
  }
  if (agentName === "Sentiment Agent") {
    const n = number(m.article_count, null);
    if (n) {
      const pos = number(m.finbert_positive, 0), neg = number(m.finbert_negative, 0), neu = number(m.finbert_neutral, 0);
      const tone = pos > neg * 1.5 ? "Mostly good news" : neg > pos * 1.5 ? "Mostly bad news" : "Mixed news";
      return `${tone}: of ${n} recent headlines, ${pos} were positive, ${neu} neutral and ${neg} negative.`;
    }
    return a?.overall_assessment || "";
  }
  if (agentName === "Macro-Economic Agent") {
    const sector = a?.sector || row.sector || "its";
    const swing = { LOW: "calmer", MODERATE: "normal", HIGH: "bigger" }[label] || "changing";
    const ev = number(m.expected_vol_pct, null);
    return `The economy outlook for ${sector} companies points to ${swing} market swings over the next 3 months${ev !== null ? ` (forecast ${fmt(ev, 1)}% a year)` : ""}. This is the same for every company in the sector.`;
  }
  return a?.overall_assessment || "";
}

function whyGoldReason(agentName, row) {
  if (agentName === "Market + Volatility Agent") return `The price swings about ${fmt(number(row.ann_volatility_pct_num, 0), 0)}% a year.`;
  if (agentName === "Fundamental Agent") return `Based on its price-to-earnings ratio, beta and biggest drop (${fmt(number(row.max_drawdown_pct_num, 0), 0)}%).`;
  if (agentName === "Sentiment Agent") return "Based on the tone of recent news headlines.";
  if (agentName === "Macro-Economic Agent") return "Based on interest rates and inflation; the same for every company.";
  return "";
}

function whyShowDetail(show) {
  ["whyScale", "whyFactors", "whyMath", "whyTrust"].forEach((id) => { $(id).hidden = !show; });
  document.querySelectorAll("#whySection .why-subtitle, #whySection .why-hint, #whySection .why-glossary")
    .forEach((el) => { el.hidden = !show; });
}

function renderWhyScore(row, final, outputs, fallback, activeType = "critic") {
  const section = $("whySection");
  if (!section) return;
  const ticker = row?.ticker || "This company";
  const agents = whyAgentList(outputs);
  const byName = Object.fromEntries(agents.map((a) => [a.agent, a]));
  const ruleWeights = final?.combination_rule?.weights;
  if (!fallback && !ruleWeights) {
    if (activeType === "chat") { section.hidden = true; return; }  // focused chat answers have no combined score
    // Saved by an older version of the critic that did not store its weights: offer a fresh run.
    const mode = activeType === "debate" ? "debate" : "critic";
    $("whyLead").innerHTML = `<strong>${escapeHtml(ticker)} scores ${fmt(final?.final_risk_score, 2)} out of 10.</strong> `
      + "This saved result comes from an older version of the system that did not record how the score was built. "
      + `<button type="button" class="why-refresh" id="whyRefresh">Explain this score</button>`
      + `<small class="why-refresh-note">Re-runs the four agents (about 30–60 seconds) and shows the step-by-step breakdown.</small>`;
    $("whyRefresh").onclick = () => generateVerdict(row, mode);
    whyShowDetail(false);
    section.hidden = false;
    return;
  }
  whyShowDetail(true);
  const useGold = Boolean(fallback);

  // Collect each part's score and weight; parts with no score (e.g. no news) are left out and the rest re-weighted.
  const parts = [];
  Object.keys(WHY_PARTS).forEach((name) => {
    const a = byName[name];
    const score = useGold ? number(row?.[WHY_PARTS[name].gold], null) : number(a?.risk_score, null);
    const weight = number((useGold ? GOLD_WEIGHTS : ruleWeights)[name], 0);
    parts.push({ name, a, score, weight, missing: score === null || weight <= 0 });
  });
  const live = parts.filter((p) => !p.missing);
  if (!live.length) { section.hidden = true; return; }
  const wsum = live.reduce((s, p) => s + p.weight, 0);
  live.forEach((p) => {
    p.share = p.weight / wsum;
    p.push = p.share * (p.score - WHY_MIDPOINT);
  });
  const combined = WHY_MIDPOINT + live.reduce((s, p) => s + p.push, 0);
  const score = number(final?.final_risk_score, number(row?.composite_risk_num, combined));
  const label = final?.final_risk_label || row?.risk_label || "MODERATE";
  const pctRank = useGold ? null : number(final?.risk_percentile, null);
  const cuts = useGold ? [3.5, 6.0] : [3.7, 7.3];

  // 1. One-line answer
  const up = [...live].sort((x, y) => y.push - x.push)[0];
  const down = [...live].sort((x, y) => x.push - y.push)[0];
  const labelWord = { LOW: "low", MODERATE: "medium", HIGH: "high" }[label] || String(label).toLowerCase();
  let lead = `<strong>${escapeHtml(ticker)} scores ${fmt(score, 2)} out of 10, which is ${labelWord} risk.</strong> `;
  lead += pctRank !== null
    ? `In plain words: it is riskier than about ${Math.round(pctRank * 100)}% of the companies we track. `
    : "Scores run from 1 (safest) to 10 (riskiest). ";
  if (up && up.push > 0.05) lead += `The biggest thing pushing it up is <strong>${WHY_PARTS[up.name].name.toLowerCase()}</strong>. `;
  if (down && down.push < -0.05) lead += `The biggest thing keeping it lower is <strong>${WHY_PARTS[down.name].name.toLowerCase()}</strong>.`;
  $("whyLead").innerHTML = lead;

  // 2. Scale bar 1-10 with LOW / MODERATE / HIGH zones
  const at = (v) => `${((Math.min(10, Math.max(1, v)) - 1) / 9) * 100}%`;
  $("whyScale").innerHTML = `
    <div class="why-scale-track">
      <span class="zone low" style="width:${at(cuts[0])}">Low</span>
      <span class="zone moderate" style="width:calc(${at(cuts[1])} - ${at(cuts[0])})">Medium</span>
      <span class="zone high" style="flex:1">High</span>
      <span class="why-marker" style="left:${at(score)}"><b>${fmt(score, 1)}</b></span>
    </div>
    <div class="why-scale-ends"><span>1 · safest</span><span>10 · riskiest</span></div>`;

  // 3. What moved the score
  const maxAbs = Math.max(0.3, ...live.map((p) => Math.abs(p.push)));
  const rows = [...live].sort((x, y) => Math.abs(y.push) - Math.abs(x.push)).map((p) => {
    const info = WHY_PARTS[p.name];
    const dir = p.push > 0.05 ? "up" : p.push < -0.05 ? "down" : "flat";
    const verb = dir === "up" ? "Raises risk" : dir === "down" ? "Lowers risk" : "About neutral";
    const width = (Math.abs(p.push) / maxAbs) * 50;
    const reason = useGold ? whyGoldReason(p.name, row) : whyReason(p.name, p.a, row);
    return `
      <div class="why-factor ${dir}">
        <div class="why-factor-head">
          <strong>${info.name}</strong>
          <span class="why-verb">${verb} ${dir === "flat" ? "" : `${p.push > 0 ? "+" : "−"}${fmt(Math.abs(p.push), 2)}`}</span>
        </div>
        <div class="why-bar" aria-hidden="true"><span class="why-mid"></span><span class="why-fill" style="${dir === "down" ? `right:50%` : `left:50%`};width:${width}%"></span></div>
        <p>${escapeHtml(reason)}</p>
        <small>Looks at ${info.what}. Its own score: ${fmt(p.score, 1)}/10 · counts for ${Math.round(p.share * 100)}% of the result</small>
      </div>`;
  });
  parts.filter((p) => p.missing).forEach((p) => {
    rows.push(`
      <div class="why-factor missing">
        <div class="why-factor-head"><strong>${WHY_PARTS[p.name].name}</strong><span class="why-verb">Left out</span></div>
        <p>${p.name === "Sentiment Agent" ? "No recent news was found for this company, so news was left out and the other parts count for more." : "This part had no usable result, so it was left out and the other parts count for more."}</p>
      </div>`);
  });
  $("whyFactors").innerHTML = rows.join("");

  // 4. The arithmetic, step by step
  const pushes = [...live].sort((x, y) => Math.abs(y.push) - Math.abs(x.push))
    .map((p) => `${p.push >= 0 ? "+" : "−"} ${fmt(Math.abs(p.push), 2)} <i>${WHY_PARTS[p.name].name.toLowerCase()}</i>`).join(" ");
  let math = `<span>Middle of the scale <b>5.50</b></span><span class="op">${pushes}</span><span>= combined <b>${fmt(combined, 2)}</b></span>`;
  if (pctRank !== null) {
    math += `<span class="op">→</span><span>compared with all companies: riskier than <b>${Math.round(pctRank * 100)}%</b></span><span class="op">→</span><span>final score <b>${fmt(score, 2)}</b></span>`;
  }
  const weightNote = useGold
    ? "This is the simple baseline score with fixed weights (30% finances, 30% price swings, 20% news, 20% economy). Run the full analysis to use the AI agents."
    : "The weights come from history: parts that predicted risk better in the past count for more (Bates–Granger weighting).";
  $("whyMath").innerHTML = `<div class="why-math-line">${math}</div><small>${weightNote}</small>`;

  // 5. How sure are we?
  const conf = number(final?.confidence, null);
  let trust = conf === null ? "" : `<strong>How sure are we?</strong> Confidence ${fmt(conf, 2)} out of 1. `;
  if (!useGold) {
    const highs = live.filter((p) => p.a?.risk_label === "HIGH").map((p) => WHY_PARTS[p.name].name.toLowerCase());
    const lows = live.filter((p) => p.a?.risk_label === "LOW").map((p) => WHY_PARTS[p.name].name.toLowerCase());
    if (highs.length && lows.length) {
      trust += `The parts disagree: ${lows.join(" and ")} ${lows.length > 1 ? "say" : "says"} low risk, but ${highs.join(" and ")} ${highs.length > 1 ? "say" : "says"} high risk. `;
    }
    if (final?.requires_human_review || (conf !== null && conf < 0.6)) trust += "Treat this as a starting point and have a person double-check it.";
    else trust += "The parts mostly agree, so the result is fairly reliable.";
  }
  $("whyTrust").innerHTML = trust;
  section.hidden = false;
}

// Trading-app chart: green when the price rose over the selected range, red when it fell.
const UP_COLOR = "#0fa968";
const DOWN_COLOR = "#e0493f";

function setChartRange(days) {
  state.chartRange = days;
  document.querySelectorAll("#rangeBar button").forEach((b) => b.classList.toggle("active", Number(b.dataset.range) === days));
  if (state.priceRows) drawPriceChart(state.priceRows, state.priceTicker);
}

document.querySelectorAll("#rangeBar button").forEach((b) => b.addEventListener("click", () => setChartRange(Number(b.dataset.range))));

function renderPriceHeader(points) {
  const priceEl = $("stockPrice");
  const changeEl = $("stockChange");
  if (!priceEl || !changeEl) return;
  if (points.length < 2) {
    priceEl.textContent = "-";
    changeEl.textContent = "";
    return;
  }
  const first = points[0].y;
  const last = points[points.length - 1].y;
  const diff = last - first;
  const rel = first ? (diff / first) * 100 : 0;
  const rangeName = { 21: "past month", 63: "past 3 months", 126: "past 6 months", 252: "past year", 0: "all time" }[state.chartRange ?? 252] || "period";
  priceEl.textContent = `$${last.toFixed(2)}`;
  changeEl.textContent = `${diff >= 0 ? "▲ +" : "▼ −"}$${Math.abs(diff).toFixed(2)} (${diff >= 0 ? "+" : "−"}${Math.abs(rel).toFixed(2)}%) ${rangeName}`;
  changeEl.className = `price-change ${diff >= 0 ? "up" : "down"}`;
}

function drawPriceChart(rows, ticker) {
  state.priceRows = rows;
  state.priceTicker = ticker;
  const range = state.chartRange ?? 252;
  const wrap = $("priceChart")?.closest(".chart-wrap") || document.querySelector(".chart-wrap");
  const allPoints = rows
    .map((row) => ({ x: row.date, y: number(row.close) }))
    .filter((point) => point.y !== null);
  const points = range > 0 ? allPoints.slice(-range) : allPoints;
  renderPriceHeader(points);
  const up = points.length < 2 || points[points.length - 1].y >= points[0].y;
  const lineColor = up ? UP_COLOR : DOWN_COLOR;

  if (priceChartInstance) {
    priceChartInstance.destroy();
    priceChartInstance = null;
  }

  let canvas = $("priceChart");
  if (points.length < 2) {
    wrap.innerHTML = `<div class="chart-empty">No price data found for ${ticker}</div>`;
    return;
  }
  if (!canvas) {
    wrap.innerHTML = `<canvas id="priceChart" role="img" aria-label="Price chart"></canvas>`;
    canvas = $("priceChart");
  }

  const ctx = canvas.getContext("2d");
  const gradient = ctx.createLinearGradient(0, 0, 0, 320);
  gradient.addColorStop(0, up ? "rgba(15, 169, 104, 0.16)" : "rgba(224, 73, 63, 0.16)");
  gradient.addColorStop(1, "rgba(255, 255, 255, 0)");
  const base = points[0].y;

  priceChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels: points.map((point) => point.x),
      datasets: [
        {
          data: points.map((point) => point.y),
          borderColor: lineColor,
          backgroundColor: gradient,
          borderWidth: 2,
          fill: true,
          tension: 0.15,
          pointRadius: 0,
          pointHoverRadius: 5,
          pointHoverBackgroundColor: lineColor,
          pointHoverBorderColor: "#ffffff",
          pointHoverBorderWidth: 2,
        },
        {
          // Dotted line at the starting price of the range, as on trading apps.
          data: points.map(() => base),
          borderColor: "#c4cad3",
          borderWidth: 1,
          borderDash: [2, 4],
          pointRadius: 0,
          pointHoverRadius: 0,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 250 },
      interaction: { intersect: false, mode: "index" },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "#111418",
          padding: 10,
          displayColors: false,
          titleFont: { size: 11, weight: "600" },
          bodyFont: { size: 13, weight: "700" },
          filter: (item) => item.datasetIndex === 0,
          callbacks: {
            label: (item) => {
              const v = Number(item.parsed.y);
              const ch = base ? ((v - base) / base) * 100 : 0;
              return `$${v.toFixed(2)}  (${ch >= 0 ? "+" : ""}${ch.toFixed(2)}%)`;
            },
          },
        },
      },
      scales: {
        x: { display: false },
        y: { display: false, grace: "6%" },
      },
    },
  });
}

function drawRiskGauge(score, label) {
  const host = $("riskGauge");
  if (!host) return;
  const clamped = Math.max(0, Math.min(10, number(score, 0)));
  const radius = 64;
  const circumference = Math.PI * radius; // half circle
  const fraction = clamped / 10;
  const color = riskColor(label);

  host.innerHTML = `
    <svg width="160" height="104" viewBox="0 0 160 104">
      <path class="gauge-track" d="M 16 96 A ${radius} ${radius} 0 0 1 144 96" />
      <path class="gauge-value" stroke="${color}"
            stroke-dasharray="${(fraction * circumference).toFixed(1)} ${circumference.toFixed(1)}"
            d="M 16 96 A ${radius} ${radius} 0 0 1 144 96" />
      <text x="80" y="78" class="gauge-center gauge-score" fill="${color}">${fmt(clamped, 1)}</text>
      <text x="80" y="94" class="gauge-center gauge-max">/ 10</text>
    </svg>
    <span class="gauge-caption">1 = low risk · 10 = high risk</span>
  `;
}

function criticCardFromFinal(finalOutput, activeType, executionMode = "baseline") {
  if (activeType === "chat" || activeType === "fallback") return null;
  if (!finalOutput || finalOutput.final_risk_score === undefined) return null;
  const drivers = finalOutput.main_risk_drivers || [];
  const offsets = finalOutput.risk_offsets || [];
  const evidence = [
    finalOutput.final_decision,
    finalOutput.disagreement_detected ? "Critic detected a material disagreement across agents." : "Critic did not detect a material disagreement across agents.",
    finalOutput.requires_human_review ? "Human review is required before using this verdict." : "No human-review flag was raised by the critic.",
    ...(finalOutput.freshness_warnings || []).map((item) => `Freshness: ${item}`),
    ...drivers.map((item) => `Risk driver: ${item}`),
    ...offsets.map((item) => `Offset: ${item}`),
  ].filter(Boolean);

  return {
    agent: "Critic / Orchestrator Agent",
    claim_type: criticName(finalOutput.critic_type) || (activeType === "debate" ? "DEBATE_SYNTHESIS" : "CRITIC_SYNTHESIS"),
    risk_score: finalOutput.final_risk_score,
    risk_label: finalOutput.final_risk_label,
    confidence: finalOutput.confidence,
    execution_mode: finalOutput.execution_mode || executionMode,
    attempts: finalOutput.attempts || 1,
    evidence,
    negative_signals: [],
  };
}

function renderAgentCards(outputs = [], finalOutput = null, activeType = "", executionMode = "baseline") {
  const grid = $("agentGrid");
  grid.textContent = "";
  const cards = [...(outputs || [])];
  const criticCard = criticCardFromFinal(finalOutput, activeType, executionMode);
  if (criticCard) cards.push(criticCard);

  if (!cards.length) {
    grid.innerHTML = `<div class="empty">Generate a full agent verdict to view specialist evidence for this ticker.</div>`;
    return;
  }

  cards.forEach((agent) => {
    const score = number(agent.risk_score ?? agent.macro_risk_score);
    const scoreText = score === null ? "Unavailable" : fmt(score, 2);
    const meterWidth = score === null ? 0 : Math.max(0, Math.min(100, score * 10));
    const style = agentStyle(agent.agent);
    const article = document.createElement("article");
    article.className = "agent-card";
    article.innerHTML = `
      <header>
        <div>
          <h4><span class="agent-icon" style="background:${style.color}">${style.tag}</span>${agent.agent || "Agent"}</h4>
          <p>${agent.claim_type || "Claim"}</p>
        </div>
        <span class="label-pill ${riskClass(agent.risk_label)}">${agent.risk_label || "-"}</span>
      </header>
      <div class="agent-score">${scoreText}</div>
      <div class="agent-meter"><span style="width:${meterWidth}%;background:${riskColor(agent.risk_label)}"></span></div>
      <p>Confidence: ${agent.confidence ?? "-"}</p>
      <ul class="evidence-list"></ul>
    `;
    const list = article.querySelector(".evidence-list");
    const execution = document.createElement("p");
    execution.className = "agent-execution-meta";
    const attempts = Number(agent.attempts || 1);
    execution.textContent = `${agent.execution_mode || "baseline"} mode · ${attempts} attempt${attempts === 1 ? "" : "s"}`;
    article.insertBefore(execution, list);

    const reliabilityNotes = [
      ...(agent.healing_actions || []).map((item) => `Healing: ${item}`),
      ...(agent.data_quality_warnings || []).map((item) => `Data quality: ${cleanEvidence(item)}`),
    ];
    reliabilityNotes.forEach((item) => {
      const note = document.createElement("p");
      note.className = "agent-reliability-note";
      note.textContent = item;
      article.insertBefore(note, list);
    });
    const evidenceItems = [
      ...(agent.evidence || []),
      ...(agent.negative_signals || []).map((item) => `Signal: ${item}`),
    ];
    evidenceItems.slice(0, 5).forEach((item) => {
      const li = document.createElement("li");
      li.textContent = item;
      list.appendChild(li);
    });
    grid.appendChild(article);
  });
}

function renderFeaturePriority(payload) {
  const host = $("prioritySummary");
  const badge = $("priorityFreshnessBadge");
  if (!host || !badge) return;
  host.textContent = "";

  if (!payload?.available) {
    badge.textContent = "Unavailable";
    badge.className = "status-pill risk-moderate";
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = payload?.message || "Run the feature-priority generator to populate this view.";
    host.appendChild(empty);
    return;
  }

  const freshness = payload.freshness || {};
  badge.textContent = freshness.status || "UNKNOWN";
  badge.className = `status-pill ${freshness.status === "RECENT" ? "risk-low" : "risk-moderate"}`;

  const summary = document.createElement("div");
  summary.className = "priority-metrics";
  [["Features", payload.feature_count ?? 0], ["High priority", payload.high_priority_count ?? 0], ["Stale/expired", freshness.stale_or_expired_count ?? 0], ["Missing", freshness.missing_value_count ?? 0]].forEach(([label, value]) => {
    const item = document.createElement("div");
    item.className = "priority-metric";
    const valueNode = document.createElement("strong");
    valueNode.textContent = String(value);
    const labelNode = document.createElement("span");
    labelNode.textContent = label;
    item.append(valueNode, labelNode);
    summary.appendChild(item);
  });
  host.appendChild(summary);

  const list = document.createElement("div");
  list.className = "priority-list";
  (payload.top_features || []).forEach((feature) => {
    const item = document.createElement("article");
    item.className = "priority-item";
    const heading = document.createElement("div");
    heading.className = "priority-item-head";
    const name = document.createElement("strong");
    name.textContent = feature.feature;
    const band = document.createElement("span");
    band.className = `label-pill ${feature.priority_band === "HIGH" || feature.priority_band === "CRITICAL" ? "risk-high" : "risk-moderate"}`;
    band.textContent = feature.priority_band || "-";
    heading.append(name, band);
    const detail = document.createElement("p");
    const age = feature.age_days === null || feature.age_days === undefined ? "age unavailable" : `${fmt(feature.age_days, 0)}d old`;
    detail.textContent = `${feature.source} · ${feature.freshness_status || "UNKNOWN"} · ${age} · value ${feature.value}`;
    const reason = document.createElement("small");
    reason.textContent = feature.reason || "Priority is based on configured financial impact and data quality.";
    item.append(heading, detail, reason);
    list.appendChild(item);
  });
  host.appendChild(list);
}

function modelStatusClass(status = "") {
  if (String(status).includes("active") || String(status).includes("configured")) return "risk-low";
  if (String(status).includes("fallback") || String(status).includes("rule")) return "risk-moderate";
  return "";
}

function renderModelRegistry(payload) {
  const registry = $("modelRegistry");
  const charts = $("trainingCharts");
  if (!registry || !charts) return;

  Object.values(trainingChartInstances).forEach((chart) => chart.destroy());
  Object.keys(trainingChartInstances).forEach((key) => delete trainingChartInstances[key]);

  registry.textContent = "";
  charts.textContent = "";

  const models = payload?.models || [];
  if (!models.length) {
    registry.innerHTML = `<div class="empty">No model registry data available.</div>`;
    return;
  }

  models.forEach((model) => {
    const card = document.createElement("article");
    card.className = "model-card";
    card.innerHTML = `
      <div>
        <strong>${model.agent}</strong>
        <p>${model.model}</p>
      </div>
      <span class="label-pill ${modelStatusClass(model.status)}">${model.status}</span>
      <dl>
        <div><dt>Backend</dt><dd>${model.backend || "-"}</dd></div>
        <div><dt>Claim</dt><dd>${model.claim_type || "-"}</dd></div>
        <div><dt>Training rows</dt><dd>${model.train_examples || 0}</dd></div>
      </dl>
      <p class="model-data">${model.data || ""}</p>
    `;
    registry.appendChild(card);
  });

  models
    .filter((model) => model.training?.available && (model.training.train_loss || []).length)
    .forEach((model, index) => {
      const chartCard = document.createElement("article");
      chartCard.className = "training-card";
      const canvasId = `trainingChart${index}`;
      const latest = model.training.train_loss.at(-1);
      const metrics = model.metrics || {};
      chartCard.innerHTML = `
        <div class="training-head">
          <div>
            <strong>${model.agent}</strong>
            <p>${model.model}</p>
          </div>
          <span class="status-pill">loss ${latest ? fmt(latest.loss, 3) : "-"}</span>
        </div>
        <div class="training-metrics">
          <span>Steps ${model.training.summary?.global_step || "-"}</span>
          <span>Epoch ${fmt(model.training.summary?.epoch, 2)}</span>
          <span>Accuracy ${metrics.eval_accuracy === undefined ? "-" : pct(Number(metrics.eval_accuracy) * 100, 1)}</span>
          <span>Macro F1 ${metrics.eval_macro_f1 === undefined ? "-" : fmt(metrics.eval_macro_f1, 3)}</span>
        </div>
        <div class="training-chart-wrap"><canvas id="${canvasId}" aria-label="${model.agent} training loss"></canvas></div>
      `;
      charts.appendChild(chartCard);

      const train = model.training.train_loss || [];
      const evalLoss = model.training.eval_loss || [];
      const evalByStep = new Map(evalLoss.map((point) => [point.step, point.loss]));
      const ctx = $(canvasId).getContext("2d");
      trainingChartInstances[canvasId] = new Chart(ctx, {
        type: "line",
        data: {
          labels: train.map((point) => point.step),
          datasets: [
            {
              label: "train loss",
              data: train.map((point) => point.loss),
              borderColor: index === 0 ? "#2563eb" : "#7c5cff",
              backgroundColor: "transparent",
              borderWidth: 2.5,
              tension: 0.25,
              pointRadius: 2,
            },
            {
              label: "eval loss",
              data: train.map((point) => evalByStep.get(point.step) ?? null),
              borderColor: "#e2910f",
              backgroundColor: "transparent",
              borderWidth: 2,
              borderDash: [5, 5],
              tension: 0.25,
              pointRadius: 3,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { boxWidth: 10, color: "#6b7686", font: { size: 11 } } },
            tooltip: { backgroundColor: "#141b2b", padding: 10 },
          },
          scales: {
            x: { title: { display: true, text: "step" }, grid: { display: false }, ticks: { color: "#97a1b0", font: { size: 10 } } },
            y: { title: { display: true, text: "loss" }, grid: { color: "#eef1f6" }, ticks: { color: "#97a1b0", font: { size: 10 } } },
          },
        },
      });
    });

  if (!charts.children.length) {
    charts.innerHTML = `<div class="empty">No local training loss history found for the currently configured models.</div>`;
  }
}

function renderPolicyTrail(finalOutput = {}) {
  const list = $("policyTrail");
  list.textContent = "";
  const policies = finalOutput.policy_evidence_trail || [];
  if (!policies.length) {
    list.innerHTML = `<div class="empty">No Policy A-H evidence available.</div>`;
    return;
  }

  policies.forEach((policy) => {
    const row = document.createElement("div");
    row.className = "policy-row";
    row.innerHTML = `
      <div class="policy-id">Policy ${policy.policy_id}</div>
      <div>
        <strong>${policy.policy_name}</strong>
        <p>${(policy.evidence || [])[0] || "No evidence captured."}</p>
      </div>
      <span class="label-pill">${policy.status}</span>
    `;
    list.appendChild(row);
  });
}

function renderContradictions(verdictPayload) {
  const list = $("contradictions");
  const debate = verdictPayload.debate || {};
  const final = verdictPayload.final_output || {};
  const contradictions = debate.contradictions || final.contradictions || [];
  const revisionRounds = debate.final_output?.revision_rounds ?? final.revision_rounds;
  list.textContent = "";

  if (!contradictions.length) {
    list.innerHTML = `<div class="empty">No contradiction records found for this ticker.</div>`;
  } else {
    contradictions.forEach((item) => {
      const row = document.createElement("div");
      row.className = "contradiction-row";
      row.innerHTML = `<strong>${item.type || "Contradiction"}</strong><p>${item.detail || ""}</p><p>Severity: ${item.severity || "-"}</p>`;
      list.appendChild(row);
    });
  }

  if (revisionRounds !== undefined) {
    const row = document.createElement("div");
    row.className = "monitor-row";
    row.innerHTML = `<strong>Revision rounds</strong><p>${revisionRounds}</p>`;
    list.appendChild(row);
  }
}

function renderMonitoring(records = []) {
  const list = $("monitoring");
  list.textContent = "";
  const latest = records.slice(-8).reverse();
  if (!latest.length) {
    list.innerHTML = `<div class="empty">No monitoring records found for this ticker.</div>`;
    return;
  }

  const groups = [];
  latest.forEach((record) => {
    const timestamp = record.timestamp || "Unknown time";
    const epoch = Date.parse(timestamp);
    let group = groups.find((item) => {
      if (!Number.isFinite(epoch) || !Number.isFinite(item.epoch)) return item.timestamp === timestamp;
      return Math.abs(item.epoch - epoch) <= 5 * 60 * 1000;
    });
    if (!group) {
      group = { timestamp, epoch, records: [] };
      groups.push(group);
    }
    group.records.push(record);
  });

  const runLabel = (runType = "run") => {
    const labels = {
      critic_verdict: "Critic verdict",
      debate_state_machine: "Debate state machine",
      compare_debate_state_machine: "Comparison debate",
    };
    return labels[runType] || runType.replaceAll("_", " ");
  };

  const formatTime = (value) => {
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return value;
    return date.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  };

  groups.slice(0, 4).forEach((group, index) => {
    const run = document.createElement("section");
    run.className = "monitor-run";

    const header = document.createElement("div");
    header.className = "monitor-run-head";
    header.innerHTML = `<div><span class="monitor-run-label">Run ${groups.length - index}</span><strong>${formatTime(group.timestamp)}</strong></div><span class="monitor-count">${group.records.length} event${group.records.length === 1 ? "" : "s"}</span>`;
    run.appendChild(header);

    group.records.forEach((record) => {
      const row = document.createElement("div");
      row.className = "monitor-event";

      const title = document.createElement("div");
      title.className = "monitor-event-title";
      const label = document.createElement("strong");
      label.textContent = runLabel(record.run_type);
      const risk = document.createElement("span");
      const riskLabel = String(record.final_risk_label || "-").toLowerCase();
      risk.className = `status-pill risk-${riskLabel}`;
      risk.textContent = String(record.final_risk_label || "-");
      title.append(label, risk);

      const details = document.createElement("p");
      details.textContent = `Score ${fmt(record.final_risk_score, 2)}  |  Confidence ${fmt(record.confidence, 2)}  |  ${record.contradiction_count ?? 0} contradiction${record.contradiction_count === 1 ? "" : "s"}`;
      row.append(title, details);
      run.appendChild(row);
    });
    list.appendChild(run);
  });
}

// Turn raw system messages (endpoint errors) into one plain sentence for the reader.
function cleanEvidence(item) {
  const text = String(item ?? "");
  if (/fallback reason|HTTP \d{3}|SERVICE_UNAVAILABLE|Remote LoRA/i.test(text)) {
    return "The Mistral market model was offline for this run, so the market score used the price-volatility rule instead.";
  }
  return text;
}

function cleanList(items) {
  return [...new Set((items || []).filter(Boolean).map(cleanEvidence))];
}

function renderDrivers(finalOutput) {
  const drivers = $("riskDrivers");
  drivers.textContent = "";
  cleanList(finalOutput.main_risk_drivers).slice(0, 4).forEach((item) => {
    const driver = document.createElement("div");
    driver.className = "driver";
    driver.textContent = item;
    drivers.appendChild(driver);
  });
}

function populateCompareOptions() {
  const datalist = $("compareOptions");
  if (!datalist) return;
  datalist.textContent = "";
  state.rows
    .slice()
    .sort((a, b) => String(a.ticker).localeCompare(String(b.ticker)))
    .forEach((row) => {
      const option = document.createElement("option");
      option.value = row.company && row.company !== row.ticker ? `${row.company} (${row.ticker})` : row.ticker;
      datalist.appendChild(option);
    });
}

function resolveCompareTicker(query) {
  const trimmed = String(query || "").trim();
  if (!trimmed) return null;

  const upper = trimmed.toUpperCase();
  const exactTicker = state.rows.find((row) => row.ticker === upper);
  if (exactTicker) return exactTicker.ticker;

  // "Company Name (TICKER)" picked from the datalist
  const parenMatch = trimmed.match(/\(([A-Za-z.\-]+)\)\s*$/);
  if (parenMatch) {
    const row = state.rows.find((r) => r.ticker === parenMatch[1].toUpperCase());
    if (row) return row.ticker;
  }

  const lower = trimmed.toLowerCase();
  const exactCompany = state.rows.find((row) => (row.company || "").toLowerCase() === lower);
  if (exactCompany) return exactCompany.ticker;

  const partial = state.rows.find((row) => (row.company || "").toLowerCase().includes(lower) || row.ticker.toLowerCase().includes(lower));
  return partial ? partial.ticker : null;
}

function compareInputLabel(row) {
  return row.company && row.company !== row.ticker ? `${row.company} (${row.ticker})` : row.ticker;
}

function compareSourceLabel(source) {
  if (source === "debate") return "Debate verdict";
  if (source === "critic") return "Generated critic verdict";
  return "Gold fallback baseline";
}

function renderCompare() {
  const container = $("compareGrid");
  if (!container) return;
  container.textContent = "";

  if (!state.comparePair || !state.comparePayload) {
    container.innerHTML = `<div class="empty">Type a second company and click "Compare".</div>`;
    return;
  }

  const summary = state.comparePayload.summary;
  if (summary) {
    const summaryCard = document.createElement("div");
    summaryCard.className = "compare-summary";
    summaryCard.innerHTML = `
      <strong>${summary.lower_risk_ticker} is lower risk</strong>
      <p>${summary.decision}</p>
      <p>${state.comparePayload.comparison_mode === "fresh_debate" ? "Compared after running fresh debate reviews for both companies." : "Compared from saved verdicts or Gold fallback data."}</p>
    `;
    container.appendChild(summaryCard);
  }

  (state.comparePayload.companies || []).forEach((companyResult) => {
      const row = companyResult.company || {};
      const card = document.createElement("div");
      card.className = "compare-card";
      card.innerHTML = `
        <strong>${row.ticker}</strong>
        <span class="label-pill ${riskClass(companyResult.label)}">${companyResult.label || "-"}</span>
        <p>${row.company && row.company !== row.ticker ? row.company : ""}</p>
        <p>${compareSourceLabel(companyResult.verdict_source)} score ${fmt(companyResult.score, 2)} | Confidence ${companyResult.confidence === null || companyResult.confidence === undefined ? "-" : fmt(companyResult.confidence, 2)}</p>
        <p>Gold baseline ${fmt(row.composite_risk, 2)} | Vol ${pct(row.ann_volatility_pct, 1)} | Drawdown ${pct(row.max_drawdown_pct, 1)}</p>
        <p>${companyResult.has_generated_verdict ? "Agent verdict available" : "Run a verdict for this ticker to compare specialist-agent output."}</p>
      `;
      container.appendChild(card);
    });
}

async function generateVerdict(row, mode = "critic", question = "") {
  if (state.generating) return;
  setGenerateBusy(true, mode);
  state.lastChatPayload = null;
  hideFeedbackPanel();
  const companyLabel = row.company && row.company !== row.ticker ? `${row.company} (${row.ticker})` : row.ticker;
  renderAdvisorAnswer({
    stance: mode === "debate" ? `Running debate for ${companyLabel}` : `Generating full verdict for ${companyLabel}`,
    className: "risk-moderate",
    body: "The backend is running the project agents, saving artifacts, and logging monitoring metadata.",
    bullets: ["The dashboard refreshes when the run completes."],
    drivers: [],
    offsets: [],
  });
  try {
    const generation = await postJson(api.generateVerdict, {
      ticker: row.ticker,
      company: row.company || row.ticker,
      sector: row.sector || "General",
      query: question,
      mode,
    });
    state.lastGeneration = { ticker: row.ticker, cached: Boolean(generation.cached), mode };
    if (state.siCache) delete state.siCache[row.ticker];  // the critic may have changed
    await loadCompanies();
    await selectTicker(row.ticker, question);
  } catch (error) {
    renderRunError(error);
  } finally {
    setGenerateBusy(false, mode);
  }
}

async function runChatQuestion(row, question = "") {
  if (state.generating) return;
  setGenerateBusy(true, "chat");
  const companyLabel = row.company && row.company !== row.ticker ? `${row.company} (${row.ticker})` : row.ticker;
  renderAdvisorAnswer({
    stance: `Routing question for ${companyLabel}`,
    className: "risk-moderate",
    body: "The chatbot is reading the question and selecting only the relevant project agent scope.",
    bullets: ["Financial questions run the Fundamental Agent only; investment verdict questions run the full critic flow."],
    drivers: [],
    offsets: [],
  });

  try {
    if (state.selectedTicker !== row.ticker) {
      await selectTicker(row.ticker, question);
    }

    const payload = await postJson(api.chat, {
      ticker: row.ticker,
      company: row.company || row.ticker,
      sector: row.sector || "General",
      query: question || `Can I invest in ${row.ticker}?`,
    });
    state.lastChatPayload = payload;
    const final = payload.final_output || {};
    const answer = payload.answer || buildInvestmentAnswer(payload.company || row, final, question, false);
    const currentRow = payload.company || row;
    const answerCompany = currentRow.company && currentRow.company !== currentRow.ticker ? `${currentRow.company} (${currentRow.ticker})` : currentRow.ticker;
    // Always say which company this verdict is for. Kept separate from the text so plain-text
    // views do not show raw markup; the answer card renders it in bold.
    if (answer.body && !String(answer.body).includes(currentRow.ticker)) {
      answer.companyPrefix = answerCompany;
    }
    if (answer.stance && !String(answer.stance).includes(currentRow.ticker)) answer.stance = `${answer.stance}: ${escapeHtml(currentRow.ticker)}`;
    const focusedPayload = {
      final_output: final,
      debate: null,
      active_verdict_type: "chat",
      fallback: false,
    };

    state.current = {
      ...(state.current || {}),
      company: currentRow,
      chat: payload,
      final_output: final,
      active_verdict_type: "chat",
      fallback: false,
    };

    $("selectedTitle").textContent = currentRow.company && currentRow.company !== currentRow.ticker
      ? `${currentRow.company} (${currentRow.ticker}) - ${currentRow.sector || "Unknown sector"}`
      : `${currentRow.ticker} - ${currentRow.sector || "Unknown sector"}`;
    $("compositeRisk").textContent = fmt(final.final_risk_score ?? currentRow.composite_risk, 2);
    $("riskLabel").textContent = final.final_risk_label ?? currentRow.risk_label ?? "-";
    $("riskLabel").className = riskClass(final.final_risk_label ?? currentRow.risk_label);
    $("confidence").textContent = final.confidence === null || final.confidence === undefined ? "-" : fmt(final.confidence, 2);
    $("reviewFlag").textContent = final.requires_human_review ? "Human review required" : "Focused chat";
    $("criticType").textContent = payload.intent?.label || criticName(final.critic_type) || "Focused chat";
    $("disagreementBadge").textContent = payload.intent?.id === "investment" ? "Full" : "Focused";
    $("disagreementBadge").className = `status-pill ${riskClass(final.final_risk_label)}`;
    $("finalDecision").textContent = final.final_decision || answer.body;
    $("jsonLink").hidden = true;
    $("pdfLink").hidden = true;

    renderDecisionHero(currentRow, final, focusedPayload, answer);
    renderAdvisorAnswer(answer);
    renderDrivers(final);
    renderAgentCards(payload.agent_outputs || [], final, "chat");
    renderWhyScore(currentRow, final, payload.agent_outputs || [], false, "chat");
    renderPolicyTrail(final);
    renderContradictions(focusedPayload);
    showFeedbackPanel();
  } catch (error) {
    renderRunError(error);
  } finally {
    setGenerateBusy(false, "chat");
  }
}

async function selectTicker(ticker, question = "") {
  if (ticker !== state.selectedTicker) $("selfImprovingPanel").hidden = true;  // comparison belongs to the previous company
  const previousTicker = state.selectedTicker;
  state.selectedTicker = ticker;
  updateTickerScore(previousTicker);
  updateTickerScore(ticker);
  state.lastChatPayload = null;
  hideFeedbackPanel();
  document.querySelectorAll(".ticker-item").forEach((item) => item.classList.toggle("active", item.dataset.ticker === ticker));

  const [verdictPayload, pricePayload, monitoringPayload, priorityPayload] = await Promise.all([
    fetchJson(api.verdict(ticker)),
    fetchJson(api.prices(ticker)),
    fetchJson(api.monitoring(ticker)),
    fetchJson(api.featurePriority(ticker)),
  ]);

  state.current = verdictPayload;
  state.featurePriority = priorityPayload;
  state.monitoring = monitoringPayload.records || [];
  const row = verdictPayload.company;
  const final = verdictPayload.final_output;
  const outputs = verdictPayload.active_verdict_type === "debate"
    ? verdictPayload.debate?.agent_outputs || verdictPayload.verdict?.agent_outputs || []
    : verdictPayload.verdict?.agent_outputs || verdictPayload.debate?.agent_outputs || [];
  const activeJsonUrl = verdictPayload.active_verdict_type === "debate" && verdictPayload.debate_url ? verdictPayload.debate_url : verdictPayload.json_url;
  const rec = buildInvestmentAnswer(row, final, question, verdictPayload.fallback);
  const priceRows = pricePayload.prices || [];
  const latestPriceDate = priceRows.length ? priceRows[priceRows.length - 1].date : null;

  $("selectedTitle").textContent = row.company && row.company !== row.ticker ? row.company : row.ticker;
  $("stockSub").textContent = `${row.ticker} · ${row.sector || "Unknown sector"}`;
  $("compositeRisk").textContent = fmt(final.final_risk_score ?? row.composite_risk, 2);
  $("riskLabel").textContent = final.final_risk_label ?? row.risk_label ?? "-";
  $("riskLabel").className = riskClass(final.final_risk_label ?? row.risk_label);
  $("volatility").textContent = pct(row.ann_volatility_pct, 1);
  $("drawdown").textContent = pct(row.max_drawdown_pct, 1);
  $("confidence").textContent = final.confidence === null || final.confidence === undefined ? "-" : fmt(final.confidence, 2);
  $("reviewFlag").textContent = verdictPayload.fallback ? "Gold fallback" : final.requires_human_review ? "Human review required" : "Auto verdict";
  $("asOfDate").textContent = `Last close · ${latestPriceDate || row.as_of_date || "-"}`;
  $("criticType").textContent = criticName(final.critic_type) || (verdictPayload.active_verdict_type === "debate" ? "Debate review output" : "critic");
  $("disagreementBadge").textContent = verdictPayload.fallback ? "Fallback" : final.disagreement_detected ? "Disagreement" : "Aligned";
  $("disagreementBadge").className = `status-pill ${verdictPayload.fallback || final.disagreement_detected ? "risk-moderate" : "risk-low"}`;
  $("finalDecision").textContent = final.final_decision || rec.body;
  $("jsonLink").hidden = !activeJsonUrl;
  $("pdfLink").hidden = !verdictPayload.pdf_url;
  $("jsonLink").href = activeJsonUrl || "#";
  $("pdfLink").href = verdictPayload.pdf_url || "#";
  $("priceSubtitle").textContent = `Daily close · ${pricePayload.count || 0} trading days of history`;
  $("generateVerdictButton").hidden = !verdictPayload.fallback;
  $("runDebateButton").hidden = false;

  renderDecisionHero(row, final, verdictPayload, rec);
  renderAdvisorAnswer(rec);
  renderDrivers(final);
  drawPriceChart(priceRows, ticker);
  const executionMode = (verdictPayload.active_verdict_type === "debate" ? verdictPayload.debate : verdictPayload.verdict)?.execution_mode || "baseline";
  renderAgentCards(outputs, final, verdictPayload.active_verdict_type, executionMode);
  renderWhyScore(row, final, outputs, verdictPayload.fallback, verdictPayload.active_verdict_type);
  renderFeaturePriority(priorityPayload);
  renderPolicyTrail(final);
  renderContradictions(verdictPayload);
  renderMonitoring(state.monitoring);

  const compareInputA = $("compareInputA");
  if (compareInputA && document.activeElement !== compareInputA) {
    compareInputA.value = compareInputLabel(row);
  }
  renderCompare();
  refreshLearnedTile(ticker, row, question, verdictPayload.fallback);
}

// Runs the four agents + both critics for the selected company (4-7 s). This also saves
// the critic verdict, so a company that only had the Gold-table score gets a real critic
// score, and the top card shows how far the self-improving critic moves it.
async function fetchCompare(row) {
  state.siCache = state.siCache || {};
  if (!state.siCache[row.ticker]) {
    state.siCache[row.ticker] = postJson(api.selfImprovingCompare, {
      ticker: row.ticker,
      company: row.company || row.ticker,
      sector: row.sector || "General",
    }).catch((error) => {
      delete state.siCache[row.ticker];
      throw error;
    });
  }
  return state.siCache[row.ticker];
}

async function refreshLearnedTile(ticker, row, question, wasFallback) {
  const tile = $("heroLearned");
  const note = $("heroLearnedDelta");
  tile.textContent = "…";
  note.textContent = wasFallback ? "Running agents and critic…" : "Comparing…";
  if (wasFallback) $("artifactStatus").textContent = "Running the four agents and the critic for this company…";
  try {
    const payload = await fetchCompare(row);
    if (state.selectedTicker !== ticker) return;
    state.autoCriticDone = state.autoCriticDone || new Set();
    if (!state.autoCriticDone.has(ticker)) {
      // Reload once: the compare run just saved a fresh critic verdict, so the hero,
      // final verdict and agent scorecards show the same run as this panel.
      state.autoCriticDone.add(ticker);
      await selectTicker(ticker, question);
      return;
    }
    // Measure the change against the verdict shown on this card (critic or debate).
    const shown = state.current?.final_output || {};
    const curScore = number(shown.final_risk_score) ?? number(payload.current?.final_risk_score);
    const curLabel = shown.final_risk_label || payload.current?.final_risk_label;
    const learned = payload.self_improving || {};
    const delta = number(learned.final_risk_score) !== null && curScore !== null ? learned.final_risk_score - curScore : null;
    if (delta !== null) {
      state.siScores = state.siScores || {};
      state.siScores[ticker] = {
        raw: curScore, raw_label: curLabel, learned: learned.final_risk_score, learned_label: learned.final_risk_label, delta,
        source: payload.cached_verdict ? "live-cached" : "live", as_of: new Date().toISOString(),
      };
      updateTickerScore(ticker);
    }
    const pill = (label) => `<em class="hero-learned-label ${riskClass(label)}">${escapeHtml(label || "-")}</em>`;
    const dir = delta === null || Math.abs(delta) < 0.005 ? "flat" : delta < 0 ? "down" : "up";
    tile.innerHTML = `
      <span class="hero-learned-row"><small>Old rule</small>${fmt(curScore, 2)}${pill(curLabel)}</span>
      <span class="hero-learned-row"><small>Learned rule</small>${fmt(learned.final_risk_score, 2)}${pill(learned.final_risk_label)}</span>`;
    note.innerHTML = delta === null ? "" : `<b class="hero-delta ${dir}">${dir === "down" ? "▼" : dir === "up" ? "▲" : "="} ${delta >= 0 ? "+" : ""}${fmt(delta, 2)}</b> ${
      curLabel && curLabel !== learned.final_risk_label ? `label ${escapeHtml(curLabel)} → ${escapeHtml(learned.final_risk_label)}` : "same label"}`;
  } catch (error) {
    if (state.selectedTicker !== ticker) return;
    tile.textContent = "-";
    note.textContent = "Unavailable: " + error.message.slice(0, 80);
  }
}

function reportTitle(filename) {
  return filename
    .replace(/\.png$/, "")
    .replace(/^\d+_/, "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function renderReportTabs() {
  const tabs = $("reportTabs");
  tabs.textContent = "";
  REPORT_CATEGORIES.forEach((category) => {
    const button = document.createElement("button");
    button.className = `report-tab ${category.id === state.reportCategory ? "active" : ""}`;
    button.type = "button";
    button.textContent = category.label;
    button.addEventListener("click", () => {
      state.reportCategory = category.id;
      renderReportTabs();
      renderReportGrid();
    });
    tabs.appendChild(button);
  });
}

function renderReportGrid() {
  const grid = $("reportGrid");
  grid.textContent = "";
  const category = REPORT_CATEGORIES.find((item) => item.id === state.reportCategory) || REPORT_CATEGORIES[0];
  category.files.forEach((filename) => {
    const figure = document.createElement("figure");
    figure.className = "report-card";
    const src = `/data/reports/${filename}`;
    figure.innerHTML = `<img src="${src}" alt="${reportTitle(filename)}" loading="lazy"><figcaption>${reportTitle(filename)}</figcaption>`;
    figure.addEventListener("click", () => openLightbox(src, reportTitle(filename)));
    grid.appendChild(figure);
  });
}

function openLightbox(src, alt) {
  $("lightboxImage").src = src;
  $("lightboxImage").alt = alt;
  $("lightbox").hidden = false;
}

function closeLightbox() {
  $("lightbox").hidden = true;
  $("lightboxImage").src = "";
}

async function loadCompanies() {
  const payload = await fetchJson(api.companies);
  state.rows = payload.companies || [];
  renderCounts();
  applyFilters();
  populateCompareOptions();
  loadSelfImprovingScores();
}

async function boot() {
  try {
    renderReportTabs();
    renderReportGrid();
    const [modelPayload] = await Promise.all([
      fetchJson(api.modelTraining).catch((error) => ({ models: [], notes: [error.message] })),
      loadCompanies(),
    ]);
    state.modelTraining = modelPayload;
    renderModelRegistry(modelPayload);
    const first = state.filteredRows[0] || state.rows[0];
    await selectTicker(first.ticker);
  } catch (error) {
    document.body.innerHTML = `<main class="workspace"><div class="panel"><h2>Unable to load app data</h2><p>${error.message}</p></div></main>`;
  }
}

$("lightboxClose").addEventListener("click", closeLightbox);
$("lightbox").addEventListener("click", (event) => {
  if (event.target.id === "lightbox") closeLightbox();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeLightbox();
});

document.addEventListener("click", (event) => {
  const button = event.target.closest(".segmented button");
  if (!button) return;
  document.querySelectorAll(".segmented button").forEach((item) => item.classList.remove("active"));
  button.classList.add("active");
  state.activeFilter = button.dataset.filter;
  applyFilters();
});

$("searchInput").addEventListener("input", applyFilters);

$("feedbackGoodButton").addEventListener("click", () => submitChatFeedback("good"));
$("feedbackReviewButton").addEventListener("click", () => submitChatFeedback("needs_review"));

function screeningDirection(question) {
  const q = normalizeText(question);
  const screening = /\b(which|what|list|top|best|safest|safe|lowest|highest|riskiest|most|least|any|some|companies|stocks)\b/.test(q)
    || /\b(low|high|moderate|less|more|no)\s+risk\b/.test(q) || /\brisk\w*\s+(company|companies|stock|stocks)\b/.test(q);
  if (!screening) return null;
  if (/\b(high|higher|highest|riskiest|risky|most risk|more risk|volatile|avoid)\b/.test(q) && !/\b(low|lower|lowest|least|safe|safest)\b/.test(q)) return "high";
  if (/\bmoderate\b/.test(q)) return "moderate";
  if (/\b(low|lower|lowest|least|safe|safest|stable|now|today|best|which)\b/.test(q)) return "low";
  return "both";
}

function renderScreeningAnswer(question, direction) {
  const rows = state.rows.filter((r) => number(r.composite_risk_num ?? r.composite_risk) !== null);
  const byRisk = [...rows].sort((a, b) => number(a.composite_risk_num ?? a.composite_risk) - number(b.composite_risk_num ?? b.composite_risk));
  // Rank within the universe (30/40/30 by percentile), not the fixed 3.5/6.0 Gold labels,
  // which put almost every company in MODERATE.
  const rankOf = new Map(byRisk.map((r, i) => [r.ticker, (i + 0.5) / byRisk.length]));
  const relLabel = (q) => (q <= 0.3 ? "LOW" : q <= 0.7 ? "MODERATE" : "HIGH");
  const line = (r) => {
    const q = rankOf.get(r.ticker);
    return `${r.ticker} · ${r.company || r.ticker} (${r.sector || "Unknown"}): risk ${fmt(number(r.composite_risk_num ?? r.composite_risk), 2)}/10, rank ${Math.round(q * byRisk.length + 0.5)} of ${byRisk.length} from safest (${relLabel(q)}), volatility ${fmt(number(r.ann_volatility_pct_num ?? r.ann_volatility_pct), 1)}%`;
  };
  const asOf = rows.map((r) => r.as_of_date).filter(Boolean).sort().pop() || "latest Gold build";
  const pick = {
    low: { title: "Lowest-risk companies right now", list: byRisk.slice(0, 10), cls: "risk-low" },
    high: { title: "Highest-risk companies right now", list: [...byRisk].reverse().slice(0, 10), cls: "risk-high" },
    moderate: { title: "Moderate-risk companies (middle of the ranking)", list: byRisk.slice(Math.floor(byRisk.length / 2) - 5, Math.floor(byRisk.length / 2) + 5), cls: "risk-moderate" },
  };
  let bullets;
  let title;
  let cls;
  if (direction === "both") {
    title = "Lowest and highest risk companies";
    cls = "risk-moderate";
    bullets = [...byRisk.slice(0, 5).map((r) => `Lowest: ${line(r)}`), ...[...byRisk].reverse().slice(0, 5).map((r) => `Highest: ${line(r)}`)];
  } else {
    ({ title, list: bullets, cls } = pick[direction]);
    bullets = bullets.map(line);
  }
  hideFeedbackPanel();
  renderAdvisorAnswer({
    stance: title,
    className: cls,
    body: `Your question does not name a company, so this ranks all ${rows.length} companies by the composite risk score in the Gold table (as of ${escapeHtml(asOf)}). Labels are relative: lowest 30% LOW, middle 40% MODERATE, top 30% HIGH. `
      + `Risk is not the same as a recommendation: lower risk means lower expected volatility and drawdown, not higher returns. `
      + `Ask about one of these by name or ticker (for example "Can I invest in ${escapeHtml(byRisk[0]?.ticker || "KO")}?") for the full four-agent verdict.`,
    bullets,
    drivers: [],
    offsets: [],
  });
}

$("askForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("askInput").value.trim();
  const row = resolveActionRowFromQuestion(question);
  if (!row) {
    const direction = screeningDirection(question);
    if (direction) renderScreeningAnswer(question, direction);
    else renderCompanyNotFound(question);
    return;
  }
  await runChatQuestion(row, question || `Can I invest in ${row.ticker}?`);
});

$("generateVerdictButton").addEventListener("click", async () => {
  const question = $("askInput").value.trim();
  const row = resolveActionRowFromQuestion(question);
  if (!row) {
    renderCompanyNotFound(question);
    return;
  }
  await generateVerdict(row, "critic", question);
});

$("runDebateButton").addEventListener("click", async () => {
  const question = $("askInput").value.trim();
  const row = resolveActionRowFromQuestion(question);
  if (!row) {
    renderCompanyNotFound(question);
    return;
  }
  await generateVerdict(row, "debate", question);
});

// ─── Self-improving comparison ─────────────────────────────────────────

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

// What actually happened, on the critic's own 1-10 scale: score = 1 + 9 x realized
// percentile (agents/orchestrator/critic_rule.py), so it reads directly against both critics.
function siRealizedCell(label, realizedPct) {
  const q = number(realizedPct);
  if (q === null) return siLabelPill(label);
  return `${fmt(1 + 9 * q, 2)} ${siLabelPill(label)} <small>riskier than ${pct(q * 100, 0)} of companies</small>`;
}

function siLabelPill(label) {
  return `<span class="label-pill ${riskClass(label)}">${escapeHtml(label || "-")}</span>`;
}

function siMetricRow(name, block, metric, lowerIsBetter = false) {
  if (!block) return "";
  const base = block.baseline?.[metric];
  const learned = block.learned?.[metric];
  const ci = block.delta_ci95?.[metric];
  const delta = number(learned) !== null && number(base) !== null ? learned - base : null;
  const sign = ci ? (ci[0] > 0 ? 1 : ci[1] < 0 ? -1 : 0) : 0;
  const better = !ci ? "" : sign === 0 ? "no clear difference" : (lowerIsBetter ? sign < 0 : sign > 0) ? "▲ better" : "▼ worse";
  return `<tr><td>${name}</td><td>${fmt(base, 3)}</td><td>${fmt(learned, 3)}</td><td>${delta === null ? "-" : (delta >= 0 ? "+" : "") + fmt(delta, 3)} ${better}</td><td>${ci ? `[${fmt(ci[0], 3)}, ${fmt(ci[1], 3)}]` : "-"}</td></tr>`;
}

function renderSelfImproving(payload) {
  const panel = $("selfImprovingPanel");
  panel.hidden = false;
  const current = payload.current || {};
  const learned = payload.self_improving || {};
  const policy = payload.policy || {};
  const gate = policy.gate || {};
  const who = payload.company_label || payload.ticker || "";
  $("selfImprovingSubtitle").textContent = `${who}: the same four agent outputs, combined by the current critic and by the policy learned from realized outcomes`;
  const badge = $("selfImprovingBadge");
  badge.textContent = `${policy.version || "?"} · ${policy.status === "active" ? "approved" : "candidate, not yet approved"}`;
  badge.className = `status-pill ${policy.status === "active" ? "risk-low" : "risk-moderate"}`;

  // The policy reads the market signal it was learned on: the Mistral card score
  // (mistral_card) or the volatility-rule score (volatility_percentile, policy v1).
  const marketInputNote = (c) => {
    const note = (text) => `<br><small style="opacity:.7">${text}</small>`;
    if (c.input === "mistral_card") return note("Mistral 7B score, same as its agent card");
    if (c.input === "volatility_percentile_fallback") return note("Mistral unavailable: volatility-rule score used instead");
    if (c.input === "volatility_percentile" && c.shown_score != null && c.raw_score != null
        && Math.abs(number(c.shown_score, 0) - number(c.raw_score, 0)) >= 0.01) {
      return note(`volatility-rule score, the signal it was learned on (agent card shows ${fmt(c.shown_score, 2)})`);
    }
    if (c.input === "unavailable") return note("no market score for this company");
    return "";
  };
  const reasons = (items, none) => (items && items.length
    ? `<ul>${items.slice(0, 4).map((r) => `<li>${escapeHtml(r)}</li>`).join("")}</ul>`
    : `<ul><li>${none}</li></ul>`);
  const contributions = learned.contributions || [];
  const top = contributions.reduce((a, c) => (number(c.effective_weight, 0) > number(a?.effective_weight, -1) ? c : a), null);
  const rows = contributions.map((c) => {
    const w = number(c.effective_weight, 0);
    const b = number(c.baseline_weight, 0);
    return `<tr>
      <td>${escapeHtml(c.agent)}${marketInputNote(c)}</td>
      <td>${c.raw_score === null ? "—" : fmt(c.raw_score, 2)}</td>
      <td>${c.calibrated_percentile === null ? "—" : `${pct(c.calibrated_percentile * 100, 0)} of companies`}</td>
      <td>${pct(b * 100, 0)}<span class="si-bar baseline" style="width:${Math.round(b * 60)}px"></span></td>
      <td>${pct(w * 100, 0)}<span class="si-bar" style="width:${Math.round(w * 60)}px"></span></td>
    </tr>`;
  }).join("");

  // Where the self-improving result sits among all companies (30/40/30 bands).
  const q = Math.max(0, Math.min(1, number(learned.quantile, 0)));
  const riskBar = `<div class="si-riskbar">
      <div class="si-riskbar-track">
        <span class="zone low">LOW · bottom 30%</span><span class="zone moderate">MODERATE · middle 40%</span><span class="zone high">HIGH · top 30%</span>
        <span class="si-riskbar-marker" style="left:${(q * 100).toFixed(1)}%"><b>${escapeHtml(payload.ticker || "")} ${pct(q * 100, 0)}</b></span>
      </div>
      <p>Expected to be riskier than <strong>${pct(q * 100, 0)}</strong> of companies over the next 60 trading days, so the label is <strong>${escapeHtml(learned.final_risk_label || "-")}</strong>.</p>
    </div>`;

  const val = policy.validation;
  const test = policy.test_report;
  const plainEvidence = (m) => (m ? `ranks risk more accurately (${fmt(m.learned?.spearman, 2)} vs ${fmt(m.baseline?.spearman, 2)}, where 1 = perfect order)
      and gets the LOW / MODERATE / HIGH label right ${pct(number(m.learned?.accuracy, 0) * 100, 0)} vs ${pct(number(m.baseline?.accuracy, 0) * 100, 0)} of the time` : "");
  const canApprove = policy.status !== "active" && gate.passed;
  $("selfImprovingBody").innerHTML = `
    <div class="si-summary">
      <p>All four agents scored this company. The two critics combine the <strong>same four scores</strong> in different ways:</p>
      <ul>
        <li><strong>Old rule (current critic):</strong> each agent weighted by how accurate it was on past data (Bates–Granger) → <strong>${fmt(current.final_risk_score, 2)}</strong> ${siLabelPill(current.final_risk_label)}</li>
        <li><strong>Learned rule (self-improving critic):</strong> weights learned from what really happened to past stock prices → <strong>${fmt(learned.final_risk_score, 2)}</strong> ${siLabelPill(learned.final_risk_label)}</li>
      </ul>
      ${top ? `<p class="si-why">Why they differ: in past data, the <strong>${escapeHtml(top.agent)}</strong> was the agent whose scores matched real outcomes, so the learned rule gives it <strong>${pct(number(top.effective_weight, 0) * 100, 0)}</strong> of the weight (the old rule gives it ${pct(number(top.baseline_weight, 0) * 100, 0)}).
        Our outcome is future price swings and drops, and past price behaviour is the best known predictor of that. The other agents still explain <em>why</em> a company is risky and can trigger human review.</p>` : ""}
    </div>
    ${riskBar}
    <div class="si-columns">
      <div class="si-card">
        <h4>Old rule · current critic</h4>
        <div class="si-score"><strong>${fmt(current.final_risk_score, 2)}</strong>${siLabelPill(current.final_risk_label)}
          <span class="status-pill">${current.requires_human_review ? "Asks a human" : "No human needed"}</span></div>
        <ul><li>One fixed weight per agent, set by its past accuracy (Bates &amp; Granger 1969): ${escapeHtml(Object.entries(current.weights || {}).map(([k, v]) => `${k.replace(" Agent", "").replace("Market + Volatility", "Market")} ${Math.round(v * 100)}%`).join(", "))}</li><li>Label by rank among all companies: bottom 30% LOW, middle 40% MODERATE, top 30% HIGH (Fama &amp; French 1993)</li></ul>
        ${current.requires_human_review ? "<p class=\"si-sub\">Why it asks a human:</p>" : ""}${reasons(current.review_reasons, "Nothing unusual")}
      </div>
      <div class="si-card learned">
        <h4>Learned rule · self-improving critic</h4>
        <div class="si-score"><strong>${fmt(learned.final_risk_score, 2)}</strong>${siLabelPill(learned.final_risk_label)}
          <span class="status-pill">${learned.requires_human_review ? "Asks a human" : "No human needed"}</span></div>
        <ul><li>Weights learned from real 60-day outcomes (price swings + drops)</li><li>Label by rank among all companies: bottom 30% LOW, middle 40% MODERATE, top 30% HIGH</li></ul>
        ${learned.requires_human_review ? "<p class=\"si-sub\">Why it asks a human:</p>" : ""}${reasons(learned.review_reasons, "It asks a human only for score ranges where it was often wrong in the past; this is not one of them")}
      </div>
    </div>
    <div class="si-table-wrap"><table class="si-table">
      <thead><tr><th>Agent</th><th>Agent's score (1–10)</th><th>In the past, riskier than</th><th>Old rule: how much it counts</th><th>Learned rule: how much it counts</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
    <div class="si-evidence">
      <p><strong>Is the learned rule better?</strong> Tested on companies it never learned from, it ${plainEvidence(test || val)}.
        It was also re-tested on 6 later dates (April–July 2026) and won on every one (docs, section 27.9).
        These figures compare it with the earlier hand-weighted rule (35/25/15/25, cut-offs 3.5/6.0) that was in use when it was approved; the comparison with today's old rule is in docs section 27.14.</p>
      <details class="si-details"><summary>Show the detailed evidence</summary>
        <p>Learned from ${escapeHtml(policy.n_train_rows)} company-dates (${escapeHtml((policy.learn_dates || []).join(", "))}). Safety check before approval: <strong>${gate.passed ? "passed" : "not passed"}</strong> (${escapeHtml((gate.reasons || []).join("; "))}).
          Spearman ρ = how well the risk order matches reality (1 = perfect). Rank error = how many percentile points off, on average (lower is better). Macro-F1 = label quality across LOW, MODERATE and HIGH (1 = perfect). The range is a 95% bootstrap interval of the difference.</p>
        <div class="si-table-wrap"><table class="si-table">
          <thead><tr><th>Validation companies (used for the safety check)</th><th>Hand rule (at approval)</th><th>Learned rule</th><th>Difference</th><th>95% range</th></tr></thead>
          <tbody>${siMetricRow("Spearman ρ", val, "spearman")}${siMetricRow("Rank error (pts)", val, "rank_mae_pts", true)}${siMetricRow("Label macro-F1", val, "macro_f1")}</tbody>
        </table></div>
        ${test ? `<div class="si-table-wrap"><table class="si-table">
          <thead><tr><th>Test companies (${escapeHtml(policy.test_report_note || "")})</th><th>Hand rule (at approval)</th><th>Learned rule</th><th>Difference</th><th>95% range</th></tr></thead>
          <tbody>${siMetricRow("Spearman ρ", test, "spearman")}${siMetricRow("Rank error (pts)", test, "rank_mae_pts", true)}${siMetricRow("Label macro-F1", test, "macro_f1")}</tbody>
        </table></div>` : ""}
      </details>
      ${canApprove ? `<button id="selfImprovingApprove" class="secondary-action si-approve" type="button">Approve ${escapeHtml(policy.version)} as the active policy</button>` : ""}
    </div>`;
  const approve = $("selfImprovingApprove");
  if (approve) {
    approve.addEventListener("click", async () => {
      if (!window.confirm(`Approve ${policy.version}? The self-improving view will use it as the active policy.`)) return;
      approve.disabled = true;
      try {
        await postJson(api.selfImprovingPromote, { confirm: true });
        state.siCache = {};  // results were computed with the old policy
        await runSelfImproving();
      } catch (error) {
        approve.disabled = false;
        renderRunError(error);
      }
    });
  }
  panel.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function runSelfImproving() {
  // Use the company named in the question box, otherwise the company selected in the sidebar.
  const question = $("askInput").value.trim();
  const row = (question && findCompanyFromQuestion(question)) || state.rows.find((r) => r.ticker === state.selectedTicker);
  if (!row) {
    renderCompanyNotFound(question);
    return;
  }
  const button = $("selfImprovingButton");
  button.disabled = true;
  button.textContent = "Comparing…";
  try {
    const payload = await fetchCompare(row);
    renderSelfImproving({ ...payload, company_label: row.company && row.company !== row.ticker ? `${row.company} (${row.ticker})` : row.ticker });
  } catch (error) {
    $("selfImprovingPanel").hidden = false;
    $("selfImprovingBadge").textContent = "unavailable";
    $("selfImprovingBody").innerHTML = `<p class="si-evidence">${escapeHtml(error.message)}</p>`;
  } finally {
    button.disabled = false;
    button.textContent = "Why this score?";
  }
}

$("selfImprovingButton").addEventListener("click", runSelfImproving);

function siBarPair(name, current, learned, { max = 1, digits = 3, lowerIsBetter = false, asPct = false, ci = null } = {}) {
  const show = (v) => (v === null || v === undefined ? "-" : asPct ? pct(v * 100, 1) : fmt(v, digits));
  const width = (v) => `${Math.max(0, Math.min(100, (number(v, 0) / max) * 100))}%`;
  const delta = number(learned) !== null && number(current) !== null ? learned - current : null;
  // With a bootstrap CI, call it better/worse only when the CI excludes 0.
  const sign = ci ? (ci[0] > 0 ? 1 : ci[1] < 0 ? -1 : 0) : delta === null ? 0 : Math.sign(delta);
  const better = !ci ? "" : sign === 0 ? "no clear difference" : (lowerIsBetter ? sign < 0 : sign > 0) ? "better" : "worse";
  return `<div class="si-metric">
    <div class="si-metric-name">${escapeHtml(name)}${lowerIsBetter ? " <span>(lower is better)</span>" : ""}</div>
    <div class="si-metric-row"><span class="si-metric-who">Current</span><span class="si-track"><span class="si-fill baseline" style="width:${width(current)}"></span></span><span class="si-metric-val">${show(current)}</span></div>
    <div class="si-metric-row"><span class="si-metric-who">Self-improving</span><span class="si-track"><span class="si-fill" style="width:${width(learned)}"></span></span><span class="si-metric-val">${show(learned)}${better ? ` <em class="${better.replace(/ /g, "-")}">${better}</em>` : ""}</span></div>
  </div>`;
}

function renderSelfImprovingOverview(data, split, onlyChanged = true) {
  const panel = $("selfImprovingPanel");
  panel.hidden = false;
  const policy = data.policy || {};
  $("selfImprovingBadge").textContent = `${policy.version || "?"} · ${policy.status === "active" ? "approved" : "candidate, not yet approved"}`;
  $("selfImprovingBadge").className = `status-pill ${policy.status === "active" ? "risk-low" : "risk-moderate"}`;
  $("selfImprovingSubtitle").textContent = "Every held-out company: the current critic vs the self-improving critic, checked against what actually happened over the next 60 trading days";
  const metrics = split === "test" ? policy.test_report : policy.validation;
  const t = data.tally || {};
  const changed = (data.companies || []).filter((c) => !onlyChanged || c.label_changed);
  const verdict = (ok) => (ok ? `<span class="si-ok">✓</span>` : `<span class="si-miss">✗</span>`);
  const rows = changed.map((c) => {
    const curOk = c.current_label === c.realized_label;
    const newOk = c.learned_label === c.realized_label;
    return `<tr class="${c.label_changed ? "" : "si-same"}">
      <td>${escapeHtml(c.ticker)}${split === "val" ? ` <small>${escapeHtml(c.as_of)}</small>` : ""}</td>
      <td>${fmt(c.current_score, 2)} ${siLabelPill(c.current_label)} ${verdict(curOk)}</td>
      <td>${fmt(c.learned_score, 2)} ${siLabelPill(c.learned_label)} ${verdict(newOk)}${c.learned_review ? ` <span class="status-pill">review</span>` : ""}</td>
      <td>${siRealizedCell(c.realized_label, c.realized_pct)}</td>
    </tr>`;
  }).join("");
  const scopeLabel = split === "test"
    ? `${data.n} test companies at ${escapeHtml(data.as_of)} (never used for learning or the gate)`
    : `${data.n} validation company-dates (used for the gate)`;

  $("selfImprovingBody").innerHTML = `
    <div class="si-toggle">
      <button type="button" data-split="test" class="${split === "test" ? "active" : ""}">Test companies</button>
      <button type="button" data-split="val" class="${split === "val" ? "active" : ""}">Validation companies</button>
      <label><input type="checkbox" id="siOnlyChanged" ${onlyChanged ? "checked" : ""}> only companies whose label changed</label>
    </div>
    <p class="si-evidence">${scopeLabel}.</p>
    <div class="si-tiles">
      <div class="si-tile"><span>Label accuracy</span><strong>${pct(data.current_accuracy * 100, 1)} → ${pct(data.learned_accuracy * 100, 1)}</strong><small>current → self-improving</small></div>
      <div class="si-tile"><span>Labels changed</span><strong>${data.label_changed} of ${data.n}</strong><small>${split === "test" ? "companies" : "company-dates"} where the two critics disagree</small></div>
      <div class="si-tile"><span>When they disagree, who was right?</span><strong>${t.only_learned_right ?? 0} vs ${t.only_current_right ?? 0}</strong><small>self-improving vs current; both wrong on ${t.both_wrong ?? 0} overall</small></div>
    </div>
    <div class="si-metrics">
      ${siBarPair("Spearman ρ vs realized risk", metrics?.baseline?.spearman, metrics?.learned?.spearman, { ci: metrics?.delta_ci95?.spearman })}
      ${siBarPair("Label macro-F1", metrics?.baseline?.macro_f1, metrics?.learned?.macro_f1, { ci: metrics?.delta_ci95?.macro_f1 })}
      ${siBarPair("Label accuracy", metrics?.baseline?.accuracy, metrics?.learned?.accuracy, { asPct: true })}
      ${siBarPair("Rank error (percentile pts)", metrics?.baseline?.rank_mae_pts, metrics?.learned?.rank_mae_pts, { max: 30, digits: 1, lowerIsBetter: true, ci: metrics?.delta_ci95?.rank_mae_pts })}
    </div>
    <div class="si-table-wrap"><table class="si-table si-overview">
      <thead><tr><th>Company</th><th>Current critic</th><th>Self-improving critic</th><th>What actually happened</th></tr></thead>
      <tbody>${rows || `<tr><td colspan="4">No companies.</td></tr>`}</tbody>
    </table></div>
    <p class="si-evidence">"better"/"worse" shown only when the 95% bootstrap CI of the difference excludes 0 (none for accuracy). ✓ = label matched the realized 60-day volatility + drawdown percentile (30/40/30). What actually happened is shown on the same 1–10 scale: score = 1 + 9 × percentile. Current critic: Bates–Granger weights, labels 30/40/30, applied the same way to every date. Self-improving: learned weights ${escapeHtml(Object.entries(policy.weights || {}).map(([k, v]) => `${k} ${Math.round(v * 100)}%`).join(", "))}.</p>`;

  panel.querySelectorAll(".si-toggle button").forEach((b) => b.addEventListener("click", () => runSelfImprovingOverview(b.dataset.split, $("siOnlyChanged").checked)));
  $("siOnlyChanged").addEventListener("change", (e) => renderSelfImprovingOverview(data, split, e.target.checked));
}

async function runSelfImprovingOverview(split = "test", onlyChanged = true) {
  const button = $("selfImprovingOverviewButton");
  button.disabled = true;
  try {
    const data = await fetchJson(`${api.selfImprovingOverview}?split=${split}`);
    renderSelfImprovingOverview(data, split, onlyChanged);
    $("selfImprovingPanel").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    $("selfImprovingPanel").hidden = false;
    $("selfImprovingBadge").textContent = "unavailable";
    $("selfImprovingBody").innerHTML = `<p class="si-evidence">${escapeHtml(error.message)}</p>`;
  } finally {
    button.disabled = false;
  }
}

// "Overall comparison" for ONE company: today's live verdicts plus every past ledger date,
// each checked against what actually happened over the next 60 trading days.
function renderCompanyComparison(row, live, hist) {
  const panel = $("selfImprovingPanel");
  panel.hidden = false;
  const policy = hist.policy || live?.policy || {};
  const who = row.company && row.company !== row.ticker ? `${row.company} (${row.ticker})` : row.ticker;
  $("selfImprovingSubtitle").textContent = `${who}: current critic vs self-improving critic, today and at past dates against what actually happened over the next 60 trading days`;
  $("selfImprovingBadge").textContent = `${policy.version || "?"} · ${policy.status === "active" ? "approved" : "candidate, not yet approved"}`;
  $("selfImprovingBadge").className = `status-pill ${policy.status === "active" ? "risk-low" : "risk-moderate"}`;

  const mark = (ok) => (ok ? `<span class="si-ok">✓</span>` : `<span class="si-miss">✗</span>`);
  // A training company's rows were learned from only on learning dates; other dates are held out.
  const rowRole = (h) => (h.split === "test" ? "test company (never used)"
    : h.purpose && h.purpose !== "learn" ? "held-out date (not used for learning)"
    : h.split === "val" ? "validation (safety check)" : "used for learning");
  const past = hist.history || [];
  const curRight = past.filter((h) => h.current_right).length;
  const newRight = past.filter((h) => h.learned_right).length;
  const shown = state.current?.ticker === row.ticker ? state.current.final_output || {} : {};
  const cur = { score: number(shown.final_risk_score) ?? number(live?.current?.final_risk_score), label: shown.final_risk_label || live?.current?.final_risk_label };
  const learned = live?.self_improving || {};
  const delta = cur.score !== null && number(learned.final_risk_score) !== null ? learned.final_risk_score - cur.score : null;

  const todayRow = live ? `<tr class="si-today">
      <td><strong>Today</strong> <small>live run</small></td>
      <td>${fmt(cur.score, 2)} ${siLabelPill(cur.label)}</td>
      <td>${fmt(learned.final_risk_score, 2)} ${siLabelPill(learned.final_risk_label)}${delta === null ? "" : ` <small>(${delta >= 0 ? "+" : ""}${fmt(delta, 2)})</small>`}</td>
      <td><small>Not known yet: the next 60 trading days</small></td>
    </tr>` : "";
  const pastRows = past.slice().reverse().map((h) => `<tr>
      <td>${escapeHtml(h.as_of)} <small>${escapeHtml(rowRole(h))}</small></td>
      <td>${fmt(h.current_score, 2)} ${siLabelPill(h.current_label)} ${mark(h.current_right)}</td>
      <td>${fmt(h.learned_score, 2)} ${siLabelPill(h.learned_label)} ${mark(h.learned_right)}</td>
      <td>${siRealizedCell(h.realized_label, h.realized_pct)}</td>
    </tr>`).join("");
  const inSample = past.some((h) => h.split === "train" && (h.purpose || "learn") === "learn");

  $("selfImprovingBody").innerHTML = `
    ${past.length ? `<div class="si-tiles">
      <div class="si-tile"><span>Right at past dates</span><strong>${curRight} → ${newRight} of ${past.length}</strong><small>current → self-improving</small></div>
      <div class="si-tile"><span>Today</span><strong>${fmt(cur.score, 2)} → ${fmt(learned.final_risk_score, 2)}</strong><small>${escapeHtml(cur.label || "-")} → ${escapeHtml(learned.final_risk_label || "-")}</small></div>
    </div>` : ""}
    <div class="si-table-wrap"><table class="si-table si-overview">
      <thead><tr><th>Date</th><th>Current critic</th><th>Self-improving critic</th><th>What actually happened</th></tr></thead>
      <tbody>${todayRow}${pastRows || `<tr><td colspan="4">${escapeHtml(row.ticker)} has no past dates in the learning ledger.</td></tr>`}</tbody>
    </table></div>
    <p class="si-evidence">✓ = label matched the realized 60-day volatility + drawdown percentile (30/40/30). What actually happened is shown on the same 1–10 scale: score = 1 + 9 × percentile.${inSample
      ? ` ${escapeHtml(row.ticker)} is one of the companies the learned rule learned from, so rows marked "used for learning" are not a fair test. For a fair check, pick a test company or use "Show all held-out companies".`
      : ""} <button type="button" id="siShowAll" class="link-button">Show all held-out companies</button></p>`;
  $("siShowAll").addEventListener("click", () => runSelfImprovingOverview("test"));
  panel.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function runCompanyComparison() {
  const question = $("askInput").value.trim();
  const row = (question && findCompanyFromQuestion(question)) || state.rows.find((r) => r.ticker === state.selectedTicker);
  if (!row) {
    renderCompanyNotFound(question);
    return;
  }
  const button = $("selfImprovingOverviewButton");
  button.disabled = true;
  button.textContent = "Comparing…";
  try {
    const [live, hist] = await Promise.all([
      fetchCompare(row).catch(() => null),
      fetchJson(`/api/self-improving/company/${encodeURIComponent(row.ticker)}`),
    ]);
    renderCompanyComparison(row, live, hist);
  } catch (error) {
    $("selfImprovingPanel").hidden = false;
    $("selfImprovingBadge").textContent = "unavailable";
    $("selfImprovingBody").innerHTML = `<p class="si-evidence">${escapeHtml(error.message)}</p>`;
  } finally {
    button.disabled = false;
    button.textContent = "Track record";
  }
}

$("selfImprovingOverviewButton").addEventListener("click", runCompanyComparison);

$("compareForm").addEventListener("submit", (event) => {
  event.preventDefault();
  const inputA = $("compareInputA");
  const inputB = $("compareInputB");
  const tickerA = resolveCompareTicker(inputA.value);
  const tickerB = resolveCompareTicker(inputB.value);

  let hasError = false;
  [[inputA, tickerA], [inputB, tickerB]].forEach(([input, ticker]) => {
    if (!ticker) {
      input.classList.add("input-error");
      setTimeout(() => input.classList.remove("input-error"), 1200);
      hasError = true;
    }
  });
  if (hasError) return;

  if (tickerA === tickerB) {
    inputB.classList.add("input-error");
    setTimeout(() => inputB.classList.remove("input-error"), 1200);
    return;
  }

  state.comparePair = [tickerA, tickerB];
  $("compareGrid").innerHTML = `<div class="empty">Running fresh debate review for ${tickerA} and ${tickerB} before comparing...</div>`;
  postJson("/api/compare", {
    tickers: state.comparePair,
    run_debate: true,
    query: `Compare ${tickerA} and ${tickerB} using fresh debate review outputs.`,
  })
    .then((payload) => {
      state.comparePayload = payload;
      renderCompare();
    })
    .catch((error) => {
      state.comparePayload = null;
      $("compareGrid").innerHTML = `<div class="empty">Compare failed: ${error.message}</div>`;
    });
});

boot();
