const pieceMap = {
  p: { glyph: "\u265F", color: "black" },
  r: { glyph: "\u265C", color: "black" },
  n: { glyph: "\u265E", color: "black" },
  b: { glyph: "\u265D", color: "black" },
  q: { glyph: "\u265B", color: "black" },
  k: { glyph: "\u265A", color: "black" },
  P: { glyph: "\u2659", color: "white" },
  R: { glyph: "\u2656", color: "white" },
  N: { glyph: "\u2658", color: "white" },
  B: { glyph: "\u2657", color: "white" },
  Q: { glyph: "\u2655", color: "white" },
  K: { glyph: "\u2654", color: "white" },
};

const files = ["a", "b", "c", "d", "e", "f", "g", "h"];
const boardEl = document.getElementById("board");
const turnChipEl = document.getElementById("turn-chip");
const boardMetaEl = document.getElementById("board-meta");
const statusEl = document.getElementById("status");
const submitBtn = document.getElementById("submit-btn");

function parseFenBoard(fen) {
  const boardPart = fen.trim().split(/\s+/)[0];
  const rows = boardPart.split("/");
  if (rows.length !== 8) throw new Error("FEN must have 8 ranks.");

  return rows.map((row) => {
    const expanded = [];
    for (const char of row) {
      if (/\d/.test(char)) {
        for (let i = 0; i < Number(char); i += 1) expanded.push(null);
      } else {
        expanded.push(char);
      }
    }
    if (expanded.length !== 8) throw new Error("Each FEN rank must expand to 8 squares.");
    return expanded;
  });
}

function renderBoard(fen) {
  const parts = fen.trim().split(/\s+/);
  if (parts.length < 2) throw new Error("Full FEN is required.");
  const rows = parseFenBoard(fen);
  boardEl.innerHTML = "";

  rows.forEach((row, rankIdx) => {
    row.forEach((piece, fileIdx) => {
      const square = document.createElement("div");
      square.className = `square ${(rankIdx + fileIdx) % 2 === 0 ? "light" : "dark"}`;
      const rank = 8 - rankIdx;
      const file = files[fileIdx];

      if (piece) {
        const pieceEl = document.createElement("span");
        pieceEl.className = `piece ${pieceMap[piece].color}`;
        pieceEl.textContent = pieceMap[piece].glyph;
        square.appendChild(pieceEl);
      }

      if (fileIdx === 0) {
        const rankEl = document.createElement("span");
        rankEl.className = "coord rank";
        rankEl.textContent = rank;
        square.appendChild(rankEl);
      }
      if (rankIdx === 7) {
        const fileEl = document.createElement("span");
        fileEl.className = "coord file";
        fileEl.textContent = file;
        square.appendChild(fileEl);
      }
      boardEl.appendChild(square);
    });
  });

  const side = parts[1] === "w" ? "White" : "Black";
  turnChipEl.textContent = `${side} to move`;
  boardMetaEl.textContent = `Rendered from FEN. Side to move: ${side}.`;
}

function pct(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function renderDistribution(multiclass) {
  const container = document.getElementById("distribution-results");
  const order = ["good", "inaccuracy", "mistake", "blunder"];
  const ranked = [...order].sort((left, right) => multiclass[right] - multiclass[left]);
  container.innerHTML = "";

  order.forEach((label) => {
    const card = document.createElement("article");
    const rank = ranked.indexOf(label) + 1;
    const isTop = rank === 1;
    card.className = `dist-card ${label} ${isTop ? "top" : ""}`;
    card.innerHTML = `
      <div class="dist-head">
        <span class="dist-label">${label}</span>
        <span class="dist-rank">#${rank}</span>
      </div>
      <div class="dist-prob">${pct(multiclass[label])}</div>
      <div class="dist-note">${isTop ? "Highest model probability" : "Secondary outcome"}</div>
    `;
    container.appendChild(card);
  });
}

function renderRiskCard(targetId, title, probability, threshold, alert) {
  const el = document.getElementById(targetId);
  el.innerHTML = `
    <div class="risk-number">${pct(probability)}</div>
    <div class="risk-pill ${alert ? "alert" : "safe"}">
      ${alert ? "Above tuned alert threshold" : "Below tuned alert threshold"}
    </div>
    <div>Threshold used for demo alerting: <strong>${threshold.toFixed(2)}</strong></div>
    <div>${title} probability from dedicated binary CatBoost model.</div>
  `;
}

function renderMeta(meta) {
  const el = document.getElementById("meta-result");
  const topLines = (meta.engine_top_lines || [])
    .map((line, idx) => {
      const evalText = line.eval_cp === null || line.eval_cp === undefined ? "?" : `${line.eval_cp} cp`;
      return `<div class="line-chip">#${idx + 1}: ${line.move || "?"} | ${evalText}</div>`;
    })
    .join("");

  el.innerHTML = `
    <div class="meta-card">
      <strong>Phase</strong>
      <div>${meta.phase}</div>
    </div>
    <div class="meta-card">
      <strong>Side to move</strong>
      <div>${meta.side_to_move}</div>
    </div>
    <div class="meta-card">
      <strong>Ply</strong>
      <div>${meta.ply}</div>
    </div>
    <div class="meta-card">
      <strong>Inference time</strong>
      <div>${meta.inference_ms} ms</div>
    </div>
    <div class="meta-card">
      <strong>Demo engine</strong>
      <div>depth ${meta.engine_depth}, MultiPV ${meta.engine_multipv}</div>
    </div>
    <div class="meta-card">
      <strong>Initial time default</strong>
      <div>${meta.used_initial_time_default ? "Used current clock as initial time" : "Explicit initial time provided"}</div>
    </div>
    <div class="meta-card">
      <strong>Cache</strong>
      <div>${meta.cache_hit ? "Repeated input served from cache" : "Fresh engine analysis"}</div>
    </div>
    <div class="meta-card">
      <strong>Stockfish top lines</strong>
      <div class="top-lines">${topLines || "No lines available."}</div>
    </div>
  `;
}

async function submitPrediction(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const formData = new FormData(form);
  const payload = Object.fromEntries(formData.entries());

  try {
    renderBoard(payload.fen);
  } catch (err) {
    statusEl.textContent = err.message;
    return;
  }

  submitBtn.disabled = true;
  statusEl.textContent = "Running local models and Stockfish analysis...";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok || !data.ok) {
      throw new Error(data.error || "Prediction failed.");
    }

    renderDistribution(data.result.multiclass);
    renderRiskCard(
      "blunder-result",
      "Blunder",
      data.result.binary.blunder_probability,
      data.result.binary.blunder_threshold,
      data.result.binary.blunder_alert
    );
    renderRiskCard(
      "mistake-result",
      "Mistake-or-worse",
      data.result.binary.mistake_or_worse_probability,
      data.result.binary.mistake_or_worse_threshold,
      data.result.binary.mistake_or_worse_alert
    );
    renderMeta(data.result.meta);
    statusEl.textContent = "Prediction complete.";
  } catch (err) {
    statusEl.textContent = err.message;
  } finally {
    submitBtn.disabled = false;
  }
}

document.getElementById("predict-form").addEventListener("submit", submitPrediction);
document.getElementById("fen").addEventListener("input", (event) => {
  try {
    renderBoard(event.target.value);
    statusEl.textContent = "Ready.";
  } catch {
    // ignore while typing
  }
});

renderBoard(document.getElementById("fen").value);
