// 本段策略损失、局面数和对局结果。数据来自 progress.js。
window.roundHistory = (() => {
  const field = id => document.getElementById(id);
  const slider = field("history-round");
  const margin = {left: 44, right: 15, top: 12, bottom: 23};
  let data, follow = true, lastKey = "";

  function lossAxisMax(col, peak) {
    const step = col === 2 ? 0.25 : 1;
    return step * Math.max(4, Math.ceil(peak / step));
  }

  function frame(id, low, high, maxRound, selected, format) {
    const canvas = field(id);
    const w = Math.max(160, canvas.clientWidth), h = canvas.clientHeight || 145;
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    const ctx = canvas.getContext("2d");
    ctx.scale(scale, scale);
    const left = margin.left, right = w - margin.right, top = margin.top, bottom = h - margin.bottom;
    const x = r => left + (right - left) * r / Math.max(maxRound, 1);
    const y = v => bottom - (bottom - top) * (v - low) / (high - low);
    ctx.font = '11px system-ui, sans-serif';
    ctx.strokeStyle = "#d2d9cf";
    ctx.fillStyle = "#475c50";
    ctx.lineWidth = 1;
    for (const ratio of [0, .25, .5, .75, 1]) {
      const v = low + (high - low) * ratio;
      ctx.beginPath(); ctx.moveTo(left, y(v)); ctx.lineTo(right, y(v)); ctx.stroke();
      ctx.fillText(format(v), 1, y(v) + 4);
    }
    ctx.textAlign = "center";
    for (const r of new Set([0, Math.round(maxRound / 2), maxRound])) ctx.fillText(String(r + (data.config.round_offset || 0)), x(r), h - 4);
    function marker() {
      ctx.save(); ctx.strokeStyle = "#70786c"; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x(selected), top); ctx.lineTo(x(selected), bottom); ctx.stroke(); ctx.restore();
    }
    return {ctx, x, y, marker};
  }

  function line(id, points, col, maxRound, selected, color, integer = false) {
    const values = points.map(p => p[col]);
    const peak = Math.max(0, ...values);
    const max = integer ? 2000 * Math.max(1, Math.ceil(peak / 2000)) : lossAxisMax(col, peak);
    const chart = frame(id, 0, max, maxRound, selected,
      v => integer ? String(Math.round(v)) : String(Number(v.toFixed(3))));
    const {ctx, x, y} = chart;
    ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 2;
    for (const [i, p] of points.entries()) {
      if (i === 0) ctx.moveTo(x(p[0]), y(p[col])); else ctx.lineTo(x(p[0]), y(p[col]));
    }
    ctx.stroke(); chart.marker();
    const p = points.find(p => p[0] === selected);
    if (p) { ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x(selected), y(p[col]), 3, 0, Math.PI * 2); ctx.fill(); }
  }

  function outcomes(rows, maxRound, selected) {
    const chart = frame("round-outcomes", 0, 1, maxRound, selected, v => (100*v).toFixed(0)+"%");
    const {ctx, x, y} = chart;
    const colors = ["#3e5f50", "#dca75f", "#c9d7ce"];
    const fractions = rows.map(r => {
      const n = r.black + r.draw + r.white;
      return [0, r.black / n, (r.black + r.draw) / n, 1];
    });
    for (let band = 0; band < 3 && rows.length; band++) {
      ctx.fillStyle = colors[band]; ctx.beginPath();
      for (let i = 0; i < rows.length; i++) {
        const px = x(rows[i].round), py = y(fractions[i][band + 1]);
        if (!i) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      for (let i = rows.length - 1; i >= 0; i--) ctx.lineTo(x(rows[i].round), y(fractions[i][band]));
      ctx.closePath(); ctx.fill();
    }
    chart.marker();
  }

  function render(force = false) {
    if (!data) return;
    const rows = data.rounds;
    const end = rows.at(-1)?.round || 0;
    slider.min = end ? 1 : 0;
    slider.max = end;
    if (follow) slider.value = end;
    const r = Number(slider.value);
    const key = [end, r, field("round-policy").clientWidth].join("/");
    if (key === lastKey && !force) return;
    lastKey = key;
    const points = rows.map(row => [row.round, row.policy_loss]);
    field("history-note").textContent = "每个点为该轮 " + data.config.steps + " 次权重更新的平均策略损失。";
    field("history-steps").disabled = !r;
    field("round-label").textContent = r ? "累计第 "+(r+(data.config.round_offset||0))+" 轮" : "等待训练";
    const point = points.find(p => p[0] === r);
    field("number-policy").textContent = point ? point[1].toFixed(4) : "—";
    line("round-policy", points, 1, end, r, "#26795b");
    line("round-states", rows.map(h => [h.round, h.states]), 1, end, r, "#6a618e", true);
    outcomes(rows, end, r);
    const chosen = rows.find(h => h.round === r);
    field("number-states").textContent = chosen ? chosen.states.toLocaleString() : "—";
    field("number-outcomes").textContent = chosen ? "黑胜 "+chosen.black+" · 和棋 "+chosen.draw+" · 白胜 "+chosen.white : "—";
  }

  slider.addEventListener("input", () => { follow = false; render(); });
  field("history-follow").addEventListener("click", () => { follow = true; render(true); });
  for (const canvas of document.querySelectorAll("#round-history .round-trends canvas")) {
    canvas.addEventListener("click", e => {
      const fraction = (e.clientX - canvas.getBoundingClientRect().left - margin.left) /
        (canvas.clientWidth - margin.left - margin.right);
      const end = Number(slider.max);
      slider.value = Math.round(Math.min(1, Math.max(0, fraction)) * end);
      follow = false; render(true);
    });
  }
  window.addEventListener("resize", () => render(true));
  return { lossAxisMax, update(d) { data = d; render(); } };
})();
