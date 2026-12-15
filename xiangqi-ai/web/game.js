const X = Xiangqi,
  B = BranchPlay,
  $ = (id) => document.getElementById(id);
const color = (side) => (side === 1 ? '红' : '黑');
let states = [X.initial()],
  records = [],
  human = 1,
  selected = null,
  busy = false,
  epoch = 0,
  undoCount = 0;
let session = null,
  info = null,
  error = '',
  queue = Promise.resolve(),
  idlePending = false;
let renderedRecord = null;
const current = () => states.at(-1);
const serial = (fn) => {
  const task = queue.then(fn);
  queue = task.catch(() => {});
  return task;
};
async function unpack(text) {
  const bytes = Uint8Array.from(atob(text.trim()), (c) => c.charCodeAt(0));
  return new Uint8Array(
    await new Response(
      new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip')),
    ).arrayBuffer(),
  );
}
function payload() {
  if (EMBEDDED) return Promise.resolve(EMBEDDED);
  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = './weights.js?rev=' + Date.now() + '-' + performance.now();
    script.onload = () => {
      const p = globalThis.branchXiangqiWeights;
      delete globalThis.branchXiangqiWeights;
      script.remove();
      p?.graph ? resolve(p) : reject(Error('权重发布文件不完整'));
    };
    script.onerror = () => {
      script.remove();
      reject(Error('请确认 weights.js 与棋盘在同一目录'));
    };
    document.head.append(script);
  });
}
async function refresh() {
  if (EMBEDDED && session) return;
  const p = await payload();
  if (info?.sha256 === p.sha256 && info?.graphSha256 === p.graphSha256) return;
  const graph = await unpack(p.graph);
  if (crypto.subtle) {
    const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', graph)), (v) =>
      v.toString(16).padStart(2, '0'),
    ).join('');
    if (hash !== p.graphSha256) throw Error('模型文件校验失败');
  }
  const latest = await ort.InferenceSession.create(graph, { executionProviders: ['wasm'] });
  const prior = session;
  session = latest;
  info = { round: p.round, sha256: p.sha256, graphSha256: p.graphSha256 };
  $('version').textContent = '完整版 Transformer · 90 格 · 6 层 · 7 个预测头 · 自博弈第 ' + p.round + ' 轮';
  $('version').title = p.sha256;
  if (prior) await prior.release();
}
async function evaluate(inputs, valid = () => true) {
  const result = [];
  for (const input of inputs) {
    if (!valid()) break;
    result.push(await B.infer(ort, session, input));
    if (result.length % 32 === 0) await new Promise((resolve) => setTimeout(resolve, 0));
  }
  return result;
}
async function decide(s, width, depth = 3, replies = 1, valid = () => true) {
  const gen = B.choose(s, width, depth, replies);
  let reply = gen.next();
  while (!reply.done) {
    const predictions = await evaluate(reply.value, valid);
    if (!valid()) return null;
    reply = gen.next(predictions);
  }
  return reply.value;
}
function commit(move, analysis = null) {
  const s = current();
  records.push({
    move,
    side: s.turn,
    notation: X.notation(s, move),
    analysis,
    model: analysis ? info : null,
  });
  states.push(X.play(s, move));
  selected = null;
}
async function aiTurn() {
  const s = current();
  if (!session || error || busy || s.turn === human || X.result(s, X.legal(s))) return;
  const version = epoch,
    width = Number($('width').value),
    depth = Number($('depth').value),
    replies = Number($('replies').value);
  busy = true;
  render();
  try {
    await serial(async () => {
      if (epoch !== version) return;
      await refresh();
      if (epoch !== version) return;
      const answer = await decide(s, width, depth, replies, () => epoch === version);
      if (answer && epoch === version) commit(answer.move, answer);
    });
  } catch (e) {
    if (epoch === version) error = '模型暂不可用：' + e.message;
  } finally {
    if (epoch === version) {
      busy = false;
      render();
    }
  }
}
function reset() {
  epoch++;
  human = Number($('side').value);
  busy = false;
  selected = null;
  undoCount = 0;
  states = [X.initial()];
  records = [];
  drawGrid();
  render();
  aiTurn();
}
function undo() {
  const i = records.findLastIndex((r) => r.side === human);
  if (i < 0) return;
  epoch++;
  busy = false;
  undoCount++;
  selected = null;
  records.length = i;
  states.length = i + 1;
  render();
}
function pick(i) {
  const s = current(),
    moves = X.legal(s);
  if (!session || error || busy || s.turn !== human || X.result(s, moves)) return;
  const attempted = selected === null ? -1 : selected * 90 + i;
  if (moves.includes(attempted)) {
    commit(attempted);
    render();
    aiTurn();
  } else {
    selected = X.owner(s.board[i]) === human && selected !== i ? i : null;
    render();
  }
}
function drawGrid() {
  const c = document.querySelector('#board canvas'),
    ratio = devicePixelRatio || 1;
  if (!c.clientWidth) return;
  c.width = c.clientWidth * ratio;
  c.height = c.clientHeight * ratio;
  const ctx = c.getContext('2d');
  ctx.scale(c.width / 900, c.height / 1000);
  const point = (x) => 50 + 100 * x;
  const line = (x, y, a, b) => {
    ctx.beginPath();
    ctx.moveTo(point(x), point(y));
    ctx.lineTo(point(a), point(b));
    ctx.stroke();
  };
  ctx.strokeStyle = '#805c37';
  ctx.lineWidth = 2;
  for (let y = 0; y < 10; y++) line(0, y, 8, y);
  for (let x = 0; x < 9; x++) {
    if (!x || x === 8) line(x, 0, x, 9);
    else {
      line(x, 0, x, 4);
      line(x, 5, x, 9);
    }
  }
  for (const y of [0, 7]) {
    line(3, y, 5, y + 2);
    line(5, y, 3, y + 2);
  }
  ctx.strokeRect(42, 42, 816, 916);
  ctx.fillStyle = '#8c7045';
  ctx.textAlign = 'center';
  ctx.font = '43px serif';
  ctx.fillText('楚 河', 250, 515);
  ctx.fillText('漢 界', 650, 515);
  ctx.font = '17px monospace';
  for (let i = 0; i < 9; i++) ctx.fillText('abcdefghi'[human === 1 ? i : 8 - i], point(i), 987);
}
const cells = Array.from({ length: 90 }, (_, slot) => {
  const button = document.createElement('button');
  button.onclick = () => pick(human === 1 ? slot : 89 - slot);
  $('grid').append(button);
  return button;
});
function lineDetails(root, line, decidesScore) {
  const item = document.createElement('li');
  item.className = 'branch-line' + (decidesScore ? ' critical' : '');
  const label = document.createElement('strong');
  label.textContent = decidesScore ? '决定候选得分' : '棋路评分';
  const score = document.createElement('span');
  score.className = 'score';
  score.textContent = line.score.toFixed(4);
  score.title = String(line.score);
  const path = document.createElement('p');
  path.className = 'line-path';
  let s = root;
  for (const [i, move] of line.path.entries()) {
    const moveText = document.createElement('span');
    moveText.textContent = i + 1 + '. ' + X.notation(s, move);
    moveText.title = color(s.turn) + '方 · ' + X.iccs(move);
    path.append(moveText);
    s = X.play(s, move);
  }
  item.append(label, score, path);
  if (line.ending) {
    const end = document.createElement('small');
    end.textContent =
      '终局 · ' +
      (line.ending.winner ? color(line.ending.winner) + '胜' : '和棋') +
      ' · ' +
      line.ending.reason;
    item.append(end);
  }
  return item;
}
function renderAnalysis() {
  const ix = records.findLastIndex((r) => r.analysis);
  $('analysis').hidden = ix < 0;
  const r = records[ix] ?? null;
  if (r === renderedRecord) return;
  renderedRecord = r;
  if (!r) return;
  const a = r.analysis,
    root = states[ix],
    body = $('lines');
  body.replaceChildren();
  $('context').textContent =
    '第 ' +
    (1 + Math.floor(ix / 2)) +
    ' 回合 · ' +
    color(root.turn) +
    '方 · ' +
    a.branches.length +
    ' 个候选 · 至多 ' +
    (a.depth ?? 3) +
    ' 着 · 每次至多 ' +
    (a.replies ?? 1) +
    ' 种应手 · 模型第 ' +
    r.model.round +
    ' 轮';
  for (const [i, branch] of a.branches.entries()) {
    const group = document.createElement('details');
    group.className = 'candidate' + (i === a.selected ? ' picked' : '');
    const summary = document.createElement('summary');
    const name = document.createElement('strong');
    const move = branch.path[0];
    name.textContent = X.notation(root, move);
    name.title = X.iccs(move);
    const lines = branch.lines ?? [branch];
    const note = document.createElement('small');
    note.textContent = lines.length + ' 条棋路' + (i === a.selected ? ' · 实际落子' : '');
    const score = document.createElement('span');
    score.className = 'score';
    score.textContent = branch.score.toFixed(4);
    score.title = String(branch.score);
    summary.append(name, note, score);
    group.append(summary);
    const expand = () => {
      if (!group.open || group.querySelector('ul')) return;
      const list = document.createElement('ul');
      list.className = 'branch-lines';
      list.append(...lines.map((line, j) => lineDetails(root, line, j === (branch.critical ?? 0))));
      group.append(list);
    };
    group.addEventListener('toggle', expand);
    group.open = i === a.selected;
    expand();
    body.append(group);
  }
}
function render() {
  const s = current(),
    legal = X.legal(s),
    end = X.result(s, legal),
    last = records.at(-1);
  const targets = new Set(
    selected === null ? [] : legal.filter((m) => X.src(m) === selected).map(X.dst),
  );
  cells.forEach((el, slot) => {
    const i = human === 1 ? slot : 89 - slot,
      p = s.board[i];
    el.className =
      'point' +
      (X.owner(p) === 1 ? ' red' : '') +
      (i === selected ? ' chosen' : '') +
      (targets.has(i) ? ' target' : '') +
      (last && [X.src(last.move), X.dst(last.move)].includes(i) ? ' last' : '');
    el.dataset.square = X.coord(i);
    el.setAttribute('aria-label', X.coord(i) + ' ' + (p ? color(X.owner(p)) + X.name(p) : '空位'));
    el.replaceChildren();
    if (p) {
      const v = document.createElement('span');
      v.className = 'piece';
      v.textContent = X.name(p);
      el.append(v);
    }
  });
  $('status').textContent =
    error ||
    (!session
      ? '加载离线模型…'
      : end
        ? (end.winner ? color(end.winner) + '胜' : '和棋') + ' · ' + end.reason
        : busy
          ? '模型正在比较各候选棋路…'
          : color(s.turn) +
            '方行棋' +
            (s.turn === human ? ' · 轮到你' : '') +
            (s.checked ? ' · 被将军' : ''));
  $('retry').hidden = !error;
  for (const id of ['width', 'depth', 'replies']) $(id).disabled = busy;
  $('undo').disabled = !records.some((r) => r.side === human);
  $('last').textContent = last
    ? '上一着　' + color(last.side) + '方 ' + last.notation + '　' + X.iccs(last.move)
    : '点选己方棋子，再点目标位置。';
  $('record').hidden = !records.length;
  $('moves').textContent = records
    .map((r, i) => (i % 2 ? '' : ' ' + (i / 2 + 1) + '. ') + r.notation + '  ')
    .join('');
  renderAnalysis();
}
function download(data, name, type) {
  const u = URL.createObjectURL(new Blob([data], { type })),
    a = document.createElement('a');
  a.href = u;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(u), 1000);
}
$('save').onclick = () => {
  const ending = X.result(current(), X.legal(current()));
  const recordedLine = (line) => ({
    path: line.path.map(X.iccs),
    rootScore: line.score,
    ending: line.ending ?? null,
  });
  const plies = records.map((r) => ({
    move: X.iccs(r.move),
    side: r.side,
    ...(r.analysis
      ? {
          model: r.model,
          selected: r.analysis.selected,
          depth: r.analysis.depth ?? 3,
          replies: r.analysis.replies ?? 1,
          branches: r.analysis.branches.map((b) => ({
            ...recordedLine(b),
            critical: b.critical ?? 0,
            lines: (b.lines ?? [b]).map(recordedLine),
          })),
        }
      : {}),
  }));
  download(
    JSON.stringify({ human, undoCount, ending, plies }, null, 2),
    '分支象棋-' + records.length + '着.json',
    'application/json',
  );
};
$('licenses').onclick = async () =>
  download(await unpack($('license').textContent), '开源许可.txt', 'text/plain');
async function init() {
  let mjs, wasm;
  try {
    const [j, w] = await Promise.all(
      ['ort-mjs', 'ort-wasm'].map((id) => unpack($(id).textContent)),
    );
    mjs = URL.createObjectURL(new Blob([j], { type: 'text/javascript' }));
    wasm = URL.createObjectURL(new Blob([w], { type: 'application/wasm' }));
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = { mjs, wasm };
    await serial(refresh);
  } catch (e) {
    error = '模型加载失败：' + e.message;
  } finally {
    if (mjs) URL.revokeObjectURL(mjs);
    if (wasm) URL.revokeObjectURL(wasm);
  }
  render();
  aiTurn();
}
async function idle() {
  if (EMBEDDED || !session || busy || idlePending || document.hidden || error) return;
  idlePending = true;
  try {
    await serial(refresh);
  } catch (e) {
    error = '权重更新失败：' + e.message;
    render();
  } finally {
    idlePending = false;
  }
}
for (const [id, min, max, initial, unit] of [
  ['width', 2, B.limits.width, 4, '个'],
  ['depth', 1, B.limits.depth, 3, '着'],
  ['replies', 1, B.limits.replies, 1, '种'],
])
  for (let n = min; n <= max; n++)
    $(id).add(new Option(n + ' ' + unit, n, n === initial, n === initial));
$('side').onchange = reset;
$('reset').onclick = reset;
$('undo').onclick = undo;
$('retry').onclick = async () => {
  error = '';
  if (!session) return init();
  try {
    await serial(refresh);
  } catch (e) {
    error = '权重更新失败：' + e.message;
  }
  render();
  aiTurn();
};
const params = new URLSearchParams(location.search);
if (params.has('moves')) {
  try {
    for (const text of params.get('moves').trim().split(/[ ,]+/).filter(Boolean)) {
      const s = current(),
        legal = X.legal(s),
        m = legal.find((a) => X.iccs(a) === text);
      if (m === undefined || X.result(s, legal)) throw Error('非法着法 ' + text);
      commit(m);
    }
    human = -current().turn;
    $('side').value = String(human);
  } catch (e) {
    error = e.message;
  }
}
new ResizeObserver(drawGrid).observe($('board'));
drawGrid();
render();
init();
if (!EMBEDDED) {
  setInterval(idle, 10000);
  addEventListener('focus', idle);
  document.addEventListener('visibilitychange', idle);
}
