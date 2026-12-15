// Training-only neural PUCT. Values at a node always refer to that node's side to move.
const X = require('./rules');
function make(prior = 1) {
  return { prior, n: 0, sum: 0, solved: null, edges: null };
}
function expand(n, moves, logits) {
  const max = Math.max(...logits),
    w = logits.map((v) => Math.exp(v - max)),
    sum = w.reduce((a, b) => a + b, 0);
  n.edges = moves.map((m, i) => ({ move: m, child: make(w[i] / sum) }));
}
function prove(n) {
  if (!n.edges) return;
  if (n.edges.some((e) => e.child.solved === -1)) n.solved = 1;
  else if (n.edges.every((e) => e.child.solved !== null))
    n.solved = Math.max(...n.edges.map((e) => -e.child.solved));
}
function policyCounts(n) {
  if (n.solved !== null) return n.edges.map((e) => Number(e.child.solved === -n.solved));
  const counts = n.edges.map((e) => (e.child.solved === 1 ? 0 : e.child.n));
  return counts.some((x) => x > 0) ? counts : n.edges.map((e) => Number(e.child.solved !== 1));
}
function pick(n) {
  let best = null,
    high = -Infinity;
  for (const e of n.edges) {
    const c = e.child;
    if (c.solved === 1) continue;
    const q = c.solved !== null ? -c.solved : c.n ? -c.sum / c.n : (n.n ? n.sum / n.n : 0) - 0.15;
    const v = q + (1.65 * c.prior * Math.sqrt(1 + n.n)) / (1 + c.n);
    if (v > high) {
      high = v;
      best = e;
    }
  }
  return best;
}
function probeReply(edge, child, moves) {
  if (edge.tactic !== null) return;
  // This label is local to training. A danger label requires an actual winning reply.
  for (const move of moves) {
    const reply = X.play(child, move);
    const end = X.result(reply, X.legal(reply));
    if (end?.winner === child.turn) {
      edge.tactic = -1;
      edge.child.solved = 1;
      return;
    }
  }
  edge.tactic = 0;
}

function* search(start, budget, noise, inspectAll = false) {
  const root = make(),
    moves = X.legal(start);
  const first = yield { state: start, moves };
  expand(root, moves, first.logits);
  for (const e of root.edges) {
    const next = X.play(start, e.move);
    const legal = X.legal(next);
    const ending = X.result(next, legal);
    e.tactic = null;
    if (ending) {
      e.child.solved = ending.winner * next.turn;
      e.tactic = -e.child.solved;
    } else if (inspectAll || start.checked) probeReply(e, next, legal);
  }
  if (noise) noise(root.edges);
  prove(root);
  // Cover low-prior replies as well. With normal budgets every unresolved first
  // move gets a visit; alternate the two ends for unusually wide positions.
  const unresolved = root.edges
    .filter((e) => e.child.solved === null)
    .sort((a, b) => b.child.prior - a.child.prior);
  const initial = [];
  const slots = Math.min(unresolved.length, Math.floor(budget * 0.75));
  for (let i = 0; i < slots; i++) initial.push(i % 2 === 0 ? unresolved.shift() : unresolved.pop());
  const extra = budget >= 160 ? Math.ceil(budget * 1.6) : 2 * budget;
  let limit = start.checked || root.edges.some((e) => e.tactic === -1) ? extra : budget;
  for (let k = 0; k < limit && root.solved === null; k++) {
    let node = root,
      state = start;
    const trail = [node];
    while (node.edges && node.solved === null) {
      const edge = node === root && k < initial.length ? initial[k] : pick(node);
      state = X.play(state, edge.move);
      if (node === root && edge.tactic === null) {
        probeReply(edge, state, X.legal(state));
        if (edge.tactic === -1) limit = extra;
      }
      node = edge.child;
      trail.push(node);
    }
    let value = node.solved;
    if (value === null) {
      const legal = X.legal(state),
        end = X.result(state, legal);
      if (end) {
        value = end.winner * state.turn;
        node.solved = value;
      } else {
        const p = yield { state, moves: legal };
        expand(node, legal, p.logits);
        value = p.value;
      }
    }
    for (let j = trail.length - 1; j >= 0; j--) {
      const n = trail[j];
      prove(n);
      if (n.solved !== null) value = n.solved;
      n.n++;
      n.sum += value;
      value = -value;
    }
  }
  return root;
}
module.exports = { search, policyCounts };
