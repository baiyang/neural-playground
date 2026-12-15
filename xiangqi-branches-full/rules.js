// Geometry comes from our original project's rules.cpp. No chess evaluator is linked.
const Xiangqi = (() => {
  const node = typeof module !== 'undefined' && module.exports;
  const bytes = node
    ? require('node:fs').readFileSync(require('node:path').join(__dirname, 'rules.wasm'))
    : Uint8Array.from(atob(document.getElementById('rules-wasm').textContent.trim()), (c) =>
        c.charCodeAt(0),
      );
  const api = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
  const boardPtr = api.board_ptr(),
    movePtr = api.moves_ptr();
  const mem = new Uint8Array(api.memory.buffer, boardPtr, 90),
    output = new Int32Array(api.memory.buffer, movePtr, 8100);
  const owner = (p) => (p === 0 ? 0 : p < 8 ? 1 : -1);
  const src = (m) => Math.floor(m / 90),
    dst = (m) => m % 90;
  const coord = (i) => 'abcdefghi'[i % 9] + (9 - Math.floor(i / 9));
  const iccs = (m) => coord(src(m)) + coord(dst(m));
  const symbol = '.KABNRCP.kabnrcp';
  const checked = (b, side) => {
    mem.set(b);
    return !!api.in_check(boardPtr, side);
  };
  function state(board, turn, previous = null, move = null, quiet = 0, reversible = false) {
    return {
      board,
      turn,
      previous,
      lastMove: move,
      quiet,
      reversible,
      ply: previous ? previous.ply + 1 : 0,
      key: String.fromCharCode(turn, ...board),
      checked: checked(board, turn),
    };
  }
  function position(rows, side = 1) {
    const board = Uint8Array.from(rows.join(''), (c) => symbol.indexOf(c));
    if (board.length !== 90 || board.some((x) => x > 15)) throw Error('棋盘格式错误');
    return state(board, side);
  }
  const initial = () =>
    position([
      'rnbakabnr',
      '.........',
      '.c.....c.',
      'p.p.p.p.p',
      '.........',
      '.........',
      'P.P.P.P.P',
      '.C.....C.',
      '.........',
      'RNBAKABNR',
    ]);
  function legal(s) {
    mem.set(s.board);
    return Array.from(output.subarray(0, api.legal_moves(boardPtr, s.turn, movePtr)));
  }
  const historyCache = new WeakMap();
  function historyContext(s) {
    let features = historyCache.get(s);
    if (features) return features;
    let earlier = 0;
    for (let p = s; p.previous && p.reversible; p = p.previous) {
      if (p.previous.key === s.key && ++earlier === 2) break;
    }
    features = [1, earlier / 2, Math.min(s.quiet, 120) / 120, Math.min(s.ply, 320) / 320];
    historyCache.set(s, features);
    return features;
  }
  function play(s, m) {
    const a = src(m),
      b = dst(m),
      board = s.board.slice(),
      taken = board[b],
      p = board[a];
    board[b] = p;
    board[a] = 0;
    const reversible = !taken && ((p & 7) !== 7 || Math.floor(a / 9) === Math.floor(b / 9));
    return state(board, -s.turn, s, m, taken ? 0 : s.quiet + 1, reversible);
  }
  function result(s, moves) {
    if (!moves.length) return { winner: -s.turn, reason: s.checked ? '将死' : '困毙' };
    let same = 1,
      p = s;
    const checks = { 1: true, [-1]: true };
    while (p.previous && p.reversible) {
      checks[-p.turn] &&= p.checked;
      p = p.previous;
      if (p.key === s.key && ++same === 3) {
        if (checks[1] !== checks[-1]) return { winner: checks[1] ? -1 : 1, reason: '单方长将' };
        return { winner: 0, reason: '同一局面三次出现' };
      }
    }
    if (s.quiet >= 120 || s.ply >= 320)
      return { winner: 0, reason: s.quiet >= 120 ? '连续120着未吃子' : '达到320着上限' };
    return null;
  }
  const canonicalMove = (m, side) => (side === 1 ? m : 8099 - m);
  function tokens(s) {
    return Array.from({ length: 90 }, (_, i) => {
      let p = s.board[s.turn === 1 ? i : 89 - i];
      if (p && s.turn === -1) p ^= 8;
      return p > 8 ? p - 1 : p;
    });
  }
  const name = (p) => (owner(p) > 0 ? ' 帅仕相马车炮兵' : ' 将士象马车炮卒')[p & 7];
  function notation(s, m) {
    const a = src(m),
      b = dst(m),
      p = s.board[a],
      x = a % 9,
      y = b % 9,
      delta = Math.floor(b / 9) - Math.floor(a / 9);
    const num = (n) => (s.turn === 1 ? '〇一二三四五六七八九'[n] : String(n));
    const file = (c) => num(s.turn === 1 ? 9 - c : c + 1);
    if (s.board.some((t, k) => k !== a && t === p && k % 9 === x))
      return name(p) + ' ' + coord(a) + '→' + coord(b);
    return (
      name(p) +
      file(x) +
      (!delta ? '平' : delta * s.turn < 0 ? '进' : '退') +
      (y !== x || !delta ? file(y) : num(Math.abs(delta)))
    );
  }
  return {
    initial,
    position,
    legal,
    historyContext,
    play,
    result,
    tokens,
    canonicalMove,
    src,
    dst,
    coord,
    iccs,
    owner,
    name,
    notation,
  };
})();
if (typeof module !== 'undefined') module.exports = Xiangqi;
