// Evaluation only. Enumerate every legal reply and prove a mate or stalemate on ply three.
const fs = require('node:fs'),
  crypto = require('node:crypto'),
  X = require('../rules');
function mate(s, m) {
  const child = X.play(s, m);
  return X.legal(child).length === 0;
}
function proof(s, first) {
  const other = X.play(s, first),
    replies = X.legal(other);
  if (X.result(other, replies)) return null;
  const wins = {};
  for (const reply of replies) {
    const at = X.play(other, reply),
      legal = X.legal(at);
    if (X.result(at, legal)) return null;
    const mates = legal.filter((m) => mate(at, m));
    if (!mates.length) return null;
    wins[X.iccs(reply)] = mates.map(X.iccs);
  }
  return wins;
}
function solutions(s) {
  const legal = X.legal(s);
  if (X.result(s, legal) || legal.some((m) => mate(s, m))) return {};
  const answers = {};
  for (const m of legal) {
    const forced = proof(s, m);
    if (forced) answers[X.iccs(m)] = forced;
  }
  return answers;
}
function prepare(source) {
  const corpus = JSON.parse(source),
    seen = new Set(),
    cases = [];
  for (const [index, game] of corpus.games.entries()) {
    let s = X.initial();
    const states = [];
    for (const text of game.played) {
      const legal = X.legal(s),
        action = legal.find((m) => X.iccs(m) === text);
      if (!legal.includes(action) || X.result(s, legal)) throw Error('棋谱含非法着法');
      states.push(s);
      s = X.play(s, action);
    }
    if (X.result(s, X.legal(s))?.winner !== game.ending.winner) throw Error('终局标签错误');
    // Select at most one distinct question per game, never using the evaluated model.
    for (let i = states.length - 3; i >= Math.max(8, states.length - 22); i--) {
      const root = states[i];
      if (seen.has(root.key)) continue;
      const answers = solutions(root);
      if (Object.keys(answers).length) {
        seen.add(root.key);
        cases.push({ game: index + 1, opening: game.played.slice(0, i), answers });
        break;
      }
    }
  }
  return {
    sourceGames: corpus.games.length,
    sha256: crypto.createHash('sha256').update(source).digest('hex'),
    cases,
  };
}
if (require.main === module) {
  const [input, output] = process.argv.slice(2),
    data = prepare(fs.readFileSync(input));
  fs.writeFileSync(output, JSON.stringify(data));
  console.log('3 着必胜题', data.cases.length, '来源局数', data.sourceGames);
}
module.exports = { solutions, proof };
