// Execute the offline game's round 260 inference in Node.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const html = fs.readFileSync(path.join(__dirname, "gomoku-duel.html"), "utf8");
const code = html.match(/<script>([\s\S]*?)<\/script>/)[1].split("function startApp()")[0];
const size = Number(process.argv[2] ?? 8);
if (![8, 16].includes(size)) throw new Error("Usage: node web/check_browser.cjs [8|16]");
const board = Array(size * size).fill(0);
board[1] = 1; // Black opened at B1. White is about to move.
const weights = Array.from(html.matchAll(/<script id="weights-(\w+)" type="application\/octet-stream">([^<]+)<\/script>/g));
if (weights.length !== 1 || weights[0][1] !== "immediate260") {
  throw new Error("The offline game must contain only the round 260 weights");
}
const [, name, encoded] = weights[0];
const result = vm.runInNewContext(code + `
  const model = decodeWeights(encoded);
  const scores = predictScores(board, -1, 1, model);
  const move = chooseMove(board, -1, 1, model);
  const legalScores = Array.from(scores, (score, i) => board[i] === 0 ? score : -Infinity);
  if (move !== legalScores.indexOf(Math.max(...legalScores))) {
    throw new Error("Move does not match the CNN policy scores");
  }
  ({ scores: Array.from(scores), move })
`, { board, encoded, atob: s => Buffer.from(s, "base64").toString("latin1") });
process.stdout.write(JSON.stringify({ [name]: result }));
