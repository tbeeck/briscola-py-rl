/**
 * Replays games recorded by tests/web_parity_test.py through web/engine.js and
 * checks observations, heuristic choices, trick winners and final scores.
 * Usage: node tests/web_parity.mjs games.json   (exit code 1 on any mismatch)
 */
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";

const { Game, embedding, heuristicChoice } = createRequire(import.meta.url)("../web/engine.js");

const games = JSON.parse(readFileSync(process.argv[2], "utf8"));
const errors = [];
let steps = 0;

for (const [gi, rec] of games.entries()) {
  const g = new Game(rec.players, rec.goes_first, rec.order);
  let t = 0, w = 0;
  const fail = (msg) => errors.push(`game ${gi} step ${t}: ${msg}`);
  for (const step of rec.steps) {
    const obs = embedding(g, g.actionOn);
    const diff = step.obs.findIndex((v, i) => Math.abs(v - obs[i]) > 1e-6);
    if (diff >= 0) fail(`obs[${diff}] js=${obs[diff]} py=${step.obs[diff]}`);
    if (heuristicChoice(g) !== step.heuristic) fail(`heuristic js=${heuristicChoice(g)} py=${step.heuristic}`);
    if (g.actionOn !== step.seat) fail(`seat js=${g.actionOn} py=${step.seat}`);
    g.play(step.card);
    if (g.shouldScoreTrick()) {
      const seat = g.scoreTrick();
      if (seat !== rec.trick_winners[w]) fail(`trick winner js=${seat} py=${rec.trick_winners[w]}`);
      w++;
    }
    if (g.needsRedeal()) g.redeal();
    t++;
    steps++;
  }
  if (!g.gameOver()) fail("game not over");
  if (JSON.stringify(g.scores()) !== JSON.stringify(rec.scores)) fail(`scores js=${g.scores()} py=${rec.scores}`);
}

if (errors.length) {
  console.error(errors.slice(0, 20).join("\n"));
  process.exit(1);
}
console.log(`ok: ${games.length} games, ${steps} decisions`);
