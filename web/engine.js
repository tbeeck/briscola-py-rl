/**
 * Briscola rules, observation encoding and baseline bots, ported from
 * lib/briscola/game.py, lib/briscola_env/embedding.py and lib/eval.py.
 *
 * Cards are integers 0..39: suit * 10 + (rank - 1), suits in SUITS order,
 * matching card_embedding() in Python. tests/web_parity_test.py replays Python
 * games through this file and checks every observation, trick winner, final
 * score and heuristic choice.
 *
 * A plain script (no ES modules) so index.html also works from file://; it defines the
 * global `Briscola`, and Node can require() it.
 */
const Briscola = (() => {
  const SUITS = ["cups", "coins", "swords", "batons"];
  const HAND_SIZE = 3;
  const NUM_CARDS = 40;
  const OBS_SIZE = 222;

  const suitOf = (c) => Math.floor(c / 10);
  const rankOf = (c) => (c % 10) + 1;
  const POINTS = { 1: 11, 3: 10, 10: 4, 9: 3, 8: 2 };
  const score = (c) => POINTS[rankOf(c)] ?? 0;
  const strength = (c) => (score(c) > 0 ? score(c) + 20 : rankOf(c));

  /** Fisher-Yates shuffle of 0..39 with the given random() source. */
  function shuffledDeck(random = Math.random) {
    const d = Array.from({ length: NUM_CARDS }, (_, i) => i);
    for (let i = d.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [d[i], d[j]] = [d[j], d[i]];
    }
    return d;
  }

  class Game {
    /**
     * `order` is the shuffled deck: order[0] becomes the face-up briscola and the
     * rest is drawn from the front, as in BriscolaGame after its shuffle.
     */
    constructor(players, goesFirst, order = shuffledDeck()) {
      if (players !== 2 && players !== 4) throw new Error(`invalid players: ${players}`);
      this.n = players;
      this.briscola = order[0];
      this.deck = order.slice(1);
      this.hands = Array.from({ length: players }, () => []);
      this.piles = Array.from({ length: players }, () => []);
      this.trick = [];
      this.actionOn = goesFirst;
      this.dealCards(HAND_SIZE);
    }

    trumpSuit() { return suitOf(this.briscola); }
    leadSuit() { return this.trick.length ? suitOf(this.trick[0]) : null; }
    trickOrder() { return Array.from({ length: this.n }, (_, i) => (this.actionOn + i) % this.n); }
    shouldScoreTrick() { return this.trick.length === this.n; }
    needsRedeal() {
      return this.trick.length === 0 && this.deck.length > 0 && this.hands.every((h) => h.length < HAND_SIZE);
    }
    gameOver() { return this.deck.length === 0 && this.hands.every((h) => h.length === 0); }
    scores() { return this.piles.map((p) => p.reduce((s, c) => s + score(c), 0)); }
    winners() {
      const s = this.scores();
      const top = Math.max(...s);
      return s.flatMap((v, i) => (v === top ? [i] : []));
    }

    /** Deal n cards each in turn order from actionOn; the briscola is the last card. */
    dealCards(n) {
      const cards = this.deck.splice(0, n * this.n);
      if (cards.length < n * this.n) cards.push(this.briscola);
      this.trickOrder().forEach((seat, i) => {
        for (let j = i; j < cards.length; j += this.n) this.hands[seat].push(cards[j]);
      });
    }

    redeal() { this.dealCards(1); }

    play(card) {
      const hand = this.hands[this.actionOn];
      const k = hand.indexOf(card);
      if (this.shouldScoreTrick() || this.needsRedeal() || k < 0) throw new Error(`card not playable: ${card}`);
      hand.splice(k, 1);
      this.trick.push(card);
      this.actionOn = (this.actionOn + 1) % this.n;
    }

    /** [seat, card] of the current trick's winner. actionOn is the trick leader here. */
    trickWinner() {
      const trump = this.trumpSuit();
      const lead = this.leadSuit();
      let w = null;
      for (const c of this.trick) {
        if (w === null) w = c;
        else if (suitOf(c) === trump && suitOf(w) !== trump) w = c;
        else if (suitOf(c) === lead && suitOf(w) !== trump && suitOf(w) !== lead) w = c;
        else if (suitOf(c) === trump && suitOf(w) === trump && strength(c) > strength(w)) w = c;
        else if (suitOf(c) === lead && suitOf(w) === lead && strength(c) > strength(w)) w = c;
      }
      return [this.trickOrder()[this.trick.indexOf(w)], w];
    }

    /** Give the trick to its winner, who leads next. Returns the winning seat. */
    scoreTrick() {
      const [seat] = this.trickWinner();
      this.piles[seat].push(...this.trick);
      this.trick = [];
      this.actionOn = seat;
      return seat;
    }
  }

  /** The 222-dim observation for `player`, identical to game_embedding() in Python. */
  function embedding(g, player) {
    const obs = new Float32Array(OBS_SIZE);
    const HAND = 0, TRICK = 40, LEAD = 80, TLEN = 84, TPTS = 88, BRIS = 89, TRUMP = 129;
    const PLAYED = 133, UNSEEN = 173, DECK = 213, SCORES = 214, PRESENT = 218;
    const hand = g.hands[player];
    const played = g.piles.flat();
    for (const c of hand) obs[HAND + c] = 1;
    for (const c of g.trick) obs[TRICK + c] = 1;
    for (const c of played) obs[PLAYED + c] = 1;
    if (g.trick.length) obs[LEAD + suitOf(g.trick[0])] = 1;
    obs[TLEN + g.trick.length] = 1;
    obs[TPTS] = Math.min(g.trick.reduce((s, c) => s + score(c), 0) / 30, 1);
    obs[BRIS + g.briscola] = 1;
    obs[TRUMP + suitOf(g.briscola)] = 1;
    const known = new Set([...hand, ...g.trick, ...played]);
    const briscolaInDeck = g.deck.length > 0;
    if (briscolaInDeck) known.add(g.briscola);
    for (let i = 0; i < NUM_CARDS; i++) if (!known.has(i)) obs[UNSEEN + i] = 1;
    obs[DECK] = (briscolaInDeck ? g.deck.length + 1 : 0) / NUM_CARDS;
    const s = g.scores();
    for (let rel = 0; rel < g.n; rel++) {
      obs[SCORES + rel] = s[(player + rel) % g.n] / 120;
      obs[PRESENT + rel] = 1;
    }
    return obs;
  }

  function winnerIndex(trick, trump, lead) {
    let best = 0;
    for (let i = 1; i < trick.length; i++) {
      const c = trick[i], w = trick[best];
      if (suitOf(c) === trump && suitOf(w) !== trump) best = i;
      else if (suitOf(c) === suitOf(w) && (suitOf(c) === trump || suitOf(c) === lead) && strength(c) > strength(w)) best = i;
      else if (suitOf(c) === lead && suitOf(w) !== trump && suitOf(w) !== lead) best = i;
    }
    return best;
  }

  function lexLess(a, b) {
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] < b[i];
    return false;
  }

  function minBy(cards, key) {
    let best = cards[0];
    for (const c of cards.slice(1)) if (lexLess(key(c), key(best))) best = c;
    return best;
  }

  /** HeuristicAgent from lib/eval.py: cheap leads, take worthwhile tricks as cheaply as possible. */
  function heuristicChoice(g) {
    const hand = g.hands[g.actionOn];
    const trump = g.trumpSuit();
    const dumpKey = (c) => [score(c) > 0 ? 1 : 0, suitOf(c) === trump ? 1 : 0, strength(c)];
    if (!g.trick.length) return minBy(hand, dumpKey);
    const lead = g.leadSuit();
    const points = g.trick.reduce((s, c) => s + score(c), 0);
    const winning = hand.filter((c) => winnerIndex([...g.trick, c], trump, lead) === g.trick.length);
    const byStrength = (a, b) => strength(a) - strength(b);
    const nonTrump = winning.filter((c) => suitOf(c) !== trump).sort(byStrength);
    const trumps = winning.filter((c) => suitOf(c) === trump).sort(byStrength);
    if (nonTrump.length && (points > 0 || score(nonTrump[0]) === 0)) return nonTrump[0];
    if (trumps.length && (points >= 10 || (points >= 4 && score(trumps[0]) === 0))) return trumps[0];
    return minBy(hand, dumpKey);
  }

  function randomChoice(g, random = Math.random) {
    const hand = g.hands[g.actionOn];
    return hand[Math.floor(random() * hand.length)];
  }

  return { SUITS, HAND_SIZE, NUM_CARDS, OBS_SIZE, suitOf, rankOf, score, strength, shuffledDeck, Game, embedding, heuristicChoice, randomChoice };
})();

if (typeof module === "object") module.exports = Briscola;
