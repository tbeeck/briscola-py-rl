"""The browser engine (web/engine.js) must match the Python engine exactly."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from lib.briscola.briscola import BriscolaDeck
from lib.briscola.game import BriscolaGame
from lib.briscola_env.embedding import card_embedding, game_embedding
from lib.eval import HeuristicAgent

ROOT = Path(__file__).resolve().parent.parent


def record_game(players: int, seed: int) -> dict:
    """Play a game with mixed random/heuristic moves, recording what JS needs to replay it."""
    rng = np.random.default_rng(seed)
    game = BriscolaGame(players=players, goes_first=int(rng.integers(players)), seed=seed)
    rec = {
        "players": players,
        "goes_first": game.action_on,
        "order": _shuffled_order(seed),
        "steps": [],
        "trick_winners": [],
    }
    heuristic = HeuristicAgent()
    while not (game.game_over() and not game.trick):
        seat = game.action_on
        h = heuristic.act([game])[0]
        hand = game.players[seat].hand
        card = h if rng.random() < 0.5 else hand[int(rng.integers(len(hand)))]
        rec["steps"].append({
            "seat": seat,
            "obs": game_embedding(game, seat).tolist(),
            "heuristic": card_embedding(h),
            "card": card_embedding(card),
        })
        game.play(card)
        if game.should_score_trick():
            rec["trick_winners"].append(game.score_trick())
        if game.needs_redeal():
            game.redeal()
    rec["scores"] = [p.score() for p in game.players]
    return rec


def _shuffled_order(seed: int) -> list[int]:
    """The deck right after BriscolaGame's shuffle: briscola first, then the opening deal and draw pile."""
    deck = BriscolaDeck()
    deck.shuffle(np.random.default_rng(seed))
    return [card_embedding(c) for c in deck.cards]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_engine_matches_python(tmp_path):
    games = [record_game(p, s) for p in (2, 4) for s in range(150)]
    path = tmp_path / "games.json"
    path.write_text(json.dumps(games))
    out = subprocess.run(
        ["node", str(ROOT / "tests" / "web_parity.mjs"), str(path)],
        capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr


def _load_build():
    import importlib.util

    spec = importlib.util.spec_from_file_location("web_build", ROOT / "web" / "build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_models_js_matches_model_files():
    """web/models.js must be regenerated (python web/build.py) whenever models.json or a model changes."""
    import base64

    text = (ROOT / "web" / "models.js").read_text()
    embedded = json.loads(text[text.index("{"): text.rindex("}") + 1])
    spec = json.loads((ROOT / "web" / "models.json").read_text())
    assert {k: [m["name"] for m in v] for k, v in embedded.items()} == {
        k: [m["name"] for m in v] for k, v in spec.items()
    }
    for players, models in spec.items():
        for m, e in zip(models, embedded[players]):
            assert base64.b64decode(e["onnx"]) == (ROOT / m["path"]).read_bytes(), m["path"]


def test_vendored_onnxruntime_matches_pinned_hashes():
    import base64

    build = _load_build()
    vendor = ROOT / "web" / "vendor"
    script = (vendor / "ort.wasm-core.min.js").read_bytes()
    assert build.sri(script) == build.ORT_FILES["package/dist/ort.wasm-core.min.js"]
    text = (vendor / "ort-wasm-simd.wasm.js").read_text()
    wasm = base64.b64decode(text[text.index('"') + 1: text.rindex('"')])
    pinned = build.ORT_FILES["package/dist/ort-wasm-simd.wasm"]
    assert build.sri(wasm) == pinned
    assert pinned in (ROOT / "web" / "ort-loader.js").read_text()
