# Web player

Play Briscola in the browser against the trained ONNX models, the heuristic bot, or random play.
Plain HTML/CSS/JS with no build step, no network access and no server: open `web/index.html` directly.

You are always seat 0; who leads first is random. In 4 players (free-for-all) each opponent seat can use a
different strategy. "Show model hint" shows the model's probability for each card in your hand.

## Files

| File | Role |
|---|---|
| `engine.js` | Rules, 222-dim observation, heuristic and random bots, ported from the Python code |
| `app.js` | Game loop and UI |
| `ort-loader.js` | Loads the vendored onnxruntime-web and checks the wasm's SHA-384 |
| `models.json` | Models offered per player count (paths relative to the repo root) |
| `models.js` | Generated: those models embedded as base64 |
| `vendor/` | Generated: onnxruntime-web 1.18.0 |
| `build.py` | Regenerates `models.js` and `vendor/` |

Everything is plain scripts (no ES modules) and the models and wasm are embedded in `.js` files, because
browsers block module imports and `fetch()` on `file://`.

## Changing models

Edit `models.json`, then run `python web/build.py`. `tests/web_parity_test.py` fails if `models.js` is stale.

## Vendored onnxruntime-web

[onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web) 1.18.0 (MIT, Microsoft), the single-threaded
`ort.wasm-core.min.js` build. It bundles its own loader, so the only other file it needs is
`ort-wasm-simd.wasm`, which is checked in as base64 in `vendor/ort-wasm-simd.wasm.js` (14 MB). It is loaded
only when a model opponent or the hint is first used.

Checksums:
- `build.py` only writes `vendor/` from an npm tarball whose SHA-512 matches the registry's published
  integrity, and only if both files match their pinned SHA-384.
- `ort-loader.js` checks the decoded wasm's SHA-384 in the browser before using it.
- `tests/web_parity_test.py` rechecks the checked-in files against the pinned hashes.

To regenerate or upgrade:
```
npm pack onnxruntime-web@1.18.0
python web/build.py --vendor onnxruntime-web-1.18.0.tgz
```
For another version, update `ORT_VERSION`, `ORT_TARBALL_SHA512` (`npm view onnxruntime-web@X dist.integrity`)
and the `ORT_FILES` hashes in `build.py`, plus `WASM_SHA384` in `ort-loader.js`.

## Tests

`tests/web_parity_test.py` replays 300 Python games through `engine.js` (needs `node`; skipped otherwise)
and checks every observation, heuristic choice, trick winner and final score, so the browser feeds the
models the same input they were trained and evaluated on.
