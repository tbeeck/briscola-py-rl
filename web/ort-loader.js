/**
 * onnxruntime-web setup from the vendored copy in vendor/ (no network, works from file://).
 *
 * vendor/ holds onnxruntime-web 1.18.0's single-threaded build, ort.wasm-core.min.js,
 * which bundles its own loader and only needs the .wasm binary. Browsers can't fetch
 * files from file://, so build.py embeds the binary as base64 in
 * vendor/ort-wasm-simd.wasm.js. Here we decode it, check its SHA-384 against the
 * value pinned below, and give ORT a blob: URL to it.
 *
 * Both scripts are loaded the first time a model is needed, so games against the
 * heuristic or random bot don't pay for the 14 MB file. build.py checks the npm
 * tarball and both files against pinned hashes when regenerating vendor/, and
 * tests/web_parity_test.py rechecks the checked-in files.
 */
const BriscolaOrt = (() => {
  const WASM_SHA384 = "sha384-fRaLGPIzvF2phGW4iOtonTas/h/+gi5pnuRbYIFDHMAY6wl8PjBiOd42lVUpDaNd";

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const el = document.createElement("script");
      el.src = src;
      el.onload = resolve;
      el.onerror = () => reject(new Error(`could not load ${src}`));
      document.head.appendChild(el);
    });
  }

  async function verify(bytes) {
    if (!crypto.subtle) {
      console.warn("crypto.subtle unavailable: skipping the wasm checksum");
      return;
    }
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-384", bytes));
    let bin = "";
    for (const b of digest) bin += String.fromCharCode(b);
    if ("sha384-" + btoa(bin) !== WASM_SHA384) throw new Error("vendored wasm checksum mismatch");
  }

  let ready = null;

  /** Resolves once the global `ort` is loaded and configured. Safe to call repeatedly. */
  function initOrt() {
    if (!ready) {
      ready = (async () => {
        await Promise.all([loadScript("vendor/ort.wasm-core.min.js"), loadScript("vendor/ort-wasm-simd.wasm.js")]);
        const bytes = Uint8Array.from(atob(window.ORT_WASM_SIMD_BASE64), (ch) => ch.charCodeAt(0));
        delete window.ORT_WASM_SIMD_BASE64;
        await verify(bytes);
        const url = URL.createObjectURL(new Blob([bytes], { type: "application/wasm" }));
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.simd = true;
        ort.env.wasm.proxy = false;
        ort.env.wasm.wasmPaths = { "ort-wasm-simd.wasm": url };
      })();
      ready.catch(() => (ready = null));
    }
    return ready;
  }

  return { initOrt };
})();
