/* Runs the fire and smoke model off the main thread, so the dashboard and the 3D twin never stutter. */
let ort = null, session = null;

self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'init') {
    try {
      ort = await import(m.base + 'ort/ort.wasm.bundle.min.mjs');
      ort.env.wasm.wasmPaths = m.base + 'ort/';
      ort.env.wasm.numThreads = 1;
      session = await ort.InferenceSession.create(m.base + 'models/fire_smoke.onnx', { executionProviders: ['wasm'] });
      self.postMessage({ type: 'ready' });
    } catch (err) {
      self.postMessage({ type: 'error', message: String(err && err.message || err) });
    }
    return;
  }
  if (m.type === 'run') {
    try {
      const s = m.size, px = new Uint8ClampedArray(m.buffer), n = s * s, input = new Float32Array(3 * n);
      for (let i = 0; i < n; i++) {
        input[i] = px[i * 4] / 255; input[n + i] = px[i * 4 + 1] / 255; input[2 * n + i] = px[i * 4 + 2] / 255;
      }
      const feeds = { [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, s, s]) };
      const out = (await session.run(feeds))[session.outputNames[0]];
      const data = new Float32Array(out.data);
      self.postMessage({ type: 'result', id: m.id, dims: out.dims, data }, [data.buffer]);
    } catch (err) {
      self.postMessage({ type: 'result', id: m.id, error: String(err && err.message || err) });
    }
  }
};
