/* Camera safety detection. Runs entirely in the browser (edge AI): no video leaves the device.
 *
 *   Hands:        MediaPipe Hand Landmarker  -> any hand point inside the danger zone = alarm
 *   Fire, smoke:  YOLOv8n trained on D-Fire, run with ONNX Runtime Web -> repeated detections = alarm
 *
 * Model files live in vendor/models/ (created by scripts/setup_vision.py), so it works offline.
 * Used by the dashboard (laptop camera) and camera.html (phone camera).
 */
const BASE = new URL('./vendor/', import.meta.url).href;

const FIRE_EVERY_MS = 350;        // fire model runs about 3 times a second
const HAND_EVERY_MS = 50;         // hand model about 20 times a second
const FIRE_THRESH = { fire:0.35, smoke:0.45 };   // per-check confidence that counts as a hit
const MARGIN = 0.35;              // warning zone = danger zone grown by 35% on each side

export const DEFAULT_ZONE = { x:0.35, y:0.30, w:0.30, h:0.40 };

export class SafetyVision {
  constructor({ video, overlay, source = 'laptop', onChange }){
    this.video = video; this.overlay = overlay; this.source = source; this.onChange = onChange || (() => {});
    this.enabled = { hands:true, fire:true };
    this.ready = { hands:false, fire:false };
    this.errors = { hands:null, fire:null };
    this.zone = loadZone(source);
    this.hand = { level:'clear', points:[], insideFrames:0, lastInside:0, conf:0 };
    this.fireHist = { fire:[], smoke:[] };
    this.fireBoxes = [];
    this.status = { hand:'clear', fire:'clear', smoke:'clear', fireConf:0, smokeConf:0 };
    this.drawing = null; this.zoneMode = false;
    this._loop = this._loop.bind(this);
    this._bindZoneDrawing();
  }

  /* ---------- models ---------- */
  async loadModels(){
    await Promise.all([this._loadHands(), this._loadFire()]);
    this._emit();
  }
  async _loadHands(){
    try {
      const { FilesetResolver, HandLandmarker } = await import(BASE + 'mediapipe/vision_bundle.mjs');
      const files = await FilesetResolver.forVisionTasks(BASE + 'mediapipe/wasm');
      const opts = (delegate) => ({ baseOptions:{ modelAssetPath: BASE + 'models/hand_landmarker.task', delegate },
        runningMode:'VIDEO', numHands:2, minHandDetectionConfidence:0.5, minHandPresenceConfidence:0.5, minTrackingConfidence:0.5 });
      try { this.handModel = await HandLandmarker.createFromOptions(files, opts('GPU')); }
      catch { this.handModel = await HandLandmarker.createFromOptions(files, opts('CPU')); }
      this.ready.hands = true;
    } catch (e){
      this.errors.hands = 'Hand model not found. Run scripts/setup_vision.py once.';
      console.warn('hands', e);
    }
  }
  async _loadFire(){
    try {
      const mr = await fetch(BASE + 'models/fire_smoke.json');
      if (!mr.ok) throw Object.assign(new Error('missing'), { missing:true });
      const meta = await mr.json();
      this.fireMeta = { imgsz: meta.imgsz || 320, names: meta.names || { 0:'smoke', 1:'fire' } };
      // the model runs in a background worker so the page never freezes while it thinks
      this.fireWorker = new Worker(new URL('./fire-worker.js', import.meta.url), { type:'module' });
      this.firePending = new Map(); this.fireSeq = 0;
      await new Promise((resolve, reject) => {
        this.fireWorker.onmessage = e => {
          const m = e.data;
          if (m.type === 'ready') resolve();
          else if (m.type === 'error') reject(new Error(m.message));
          else if (m.type === 'result'){ const p = this.firePending.get(m.id); if (p){ this.firePending.delete(m.id); p(m); } }
        };
        this.fireWorker.onerror = e => reject(new Error(e.message || 'worker failed'));
        this.fireWorker.postMessage({ type:'init', base:BASE });
      });
      const s = this.fireMeta.imgsz;
      this.fireCanvas = Object.assign(document.createElement('canvas'), { width:s, height:s });
      this.fireCtx = this.fireCanvas.getContext('2d', { willReadFrequently:true });
      this.ready.fire = true;
    } catch (e){
      this.errors.fire = e.missing ? 'Fire model not found. Run scripts/setup_vision.py once.' : 'Fire model failed to load: ' + (e.message || e);
      console.warn('fire', e);
    }
  }

  /* ---------- camera ---------- */
  static async cameras(){
    try { return (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput'); }
    catch { return []; }
  }
  async start(deviceId, facingMode){
    this.stop();
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('This browser blocks the camera here. Use http://localhost or an https:// address.');
    const video = deviceId ? { deviceId:{ exact:deviceId } } : { facingMode: facingMode || 'user' };
    this.stream = await navigator.mediaDevices.getUserMedia({ video:{ ...video, width:{ ideal:960 }, height:{ ideal:540 } }, audio:false });
    this.video.srcObject = this.stream;
    await this.video.play();
    this.running = true; this._lastHand = 0; this._lastFire = 0;
    requestAnimationFrame(this._loop);
  }
  stop(){
    this.running = false;
    if (this.stream) this.stream.getTracks().forEach(t => t.stop());
    this.stream = null; this.video.srcObject = null;
    this.hand = { level:'clear', points:[], insideFrames:0, lastInside:0, conf:0 };
    this.fireHist = { fire:[], smoke:[] }; this.fireBoxes = [];
    this._update(); this._draw();
  }

  /* ---------- main loop ---------- */
  async _loop(now){
    if (!this.running) return;
    const v = this.video;
    if (v.readyState >= 2 && v.videoWidth){
      if (this.enabled.hands && this.ready.hands && now - this._lastHand >= HAND_EVERY_MS){
        this._lastHand = now;
        try { this._hands(this.handModel.detectForVideo(v, now)); } catch (e){ console.warn(e); }
      }
      if (!this.enabled.hands) this.hand = { ...this.hand, level:'clear', points:[] };
      if (this.enabled.fire && this.ready.fire && !this._fireBusy && now - this._lastFire >= FIRE_EVERY_MS){
        this._lastFire = now; this._fireBusy = true;
        this._fire().catch(e => console.warn(e)).finally(() => { this._fireBusy = false; });
      }
      if (!this.enabled.fire){ this.fireHist = { fire:[], smoke:[] }; this.fireBoxes = []; }
      this._update();
      this._draw();
    }
    requestAnimationFrame(this._loop);
  }

  _hands(res){
    const pts = (res.landmarks || []).flat();
    const z = this.zone, w = grow(z);
    const inside = pts.some(p => inRect(p, z)), near = pts.some(p => inRect(p, w));
    const h = this.hand, t = performance.now();
    h.points = pts;
    h.insideFrames = inside ? h.insideFrames + 1 : 0;
    if (h.insideFrames >= 2) { h.level = 'alarm'; h.lastInside = t; }
    else if (h.level === 'alarm' && t - h.lastInside < 600) { /* hold briefly to avoid flicker */ }
    else h.level = near || inside ? 'warning' : 'clear';
    h.conf = (res.handedness || []).flat().reduce((m, c) => Math.max(m, c.score || 0), 0);
  }

  async _fire(){
    const v = this.video, s = this.fireMeta.imgsz, ctx = this.fireCtx;
    const scale = Math.min(s / v.videoWidth, s / v.videoHeight);
    const dw = v.videoWidth * scale, dh = v.videoHeight * scale, ox = (s - dw) / 2, oy = (s - dh) / 2;
    ctx.fillStyle = 'rgb(114,114,114)'; ctx.fillRect(0, 0, s, s);
    ctx.drawImage(v, ox, oy, dw, dh);
    const buffer = ctx.getImageData(0, 0, s, s).data.buffer, id = ++this.fireSeq;
    const out = await new Promise(res => { this.firePending.set(id, res); this.fireWorker.postMessage({ type:'run', id, size:s, buffer }, [buffer]); });
    if (out.error) throw new Error(out.error);
    const [, C, N] = out.dims, d = out.data, nc = C - 4, boxes = [];
    for (let i = 0; i < N; i++){
      let best = 0, cls = 0;
      for (let c = 0; c < nc; c++){ const sc = d[(4 + c) * N + i]; if (sc > best){ best = sc; cls = c; } }
      if (best < 0.15) continue;
      const cx = d[i], cy = d[N + i], bw = d[2 * N + i], bh = d[3 * N + i];
      boxes.push({ cls, name: String(this.fireMeta.names[cls] ?? cls).toLowerCase(), conf: best,
        x:(cx - bw / 2 - ox) / dw, y:(cy - bh / 2 - oy) / dh, w:bw / dw, h:bh / dh });
    }
    this.fireBoxes = nms(boxes, 0.45);
    for (const k of ['fire', 'smoke']){
      const m = this.fireBoxes.filter(b => b.name === k).reduce((a, b) => Math.max(a, b.conf), 0);
      const hist = this.fireHist[k]; hist.push(m); if (hist.length > 5) hist.shift();
    }
  }

  _update(){
    const prev = JSON.stringify(this.status);
    const lvl = k => {
      const hits = this.fireHist[k].filter(c => c >= FIRE_THRESH[k]).length;
      return hits >= 2 ? 'alarm' : hits >= 1 || Math.max(0, ...this.fireHist[k]) >= 0.2 ? 'warning' : 'clear';   // 2 hits in the last 5 checks = alarm
    };
    this.status = {
      hand: this.hand.level, fire: lvl('fire'), smoke: lvl('smoke'),
      fireConf: Math.max(0, ...this.fireHist.fire), smokeConf: Math.max(0, ...this.fireHist.smoke),
      handConf: this.hand.conf
    };
    if (JSON.stringify(this.status) !== prev) this._emit();
  }
  _emit(){ this.onChange({ ...this.status, ready:{ ...this.ready }, errors:{ ...this.errors }, running:!!this.running }); }

  /* ---------- drawing ---------- */
  _draw(){
    const c = this.overlay, v = this.video;
    const r = c.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    if (c.width !== Math.round(r.width * dpr) || c.height !== Math.round(r.height * dpr)){ c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr); }
    const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, r.width, r.height);
    // map normalized video coords to the displayed (object-fit: contain) video area
    const vw = v.videoWidth || 16, vh = v.videoHeight || 9, sc = Math.min(r.width / vw, r.height / vh);
    const W = vw * sc, H = vh * sc, X0 = (r.width - W) / 2, Y0 = (r.height - H) / 2;
    const P = (x, y) => [X0 + x * W, Y0 + y * H];
    this._map = { X0, Y0, W, H };
    const z = this.drawing || this.zone, w = grow(z);
    const danger = this.status.hand === 'alarm';
    g.setLineDash([6, 4]); g.lineWidth = 1.5; g.strokeStyle = '#E0A800';
    g.strokeRect(...P(w.x, w.y), w.w * W, w.h * H);
    g.setLineDash([]); g.lineWidth = danger ? 4 : 2.5; g.strokeStyle = '#B3142B';
    if (danger){ g.fillStyle = 'rgba(179,20,43,0.22)'; g.fillRect(...P(z.x, z.y), z.w * W, z.h * H); }
    g.strokeRect(...P(z.x, z.y), z.w * W, z.h * H);
    label(g, 'Danger zone', ...P(z.x, z.y), '#B3142B');
    // hand points
    for (const p of this.hand.points){
      const [x, y] = P(p.x, p.y);
      g.fillStyle = inRect(p, z) ? '#B3142B' : inRect(p, w) ? '#C7991C' : '#1D4E89';
      g.beginPath(); g.arc(x, y, 3.5, 0, Math.PI * 2); g.fill();
    }
    // fire and smoke boxes
    for (const b of this.fireBoxes){
      if (b.conf < 0.2) continue;
      const col = b.name === 'fire' ? '#E4572E' : '#55606B';
      g.lineWidth = 2.5; g.strokeStyle = col; g.strokeRect(...P(b.x, b.y), b.w * W, b.h * H);
      label(g, `${b.name} ${Math.round(b.conf * 100)}%`, ...P(b.x, b.y), col);
    }
  }

  /* ---------- danger zone: drag a box on the video ---------- */
  setZoneMode(on){ this.zoneMode = on; this.overlay.style.cursor = on ? 'crosshair' : ''; this.overlay.style.pointerEvents = on ? 'auto' : 'none'; }
  _bindZoneDrawing(){
    const c = this.overlay;
    c.style.pointerEvents = 'none';
    const norm = e => {
      const r = c.getBoundingClientRect(), m = this._map || { X0:0, Y0:0, W:r.width, H:r.height };
      return { x: clamp01((e.clientX - r.left - m.X0) / m.W), y: clamp01((e.clientY - r.top - m.Y0) / m.H) };
    };
    c.addEventListener('pointerdown', e => { if (!this.zoneMode) return; c.setPointerCapture(e.pointerId); this._start = norm(e); this.drawing = { ...this._start, w:0, h:0 }; });
    c.addEventListener('pointermove', e => {
      if (!this.drawing) return; const p = norm(e), s = this._start;
      this.drawing = { x:Math.min(s.x, p.x), y:Math.min(s.y, p.y), w:Math.abs(p.x - s.x), h:Math.abs(p.y - s.y) };
      if (!this.running) this._draw();
    });
    c.addEventListener('pointerup', () => {
      if (!this.drawing) return;
      if (this.drawing.w > 0.03 && this.drawing.h > 0.03){ this.zone = this.drawing; saveZone(this.source, this.zone); }
      this.drawing = null; this.setZoneMode(false); this._emit(); if (!this.running) this._draw();
    });
  }

  /* small JPEG of what the camera sees, with the overlay, for the incident log */
  snapshot(maxW = 480, quality = 0.7){
    const v = this.video; if (!v.videoWidth) return null;
    const s = Math.min(1, maxW / v.videoWidth), cv = document.createElement('canvas');
    cv.width = Math.round(v.videoWidth * s); cv.height = Math.round(v.videoHeight * s);
    const g = cv.getContext('2d'); g.drawImage(v, 0, 0, cv.width, cv.height);
    const z = this.zone; g.strokeStyle = '#B3142B'; g.lineWidth = 3; g.strokeRect(z.x * cv.width, z.y * cv.height, z.w * cv.width, z.h * cv.height);
    for (const b of this.fireBoxes){ if (b.conf < 0.2) continue; g.strokeStyle = '#E4572E'; g.strokeRect(b.x * cv.width, b.y * cv.height, b.w * cv.width, b.h * cv.height); }
    for (const p of this.hand.points){ g.fillStyle = '#B3142B'; g.fillRect(p.x * cv.width - 2, p.y * cv.height - 2, 4, 4); }
    return cv.toDataURL('image/jpeg', quality);
  }
}

/* Sends detections to the backend: rising edges at once, then a heartbeat every second while active. */
export class SafetyReporter {
  constructor(vision, source, base = ''){ this.v = vision; this.source = source; this.base = base; this.sent = {}; this.ok = null;
    this.timer = setInterval(() => this.tick(true), 1000); }
  async post(kind, level, conf, snapshot){
    try {
      const r = await fetch(this.base + '/safety', { method:'POST', headers:{ 'Content-Type':'application/json' },
        body:JSON.stringify({ kind, level, confidence: conf ?? null, source:this.source, snapshot: snapshot || null }) });
      this.ok = r.ok; return r.ok ? await r.json() : null;
    } catch { this.ok = false; return null; }
  }
  /* possible fire or smoke the local model is unsure about: ask the cloud vision model (if a key is set) */
  async verify(kind, conf){
    const now = Date.now();
    if (this.verifyOff || now - (this.lastVerify || 0) < 6000) return;
    this.lastVerify = now;
    const snap = this.v.snapshot(640, 0.75); if (!snap) return;
    try {
      const r = await fetch(this.base + '/safety/verify', { method:'POST', headers:{ 'Content-Type':'application/json' },
        body:JSON.stringify({ kind, snapshot:snap, source:this.source, local_confidence:conf }) });
      const j = r.ok ? await r.json() : null;
      if (j && !j.checked && /NVIDIA_API_KEY/.test(j.reason || '')) this.verifyOff = true;   // no key: stop asking
      this.lastVerifyResult = j;
    } catch {}
  }
  tick(heartbeat = false){
    const s = this.v.status, cur = { hand:[s.hand, s.handConf], fire:[s.fire, s.fireConf], smoke:[s.smoke, s.smokeConf] };
    for (const [kind, [level, conf]] of Object.entries(cur)){
      const was = this.sent[kind] || 'clear';
      if (level !== was || (heartbeat && level !== 'clear')){
        const snap = level === 'alarm' && was !== 'alarm' ? this.v.snapshot() : null;
        if (level === 'warning' && kind !== 'hand') this.verify(kind, conf);
        this.post(kind, level, conf, snap);
        this.sent[kind] = level;
      }
    }
  }
  close(){ clearInterval(this.timer); }
}

/* ---------- helpers ---------- */
const clamp01 = v => Math.max(0, Math.min(1, v));
const inRect = (p, r) => p.x >= r.x && p.x <= r.x + r.w && p.y >= r.y && p.y <= r.y + r.h;
function grow(z){ const mx = z.w * MARGIN, my = z.h * MARGIN; const x = clamp01(z.x - mx), y = clamp01(z.y - my);
  return { x, y, w: clamp01(z.x + z.w + mx) - x, h: clamp01(z.y + z.h + my) - y }; }
function iou(a, b){ const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y), x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1); return i / (a.w * a.h + b.w * b.h - i || 1); }
function nms(boxes, thr){ boxes.sort((a, b) => b.conf - a.conf); const keep = [];
  for (const b of boxes) if (keep.every(k => k.cls !== b.cls || iou(k, b) < thr)) keep.push(b); return keep.slice(0, 20); }
function label(g, text, x, y, col){ g.font = '600 12px Barlow, Bahnschrift, "Segoe UI", sans-serif';
  const w = g.measureText(text).width + 10; g.fillStyle = col; g.fillRect(x, Math.max(0, y - 18), w, 18);
  g.fillStyle = '#fff'; g.textBaseline = 'middle'; g.fillText(text, x + 5, Math.max(9, y - 9)); }
function loadZone(src){ try { const z = JSON.parse(localStorage.getItem('dtwin-zone-' + src)); if (z && z.w > 0) return z; } catch {} return { ...DEFAULT_ZONE }; }
function saveZone(src, z){ try { localStorage.setItem('dtwin-zone-' + src, JSON.stringify(z)); } catch {} }
