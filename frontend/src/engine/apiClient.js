/**
 * Unified API client that prefers the FastAPI backend when reachable (local GPU or Docker),
 * and seamlessly falls back to the standalone on-device Web Worker + Float32Array ResNet
 * for static deployments (GitHub Pages, Vercel, Netlify, mobile browsers).
 */

function getAppRootUrl() {
  const url = import.meta.url;
  if (url.includes('/assets/')) {
    return new URL('../', url).toString();
  }
  return `${window.location.origin}/`;
}

class AiApiClient {
  constructor() {
    this.mode = null; // 'server' | 'browser'
    this._detectPromise = null;
    this._worker = null;
    this._reqId = 0;
    this._pending = new Map();
  }

  _getWorker() {
    if (!this._worker) {
      this._worker = new Worker(new URL('./aiWorker.js', import.meta.url), { type: 'module' });
      this._worker.onmessage = (event) => {
        const { id, ok, data, error } = event.data;
        const entry = this._pending.get(id);
        if (!entry) return;
        this._pending.delete(id);
        if (ok) entry.resolve(data);
        else entry.reject(new Error(error));
      };
      this._worker.onerror = (err) => {
        for (const entry of this._pending.values()) {
          entry.reject(new Error(err.message || 'AI Worker crashed'));
        }
        this._pending.clear();
      };
    }
    return this._worker;
  }

  _callWorker(action, payload) {
    const worker = this._getWorker();
    const id = ++this._reqId;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      worker.postMessage({
        id,
        action,
        payload: { ...payload, baseUrl: getAppRootUrl() },
      });
    });
  }

  async detectMode() {
    if (this.mode) return this.mode;
    if (!this._detectPromise) {
      this._detectPromise = (async () => {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 1200);
        try {
          const res = await fetch('api/health', { signal: controller.signal });
          if (res.ok) {
            const ct = res.headers.get('content-type') || '';
            if (ct.includes('application/json')) {
              const data = await res.json();
              if (data?.status === 'ok') {
                this.mode = 'server';
                this._cachedHealth = data;
                return 'server';
              }
            }
          }
        } catch {
          // Static hosting (GitHub Pages / Vercel) -> fall back to on-device browser engine
        } finally {
          clearTimeout(timer);
        }
        this.mode = 'browser';
        return 'browser';
      })();
    }
    return this._detectPromise;
  }

  async getHealth() {
    const mode = await this.detectMode();
    if (mode === 'server') {
      return this._cachedHealth || (await fetch('api/health').then((r) => r.json()));
    }
    return {
      status: 'ok',
      mode: 'browser',
      device: 'browser-webworker',
      gpu_name: 'On-Device Browser AI (Standalone)',
      checkpoints: [{ name: 'best' }],
    };
  }

  async getTrainingHistory() {
    const mode = await this.detectMode();
    if (mode === 'server') {
      return fetch('api/training-history').then((r) => r.json());
    }
    try {
      const url = new URL('data/training_history.json', getAppRootUrl()).toString();
      const res = await fetch(url);
      if (!res.ok) return { available: false, history: [] };
      const data = await res.json();
      data.available = true;
      return data;
    } catch {
      return { available: false, history: [] };
    }
  }

  async getShowcaseGames() {
    const mode = await this.detectMode();
    if (mode === 'server') {
      return fetch('api/showcase-games').then((r) => r.json());
    }
    try {
      const url = new URL('data/showcase_games.json', getAppRootUrl()).toString();
      const res = await fetch(url);
      if (!res.ok) return { available: false, games: [] };
      const games = await res.json();
      return { available: true, games };
    } catch {
      return { available: false, games: [] };
    }
  }

  async analyze(payload) {
    const mode = await this.detectMode();
    if (mode === 'server') {
      const res = await fetch('api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(await res.text());
      return res.json();
    }
    return this._callWorker('analyze', payload);
  }

  async aiMove(payload) {
    const mode = await this.detectMode();
    if (mode === 'server') {
      const res = await fetch('api/ai-move', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(await res.text());
      return res.json();
    }
    return this._callWorker('ai-move', payload);
  }

  async solverMove(payload) {
    const mode = await this.detectMode();
    if (mode === 'server') {
      const res = await fetch('api/solver-move', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(await res.text());
      return res.json();
    }
    return this._callWorker('solver-move', payload);
  }

  async benchmarkMatch(payload) {
    const mode = await this.detectMode();
    if (mode === 'server') {
      const res = await fetch('api/benchmark/match', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(await res.text());
      return res.json();
    }
    return this._callWorker('benchmark-match', payload);
  }
}

export const apiClient = new AiApiClient();
