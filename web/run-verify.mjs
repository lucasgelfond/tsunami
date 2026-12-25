// Automated Chrome Canary CDP runner for Tsunami WebGPU + WebNN verification & benchmarking.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 8791);
const CDP_PORT = Number(process.env.CDP_PORT || 9229);
const PROFILE = '/tmp/tsunami-cdp-verify-profile';

const CHROME = fs.existsSync('/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary')
  ? '/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary'
  : '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

fs.mkdirSync(PROFILE, { recursive: true });
fs.writeFileSync(
  path.join(PROFILE, 'Local State'),
  JSON.stringify({
    browser: {
      enabled_labs_experiments: [
        'webnn-coreml@1',
        'webnn-coreml-explicit-gpu-or-npu@1',
        'web-machine-learning-neural-network@1',
      ],
    },
  }),
);

const server = spawn(process.execPath, [path.join(__dirname, 'serve.mjs')], {
  env: { ...process.env, PORT: String(PORT) },
  stdio: 'inherit',
});

await new Promise((r) => setTimeout(r, 700));

const mode = process.argv[2] || 'all';
const isKernelsMode = mode === 'kernels';
const targetPagePath = isKernelsMode
  ? '/web/tests/kernel-microtests/index.html'
  : '/web/tests/universal-bench/index.html';

const chrome = spawn(CHROME, [
  `--remote-debugging-port=${CDP_PORT}`,
  '--enable-unsafe-webgpu',
  '--no-first-run',
  '--no-default-browser-check',
  '--disable-gpu-sandbox',
  `--user-data-dir=${PROFILE}`,
  `http://localhost:${PORT}${targetPagePath}`,
], { stdio: 'ignore' });

async function waitForCdp() {
  for (let i = 0; i < 60; i++) {
    try {
      const resp = await fetch(`http://127.0.0.1:${CDP_PORT}/json/list`);
      const pages = await resp.json();
      const page = pages.find((p) => p.type === 'page' && p.url.includes(isKernelsMode ? 'kernel-microtests' : 'universal-bench'));
      if (page && page.webSocketDebuggerUrl) return page.webSocketDebuggerUrl;
    } catch {}
    await new Promise((r) => setTimeout(r, 300));
  }
  throw new Error('Timed out waiting for Chrome CDP target');
}

function connectCdp(wsUrl) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsUrl);
    let nextId = 1;
    const pending = new Map();
    ws.addEventListener('open', () => {
      const send = (method, params = {}) => new Promise((res, rej) => {
        const id = nextId++;
        pending.set(id, { res, rej });
        ws.send(JSON.stringify({ id, method, params }));
      });
      resolve({ ws, send });
    });
    ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id && pending.has(msg.id)) {
        const { res, rej } = pending.get(msg.id);
        pending.delete(msg.id);
        if (msg.error) rej(new Error(msg.error.message));
        else res(msg.result);
      } else if (msg.method === 'Runtime.consoleAPICalled') {
        const text = msg.params.args.map((a) => a.value ?? a.description ?? '').join(' ');
        console.log('[browser]', text);
      } else if (msg.method === 'Runtime.exceptionThrown') {
        console.error('[browser exception]', JSON.stringify(msg.params.exceptionDetails));
      }
    });
    ws.addEventListener('error', reject);
  });
}

async function evalJs(send, expression) {
  const res = await send('Runtime.evaluate', {
    expression,
    awaitPromise: true,
    returnByValue: true,
  });
  if (res.exceptionDetails) {
    throw new Error(`Browser eval error: ${res.exceptionDetails.exception?.description || res.exceptionDetails.text}`);
  }
  return res.result?.value;
}

try {
  const wsUrl = await waitForCdp();
  const { ws, send } = await connectCdp(wsUrl);
  await send('Runtime.enable');

  const readyFlag = isKernelsMode ? 'window.__microReady' : 'window.__harnessReady';
  for (let i = 0; i < 40; i++) {
    const ready = await evalJs(send, `Boolean(${readyFlag})`);
    if (ready) break;
    await new Promise((r) => setTimeout(r, 200));
  }

  const results = {};

  if (isKernelsMode) {
    results.webgpuMicro = await evalJs(send, 'window.runWebGpuKernelMicrotests()');
    results.webnnMicro = await evalJs(send, 'window.runWebNnKernelMicrotests()');
    results.liveMoeE2e = await evalJs(send, 'window.runLiveMoeE2eTest()');
    results.webnnDecoderE2e = await evalJs(send, 'window.runWebNnDecoderE2eTest()');
  }

  if (mode === 'all' || mode === 'models') {
    results.qwen25 = await evalJs(send, `window.runDecoderModel({
      name: 'Qwen2.5-0.5B-Instruct (Q4_K_M, headDim=64, QKV bias, 7:1 GQA)',
      url: '/web/models/test-models/qwen2.5-0.5b-instruct-q4_k_m.gguf',
      prompt: 'Write a short Python function to compute the factorial of a positive integer.',
      maxNewTokens: 48,
      checkFullParity: true,
    })`);

    results.gemma3 = await evalJs(send, `window.runDecoderModel({
      name: 'Gemma-3-1B-IT (Q4_K_M, headDim=256, GeGLU, sqrt(H), SWA+Global, sandwich norm, SPM)',
      url: '/web/models/test-models/gemma-3-1b-it-Q4_K_M.gguf',
      prompt: 'Write a short Python function to compute the factorial of a positive integer.',
      maxNewTokens: 48,
      checkFullParity: true,
    })`);

    results.nanbeige = await evalJs(send, `window.runDecoderModel({
      name: 'Nanbeige4.3-3B (Q4_K_M mixed Q4K/Q5K/Q6K/Q8, num_loops=2, interleaved RoPE, untied 166k, SPM)',
      url: '/web/models/test-models/Nanbeige4.3-3B-Q4_K_M.gguf',
      prompt: 'Write a short Python function to compute the factorial of a positive integer.',
      maxNewTokens: 48,
      checkFullParity: true,
    })`);
  }

  if (mode === 'all' || mode === 'spec') {
    results.lfm3 = await evalJs(send, `window.runSpeculativeBench({
      name: 'LFM3-1.7B + DFlash2',
      targetUrl: '/web/models/lfm3/LFM3-1.7B-QAD-Q4_0.gguf',
      draftUrl: '/web/models/lfm3/LFM3-1.7B-DFlash2.safetensors',
      tokenizerUrl: '/web/models/lfm3/tokenizer.json',
      maxNewTokens: 96,
      webnnQuantize: 'int8',
      adaptiveHorizon: false,
    })`);

    results.qwen3 = await evalJs(send, `window.runSpeculativeBench({
      name: 'Qwen3-4B + DFlash-b16',
      targetUrl: '/web/models/Qwen3-4B-Q4_0.gguf',
      draftUrl: '/web/models/Qwen3-4B-DFlash-b16.safetensors',
      tokenizerUrl: '/web/models/qwen3-tokenizer.json',
      maxNewTokens: 96,
      webnnQuantize: 'int8',
      adaptiveHorizon: true,
    })`);
  }

  console.log('\n=== SUMMARY JSON ===');
  console.log(JSON.stringify(results, null, 2));
  ws.close();
} finally {
  chrome.kill('SIGTERM');
  server.kill('SIGTERM');
}
