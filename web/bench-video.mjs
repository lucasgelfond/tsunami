// Playwright sequential 3-way benchmark runner + lossless-frame ffmpeg side-by-side compositor.
//
// Usage:
//   node web/bench-video.mjs                     # default: model=lfm3, 4 prompts
//   node web/bench-video.mjs --model=lfm3 --max-tokens=112
//   node web/bench-video.mjs --model=lfm3 --streams=2 --composite-only   # re-edit the last recording
//
// Runs sequentially (zero GPU/RAM contention):
//   1. ONNXRuntime (WebGPU main model, no drafter)
//   2. Tsunami / Magnitude (WebGPU main model, WebGPU drafter)
//   3. Tsunami / Magnitude (WebGPU main model, WebNN drafter)
//
// Captures exact wall-clock PNG screencast frames via Playwright CDP, encodes per-engine
// clips, and composites a synchronized 3-up side-by-side MP4 with ffmpeg.

import { chromium } from 'playwright-core';
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

function parseArg(name, fallback) {
  const prefix = `--${name}=`;
  const hit = process.argv.find((a) => a.startsWith(prefix));
  return hit ? hit.slice(prefix.length) : fallback;
}

const MODEL = parseArg('model', 'lfm3');
const STREAMS = Math.max(1, Math.min(2, Number(parseArg('streams', '1'))));
const OUT_WIDTH = Number(parseArg('width', '0')); // 0 = full native 1440px
const DEFAULT_MAX_TOKENS = MODEL === 'nanbeige' ? 120 : (STREAMS === 2 ? 220 : 260);
const MAX_TOKENS = Number(parseArg('max-tokens', String(DEFAULT_MAX_TOKENS)));
const DEFAULT_NUM_PROMPTS = STREAMS === 2 ? 4 : (MODEL === 'nanbeige' ? 4 : 8);
const NUM_PROMPTS = Number(parseArg('prompts', String(DEFAULT_NUM_PROMPTS)));
const COMPOSITE_ONLY = process.argv.includes('--composite-only');
const PORT = Number(parseArg('port', '8795'));
const DEFAULT_OUT = STREAMS === 2
  ? `web/demo/${MODEL}-2stream-3way-comparison.mp4`
  : `web/demo/${MODEL}-3way-comparison.mp4`;
const OUT_MP4 = path.resolve(ROOT, parseArg('out', DEFAULT_OUT));
const OUT_JSON = OUT_MP4.replace(/\.mp4$/i, '.json');
const WORK_DIR = `/tmp/tsunami-bench-video-${MODEL}${STREAMS === 2 ? '-2stream' : ''}`;
const PROFILE_BASE = `/tmp/tsunami-pw-video-profile`;

const PANEL_W = 480;
const PANEL_H = 992;
const HEADER_H = 88;

const CHROME_PATH = fs.existsSync('/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary')
  ? '/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary'
  : '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

// Varied prompts sized per model so each comparison runs ~25-32s and averages flatten out cleanly.
const ALL_PROMPTS = [
  'Write a clean Python implementation of a binary search tree with insert, search, and in-order traversal methods.',
  'Implement a concise TypeScript LRU cache class with get, set, and fixed capacity using Map.',
  'Extract every person, company, role, and date as compact JSON only: "On March 3, 2025, Priya Raman left Northwind Labs as VP Engineering to join Open Source Initiative."',
  'Write a Python function parse_iso_duration(s: str) that parses strings like "P3DT4H12M30S" into a datetime.timedelta with validation.',
  'Write a SQL query using a CTE to find the top 3 customers by total spend in each region over the last 90 days from orders(id, customer_id, region, amount, created_at).',
  'Implement a Python min-heap priority queue class with push, pop, peek, and heapify without using heapq.',
  'Write a TypeScript debounce function with leading and trailing edge options plus a cancel() method.',
  'Write a Python topological sort using Kahn\'s algorithm that detects cycles and raises ValueError.',
];
const PROMPTS = ALL_PROMPTS.slice(0, Math.max(1, Math.min(ALL_PROMPTS.length, NUM_PROMPTS)));

const MODEL_TITLES = {
  lfm3: 'LFM 3 1.7B',
  nanbeige: 'Nanbeige 4.3 3B',
  qwen3: 'Qwen 3 4B',
};

if (!COMPOSITE_ONLY) fs.rmSync(WORK_DIR, { recursive: true, force: true });
fs.mkdirSync(WORK_DIR, { recursive: true });

function seedWebNnProfile(profileDir) {
  fs.mkdirSync(profileDir, { recursive: true });
  fs.writeFileSync(
    path.join(profileDir, 'Local State'),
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
}

async function launchPanelContext(engine) {
  const profileDir = `${PROFILE_BASE}-${engine}`;
  seedWebNnProfile(profileDir);
  return chromium.launchPersistentContext(profileDir, {
    executablePath: CHROME_PATH,
    headless: false,
    viewport: { width: PANEL_W, height: PANEL_H },
    deviceScaleFactor: 1,
    args: [
      '--enable-unsafe-webgpu',
      '--disable-gpu-sandbox',
      '--no-first-run',
      '--no-default-browser-check',
      `--window-size=${PANEL_W},${PANEL_H + 88}`,
    ],
  });
}

const clipPath = (engine) => path.join(WORK_DIR, `clip-${engine}.mp4`);

function runFfmpeg(args) {
  execFileSync('ffmpeg', ['-y', ...args], { stdio: 'inherit' });
}

// Average GPU utilization over 10 s must be at or below this before an engine is recorded.
const MAX_IDLE_GPU_PCT = 15;

function gpuUtilizationPct() {
  const out = execFileSync('ioreg', ['-r', '-c', 'IOAccelerator', '-d', '1'], { encoding: 'utf8' });
  return Number(/"Device Utilization %"=(\d+)/.exec(out)[1]);
}

async function waitForIdleGpu() {
  for (;;) {
    let sum = 0;
    for (let i = 0; i < 10; i++) {
      await new Promise((r) => setTimeout(r, 1000));
      sum += gpuUtilizationPct();
    }
    const avg = sum / 10;
    console.log(`GPU utilization ${avg.toFixed(0)}%${avg > MAX_IDLE_GPU_PCT ? ', waiting' : ''}`);
    if (avg <= MAX_IDLE_GPU_PCT) return avg;
  }
}

async function renderHeaderBanner(titleText, outPng) {
  const ctx = await chromium.launchPersistentContext(`${PROFILE_BASE}-hdr`, {
    executablePath: CHROME_PATH,
    headless: true,
    viewport: { width: PANEL_W * 3, height: HEADER_H },
    deviceScaleFactor: 1,
  });
  try {
    const page = ctx.pages()[0] || await ctx.newPage();
    const icon = fs.readFileSync(path.join(__dirname, 'demo/assets/icon-dark.svg'), 'utf8');
    await page.setContent(`<!doctype html>
      <link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,600&display=swap" rel="stylesheet" />
      <style>
        * { box-sizing: border-box; margin: 0; }
        body {
          display: flex;
          align-items: center;
          gap: 14px;
          height: ${HEADER_H}px;
          padding: 0 32px;
          background: #0c0c0c;
          border-bottom: 1px solid #ffffff1a;
          color: #f7f7f8;
          font-family: Inter, sans-serif;
          -webkit-font-smoothing: antialiased;
        }
        svg { width: 42px; height: 42px; }
        h1 { font-size: 31px; font-weight: 600; letter-spacing: -0.025em; }
      </style>
      ${icon}<h1>${titleText}</h1>`, { waitUntil: 'networkidle' });
    await page.evaluate(() => document.fonts?.ready);
    await page.screenshot({ path: outPng });
  } finally {
    await ctx.close();
  }
}

const exactTps = (run) => run.totalTokens / run.totalDecodeMs;

// Panels are recorded without comparisons. Each one is rendered here from the page's own
// markup, then overlaid once both of its engines have finished.
async function renderComparisons([ort, webgpu, webnn]) {
  const comparisons = [
    { id: 'webgpu-base', run: webgpu, ref: ort, column: 1 },
    { id: 'webnn-base', run: webnn, ref: ort, column: 2 },
    { id: 'webnn-prev', run: webnn, ref: webgpu, column: 2 },
  ];
  const ctx = await chromium.launchPersistentContext(`${PROFILE_BASE}-hdr`, {
    executablePath: CHROME_PATH,
    headless: true,
    viewport: { width: PANEL_W, height: PANEL_H },
    deviceScaleFactor: 1,
  });
  try {
    const page = ctx.pages()[0] || await ctx.newPage();
    const overlays = [];
    for (const { id, run, ref, column } of comparisons) {
      const pct = (exactTps(run) / exactTps(ref) - 1) * 100;
      await page.goto(`http://localhost:${PORT}/web/demo/index.html?model=${MODEL}&engine=${run.engine}&panel=1&streams=${STREAMS}`, { waitUntil: 'networkidle' });
      await page.evaluate(({ id, text }) => {
        document.getElementById(`pct-${id}`).textContent = text;
        document.getElementById(`delta-${id}`).classList.add('ready');
        return document.fonts.ready;
      }, { id, text: `${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%` });
      const box = await page.locator(`#delta-${id}`).boundingBox();
      // yuv420p overlays need even offsets.
      const x = Math.floor(box.x / 2) * 2;
      const y = Math.floor(box.y / 2) * 2;
      const png = path.join(WORK_DIR, `delta-${id}.png`);
      await page.screenshot({
        path: png,
        clip: { x, y, width: Math.ceil(box.x + box.width - x), height: Math.ceil(box.y + box.height - y) },
      });
      overlays.push({
        png,
        x: column * PANEL_W + x,
        y: HEADER_H + y,
        showAt: Math.max(run.durationSec, ref.durationSec),
      });
    }
    return overlays;
  } finally {
    await ctx.close();
  }
}

async function recordEngine(engine) {
  console.log(`\n=== [${engine}] Launching Chrome Canary via Playwright ===`);
  const frameDir = path.join(WORK_DIR, `frames-${engine}`);
  fs.mkdirSync(frameDir, { recursive: true });

  const ctx = await launchPanelContext(engine);
  const page = ctx.pages()[0] || await ctx.newPage();
  page.on('console', (msg) => {
    if (msg.type() === 'error' || msg.type() === 'warning') {
      console.log(`[${engine} console.${msg.type()}]`, msg.text());
    }
  });
  page.on('pageerror', (err) => console.error(`[${engine} pageerror]`, err.message));

  const url = `http://localhost:${PORT}/web/demo/index.html?model=${MODEL}&engine=${engine}&panel=1&autoload=1&max_tokens=${MAX_TOKENS}&streams=${STREAMS}&blur=0.9`;
  await page.goto(url, { waitUntil: 'domcontentloaded' });

  // Wait for fonts + model load + warmup to finish BEFORE recording starts!
  await page.waitForFunction(
    () => Boolean(window.__tsunamiAppReady || window.__tsunamiAppError),
    null,
    { timeout: 600_000 },
  );
  const loadErr = await page.evaluate(() => window.__tsunamiAppError || null);
  if (loadErr) throw new Error(`[${engine}] model load failed: ${loadErr}`);
  await page.evaluate(() => document.fonts?.ready);
  const idleGpuPct = await waitForIdleGpu();

  // Start exact wall-clock PNG screencast right as Prompt 1 starts!
  const cdp = await ctx.newCDPSession(page);
  const frames = []; // { file, ts }
  let frameIdx = 0;
  const tStart = performance.now();

  // Capture initial frame at t = 0
  const initFile = path.join(frameDir, `f_${String(frameIdx++).padStart(6, '0')}.png`);
  await page.screenshot({ path: initFile });
  frames.push({ file: initFile, ts: 0 });

  cdp.on('Page.screencastFrame', async (ev) => {
    const ts = Math.max(0, performance.now() - tStart);
    const fpath = path.join(frameDir, `f_${String(frameIdx++).padStart(6, '0')}.png`);
    fs.writeFileSync(fpath, Buffer.from(ev.data, 'base64'));
    frames.push({ file: fpath, ts });
    try {
      await cdp.send('Page.screencastFrameAck', { sessionId: ev.sessionId });
    } catch {}
  });

  await cdp.send('Page.startScreencast', {
    format: 'png',
    maxWidth: PANEL_W,
    maxHeight: PANEL_H,
    everyNthFrame: 1,
  });

  let result;
  if (STREAMS === 2) {
    console.log(`[${engine}] Running continuous 2-stream queue (${PROMPTS.length} prompts, maxNewTokens=${MAX_TOKENS}/prompt)...`);
    result = await page.evaluate(
      ({ prompts, maxNewTokens }) => window.__tsunamiBench.runContinuousDualPrompts(prompts, { maxNewTokens }),
      { prompts: PROMPTS, maxNewTokens: MAX_TOKENS },
    );
  } else {
    console.log(`[${engine}] Running ${PROMPTS.length} prompts (maxNewTokens=${MAX_TOKENS})...`);
    result = await page.evaluate(
      ({ prompts, maxNewTokens }) => window.__tsunamiBench.runPrompts(prompts, { maxNewTokens, pauseMs: 450 }),
      { prompts: PROMPTS, maxNewTokens: MAX_TOKENS },
    );
  }

  // Hold final state briefly and capture final lossless PNG
  await page.waitForTimeout(400);
  await cdp.send('Page.stopScreencast');
  const endTs = performance.now() - tStart;
  const endFile = path.join(frameDir, `f_${String(frameIdx++).padStart(6, '0')}.png`);
  await page.screenshot({ path: endFile });
  frames.push({ file: endFile, ts: endTs });

  await ctx.close();

  // Resample captured PNG frames onto an EXACT 30 FPS constant-frame-rate grid
  // (1.000x true wall-clock duration, zero drift or frame-duration clamping!)
  frames.sort((a, b) => a.ts - b.ts);
  const FPS = 30;
  const totalOutFrames = Math.max(1, Math.ceil((endTs / 1000) * FPS));
  const concatLines = [];
  let ptr = 0;
  for (let k = 0; k < totalOutFrames; k++) {
    const tMs = (k * 1000) / FPS;
    while (ptr + 1 < frames.length && frames[ptr + 1].ts <= tMs) ptr++;
    concatLines.push(`file '${frames[ptr].file}'`);
    concatLines.push(`duration ${(1 / FPS).toFixed(6)}`);
  }
  concatLines.push(`file '${frames[frames.length - 1].file}'`);

  const concatPath = path.join(WORK_DIR, `concat-${engine}.txt`);
  fs.writeFileSync(concatPath, concatLines.join('\n') + '\n');

  const clipMp4 = clipPath(engine);
  runFfmpeg([
    '-f', 'concat', '-safe', '0', '-i', concatPath,
    '-vf', `fps=${FPS},scale=${PANEL_W}:${PANEL_H}:flags=lanczos,format=yuv420p`,
    '-c:v', 'libx264', '-crf', '16', '-preset', 'medium',
    clipMp4,
  ]);

  const durationSec = +(endTs / 1000).toFixed(2);
  console.log(`[${engine}] Done: ${result.overallTokPerSec} tok/s (${result.totalTokens} toks, wall ${durationSec}s, ${frames.length} frames)`);
  return { engine, clipMp4, durationSec, idleGpuPct, ...result };
}

// Start local Tsunami dev server
const server = spawn(process.execPath, [path.join(__dirname, 'serve.mjs')], {
  env: { ...process.env, PORT: String(PORT) },
  stdio: 'inherit',
});
await new Promise((r) => setTimeout(r, 700));

try {
  const headerPng = path.join(WORK_DIR, 'header.png');
  await renderHeaderBanner(MODEL_TITLES[MODEL] || MODEL, headerPng);

  const runs = COMPOSITE_ONLY
    ? JSON.parse(fs.readFileSync(OUT_JSON, 'utf8')).runs.map((r) => ({ ...r, clipMp4: clipPath(r.engine) }))
    : [await recordEngine('ort'), await recordEngine('webgpu'), await recordEngine('webnn')];
  const overlays = await renderComparisons(runs);

  const maxDur = Math.max(...runs.map((r) => r.durationSec));
  const targetDur = maxDur + 4; // Hold the finished comparison for 4s

  const pads = runs.map((r) => Math.max(0, targetDur - r.durationSec).toFixed(2));
  const filter = [
    `[0:v]tpad=stop_mode=clone:stop_duration=${pads[0]},trim=duration=${targetDur.toFixed(2)},setpts=PTS-STARTPTS[v0]`,
    `[1:v]tpad=stop_mode=clone:stop_duration=${pads[1]},trim=duration=${targetDur.toFixed(2)},setpts=PTS-STARTPTS[v1]`,
    `[2:v]tpad=stop_mode=clone:stop_duration=${pads[2]},trim=duration=${targetDur.toFixed(2)},setpts=PTS-STARTPTS[v2]`,
    `[v0][v1][v2]hstack=inputs=3[body]`,
    `[3:v]fps=30,trim=duration=${targetDur.toFixed(2)},setpts=PTS-STARTPTS[hdr]`,
    `[hdr][body]vstack=inputs=2[o0]`,
    ...overlays.map(({ x, y, showAt }, i) => `[o${i}][${4 + i}:v]overlay=${x}:${y}:enable='gte(t,${showAt})'[o${i + 1}]`),
    `[o${overlays.length}]${OUT_WIDTH > 0 ? `scale=${OUT_WIDTH}:-2:flags=lanczos,` : ''}format=yuv420p[out]`,
  ].join(';');

  console.log(`\n=== Compositing 3-way side-by-side MP4 (${targetDur.toFixed(1)}s${OUT_WIDTH > 0 ? `, width=${OUT_WIDTH}` : ', full 1440x1080'}) -> ${OUT_MP4} ===`);
  runFfmpeg([
    '-i', runs[0].clipMp4,
    '-i', runs[1].clipMp4,
    '-i', runs[2].clipMp4,
    '-loop', '1', '-i', headerPng,
    ...overlays.flatMap(({ png }) => ['-i', png]),
    '-filter_complex', filter,
    '-map', '[out]',
    '-c:v', 'libx264', '-crf', '16', '-preset', 'medium', '-movflags', '+faststart',
    '-t', targetDur.toFixed(2),
    OUT_MP4,
  ]);

  const summary = {
    model: MODEL,
    title: MODEL_TITLES[MODEL] || MODEL,
    maxTokensPerPrompt: MAX_TOKENS,
    prompts: PROMPTS,
    videoPath: path.relative(__dirname, OUT_MP4),
    videoDurationSec: +targetDur.toFixed(2),
    runs: runs.map(({ clipMp4, ...rest }) => rest),
  };
  fs.writeFileSync(OUT_JSON, JSON.stringify(summary, null, 2));

  // Extract 3 inspection key frames (start, mid, end) for visual QA
  for (const [label, ts] of [
    ['start', 1.2],
    ['mid', Math.min(targetDur * 0.4, runs[2].durationSec + 0.5)],
    ['end', Math.max(0.5, targetDur - 0.8)],
  ]) {
    runFfmpeg([
      '-ss', ts.toFixed(2),
      '-i', OUT_MP4,
      '-frames:v', '1',
      path.join(WORK_DIR, `qa-${label}.png`),
    ]);
  }

  console.log('\n=== 3-WAY BENCHMARK SUMMARY ===');
  console.log(JSON.stringify(summary, null, 2));
} finally {
  server.kill('SIGTERM');
}
