// Playwright sequential 3-way benchmark runner + lossless-frame ffmpeg side-by-side compositor.
//
// Usage:
//   node web/bench-video.mjs                     # default: model=lfm3, 4 prompts
//   node web/bench-video.mjs --model=lfm3 --max-tokens=112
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
const OUT_WIDTH = Number(parseArg('width', '0')); // 0 = full native 1802px
const DEFAULT_MAX_TOKENS = MODEL === 'nanbeige' ? 120 : (STREAMS === 2 ? 220 : 260);
const MAX_TOKENS = Number(parseArg('max-tokens', String(DEFAULT_MAX_TOKENS)));
const DEFAULT_NUM_PROMPTS = STREAMS === 2 ? 4 : (MODEL === 'nanbeige' ? 4 : 8);
const NUM_PROMPTS = Number(parseArg('prompts', String(DEFAULT_NUM_PROMPTS)));
const PORT = Number(parseArg('port', '8795'));
const DEFAULT_OUT = STREAMS === 2
  ? `web/demo/${MODEL}-2stream-3way-comparison.mp4`
  : `web/demo/${MODEL}-3way-comparison.mp4`;
const OUT_MP4 = path.resolve(ROOT, parseArg('out', DEFAULT_OUT));
const OUT_JSON = OUT_MP4.replace(/\.mp4$/i, '.json');
const WORK_DIR = `/tmp/tsunami-bench-video-${MODEL}${STREAMS === 2 ? '-2stream' : ''}`;
const PROFILE_BASE = `/tmp/tsunami-pw-video-profile`;

const PANEL_W = 600;
const PANEL_H = 900;
const HEADER_H = 74;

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

fs.rmSync(WORK_DIR, { recursive: true, force: true });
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

function runFfmpeg(args) {
  execFileSync('ffmpeg', ['-y', ...args], { stdio: 'inherit' });
}

async function renderHeaderBanner(titleText, outPng) {
  const ctx = await chromium.launchPersistentContext(`${PROFILE_BASE}-hdr`, {
    executablePath: CHROME_PATH,
    headless: true,
    viewport: { width: PANEL_W * 3 + 2, height: HEADER_H },
    deviceScaleFactor: 1,
  });
  try {
    const page = ctx.pages()[0] || await ctx.newPage();
    await page.setContent(`<!doctype html>
      <html>
      <head>
        <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&display=swap" rel="stylesheet" />
        <style>
          * { box-sizing: border-box; margin: 0; padding: 0; }
          body {
            position: relative;
            width: ${PANEL_W * 3 + 2}px;
            height: ${HEADER_H}px;
            background: #111112;
            color: #ececef;
            font-family: "IBM Plex Mono", ui-monospace, Menlo, monospace;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 0 24px;
            border-bottom: 1px solid #3a3a42;
          }
          h1 { font-size: 28px; font-weight: 700; letter-spacing: -0.025em; text-align: center; }
          span { position: absolute; right: 24px; font-size: 14px; color: #a0a0aa; }
        </style>
      </head>
      <body>
        <h1>${titleText}</h1>
        <span>${STREAMS === 2 ? '2 concurrent streams · real-time 1×' : 'real-time 1×'}</span>
      </body>
      </html>`, { waitUntil: 'networkidle' });
    await page.evaluate(() => document.fonts?.ready);
    await page.screenshot({ path: outPng });
  } finally {
    await ctx.close();
  }
}

async function recordEngine(engine, { baseTps = 0, prevTps = 0 } = {}) {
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

  const extraParams = [
    baseTps > 0 ? `base_tps=${baseTps}` : '',
    prevTps > 0 ? `prev_tps=${prevTps}` : '',
  ].filter(Boolean).join('&');
  const url = `http://localhost:${PORT}/web/demo/index.html?model=${MODEL}&engine=${engine}&panel=1&autoload=1&max_tokens=${MAX_TOKENS}&streams=${STREAMS}&blur=1.1${extraParams ? '&' + extraParams : ''}`;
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
  await page.waitForTimeout(350);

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

  const clipMp4 = path.join(WORK_DIR, `clip-${engine}.mp4`);
  runFfmpeg([
    '-f', 'concat', '-safe', '0', '-i', concatPath,
    '-vf', `fps=${FPS},scale=${PANEL_W}:${PANEL_H}:flags=lanczos,format=yuv420p`,
    '-c:v', 'libx264', '-crf', '16', '-preset', 'medium',
    clipMp4,
  ]);

  const durationSec = +(endTs / 1000).toFixed(2);
  console.log(`[${engine}] Done: ${result.overallTokPerSec} tok/s (${result.totalTokens} toks, wall ${durationSec}s, ${frames.length} frames)`);
  return { engine, clipMp4, durationSec, ...result };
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

  const runs = [];
  const ortRun = await recordEngine('ort');
  runs.push(ortRun);
  const gpuRun = await recordEngine('webgpu', { baseTps: ortRun.overallTokPerSec });
  runs.push(gpuRun);
  const aneRun = await recordEngine('webnn', { baseTps: ortRun.overallTokPerSec, prevTps: gpuRun.overallTokPerSec });
  runs.push(aneRun);

  const maxDur = Math.max(...runs.map((r) => r.durationSec));
  const targetDur = maxDur + 2.5; // Hold final frame 2.5s after slowest finishes

  const pads = runs.map((r) => Math.max(0, targetDur - r.durationSec).toFixed(2));
  const filter = [
    `[0:v]tpad=stop_mode=clone:stop_duration=${pads[0]},trim=duration=${targetDur.toFixed(2)},setpts=PTS-STARTPTS[v0]`,
    `[1:v]tpad=stop_mode=clone:stop_duration=${pads[1]},trim=duration=${targetDur.toFixed(2)},setpts=PTS-STARTPTS[v1]`,
    `[2:v]tpad=stop_mode=clone:stop_duration=${pads[2]},trim=duration=${targetDur.toFixed(2)},setpts=PTS-STARTPTS[v2]`,
    `color=c=#26262a:s=1x${PANEL_H}:r=30:d=${targetDur.toFixed(2)}[div1]`,
    `color=c=#26262a:s=1x${PANEL_H}:r=30:d=${targetDur.toFixed(2)}[div2]`,
    `[v0][div1][v1][div2][v2]hstack=inputs=5[body]`,
    `[3:v]fps=30,trim=duration=${targetDur.toFixed(2)},setpts=PTS-STARTPTS[hdr]`,
    OUT_WIDTH > 0
      ? `[hdr][body]vstack=inputs=2,scale=${OUT_WIDTH}:-2:flags=lanczos,format=yuv420p[out]`
      : `[hdr][body]vstack=inputs=2,format=yuv420p[out]`,
  ].join(';');

  console.log(`\n=== Compositing 3-way side-by-side MP4 (${targetDur.toFixed(1)}s${OUT_WIDTH > 0 ? `, width=${OUT_WIDTH}` : ', full 1802x974'}) -> ${OUT_MP4} ===`);
  runFfmpeg([
    '-i', runs[0].clipMp4,
    '-i', runs[1].clipMp4,
    '-i', runs[2].clipMp4,
    '-loop', '1', '-i', headerPng,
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
    videoPath: OUT_MP4,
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
