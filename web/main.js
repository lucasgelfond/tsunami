import initWasm, {
  get_wgsl_shader,
  plan_gguf_repack_json,
} from './pkg/tsunami_webgpu.js';
import { probeHardware, PagedMoeRunner } from './webgpu-runtime.js';
import { benchWebNnMlp } from './webnn-backend.js';

const logEl = document.getElementById('log');
const btnProbe = document.getElementById('btn-probe');
const btnBench = document.getElementById('btn-bench');
const btnWebnn = document.getElementById('btn-webnn');
const btnPlan = document.getElementById('btn-plan');
const urlInput = document.getElementById('gguf-url');

const log = (msg) => {
  logEl.textContent += `\n${msg}`;
};

const worker = new Worker('./opfs-worker.js', { type: 'module' });
let reqId = 0;
const pending = new Map();
worker.onmessage = (ev) => {
  const { id, ok, error, ...rest } = ev.data;
  const p = pending.get(id);
  if (!p) return;
  pending.delete(id);
  if (ok) p.resolve(rest);
  else p.reject(new Error(error));
};

function opfsCall(payload) {
  const id = ++reqId;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, ...payload });
  });
}

let state = null;

btnProbe.onclick = async () => {
  logEl.textContent = 'Initializing wasm + probing WebGPU & OPFS...';
  try {
    await initWasm();
    state = await probeHardware(opfsCall);
    log(JSON.stringify(state.profile, null, 2));
    log(`WebNN: ${state.webnn.note}`);
    btnBench.disabled = false;
    btnWebnn.disabled = !state.webnn.available;
    btnPlan.disabled = false;
  } catch (err) {
    log(`ERROR: ${err}`);
  }
};

btnBench.onclick = async () => {
  if (!state) return;
  log('\n--- Running Synthetic OLMoE-shaped OPFS -> WebGPU Streaming Benchmark ---');
  // OLMoE-1B-7B expert dimensions: hidden=2048, inter=1024, Q4_0 -> ~1.18 MiB per mat, ~3.55 MiB per expert
  const inDim = 2048;
  const outDim = 1024;
  const matBytes = (outDim * (inDim / 32)) * 18; // 1,179,648 B
  const align256 = (n) => (n + 255) & ~255;
  const gateOff = 0;
  const upOff = align256(matBytes);
  const downOff = align256(upOff + matBytes);
  const slotStrideBytes = (downOff + matBytes + 4095) & ~4095;
  const numExperts = 32;
  const numVramSlots = 8;
  const topK = 4;
  const batchTokens = 4; // Simulates continuous batch / 4-token speculative verify!

  const initRes = await opfsCall({
    type: 'bench_init',
    filename: 'olmoe_synth.tsu',
    numExperts,
    slotBytes: slotStrideBytes,
  });
  log(`Wrote ${numExperts} aligned expert bundles (${(initRes.totalBytes / 1048576).toFixed(1)} MiB) to OPFS in ${initRes.writeMs.toFixed(1)} ms`);

  const runner = new PagedMoeRunner(state.device, get_wgsl_shader('moe_slot_matmul_q4_0'), {
    numVramSlots,
    slotStrideBytes,
    inDim,
    outDim,
    topK,
    numExperts,
  });

  const slotTable = new Uint32Array(numExperts);
  const xData = new Float32Array(batchTokens * inDim).fill(0.05);
  const expertIds = new Uint32Array(batchTokens * topK);
  const expertWeights = new Float32Array(batchTokens * topK).fill(1.0 / topK);

  const tStart = performance.now();
  let totalReadMs = 0;
  for (let step = 0; step < 8; step++) {
    // Load 4 distinct experts for this layer step from OPFS into VRAM slots 0..3
    for (let k = 0; k < topK; k++) {
      const eid = (step * topK + k) % numExperts;
      const read = await opfsCall({
        type: 'read_expert',
        filename: 'olmoe_synth.tsu',
        offset: eid * slotStrideBytes,
        byteLen: slotStrideBytes,
      });
      totalReadMs += read.readMs;
      runner.uploadSlot(k, new Uint8Array(read.buffer));
      slotTable[eid] = k;
      for (let t = 0; t < batchTokens; t++) expertIds[t * topK + k] = eid;
    }
    runner.updateSlotTable(slotTable);
    await runner.runStep({ xData, expertIds, expertWeights, batchTokens, gateOff, upOff, downOff });
  }
  const totalMs = performance.now() - tStart;
  const mbMoved = (8 * topK * slotStrideBytes) / 1048576;
  log(`8 MoE layer steps (B=${batchTokens}, topK=${topK}, ${mbMoved.toFixed(1)} MiB streamed):`);
  log(`  total: ${totalMs.toFixed(1)} ms | OPFS read: ${totalReadMs.toFixed(1)} ms | effective: ${(mbMoved / (totalMs / 1000)).toFixed(0)} MiB/s`);
};

btnWebnn.onclick = async () => {
  if (!state?.webnn?.available) return;
  const preferred = state.webnn.devices.includes('npu')
    ? 'npu'
    : state.webnn.devices.includes('gpu')
      ? 'gpu'
      : state.webnn.devices[0];
  log(`\n--- Running Experimental WebNN MLP Benchmark (device=${preferred}) ---`);
  try {
    const res = await benchWebNnMlp(state.webnn.contexts[preferred], {
      batch: 1,
      hidden: 1024,
      inter: 2048,
      iterations: 20,
    });
    log(`WebNN (${preferred}): compile=${res.compileMs.toFixed(1)} ms | avg step=${res.avgStepMs.toFixed(2)} ms (${res.iterations} iters)`);
  } catch (err) {
    log(`WebNN ERROR: ${err}`);
  }
};

btnPlan.onclick = async () => {
  if (!state) return;
  const url = urlInput.value.trim();
  if (!url) return;
  log(`\nFetching first 8 MiB header from ${url}...`);
  try {
    const resp = await fetch(url, { headers: { Range: 'bytes=0-8388607' } });
    const bytes = new Uint8Array(await resp.arrayBuffer());
    const result = JSON.parse(plan_gguf_repack_json(bytes, JSON.stringify(state.profile)));
    log(JSON.stringify({
      model: result.plan.spec.name,
      family: result.plan.spec.family,
      blocks: result.plan.spec.blocks.length,
      schedule_len: result.plan.spec.schedule.length,
      resident_mb: +(result.plan.resident_total_bytes / 1048576).toFixed(1),
      experts_count: result.plan.experts.length,
      experts_mb: +(result.plan.experts_total_bytes / 1048576).toFixed(1),
      max_layer_scratch_mb: +(result.plan.max_layer_scratch_bytes / 1048576).toFixed(1),
      budget: result.budget,
    }, null, 2));
  } catch (err) {
    log(`ERROR: ${err}`);
  }
};
