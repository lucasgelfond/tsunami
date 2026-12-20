// Experimental WebNN backend & NPU/GPU drafter probe for Chrome Canary / Edge Dev.
//
// Enable in Chrome Canary:
//   chrome://flags/#web-machine-learning-neural-network
//   (macOS: also #webnn-coreml for ANE; Windows 11 24H2+: #webnn-onnxruntime for NPU / TensorRT-RTX)

export async function probeWebNN(gpuDevice = null) {
  if (typeof navigator === 'undefined' || !('ml' in navigator) || !navigator.ml) {
    return {
      available: false,
      devices: [],
      webgpuInterop: false,
      contexts: {},
      note: 'navigator.ml unavailable (enable chrome://flags/#web-machine-learning-neural-network in Chrome Canary)',
    };
  }

  const devices = [];
  const contexts = {};

  for (const deviceType of ['npu', 'gpu', 'cpu']) {
    try {
      const ctx = await navigator.ml.createContext({ deviceType, powerPreference: 'high-performance' });
      devices.push(deviceType);
      contexts[deviceType] = ctx;
    } catch {
      // Device type unsupported on this machine/flag configuration.
    }
  }

  let webgpuInterop = false;
  if (gpuDevice) {
    try {
      const interopCtx = await navigator.ml.createContext(gpuDevice);
      webgpuInterop = true;
      contexts.webgpu = interopCtx;
    } catch {
      webgpuInterop = false;
    }
  }

  return {
    available: devices.length > 0 || webgpuInterop,
    devices,
    webgpuInterop,
    contexts,
    note: devices.length
      ? `WebNN ready on: ${devices.join(', ')}${webgpuInterop ? ' (+ WebGPU interop)' : ''}`
      : 'navigator.ml exists, but no WebNN device contexts could be created',
  };
}

/**
 * Benchmarks a dense SwiGLU-like MLP block (`x @ W_gate`, `silu`, `* (x @ W_up)`, `@ W_down`)
 * on a WebNN MLContext using the modern `MLTensor` + `dispatch()` API.
 * This mirrors the compute primitive of a dense/looped transformer layer or NPU speculative drafter.
 */
export async function benchWebNnMlp(context, { batch = 1, hidden = 1024, inter = 2048, iterations = 20 } = {}) {
  const builder = new MLGraphBuilder(context);
  const dtype = 'float32';

  const x = builder.input('x', { dataType: dtype, shape: [batch, hidden] });
  const wGate = builder.constant(
    { dataType: dtype, shape: [hidden, inter] },
    new Float32Array(hidden * inter).fill(0.01)
  );
  const wUp = builder.constant(
    { dataType: dtype, shape: [hidden, inter] },
    new Float32Array(hidden * inter).fill(0.01)
  );
  const wDown = builder.constant(
    { dataType: dtype, shape: [inter, hidden] },
    new Float32Array(inter * hidden).fill(0.01)
  );

  const gate = builder.matmul(x, wGate);
  const act = builder.mul(gate, builder.sigmoid(gate)); // SiLU
  const up = builder.matmul(x, wUp);
  const mid = builder.mul(act, up);
  const out = builder.matmul(mid, wDown);

  const tCompile0 = performance.now();
  const graph = await builder.build({ out });
  const compileMs = performance.now() - tCompile0;

  const inputTensor = await context.createTensor({
    dataType: dtype,
    shape: [batch, hidden],
    writable: true,
  });
  const outputTensor = await context.createTensor({
    dataType: dtype,
    shape: [batch, hidden],
    readable: true,
  });
  context.writeTensor(inputTensor, new Float32Array(batch * hidden).fill(0.1));

  // Warmup
  context.dispatch(graph, { x: inputTensor }, { out: outputTensor });
  await context.readTensor(outputTensor);

  const tRun0 = performance.now();
  for (let i = 0; i < iterations; i++) {
    context.dispatch(graph, { x: inputTensor }, { out: outputTensor });
  }
  await context.readTensor(outputTensor);
  const runMs = performance.now() - tRun0;

  inputTensor.destroy?.();
  outputTensor.destroy?.();
  graph.destroy?.();

  return {
    compileMs,
    avgStepMs: runMs / iterations,
    totalMs: runMs,
    iterations,
  };
}
