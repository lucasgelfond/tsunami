// WebGPU device profiler, double-buffered staging ring, and slot-mapped MoE runner.

import { probeWebNN } from './webnn-backend.js';

export async function probeHardware(opfsCall) {
  if (!navigator.gpu) {
    throw new Error('WebGPU is not available in this browser');
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No WebGPU adapter found');

  const features = [];
  if (adapter.features.has('shader-f16')) features.push('shader-f16');
  if (adapter.features.has('subgroups')) features.push('subgroups');

  const device = await adapter.requestDevice({
    requiredFeatures: features,
    requiredLimits: {
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    },
  });

  const est = (await navigator.storage?.estimate?.()) ?? { quota: 0, usage: 0 };
  const info = adapter.info ?? {};

  // Quick OPFS bandwidth microbenchmark (16 MB synthetic random reads).
  let measuredMbS = 0;
  try {
    await opfsCall({ type: 'bench_init', filename: 'probe.tsu', numExperts: 16, slotBytes: 1024 * 1024 });
    const res = await opfsCall({
      type: 'bench_random_reads',
      filename: 'probe.tsu',
      numExperts: 16,
      slotBytes: 1024 * 1024,
      iterations: 32,
    });
    measuredMbS = res.mbPerSec;
  } catch {
    measuredMbS = 0;
  }

  const webnn = await probeWebNN(device);

  const profile = {
    adapter_name: info.description || info.architecture || info.vendor || 'webgpu-adapter',
    max_buffer_size: adapter.limits.maxBufferSize,
    max_storage_buffer_binding_size: adapter.limits.maxStorageBufferBindingSize,
    supports_f16: features.includes('shader-f16'),
    supports_subgroups: features.includes('subgroups'),
    supports_subgroup_matrix: adapter.features.has('chromium-experimental-subgroup-matrix'),
    webnn_available: webnn.available,
    webnn_devices: webnn.devices,
    webnn_webgpu_interop: webnn.webgpuInterop,
    vram_budget_bytes: Math.min(adapter.limits.maxBufferSize, 2 * 1024 * 1024 * 1024),
    ram_budget_bytes: 1024 * 1024 * 1024,
    opfs_quota_bytes: est.quota ?? 0,
    measured_opfs_read_mb_s: measuredMbS,
  };

  return { adapter, device, webnn, profile };
}

export class PagedMoeRunner {
  constructor(device, wgslMoeSource, { numVramSlots, slotStrideBytes, inDim, outDim, topK, numExperts }) {
    this.device = device;
    this.numVramSlots = numVramSlots;
    this.slotStrideBytes = slotStrideBytes;
    this.inDim = inDim;
    this.outDim = outDim;
    this.topK = topK;

    const module = device.createShaderModule({ code: wgslMoeSource });
    this.gateUpPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: 'moe_gate_up_swiglu' },
    });
    this.downPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: 'moe_down_accum' },
    });

    this.expertPool = device.createBuffer({
      size: numVramSlots * slotStrideBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.slotTable = device.createBuffer({
      size: Math.max(256, numExperts * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.paramsBuf = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  uploadSlot(slotIndex, bytesUint8) {
    this.device.queue.writeBuffer(this.expertPool, slotIndex * this.slotStrideBytes, bytesUint8);
  }

  updateSlotTable(tableUint32) {
    this.device.queue.writeBuffer(this.slotTable, 0, tableUint32);
  }

  async runStep({ xData, expertIds, expertWeights, batchTokens, gateOff, upOff, downOff }) {
    const dev = this.device;
    const xBuf = dev.createBuffer({ size: xData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const idBuf = dev.createBuffer({ size: expertIds.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const wBuf = dev.createBuffer({ size: expertWeights.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const midBuf = dev.createBuffer({
      size: batchTokens * this.topK * this.outDim * 4,
      usage: GPUBufferUsage.STORAGE,
    });

    dev.queue.writeBuffer(xBuf, 0, xData);
    dev.queue.writeBuffer(idBuf, 0, expertIds);
    dev.queue.writeBuffer(wBuf, 0, expertWeights);
    dev.queue.writeBuffer(
      this.paramsBuf,
      0,
      new Uint32Array([
        batchTokens,
        this.topK,
        this.inDim,
        this.outDim,
        this.slotStrideBytes >>> 2,
        gateOff >>> 2,
        upOff >>> 2,
        downOff >>> 2,
      ])
    );

    const bg = dev.createBindGroup({
      layout: this.gateUpPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: idBuf } },
        { binding: 3, resource: { buffer: wBuf } },
        { binding: 4, resource: { buffer: this.slotTable } },
        { binding: 5, resource: { buffer: this.expertPool } },
        { binding: 6, resource: { buffer: midBuf } },
      ],
    });

    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.gateUpPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(this.outDim / 64), batchTokens * this.topK);
    pass.end();
    dev.queue.submit([enc.finish()]);
    await dev.queue.onSubmittedWorkDone();

    xBuf.destroy();
    idBuf.destroy();
    wBuf.destroy();
    midBuf.destroy();
  }
}
