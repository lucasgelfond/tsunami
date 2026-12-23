import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  buildRopeInvFreqs,
  WGSL_LINEAR_Q4_0,
  WGSL_LINEAR_Q4_1,
  WGSL_LINEAR_Q8_0,
  WGSL_FFN_GLU_Q4_0,
  WGSL_FFN_GLU_Q4_1,
  WGSL_FFN_GLU_Q8_0,
  WGSL_PROGRESSIVE_LM_HEAD,
  WGSL_DRAFT_SELECT_CHAIN,
  WGSL_MOE_EXPERTS_Q4_0,
  WGSL_MOE_EXPERTS_Q4_1,
  WGSL_MOE_EXPERTS_Q8_0,
} from '../src/executors/webgpu/ops.ts';

const WGSL_RESERVED_IDENTIFIERS = ['active', 'meta', 'self', 'super', 'class', 'typedef', 'virtual'];

function validateWgslModule(name, code, expectedEntryPoints) {
  // 1. Balanced braces
  let depth = 0;
  for (const ch of code) {
    if (ch === '{') depth++;
    else if (ch === '}') depth--;
    assert.ok(depth >= 0, `${name}: negative brace depth`);
  }
  assert.equal(depth, 0, `${name}: unbalanced braces (${depth})`);

  // 2. Strip comments and verify no WGSL reserved keywords used as variable declarations (`let <kw>`, `var <kw>`)
  const noComments = code.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
  for (const kw of WGSL_RESERVED_IDENTIFIERS) {
    const re = new RegExp(`\\b(?:let|var)\\s+${kw}\\b`);
    assert.ok(!re.test(noComments), `${name}: uses WGSL reserved keyword '${kw}' as identifier`);
  }

  // 3. Verify all expected entry points exist
  for (const ep of expectedEntryPoints) {
    assert.ok(noComments.includes(`fn ${ep}(`), `${name}: missing entry point ${ep}`);
  }

  // 4. Verify per-entrypoint storage buffer count stays <= 8 (WebGPU default maxStorageBuffersPerShaderStage!)
  const storageBindings = [];
  for (const m of noComments.matchAll(/@binding\(\d+\)\s+var<storage[^>]*>\s+([a-zA-Z0-9_]+)\s*:/g)) {
    storageBindings.push(m[1]);
  }
  const fnParts = noComments.split(/@compute\s+@workgroup_size\([^)]+\)/).slice(1);
  for (const part of fnParts) {
    const fnName = (/fn\s+([a-zA-Z0-9_]+)\s*\(/.exec(part) || [])[1] || 'unknown';
    const used = storageBindings.filter((b) => new RegExp(`\\b${b}\\b`).test(part));
    assert.ok(
      used.length <= 8,
      `${name}::${fnName} uses ${used.length} storage buffers (${used.join(', ')}), exceeding WebGPU default limit of 8`,
    );
  }
}

test('All generated WebGPU WGSL shaders pass structural, reserved-keyword, and <=8-storage-buffer checks', () => {
  validateWgslModule('WGSL_LINEAR_Q4_0', WGSL_LINEAR_Q4_0, ['gemv_q4_0_b1', 'gemm_q4_0_b2', 'gemm_q4_0_b4', 'gemm_q4_0_b6', 'gemm_q4_0_b8', 'gemm_q4_0_tiled']);
  validateWgslModule('WGSL_LINEAR_Q4_1', WGSL_LINEAR_Q4_1, ['gemv_q4_1_b1', 'gemm_q4_1_b2', 'gemm_q4_1_b4', 'gemm_q4_1_b6', 'gemm_q4_1_b8', 'gemm_q4_1_tiled']);
  validateWgslModule('WGSL_LINEAR_Q8_0', WGSL_LINEAR_Q8_0, ['gemv_q8_0_b1', 'gemm_q8_0_b2', 'gemm_q8_0_b4', 'gemm_q8_0_b6', 'gemm_q8_0_b8', 'gemm_q8_0_tiled']);
  validateWgslModule('WGSL_FFN_GLU_Q4_0', WGSL_FFN_GLU_Q4_0, ['ffn_glu_q4_0_b1', 'ffn_glu_q4_0_b8', 'ffn_glu_q4_0_tiled']);
  validateWgslModule('WGSL_FFN_GLU_Q4_1', WGSL_FFN_GLU_Q4_1, ['ffn_glu_q4_1_b1', 'ffn_glu_q4_1_b8', 'ffn_glu_q4_1_tiled']);
  validateWgslModule('WGSL_FFN_GLU_Q8_0', WGSL_FFN_GLU_Q8_0, ['ffn_glu_q8_0_b1', 'ffn_glu_q8_0_b8', 'ffn_glu_q8_0_tiled']);
  validateWgslModule('WGSL_PROGRESSIVE_LM_HEAD', WGSL_PROGRESSIVE_LM_HEAD, ['prog_top4_b1', 'prog_top4_tiled', 'prog_find_thresh', 'prog_refine_ballot']);
  validateWgslModule('WGSL_DRAFT_SELECT_CHAIN', WGSL_DRAFT_SELECT_CHAIN, ['draft_select_chain']);
  validateWgslModule('WGSL_MOE_EXPERTS_Q4_0', WGSL_MOE_EXPERTS_Q4_0, ['moe_gate_up_q4_0', 'moe_down_accum_q4_0']);
  validateWgslModule('WGSL_MOE_EXPERTS_Q4_1', WGSL_MOE_EXPERTS_Q4_1, ['moe_gate_up_q4_1', 'moe_down_accum_q4_1']);
  validateWgslModule('WGSL_MOE_EXPERTS_Q8_0', WGSL_MOE_EXPERTS_Q8_0, ['moe_gate_up_q8_0', 'moe_down_accum_q8_0']);

  // Also check all Rust WGSL shaders in crates/tsunami-webgpu/shaders/
  const shaderDir = path.resolve(import.meta.dirname, '../crates/tsunami-webgpu/shaders');
  for (const file of fs.readdirSync(shaderDir).filter((f) => f.endsWith('.wgsl'))) {
    const src = fs.readFileSync(path.join(shaderDir, file), 'utf8');
    validateWgslModule(`rust/${file}`, src, []);
  }
});

test('buildRopeInvFreqs computes exact standard, partial, linear, Llama-3, and YaRN frequencies', () => {
  const std = buildRopeInvFreqs(128, 64, 10000.0, null);
  assert.equal(std.length, 64);
  assert.ok(Math.abs(std[0] - 1.0) < 1e-6);
  assert.ok(Math.abs(std[32] - 0.01) < 1e-5);

  const partial = buildRopeInvFreqs(128, 32, 10000.0, null);
  assert.equal(partial.length, 32);
  assert.ok(Math.abs(partial[16] - 0.01) < 1e-5);

  const lin = buildRopeInvFreqs(128, 64, 10000.0, { type: 'linear', factor: 4.0, origContext: 4096, lowFreqFactor: 1, highFreqFactor: 4, attnFactor: 1 });
  assert.ok(Math.abs(lin[0] - 0.25) < 1e-6);

  const llama3 = buildRopeInvFreqs(128, 64, 500000.0, { type: 'llama3', factor: 8.0, origContext: 8192, lowFreqFactor: 1, highFreqFactor: 4, attnFactor: 1 });
  // High frequency (j=0, short wavelength) stays unscaled; low frequency (j=63, long wavelength) scales by 1/factor
  assert.ok(Math.abs(llama3[0] - 1.0) < 1e-6);
  assert.ok(llama3[63] < buildRopeInvFreqs(128, 64, 500000.0, null)[63]);

  const yarn = buildRopeInvFreqs(128, 64, 10000.0, { type: 'yarn', factor: 4.0, origContext: 4096, lowFreqFactor: 1, highFreqFactor: 4, attnFactor: 1 });
  assert.ok(yarn[63] < std[63]);
});
