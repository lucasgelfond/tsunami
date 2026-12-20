// Dedicated OPFS I/O Worker for Tsunami.
// Uses `FileSystemSyncAccessHandle` for synchronous, byte-aligned `pread`-style reads
// from `experts.tsu` directly into a reusable staging buffer (or SharedArrayBuffer).

const handles = new Map();

async function openSync(filename) {
  if (handles.has(filename)) return handles.get(filename);
  const root = await navigator.storage.getDirectory();
  const dir = await root.getDirectoryHandle('tsunami', { create: true });
  const fh = await dir.getFileHandle(filename, { create: true });
  const sync = await fh.createSyncAccessHandle();
  handles.set(filename, sync);
  return sync;
}

function repackGgmlQ4_0ToWgpu(src) {
  const numBlocks = Math.floor(src.byteLength / 18);
  const qsBytes = numBlocks * 16;
  const outLen = (qsBytes + numBlocks * 2 + 3) & ~3;
  const out = new Uint8Array(outLen);
  for (let b = 0; b < numBlocks; b++) {
    const sOff = b * 18;
    out.set(src.subarray(sOff + 2, sOff + 18), b * 16);
    out[qsBytes + b * 2] = src[sOff];
    out[qsBytes + b * 2 + 1] = src[sOff + 1];
  }
  return out;
}

self.onmessage = async (ev) => {
  const { id, type } = ev.data;
  try {
    if (type === 'bench_init') {
      const { filename, numExperts, slotBytes } = ev.data;
      const sync = await openSync(filename);
      const total = numExperts * slotBytes;
      sync.truncate(total);
      const chunk = new Uint8Array(slotBytes);
      // Fill with valid Q4_0-like pattern (f16 scale = 0x3C00 = 1.0 every 18 bytes)
      for (let off = 0; off + 18 <= slotBytes; off += 18) {
        chunk[off] = 0x00;
        chunk[off + 1] = 0x3c;
        for (let j = 2; j < 18; j++) chunk[off + j] = 0x97;
      }
      const t0 = performance.now();
      for (let i = 0; i < numExperts; i++) {
        sync.write(chunk, { at: i * slotBytes });
      }
      sync.flush();
      const ms = performance.now() - t0;
      self.postMessage({ id, ok: true, totalBytes: total, writeMs: ms });
    } else if (type === 'read_expert') {
      const { filename, offset, byteLen } = ev.data;
      const sync = await openSync(filename);
      const buf = new ArrayBuffer(byteLen);
      const view = new Uint8Array(buf);
      const t0 = performance.now();
      const n = sync.read(view, { at: offset });
      const readMs = performance.now() - t0;
      self.postMessage({ id, ok: true, bytesRead: n, readMs, buffer: buf }, [buf]);
    } else if (type === 'bench_random_reads') {
      const { filename, numExperts, slotBytes, iterations } = ev.data;
      const sync = await openSync(filename);
      const view = new Uint8Array(slotBytes);
      const t0 = performance.now();
      for (let i = 0; i < iterations; i++) {
        const idx = (i * 37) % numExperts;
        sync.read(view, { at: idx * slotBytes });
      }
      const elapsedMs = performance.now() - t0;
      const totalMb = (iterations * slotBytes) / (1024 * 1024);
      self.postMessage({
        id,
        ok: true,
        elapsedMs,
        mbPerSec: totalMb / (elapsedMs / 1000),
      });
    } else if (type === 'stream_repack_expert') {
      // Fetches a single expert's (gate, up, down) via HTTP Range requests and writes
      // one contiguous 4 KiB-aligned bundle into `experts.tsu` (1x disk footprint!).
      const { url, filename, entry } = ev.data;
      const sync = await openSync(filename);
      const bundle = new Uint8Array(entry.aligned_byte_len);
      const fetchPart = async (span, dstRel) => {
        const resp = await fetch(url, {
          headers: { Range: `bytes=${span.offset}-${span.offset + span.len - 1}` },
        });
        if (!resp.ok && resp.status !== 206) {
          throw new Error(`HTTP ${resp.status} for range ${span.offset}`);
        }
        const rawBytes = new Uint8Array(await resp.arrayBuffer());
        const bytes = entry.dtype === 'Q4_0' ? repackGgmlQ4_0ToWgpu(rawBytes) : rawBytes;
        bundle.set(bytes, dstRel);
      };
      await Promise.all([
        fetchPart(entry.src_gate, entry.gate_in_bundle),
        fetchPart(entry.src_up, entry.up_in_bundle),
        fetchPart(entry.src_down, entry.down_in_bundle),
      ]);
      sync.write(bundle, { at: entry.dst_offset });
      self.postMessage({ id, ok: true, expert: entry.id });
    } else {
      throw new Error(`unknown opfs worker command: ${type}`);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err) });
  }
};
