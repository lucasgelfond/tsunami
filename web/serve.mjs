// Minimal static + on-the-fly TypeScript dev server with HTTP Range support
// (for >2GB GGUF streaming) and COOP/COEP headers.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { stripTypeScriptTypes } from 'node:module';

const webDir = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(webDir, '..');
const port = Number(process.env.PORT || 8787);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.ts': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.mp4': 'video/mp4',
  '.wasm': 'application/wasm',
  '.json': 'application/json',
};

const tsCache = new Map();

function loadStrippedTs(file, mtimeMs) {
  const hit = tsCache.get(file);
  if (hit && hit.mtimeMs === mtimeMs) return hit.buf;
  const src = fs.readFileSync(file, 'utf8');
  const js = stripTypeScriptTypes(src);
  const buf = Buffer.from(js, 'utf8');
  tsCache.set(file, { mtimeMs, buf });
  return buf;
}

http
  .createServer((req, res) => {
    const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
    const rel = urlPath === '/' ? 'web/demo/index.html' : urlPath.replace(/^\/+/, '');
    let file = path.join(root, rel);
    if (file.startsWith(root) && fs.existsSync(file) && fs.statSync(file).isDirectory()) {
      file = path.join(file, 'index.html');
    }
    if (!file.startsWith(root) || !fs.existsSync(file)) {
      res.writeHead(404);
      res.end('Not found');
      return;
    }
    const stat = fs.statSync(file);
    const ext = path.extname(file);
    const baseHeaders = {
      'Content-Type': MIME[ext] || 'application/octet-stream',
      'Accept-Ranges': 'bytes',
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    };

    if (ext === '.ts') {
      const buf = loadStrippedTs(file, stat.mtimeMs);
      res.writeHead(200, { ...baseHeaders, 'Content-Length': buf.byteLength });
      if (req.method !== 'HEAD') res.end(buf);
      else res.end();
      return;
    }

    if (req.method === 'HEAD') {
      res.writeHead(200, { ...baseHeaders, 'Content-Length': stat.size });
      res.end();
      return;
    }

    const range = req.headers.range;
    if (range) {
      const m = /bytes=(\d+)-(\d*)/.exec(range);
      if (m) {
        const start = Number(m[1]);
        const end = m[2] ? Math.min(Number(m[2]), stat.size - 1) : stat.size - 1;
        res.writeHead(206, {
          ...baseHeaders,
          'Content-Range': `bytes ${start}-${end}/${stat.size}`,
          'Content-Length': end - start + 1,
        });
        fs.createReadStream(file, { start, end }).pipe(res);
        return;
      }
    }

    res.writeHead(200, { ...baseHeaders, 'Content-Length': stat.size });
    fs.createReadStream(file).pipe(res);
  })
  .listen(port, () => {
    console.log(`Tsunami dev server listening on http://localhost:${port}`);
  });
