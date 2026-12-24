interface Env {
  MODELS: R2Bucket;
  MIRROR_SECRET: string;
}

function unauthorized(): Response {
  return new Response(JSON.stringify({ error: "unauthorized" }), {
    status: 401,
    headers: { "content-type": "application/json" },
  });
}

function checkAuth(request: Request, env: Env): boolean {
  const auth = request.headers.get("authorization") ?? "";
  return Boolean(env.MIRROR_SECRET) && auth === `Bearer ${env.MIRROR_SECRET}`;
}

function parseRange(rangeHeader: string | null): R2Range | undefined {
  if (!rangeHeader) return undefined;
  const match = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader.trim());
  if (!match) return undefined;
  const [, startStr, endStr] = match;
  if (startStr && endStr) {
    const offset = Number(startStr);
    const end = Number(endStr);
    if (end >= offset) {
      return { offset, length: end - offset + 1 };
    }
  } else if (startStr) {
    return { offset: Number(startStr) };
  } else if (endStr) {
    return { suffix: Number(endStr) };
  }
  return undefined;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const path = url.pathname;

    // List mirrored models
    if (request.method === "GET" && (path === "/models" || path === "/models/")) {
      const listed = await env.MODELS.list({ limit: 100 });
      const items = listed.objects.map((o) => ({
        key: o.key,
        size: o.size,
        etag: o.httpEtag,
        uploaded: o.uploaded,
        url: `${url.origin}/models/${encodeURIComponent(o.key)}`,
      }));
      return Response.json({ models: items });
    }

    // Serve model file with full HTTP Range support for resumable iOS URLSession downloads
    if ((request.method === "GET" || request.method === "HEAD") && path.startsWith("/models/")) {
      const key = decodeURIComponent(path.slice("/models/".length));
      if (!key) {
        return new Response("Missing key", { status: 400 });
      }

      if (request.method === "HEAD") {
        const head = await env.MODELS.head(key);
        if (!head) return new Response("Not Found", { status: 404 });
        const headers = new Headers();
        head.writeHttpMetadata(headers);
        headers.set("etag", head.httpEtag);
        headers.set("content-length", String(head.size));
        headers.set("accept-ranges", "bytes");
        headers.set("content-type", "application/octet-stream");
        return new Response(null, { status: 200, headers });
      }

      const rangeHeader = request.headers.get("range");
      const range = parseRange(rangeHeader);
      const object = await env.MODELS.get(key, range ? { range } : undefined);
      if (!object) {
        return new Response("Not Found", { status: 404 });
      }

      const headers = new Headers();
      object.writeHttpMetadata(headers);
      headers.set("etag", object.httpEtag);
      headers.set("accept-ranges", "bytes");
      headers.set("content-type", "application/octet-stream");
      headers.set("cache-control", "public, max-age=31536000, immutable");

      if (range && object.range) {
        const r = object.range as { offset?: number; length?: number; suffix?: number };
        const offset = r.offset ?? (r.suffix !== undefined ? object.size - r.suffix : 0);
        const length = r.length ?? object.size - offset;
        const end = offset + length - 1;
        headers.set("content-range", `bytes ${offset}-${end}/${object.size}`);
        headers.set("content-length", String(length));
        return new Response(object.body, { status: 206, headers });
      }

      headers.set("content-length", String(object.size));
      return new Response(object.body, { status: 200, headers });
    }

    // Authenticated edge-to-edge Hugging Face -> R2 multipart mirroring endpoints
    if (request.method === "POST" && path === "/mirror/start") {
      if (!checkAuth(request, env)) return unauthorized();
      const body = (await request.json()) as { key: string };
      const upload = await env.MODELS.createMultipartUpload(body.key, {
        httpMetadata: { contentType: "application/octet-stream" },
      });
      return Response.json({ key: upload.key, uploadId: upload.uploadId });
    }

    if (request.method === "POST" && path === "/mirror/part") {
      if (!checkAuth(request, env)) return unauthorized();
      const body = (await request.json()) as {
        key: string;
        uploadId: string;
        partNumber: number;
        sourceUrl: string;
        start: number;
        end: number;
      };
      const upstream = await fetch(body.sourceUrl, {
        headers: {
          Range: `bytes=${body.start}-${body.end}`,
          "User-Agent": "magnitude-ios-mirror/1.0",
        },
        redirect: "follow",
      });
      if (!upstream.ok || !upstream.body) {
        return Response.json(
          { error: `upstream status ${upstream.status}` },
          { status: 502 }
        );
      }
      const upload = env.MODELS.resumeMultipartUpload(body.key, body.uploadId);
      const uploadedPart = await upload.uploadPart(body.partNumber, upstream.body);
      return Response.json({
        partNumber: uploadedPart.partNumber,
        etag: uploadedPart.etag,
        bytes: body.end - body.start + 1,
      });
    }

    if (request.method === "POST" && path === "/mirror/complete") {
      if (!checkAuth(request, env)) return unauthorized();
      const body = (await request.json()) as {
        key: string;
        uploadId: string;
        parts: R2UploadedPart[];
      };
      const upload = env.MODELS.resumeMultipartUpload(body.key, body.uploadId);
      const obj = await upload.complete(body.parts);
      return Response.json({
        key: obj.key,
        size: obj.size,
        etag: obj.httpEtag,
      });
    }

    if (request.method === "POST" && path === "/mirror/abort") {
      if (!checkAuth(request, env)) return unauthorized();
      const body = (await request.json()) as { key: string; uploadId: string };
      const upload = env.MODELS.resumeMultipartUpload(body.key, body.uploadId);
      await upload.abort();
      return Response.json({ aborted: true });
    }

    return new Response("Not Found", { status: 404 });
  },
};
