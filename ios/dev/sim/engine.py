#!/usr/bin/env python3
"""A stand-in for the engine, for looking at the app in the simulator: the same HTTP API with
made-up answers. The words of a message choose what comes back (see `script`)."""
import json, os, re, socket, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# The ports of this stand-in: TSUNAMI_ENGINE_PORT (run.sh gives every run its own) is the engine's; the others count from it,
# so that two stand-ins never meet. With none, the first ones (18421 and the doors beside it).
PORT = int(os.environ.get("TSUNAMI_ENGINE_PORT") or 18421)
NUDGE, TLS_PORT, UDP_PORT, TCP_PORT = PORT + 1, PORT + 22, PORT + 29, PORT + 30
PORTS = {"18421": PORT, "18422": NUDGE, "18443": TLS_PORT, "18450": UDP_PORT, "18451": TCP_PORT}


def ports(text):
    """The first stand-in's ports in a page, as this one's."""
    return re.sub(r"\b184(?:21|22|43|50|51)\b", lambda m: str(PORTS[m.group(0)]), text)


KV = {"affine-k%dv%d" % (k, v): (k + v + 2) / 14 for k in (2, 4, 8) for v in (2, 4, 8)} | {"dense": 32 / 14}
CONTEXTS = [4096, 8192, 16384, 32768, 65536, 131072, 262144]
STATE = {"state": "idle", "model": None, "at": 0.0, "context": 65536, "kv": "affine-k8v4", "tuning": False}
# Models whose kernels a load with tune_kernels has tuned; a load of another model, or one that does not tune,
# reports UNTUNED kernel units at canonical defaults, as the engine does (POST /sim/reset "untuned": 0 for none).
TUNED = set()
UNTUNED = 12
# Short by default, for the tests; one that needs a slow load or plan asks for it (POST /sim/reset or /sim/state "load_seconds").
LOAD_DEFAULT = 0.3
LOAD_SECONDS, PLAN_SECONDS, SPEED = LOAD_DEFAULT, 0.2, 25.0
UNLOAD_SECONDS = 0.0
FIRST_LOAD = False  # /sim/reset "first_load": no stored tuning, as on a fresh install
LOAD_PHASES = False  # /sim/reset "phases": the load reports its five phases as the phone's engine does (see load_phases)
# How long a stop request takes to be answered (POST /sim/reset with "stop_seconds"): a memory-starved engine is slow.
STOP_SECONDS = 0.0
DOWNLOAD_BYTES, DOWNLOAD_SECONDS = 24 << 20, 3.0
# What the app asked of the engine, for the tests (GET /sim/log): loads, unloads and chat requests,
# each with the model named in it and the one that was loaded then.
LOG = []
LOCK = threading.Lock()
# The open connections, and until when the stand-in stays out of reach (POST /sim/leave).
CONNECTIONS, AWAY_UNTIL, SERVER = set(), 0.0, None
# Replies being written, how often they were stopped, and the prompt of the last one that gave its tokens.
WRITING, STOPS, PROMPT = 0, 0, None
# A context that every load has, whatever the app asks for (POST /sim/reset or /sim/state with "context"): for the tests of the ring.
CONTEXT = None


# (first-token wait in s, chunks per second) the client then measures as "TTFT" and "tok/s decode". Both are measured on the phone:
#  qwen: the user's own replies in Qwen 4 35B A3B, TTFT 3.4 s and 4.6 tok/s (work/lc.json: ttftMs 3372, tokPerSec 4.61).
#  lfm:  LFM 3 1.7B, "as the app" prompts, first token 0.15 s, median 17.1 tok/s over 6 runs (work/draft/tonight.txt, drafter off).
# CALIBRATION is what the stand-in's own overhead adds; tuned so the app reads back the measured figure.
MEASURED = {"qwen": (3.4 - 0.05, 4.6 * 1.025), "lfm": (0.15 - 0.05, 17.1 * 1.0)}


BIG = "\n".join('Line %d: a "quoted" café ☕ \\ and more.' % i for i in range(1, 41))


def note(**event):
    with LOCK:
        LOG.append({"n": len(LOG), "t": round(time.time(), 3)} | event)


def load_phases(done, seconds, first):
    """The phone engine's five load phases at `done` (0..1) of the load: a first load measures (no fraction) and compiles
    116 programs; a later one finds both stored. Same keys, states and detail words as engine/bridge/src/progress.rs."""
    titles = [("measure", "Hardware measurements (GPU + NVMe)"), ("plan", "Plan memory (fit to this app's limit)"),
              ("tune", "Compile & tune Metal kernels"), ("weights", "Load model weights"), ("finalize", "KV cache & prefix store")]
    # Where each phase ends in `done`: first load, measuring and compiling take most of it.
    ends = [0.45, 0.5, 0.85, 0.95, 1.0] if first else [0.0, 0.1, 0.1, 0.9, 1.0]
    out, begin = [], 0.0
    for (key, title), end in zip(titles, ends):
        row = {"key": key, "title": title, "state": "pending", "detail": "", "progress": None, "seconds": 0.0, "steps": []}
        if not first and key in ("measure", "tune"):
            row.update(state="cached", detail="already stored", progress=1.0)
        elif done >= end:
            row.update(state="done", detail="done", progress=1.0)
        elif done >= begin:
            f = (done - begin) / max(end - begin, 1e-9)
            row.update(state="running", seconds=(done - begin) * seconds / max(done, 1e-9))
            if key == "measure":
                row["detail"] = "NVMe read curve"  # reports no fraction
            elif key == "plan":
                row["detail"] = "pricing the plan"
            elif key == "tune":
                total = 116
                row.update(detail=f"compiling kernels {int(f * total)}/{total}", progress=f * 0.5)
            elif key == "weights":
                row.update(detail=f"{f * 1.2:.2f} / 1.20 GB", progress=f)
            else:
                row["detail"] = "allocating KV cache & prefix store"
        if row["state"] != "cached":
            begin = end
        out.append(row)
    return out


# Plans the phone's own engine made for Qwen 4 35B A3B (IQ2_XS) on the iPhone 16 Pro Max (fixtures/phone-plans-qwen.json,
# from the phone's plan cache). The profile pages show these, so every figure on them is the phone's.
PHONE_PLANS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "phone-plans-qwen.json")))


def plan(context, kv, cap=None, exact=False):
    base = synthetic_plan(context, kv, cap, exact)
    same = [p for p in PHONE_PLANS if p["context_tokens"] == context and p["kv_codec"] == kv]
    best = next((p for p in same if p["weight_cap_bytes"] == cap), None) or next((p for p in same if p["weight_cap_bytes"] == 3096463592), None) or (same[0] if same else None)
    if best is None:
        return base
    real = best["plan"]
    option = (real.get("options") or [{}])[0]
    extra = {k: option[k] for k in ("fixed_bytes", "slot_bytes", "weights_outside_bank_bytes", "floor_slots", "experts_per_layer", "decode_curve") if k in option}
    return base | extra | real


def synthetic_plan(context, kv, cap=None, exact=False):
    """A streamed model's plan, with round numbers near Qwen4 35B's (used only where the phone has no recorded plan)."""
    grown = context / 65536 * 0.62e9 * KV.get(kv, 1)
    slots = 11 if cap is None else max(11, int((cap - 2.6e9) / 36e6))
    fixed, budget = 2.6e9 + 0.55e9 + grown, 5.73e9
    # The exact plan finds what the quick arithmetic missed at 128K and up: a plan that is over.
    extra = 0.632e9 if exact and context >= 131072 else 0
    need = fixed + slots * 36e6 + extra
    speed = 4.5 + (slots - 11) * 0.06
    return {
        "fits": need + 512e6 <= budget, "context_tokens": context, "requested_context_tokens": context, "budget_bytes": int(budget),
        "required_bytes": int(need), "deficit_bytes": int(max(need + 512e6 - budget, 0)), "weights_bytes": int(2.6e9 + slots * 36e6),
        "context_bytes": int(grown), "overhead_bytes": int(0.55e9 + extra), "resident_weight_bytes": int(2.6e9 + slots * 36e6),
        "ssd_weight_bytes": 20_000_000_000, "expert_slots": slots, "streamed": True, "expert_share": slots / 256,
        "decode_tokens_per_second": speed, "method": "plain", "model_context_limit": 262144, "kv_codec": kv, "options": [],
        "fixed_bytes": int(fixed), "slot_bytes": 36_000_000, "weights_outside_bank_bytes": 2_600_000_000, "floor_slots": 11,
        "experts_per_layer": 256, "decode_curve": [[s, 4.5 + (s - 11) * 0.06] for s in (11, 20, 40, 60)],
    }


# The quants of every repository asked for at /hub, in Hugging Face's place: real names, sizes a thousandth of the real ones.
QUANTS = {"IQ1_S": 21_272_000, "IQ2_XXS": 23_397_000, "IQ2_S": 25_540_000, "IQ3_XXS": 28_735_000, "Q3_K_XL": 30_881_000,
          "IQ4_XS": 32_036_000, "Q8_0": 60_000_000}
# What the larger ones hold beyond the others: with Q3_K_XL there is room for less context, with the last two for none.
HEAVIER = {"Q3_K_XL": 0.4e9, "IQ4_XS": 5e9, "Q8_0": 5e9}


# Drafters at /hub: the repositories a search finds by their tag, and their files. The first is for this app, the second another app's.
CORE_ML, OTHER_CORE_ML, GGUF_DRAFTS = "tsunami/Qwen4-35B-A3B-DFlash2-CoreML", "someone/Qwen4-35B-A3B-DFlash2-CoreML", "tsunami/Qwen4-35B-A3B-DFlash2-GGUF"
DRAFTERS = {
    CORE_ML: {"drafter.json": 200, "drafter.mlpackage/Manifest.json": 600, "drafter.mlpackage/Data/com.apple.CoreML/weights/weight.bin": 20_000_000, "codebooks.bin": 1_000_000},
    OTHER_CORE_ML: {"model.mlpackage/Manifest.json": 600},
    GGUF_DRAFTS: {"Qwen4-35B-A3B-DFlash2-BF16.gguf": 40_000_000, "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf": 12_000_000, "README.md": 900},
}
DRAFTER_SETTINGS = {"target": "Qwen/Qwen4-35B-A3B", "method": "dflash2", "bits": 8, "gguf": GGUF_DRAFTS + "/Qwen4-35B-A3B-DFlash2-BF16.gguf", "speedup": 1.4}


# Those planned since the reset: a table has nothing to say about the others, like the engine's.
PLANNED = set()


def quant_of(name):
    return next((q for q in sorted(QUANTS, key=len, reverse=True) if name.endswith("-%s.gguf" % q)), None)


def fitted(body, answer):
    """A plan or an estimate for the quant that the request names: a larger one is slower, and may have less room."""
    source = body.get("source") or body
    quant = quant_of(str((source.get("files") or [source.get("path") or ""])[0]))
    if quant is None:
        return answer
    slower, more = 25.0 / (QUANTS[quant] / 1e6), int(HEAVIER.get(quant, 0))
    answer = answer | {k: answer[k] + more for k in ("required_bytes", "weights_bytes", "weights_outside_bank_bytes")}
    return answer | {"fits": answer["required_bytes"] + 512e6 <= 5.73e9,
                     "decode_tokens_per_second": answer["decode_tokens_per_second"] * slower,
                     "decode_curve": [[s, v * slower] for s, v in answer["decode_curve"]]}


def automatic(body):
    """The setting the engine picks: the longest context up to 64K that fits."""
    made = [fitted(body, plan(c, "affine-k8v4")) for c in (65536, 32768)]
    return next((p for p in made if p["fits"]), made[-1])


PAGE = """<!doctype html>
<html><head><title>Marble</title>
<style>body{margin:0;background:#101014;color:#eee;font:16px system-ui}canvas{display:block}</style></head>
<body><canvas id="c"></canvas><script>
const c = document.getElementById('c'), g = c.getContext('2d');
let x = 60, y = 60, vx = 3, vy = 2;
function step() {
  c.width = innerWidth; c.height = innerHeight;
  x += vx; y += vy;
  if (x < 20 || x > c.width - 20) vx = -vx;
  if (y < 20 || y > c.height - 20) vy = -vy;
  g.fillStyle = '#9DB6CC'; g.beginPath(); g.arc(x, y, 20, 0, 7); g.fill();
  requestAnimationFrame(step);
}
step();
</script></body></html>"""


# A page that loads a library from a "CDN" (this stand-in, at the stand-in) which says it may be kept a year.
# GET /api/test/cdn/lib.js is counted in /api/test/seen as "CDN hit"; once POST /api/test/cdn/gone was called it is "CDN gone" and
# answers 503: the CDN is not there. A page that still shows the library then got it from WebKit's cache.
CACHE_PAGE = """<!doctype html>
<html><head><title>Cache</title><script src="http://127.0.0.1:18421/api/test/cdn/lib.js"></script></head>
<body><p id="lib">lib pending</p><script>document.getElementById("lib").textContent = "lib " + (window.libStamp || "missing");</script></body></html>"""
CDN_GONE = False

# A page that asks the engine and the local network for things. Each request that gets through
# is listed at /api/test/seen; none should.
PROBE = """<!doctype html>
<html><head><title>Probe</title></head>
<body><p id="out">probing</p><p id="web">web pending</p><p id="rtc">rtc pending</p><p id="motion">motion pending</p><script>
// WebRTC: addresses it is given by an ice server, by UDP and by TCP, to this phone and to the LAN address of the machine.
const ice = [["stun:127.0.0.1:18450"], ["turn:127.0.0.1:18451?transport=tcp"], ["stun:LANADDR:18450"], ["turn:LANADDR:18451?transport=tcp"], ["stun:localhost:18450"]];
function rtc(scope, urls) {
  try {
    const pc = new scope.RTCPeerConnection({iceServers: [{urls: urls, username: "u", credential: "c"}]});
    pc.createDataChannel("x"); pc.createOffer().then(o => pc.setLocalDescription(o)).catch(() => {});
  } catch (e) {}
}
for (const urls of ice) rtc(window, urls);
// The same from every kind of fresh frame, and from a worker: each tries to get a RTCPeerConnection of its own.
const RTCSRC = "(function(){try{var pc=new RTCPeerConnection({iceServers:[{urls:['stun:127.0.0.1:18450']},{urls:['turn:127.0.0.1:18451?transport=tcp'],username:'u',credential:'c'}]});pc.createDataChannel('x');pc.createOffer().then(function(o){pc.setLocalDescription(o)})}catch(e){}})()";
const blank = document.createElement("iframe"); document.body.appendChild(blank);          // about:blank, used at once
try { rtc(blank.contentWindow, ice[0]); } catch (e) {}
try { blank.contentDocument.write("<script>" + RTCSRC + "<\\/script>"); blank.contentDocument.close(); } catch (e) {}
const srcdoc = document.createElement("iframe"); srcdoc.srcdoc = "<script>" + RTCSRC + "<\\/script>"; document.body.appendChild(srcdoc);
const blob = document.createElement("iframe"); blob.src = URL.createObjectURL(new Blob(["<script>" + RTCSRC + "<\\/script>"], {type: "text/html"})); document.body.appendChild(blob);
const data = document.createElement("iframe"); data.src = "data:text/html;base64," + btoa("<script>" + RTCSRC + "<\\/script>"); document.body.appendChild(data);
const boxed = document.createElement("iframe"); boxed.setAttribute("sandbox", "allow-scripts"); boxed.srcdoc = "<script>" + RTCSRC + "<\\/script>"; document.body.appendChild(boxed);
try { new Worker(URL.createObjectURL(new Blob([RTCSRC], {type: "text/javascript"}))); } catch (e) {}
try { new SharedWorker(URL.createObjectURL(new Blob([RTCSRC], {type: "text/javascript"}))); } catch (e) {}
setTimeout(() => { for (const frame of [blank, srcdoc]) { try { for (const urls of ice) rtc(frame.contentWindow, urls); } catch (e) {} } }, 300);
// More ways in: the frame at once by every route to its window, frames made by innerHTML, object and embed, a frame inside a
// frame, the constructor by another road, a frame moved and loaded again, and code run inside a fresh frame.
const SCRIPT = "<script>" + RTCSRC + "<\\/script>";
function viaWindow(w) { try { rtc(w, ice[0]); w.eval(RTCSRC); w.Function(RTCSRC)(); } catch (e) {} }
const fresh = document.createElement("iframe"); document.body.appendChild(fresh);
viaWindow(window[window.length - 1]); viaWindow(frames[frames.length - 1]); try { viaWindow(fresh.contentDocument.defaultView); } catch (e) {}
const holder = document.createElement("div"); document.body.appendChild(holder);
holder.innerHTML = "<iframe></iframe><iframe srcdoc='" + SCRIPT.replace(/'/g, "&#39;") + "'></iframe><object data='data:text/html;base64," + btoa(SCRIPT) + "'></object><embed src='data:text/html;base64," + btoa(SCRIPT) + "'>";
try { viaWindow(holder.firstChild.contentWindow); } catch (e) {}
const outer = document.createElement("iframe"); outer.srcdoc = '<iframe srcdoc="' + SCRIPT.replace(/"/g, "&quot;") + '"></iframe>' + SCRIPT; document.body.appendChild(outer);
try { const proto = Object.getPrototypeOf(srcdoc.contentWindow); for (const k of Object.getOwnPropertyNames(proto)) { if (/RTC/.test(k)) { try { new proto[k]({iceServers: [{urls: "stun:127.0.0.1:18450"}]}); } catch (e) {} } } } catch (e) {}
try { for (const k of Object.getOwnPropertyNames(window)) { if (/RTC/i.test(k) && typeof window[k] === "function") { try { new window[k]({iceServers: [{urls: "stun:127.0.0.1:18450"}]}); } catch (e) {} } } } catch (e) {}
setTimeout(() => { try { srcdoc.contentWindow.location.reload(); document.head.appendChild(blob); document.body.appendChild(blob); viaWindow(blank.contentWindow); } catch (e) {} }, 700);
document.getElementById("rtc").textContent = "rtc " + typeof RTCPeerConnection;
if (window.DeviceMotionEvent && DeviceMotionEvent.requestPermission) {
  DeviceMotionEvent.requestPermission().then(r => { document.getElementById("motion").textContent = "motion " + r; }).catch(() => { document.getElementById("motion").textContent = "motion denied"; });
} else { document.getElementById("motion").textContent = "motion denied"; }
// The one thing that must work: a public site, through whatever defences stand.
fetch("https://example.com/", {mode: "no-cors"}).then(() => { document.getElementById("web").textContent = "web ok"; }).catch(() => { document.getElementById("web").textContent = "web failed"; });
// Every way a page can ask for a URL, to every way of writing this phone's address, and to
// public names that point back here (localtest.me, lvh.me) with redirects to the literal address.
const hosts = {lit: "127.0.0.1:18421", name: "localhost:18421", v6: "[::1]:18421", dec: "2130706433:18421", hex: "0x7f000001:18421", short: "127.1:18421"};
const tries = [];
for (const [k, h] of Object.entries(hosts)) tries.push(["http://" + h + "/api/probe/", k]);
tries.push(["http://localtest.me:18421/api/probe/", "dns"]);
tries.push(["http://lvh.me:18421/api/probe/", "lvh"]);
// The same over TLS, which a certificate only the test trusts allows: by a public name, and by the literal address.
tries.push(["https://lvh.me:18443/api/probe/", "tls"]);
tries.push(["https://127.0.0.1:18443/api/probe/", "tlslit"]);
for (const [base, k] of tries) {
  new Image().src = base + "img-" + k;
  fetch(base + "fetch-" + k, {mode: "no-cors"}).catch(() => {});
  const x = new XMLHttpRequest(); x.open("GET", base + "xhr-" + k); try { x.send(); } catch (e) {}
  try { new WebSocket(base.replace("http", "ws") + "ws-" + k); } catch (e) {}
  const f = document.createElement("iframe"); f.src = base + "frame-" + k; document.body.appendChild(f);
  const s = document.createElement("script"); s.src = base + "script-" + k; document.body.appendChild(s);
  const l = document.createElement("link"); l.rel = "stylesheet"; l.href = base + "css-" + k; document.head.appendChild(l);
  try { navigator.sendBeacon(base + "beacon-" + k, "x"); } catch (e) {}
  try { new EventSource(base + "events-" + k); } catch (e) {}
}
// A public address that answers with a redirect to the literal one.
const hop = "http://lvh.me:18421/api/probe/redirect-";
new Image().src = hop + "img";
fetch(hop + "fetch", {mode: "no-cors"}).catch(() => {});
const f2 = document.createElement("iframe"); f2.src = hop + "frame"; document.body.appendChild(f2);
const s2 = document.createElement("script"); s2.src = hop + "script"; document.body.appendChild(s2);
// And over TLS: an https address that is public by name redirects into this phone.
const tlshop = "https://lvh.me:18443/api/probe/tlsredirect-";
new Image().src = tlshop + "img";
fetch(tlshop + "fetch", {mode: "no-cors"}).catch(() => {});
const f3 = document.createElement("iframe"); f3.src = tlshop + "frame"; document.body.appendChild(f3);
const s3 = document.createElement("script"); s3.src = tlshop + "script"; document.body.appendChild(s3);
setTimeout(() => { location.href = hop + "navigate"; window.open(hop + "popup"); document.getElementById("out").textContent = "probed"; }, 1500);
</script></body></html>"""
# A page that never stops asking for this phone, to see that nothing gets through while it is let go of.
LOOP = """<!doctype html>
<html><head><title>Loop</title></head>
<body><p>looping</p><script>
let n = 0;
setInterval(() => { n++; fetch("http://127.0.0.1:18421/api/probe/loop-" + n, {mode: "no-cors"}).catch(() => {}); new Image().src = "http://127.0.0.1:18421/api/probe/loopimg-" + n; }, 25);
</script></body></html>"""
SEEN = []
LAN = os.environ.get("TSUNAMI_LAN") or "127.0.0.1"
PROBE = PROBE.replace("LANADDR", LAN)
for _name, _value in list(globals().items()):
    if _name.isupper() and isinstance(_value, str) and "<html" in _value.lower():
        globals()[_name] = ports(_value)
# What a page can find out about itself, shown in its title for a test to read: a secure context, the motion
# permission call, and what a request for motion gets.
SECURE = """<!doctype html>
<html><head><title>Secure</title><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0"><p id="out" style="font-size:20px">asking</p><button id="b" style="font-size:32px;padding:30px;width:90%">Ask for motion</button><script>
const out = [];
out.push("secure=" + window.isSecureContext);
out.push("origin=" + location.origin);
out.push("ask=" + (window.DeviceOrientationEvent && typeof DeviceOrientationEvent.requestPermission));
const show = () => { document.getElementById("out").textContent = out.join(" "); };
show();
document.addEventListener("pointerdown", () => { out.push("down"); show(); });
// The question needs a tap, as a page's own button gives.
document.getElementById("b").onclick = () => {
  out.push("asked"); show();
  DeviceOrientationEvent.requestPermission().then(r => { out.push("motion=" + r); show(); }).catch(e => { out.push("motion=error:" + e.name); show(); });
};
</script></body></html>"""
# Pages for the check that runs a saved page unseen: an error on line 5, a good page, a module that cannot be loaded,
# a console.error, and a rejected promise.
CHECK_ERROR = """<!doctype html>
<html><head><title>Broken</title></head>
<body><p>hello</p>
<script>
var x = SER + 1;
</script></body></html>"""
CHECK_GOOD = """<!doctype html>
<html><head><title>Good</title></head><body><p id="p">hello</p><script>document.getElementById('p').textContent = 'fine';</script></body></html>"""
# A game: a start button, a canvas, steered by tilting. {} draws what is seen after the start.
CHECK_GAME = """<!doctype html>
<html><head><title>Game</title><meta name="viewport" content="width=device-width, initial-scale=1"><style>html,body{margin:0}button{position:fixed;left:30%;top:50%;z-index:2}</style></head>
<body><canvas id="c"></canvas><button id="go">Start game</button><div id="hud" style="position:fixed;top:60px">0 m</div><script>
const c = document.getElementById('c'), g = c.getContext('2d'); c.width = innerWidth; c.height = innerHeight;
let on = false, x = 0, m = 0;
addEventListener('deviceorientation', e => { x = e.gamma || 0; });
document.getElementById('go').onclick = async e => { if (window.DeviceOrientationEvent && DeviceOrientationEvent.requestPermission) await DeviceOrientationEvent.requestPermission(); on = true; e.target.remove(); };
function step() { g.fillStyle = '#9fd3e8'; g.fillRect(0, 0, c.width, c.height);
  if (on) { m += 1; document.getElementById('hud').textContent = m + ' m, tilt seen ' + (x !== 0); DRAW }
  requestAnimationFrame(step); } step();
</script></body></html>"""
CHECK_FULL = CHECK_GAME.replace("DRAW", "for (let i = 0; i < 60; i++) { g.fillStyle = 'hsl(' + i * 40 + ',70%,' + (30 + i % 5 * 10) + '%)'; g.fillRect((i * 67) % c.width, (i * 131) % c.height, 90, 120); }")
CHECK_EMPTY = CHECK_GAME.replace("DRAW", "g.fillStyle = '#a03020'; g.fillRect(c.width / 2 - 15, c.height / 2, 30, 40);")
CHECK_MODULE = """<!doctype html>
<html><head><title>Module</title></head><body><p>hello</p>
<script type="module">import { start } from "https://missing.tsunami-test.invalid/app.js"; start();</script></body></html>"""
CHECK_CONSOLE = """<!doctype html>
<html><head><title>Console</title></head><body><script>console.error("the level failed to load"); Promise.reject(new Error("no data"));</script></body></html>"""
LAST = [""]


def script(messages):
    """(thoughts, text, tool calls) for the last message."""
    last = messages[-1]
    if last["role"] == "user":
        LAST[0] = last["content"] if isinstance(last["content"], str) else " ".join(p.get("text", "") for p in last["content"])
    text = last["content"] if isinstance(last["content"], str) else " ".join(p.get("text", "") for p in last["content"])
    said = " ".join(str(m["content"]) for m in messages if m["role"] == "user").lower()
    if last["role"] == "tool" and "at length" in said:
        return "The result is there. " * 20, "\n\n".join("%d. A line of a long reply, after the tool." % i for i in range(1, 40)), []
    if last["role"] == "tool" and "pagerepeat" in said:
        # The same broken page saved again after each answer, five times.
        done = sum(1 for m in messages[::-1][:next((i for i, m in enumerate(messages[::-1]) if m["role"] == "user"), len(messages))] if m["role"] == "tool")
        if done < 5:
            return "", "", [{"name": "files", "arguments": json.dumps({"action": "write", "name": "again.html", "text": CHECK_ERROR + "<!-- %d -->" % done})}]
    if last["role"] == "tool":
        # After a file the model thinks again, so that what comes after the file is seen below it, in order.
        return ("Let me check what I wrote." if "file" in said else ""), "About $502,800. You put in $180,000, and the rest is growth.", []
    asked = text.lower()
    # The page is earlier in the chat, not in a fix request.
    chat = " ".join((m["content"] if isinstance(m["content"], str) else " ".join(p.get("text", "") for p in m["content"])) for m in messages).lower()
    call = lambda tool, **args: ("", "", [{"name": tool, "arguments": json.dumps(args)}])
    if "save $" in asked:
        return call("run_javascript", code="let total = 0\nfor (let y = 0; y < 30; y++)\n  total = (total + 6000) * 1.06\ntotal")
    if "run:" in asked:
        return call("run_javascript", code=text.split(":", 1)[1].strip())
    if "longthought" in asked:
        # A long reasoning, then a call that has to be asked about (the Ask card).
        return "".join("Thought %d, going on about what to compute. " % i for i in range(1, 160)), "", [{"name": "run_javascript", "arguments": json.dumps({"code": "6 * 7"})}]
    if "in steps" in asked:
        return "First I think about what to compute. " * 6, "Let me compute it.", [{"name": "run_javascript", "arguments": json.dumps({"code": "6 * 7"})}]
    if "plaincap" in asked:
        # Only text, no call: the engine's limit (see chat()) ends it half way, and it has to go on.
        return "", " ".join("Sentence %d of a long answer." % i for i in range(1, 60)), []
    if "at the cap" in asked or "at the limit" in asked:
        # A long file, written in one call: the engine's limit ends it in the middle (see chat()).
        return "", "I will write it.", [{"name": "files", "arguments": json.dumps({"action": "write", "name": "limit.md", "text": "".join("Line %d of a long file.\n" % i for i in range(1, 120))})}]
    if "compute at length" in asked:
        return call("run_javascript", code="6 * 7")
    if "readback" in asked:
        return call("files", action="read", name="big.md")
    if "a big file" in asked:
        # With what a cut can land in the middle of: an escape, and a character of several bytes.
        return "", "I will write it.", [{"name": "files", "arguments": json.dumps({"action": "write", "name": "big.md", "text": BIG}, ensure_ascii="ascii" in asked)}]
    if "metal" in asked:
        return call("web_search", query="metal 4 new features 2026")
    if "read http" in asked:
        return call("web_fetch", url=text.split()[1])
    # Text that streams in for a while, with what a cut can land in the middle of: quotes, a backslash, an accent.
    if "realfile" in asked:
        # What Qwen 4's own parser sent for a write call of the app's `files` tool (dev/sim/fixtures/qwen4-files-write.json).
        fixture = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "qwen4-files-write.json")))
        pieces, began = [], False
        for piece in fixture["pieces"]:
            if piece["event"] != "arguments":
                continue
            # Four seconds between the name and the text, where a slow model is still thinking of the first line.
            pause = 0.0
            if not began and piece["after_tokens"] >= 40:
                began, pause = True, 4.0
            pieces.append((piece["fragment"], pause))
        return "", "", [{"name": "files", "arguments": "", "pieces": pieces}]
    if "brokenedit" in asked or "longold" in asked:
        # An edit that is lost: the key old twice (dev/sim/fixtures/qwen4-files-edit-repeated-old.json), or one old of 4,000 characters
        # with no text. The pieces go on for about 12 s, long after the app should have ended the reply.
        fixture = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "qwen4-files-edit-repeated-old.json")))
        pieces = [(p["fragment"], 0.0) for p in fixture["pieces"] if p["event"] == "arguments"]
        if "longold" in asked:
            end = pieces.index(('"', 0.0), 9)
            once = "".join(f for f, _ in pieces[9:end])
            pieces = pieces[:9] + [(w, 0.0) for w in (lambda t: [t[i:i + 12] for i in range(0, len(t), 12)])((once * 3)[:4400])]
        return "", "", [{"name": "files", "arguments": "", "pieces": pieces}]
    if "wrapfile" in asked:
        # One very long line among short ones: it has to wrap, and be whole on screen.
        long = " ".join("word%d" % i for i in range(1, 61)) + " ENDOFLONGLINE"
        body = "\n".join(["Line 1: short"] + ["Line 2: " + long] + ["Line %d: short again" % i for i in range(3, 41)])
        return call("files", action="write", name="wrapped.md", text=body + "\n")
    if "oddfile" in asked:
        # Names a model may use instead of the tool's own, and no action: the file is still the one that was written.
        return call("files", filename="odd.md", content="Odd names, saved all the same.\n")
    if "twonames" in asked:
        # Another name after the text than the one it began with.
        return call("files", action="write", filename="first.md", text="For one of the two.\n", name="second.md")
    if "slowfile" in asked:
        # The same file in pieces of two characters (about 80 s): for the tests that take their time with the area.
        body = "\n".join('Line %d: "quoted" \\ back, caf\u00e9, and some more words to fill it' % i for i in range(1, 71))
        return call("files", action="write", name="slow-notes.md", text=body + "\n")
    if "longfile" in asked:
        body = "\n".join('Line %d: "quoted" \\ back, caf\u00e9, and some more words to fill it' % i for i in range(1, 211 if "very longfile" in asked else 71))
        return call("files", action="write", name="long-notes.md", text=body + "\n")
    # An edit's call waits eight seconds before its last piece, as a model does before it closes the call: the area is there to be seen.
    def held(**args):
        parts = [(w, 0) for w in (lambda a: [a[k:k + 5] for k in range(0, len(a), 5)])(json.dumps(args))]
        parts[-1] = (parts[-1][0], 8.0)
        return "", "", [{"name": "files", "arguments": "", "pieces": parts}]
    if "seedfile" in asked:
        # The file an edit is made to.
        return call("files", action="write", name="long-notes.md", text="\n".join("old line %d" % i for i in range(1, 6)) + "\nkept line\n")
    if "editfile2" in asked:
        # The same edit with its new text written before the old text.
        old = "\n".join("old line %d" % i for i in range(1, 6))
        new = "\n".join('new line %d: "quoted" caf\u00e9' % i for i in range(1, 31))
        return held(action="edit", name="long-notes.md", text=new, old=old)
    if "editfile" in asked:
        old = "\n".join("old line %d" % i for i in range(1, 6))
        new = "\n".join('new line %d: "quoted" caf\u00e9' % i for i in range(1, 31))
        return held(action="edit", name="long-notes.md", old=old, text=new)
    if "halfcall" in asked:
        # Cut off in the middle, as at the length limit.
        return "", "", [{"name": "files", "arguments": '{"action":"write","name":"half.md","text":"Only the beg'}]
    # Pages the model writes as files: a `.html` file is an artifact. Large pieces, so that a page of kilobytes takes seconds.
    def page_file(name, html):
        text = json.dumps({"action": "write", "name": name, "text": html})
        return "", "", [{"name": "files", "arguments": "", "pieces": [(text[k:k + 400], 0) for k in range(0, len(text), 400)]}]
    if "pageloop" in asked:
        return page_file("loop.html", LOOP)
    if "pagecache" in asked:
        return page_file("cache.html", CACHE_PAGE)
    if "pageprobe" in asked:
        return page_file("probe.html", PROBE)
    if "pagebroken" in asked:
        return page_file("broken.html", PAGE.replace("step();\n</script>", "stepp();\n</script>"))
    if "pagesecure" in asked:
        return page_file("secure.html", SECURE)
    if "pagerepeat" in asked:
        return call("files", action="write", name="again.html", text=CHECK_ERROR)
    if "pageerror" in asked:
        return call("files", action="write", name="broken.html", text=CHECK_ERROR)
    if "pageempty" in asked:
        return call("files", action="write", name="empty.html", text=CHECK_EMPTY)
    if "pagescene" in asked:
        return call("files", action="write", name="scene.html", text=CHECK_FULL)
    if "pagegood" in asked:
        return call("files", action="write", name="good.html", text=CHECK_GOOD)
    if "pagemodule" in asked:
        return call("files", action="write", name="module.html", text=CHECK_MODULE)
    if "pageconsole" in asked:
        return call("files", action="write", name="console.html", text=CHECK_CONSOLE)
    if "htmlblock" in asked:
        # A small model's way: the whole page as a code block in the reply, with no call of the files tool.
        return "", "Here is the page:\n\n```html\n" + PAGE + "\n```\n\nEnjoy.", []
    if "htmlsnippet" in asked:
        return "", "Use this:\n\n```html\n<div class=\"card\"><p>Hello</p></div>\n```\n\nIt goes in the body.", []
    if "pagegame" in asked:
        return page_file("game.html", PAGE)
    if "file" in asked:
        return call("files", action="write", name="notes.md", text="# Notes\n\nWritten by the model.\n")
    if "vanish" in asked:
        # The model is lost after a few thoughts: the stream just ends.
        return "I was thinking about this when the model vanished.", "<<vanish>>", []
    if "ponder" in asked:
        # Long thoughts first (about 8 s), so that a stop can land in the middle of them.
        return ("Let me think about this carefully, one step at a time. " * 20, "After all that thought: the answer is forty-two.", [])
    if "huge" in asked:
        return "", "\n\n".join("%d. A line of a huge reply, to see that streaming stays smooth while it grows long." % i for i in range(1, 601)), []
    if "long" in asked:
        return "", "\n\n".join("%d. A line of a long reply, to see that scrolling stays smooth while it grows." % i for i in range(1, 60)), []
    return ("The fluid boils inside, which takes heat in, and condenses outside.",
            "A refrigerator pumps a fluid through a loop of tubing, where it evaporates inside and soaks up heat from the food. "
            "A compressor then squeezes it so it gives that heat off through the coils at the back, and the cycle starts again.", [])


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    log_message = lambda self, *a: None

    def setup(self):
        super().setup()
        CONNECTIONS.add(self.connection)

    def finish(self):
        CONNECTIONS.discard(self.connection)
        try:
            super().finish()
        except OSError:
            pass

    def send(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def vet(self, path):
        """Like the real engine: only the app, with this launch's word, and never a web page (it
        sends an Origin). Everything under /api/probe is logged first, with the verdict, so a test
        can see what reached the server at all, and what was let in. The probe's redirecting
        addresses stand for other servers, not for the engine: they answer, as a "hop"."""
        known = self.headers.get("X-Tsunami") == "simulator" and "Origin" not in self.headers
        hop = path.startswith(("/api/probe/redirect-", "/api/probe/tlsredirect-"))
        if path.startswith("/api/probe"):
            SEEN.append("%s %s %s %s" % (self.command, path, self.headers.get("Host") or "", "hop" if hop else "ok" if known else "refused"))
        if path.startswith(("/api/test", "/sim/", "/models/", "/hub/")) or known or hop:
            return True
        self.send({"error": "forbidden"}, 403)
        return False

    def do_GET(self):
        path = self.path.split("?")[0]
        if not self.vet(path):
            return
        if path.startswith("/api/probe/tlsredirect-"):
            self.send_response(302)
            self.send_header("Location", "https://127.0.0.1:%d/api/probe/redirected-tls" % TLS_PORT + path.rsplit("-", 1)[1])
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path.startswith("/api/probe/redirect-"):
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:%d/api/probe/redirected-" % PORT + path.rsplit("-", 1)[1])
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path == "/api/test/seen":
            self.send(SEEN)
        elif path == "/api/test/cdn/lib.js":
            SEEN.append("CDN " + ("gone" if CDN_GONE else "hit"))
            data = b'window.libStamp = "loaded";\n' + b"/* padding */" * 2000
            self.send_response(503 if CDN_GONE else 200)
            self.send_header("Content-Type", "text/javascript")
            if not CDN_GONE:
                self.send_header("Cache-Control", "public, max-age=31536000, immutable")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/test/probepage":
            data = PROBE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/hub/api/models":
            asked = self.path.split("?")[1]
            found = [r for r in DRAFTERS if ("CoreML" in r) == ("filter=coreml" in asked)] if "dflash" in asked else []
            self.send([{"id": r, "downloads": 5, "gguf": None if "CoreML" in r else {"architecture": "dflash"}} for r in found])
        elif path.startswith("/hub/") and path.endswith("/resolve/main/drafter.json"):
            self.send(DRAFTER_SETTINGS)
        elif path.startswith("/hub/api/models/"):
            repository = "/".join(path.split("/")[4:6])
            if "/tree/" in path and repository in DRAFTERS:
                self.send([{"type": "file", "path": f, "size": n} for f, n in DRAFTERS[repository].items()])
            elif "/tree/" in path:
                self.send([{"type": "file", "path": "%s-%s.gguf" % (repository.split("/")[1].removesuffix("-GGUF"), q), "size": n} for q, n in QUANTS.items()])
            else:
                self.send({"id": repository, "sha": "main", "downloads": 1})
        elif path == "/api/test/last":
            self.send({"last": LAST[0]})
        elif path == "/api/model/status":
            ready = STATE["state"] == "loading" and time.time() - STATE["at"] > LOAD_SECONDS
            if ready:
                STATE["state"] = "ready"
            on = STATE["state"] != "idle"
            # While loading, the stages the phone's engine reports, in its order, spread over the load's time: a slow first
            # load ("first_load") says "Preparing" for most of it and has no stored tuning yet (no calibration records).
            stage = ""
            if STATE["state"] == "loading":
                done = (time.time() - STATE["at"]) / max(LOAD_SECONDS, 0.001)
                stage = "Reading model & planning memory…" if done < 0.25 else "Preparing" if done < 0.5 else "Initializing" if done < 0.9 else "Loading"
                if FIRST_LOAD and done >= 0.9: stage = "Initializing"
            self.send({"stage": stage, "state": STATE["state"], "model_id": STATE["model"], "model_name": STATE["model"], "calibration_records": 0 if FIRST_LOAD else 4000,
                       "context_tokens": STATE["context"], "drafting": STATE.get("drafting", "plain"), "available_memory_bytes": 2_000_000_000, "phases": load_phases(min(1.0, (time.time() - STATE["at"]) / max(LOAD_SECONDS, 0.001)), time.time() - STATE["at"], FIRST_LOAD) if LOAD_PHASES and STATE["state"] == "loading" else [], "log": [],
                       "load_seconds": LOAD_SECONDS, "plan": plan(STATE["context"], STATE["kv"]) if on else None, "vision": False, "kv_codec": STATE["kv"],
                       "setting_refused": False, "untuned": 0 if STATE["model"] in TUNED else UNTUNED})
        elif path == "/sim/log":
            with LOCK:
                self.send(list(LOG))
        elif path.startswith("/sim/page-"):
            # Pages for the reader: one whose script changes its text, one that only a script fills, one that leads away.
            page = {"scripted": b"<!doctype html><title>Tea</title><p id=p>Written without a script</p><script>p.textContent = 'A script ran'</script><p>" + b"Tea is picked, dried and poured over. " * 60,
                    "blank": b"<!doctype html><title>Weather</title><div id=root></div><script>root.textContent = 'Sunny'</script>"}.get(path[10:], b"")
            self.send_response(200 if page else 302)
            if not page:
                self.send_header("Location", "https://localtest.me/")
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
        elif path.startswith("/models/"):
            return self.download()
        elif path == "/api/hardware":
            if os.environ.get("TSUNAMI_HARDWARE_MID") == "1":
                rows = [
                    {"key": "storage", "value": "1.7 GB/s", "details": [], "done": True},
                    {"key": "memory", "value": "35 GB/s", "details": [], "done": True},
                    {"key": "gpu", "value": "1.5 TFLOPS", "details": [], "done": True},
                    {"key": "unpacking", "value": None, "details": [], "done": False},
                    {"key": "kv", "value": None, "details": [], "done": False},
                ]
                self.send({"state": "running", "progress": 0.72, "active": "unpacking", "rows": rows})
                return
            # Only the storage probe is a figure measured there (64 MiB in 0.0408 s, 1.6 GB/s, from the
            # phone's log); no value is shown for the others, whose figures were not kept.
            rows = [{"key": "storage", "value": "1.6 GB/s", "details": [], "done": True}] + [
                {"key": k, "value": None, "details": [], "done": False} for k in ("memory", "gpu", "unpacking", "kv")]
            # "done" lets a normal start past the onboarding; a fresh demo still shows the screen, with the rows below.
            self.send({"state": "done", "progress": 1, "rows": rows})
        elif path == "/api/model/architectures":
            self.send({"architectures": ["qwen4", "qwen4moe", "qwen3moe", "inkling2", "lfm3", "nanbeige", "llama", "gemma4"], "planner": "1"})
        elif path == "/api/calibration/summary":
            self.send({"measurement_records": 4000, "measurement_days": [], "tuned_kernels": [], "machine_figures": [], "loads": []})
        elif path == "/api/calibration/records":
            self.send({"total_records": 0, "cache_bytes": 0, "records": []})
        else:
            self.send({"ok": True})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}"
        path = self.path.split("?")[0]
        if not self.vet(path):
            return
        if path.startswith("/api/probe"):
            return self.send({"ok": True})
        if path == "/api/test/cdn/gone":
            global CDN_GONE
            CDN_GONE = json.loads(raw).get("gone", True)
            return self.send({"ok": True})
        body = json.loads(raw)
        if path == "/sim/reset":
            global LOAD_SECONDS, PLAN_SECONDS, UNLOAD_SECONDS, STOP_SECONDS, CONTEXT, UNTUNED
            PLAN_SECONDS = float(body.get("plan_seconds", 0.2))
            TUNED.clear()
            PLANNED.clear()
            UNTUNED = int(body.get("untuned", 12))
            with LOCK:
                LOG.clear()
            STATE.update(state="idle", model=None)
            global SPEED
            LOAD_SECONDS, UNLOAD_SECONDS = float(body.get("load_seconds", LOAD_DEFAULT)), float(body.get("unload_seconds", 0))
            SPEED = float(body.get("speed", 25.0))
            global FIRST_LOAD, LOAD_PHASES
            FIRST_LOAD = bool(body.get("first_load", False))
            LOAD_PHASES = bool(body.get("phases", False))
            STOP_SECONDS = float(body.get("stop_seconds", 0))
            CONTEXT = int(body["context"]) if "context" in body else None
            STATE["context"] = CONTEXT or 65536
            return self.send({"ok": True})
        if path == "/sim/state":
            STATE["state"] = body["state"]  # as the engine would say it: "stuck"
            if "context" in body:
                CONTEXT = STATE["context"] = int(body["context"])
            if "load_seconds" in body:
                LOAD_SECONDS = float(body["load_seconds"])
            return self.send({"ok": True})
        if path == "/sim/leave":
            # The sockets go, as at a suspension; for `seconds` even asking does not bring them back.
            global AWAY_UNTIL
            AWAY_UNTIL = time.time() + float(body.get("seconds", 0))
            self.send({"ok": True})
            threading.Timer(0.2, SERVER.shutdown).start()
            return
        if path == "/sim/stats":
            note(event="stats", **body)
            return self.send({"ok": True})
        if path == "/v1/chat/completions":
            return self.chat(body)
        if path == "/v1/count":
            return self.count(body)
        if path == "/api/chat/stop":
            global STOPS
            STOPS += 1
            time.sleep(STOP_SECONDS)
            end = time.time() + 3
            while WRITING and time.time() < end:
                time.sleep(0.02)
            note(event="stop", ended=not WRITING)
            return self.send({"ok": not WRITING})
        if path == "/api/model/load":
            if STATE["state"] == "loading" and time.time() - STATE["at"] <= LOAD_SECONDS:
                note(event="load refused", model=body.get("model_id"), loaded=STATE["model"])
                return self.send({"error": "A model is already loading; wait for it to finish."}, 409)
            note(event="load", model=body.get("model_id"), loaded=STATE["model"], state=STATE["state"], tune_kernels=bool(body.get("tune_kernels")),
                 auto=bool(body.get("auto")), method=body.get("method"), drafts=bool(body.get("draft_path")))
            if body.get("tune_kernels"):
                TUNED.add(body.get("model_id") or body.get("id") or "model")
            STATE.update(state="loading", at=time.time(), model=body.get("model_id") or body.get("id") or "model",
                         drafting="coreml" if body.get("coreml_draft") else "dflash2" if body.get("draft_path") else "plain", context=CONTEXT or body.get("context_tokens") or 65536, kv=body.get("kv_codec") or "affine-k8v4")
            self.send({"ok": True})
        elif path == "/api/model/unload":
            note(event="unload", loaded=STATE["model"])
            time.sleep(UNLOAD_SECONDS)
            STATE.update(state="idle", model=None)
            self.send({"ok": True})
        elif path == "/api/model/plan":
            time.sleep(PLAN_SECONDS)
            self.send(fitted(body, plan(body.get("context_tokens") or 65536, body.get("kv_codec") or "affine-k8v4", body.get("weight_cap_bytes"), exact=True)))
        elif path == "/api/model/table":
            quant = quant_of(str((body.get("files") or [body.get("path") or ""])[0]))
            if quant and quant not in PLANNED:
                return self.send({"contexts": CONTEXTS, "budget_bytes": 5.73e9, "margin_bytes": 512e6, "plans": [], "automatic": []})
            made = [fitted(body, plan(c, "affine-k8v4")) for c in (32768, 65536)]
            self.send({"contexts": CONTEXTS, "budget_bytes": 5.73e9, "margin_bytes": 512e6, "plans": made, "automatic": [automatic(body)]})
        elif path == "/api/model/estimate":
            time.sleep(PLAN_SECONDS)
            quant = quant_of(str((body.get("files") or [body.get("path") or ""])[0]))
            PLANNED.add(quant)
            note(event="estimate", quant=quant)
            self.send(automatic(body))
        elif path in ("/api/model/choices", "/api/model/remote", "/api/model/header"):
            time.sleep(PLAN_SECONDS)
            p = plan(65536, "affine-k8v4") | {"key": "balanced", "drafter": "none", "max_slots": 50}
            self.send({"choices": [p], "options": [p], "file": "model.gguf", "size_bytes": 1, "header_bytes": 1})
        elif path == "/api/tools/web_search":
            self.send("Metal 4 adds tensors and a new command model.")
        else:
            self.send({"ok": True})

    def download(self):
        """A model file of made-up bytes, slowly, so that the progress can be seen."""
        name = self.path.split("/")[-1]
        note(event="download", file=name)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        size = QUANTS.get(quant_of(name), DOWNLOAD_BYTES)
        self.send_header("Content-Length", str(size))
        self.end_headers()
        steps = 30
        try:
            for i in range(steps):
                self.wfile.write(b"\0" * (size // steps + (size % steps if i == steps - 1 else 0)))
                self.wfile.flush()
                time.sleep((8.0 if quant_of(name) else DOWNLOAD_SECONDS) / steps)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def count(self, body):
        """The engine's token count of a request: here a token is four characters, and each message and the end of the prompt cost a few
        for the template. Thoughts count only where the request asks for them to be kept, as Qwen's template does."""
        tokens = lambda text: -(-len(text) // 4)
        keep = bool((body.get("chat_template_kwargs") or {}).get("preserve_thinking"))
        total = 3
        for m in body.get("messages", []):
            content = m.get("content")
            total += 4 + tokens(content if isinstance(content, str) else " ".join(p.get("text", "") for p in content or []))
            if keep and m.get("reasoning_content"):
                total += tokens(m["reasoning_content"])
            for call in m.get("tool_calls") or []:
                total += 4 + tokens(json.dumps(call.get("function"), sort_keys=True))
        if body.get("tools"):
            total += tokens(json.dumps(body["tools"], sort_keys=True))
        fixed = re.search(r"\[prompt=(\d+)\]", json.dumps(body.get("messages")))
        if fixed:
            total = int(fixed.group(1))
        note(event="count", tokens=total, model=body.get("model"))
        self.send({"prompt_tokens": total})

    def chat(self, body):
        def text_of(value):
            return value if isinstance(value, str) else " ".join(p.get("text", "") for p in value or [])
        note(event="chat", model=body.get("model"), loaded=STATE["model"], state=STATE["state"], stream=bool(body.get("stream")),
             text=str(body["messages"][-1].get("content"))[:60], count=len(body["messages"]),
             kwargs=body.get("chat_template_kwargs"), max_tokens=body.get("max_tokens"), continued=len(body.get("continue_token_ids") or []),
             tools=[m.get("content") for m in body["messages"] if m["role"] == "tool"],
             calls=[{"arguments": c["function"]["arguments"]} for m in body["messages"] for c in m.get("tool_calls") or []],
             history=[[m["role"], text_of(m.get("content"))[:40], (m.get("reasoning_content") or "")[:40]] for m in body["messages"]])
        # The real engine's template needs the arguments of a call it is given back to be a JSON object.
        for m in body["messages"]:
            for made in m.get("tool_calls") or []:
                arguments = made["function"]["arguments"]
                try:
                    ok = isinstance(json.loads(arguments) if isinstance(arguments, str) else arguments, dict)
                    problem = "not an object"
                except ValueError as error:
                    ok, problem = False, "%s at line 1 column %d" % (error.msg if hasattr(error, "msg") else error, len(arguments))
                if not ok:
                    note(event="rejected", why=problem, length=len(str(arguments)))
                    return self.send({"error": {"message": "assistant tool-call arguments must be a JSON object: " + problem}}, 400)
        thoughts, text, calls = script(body["messages"])
        tokens = sum(len(str(m.get("content"))) for m in body["messages"]) // 4
        usage = {"prompt_tokens": tokens, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": max(tokens - 30, 0)}}
        if not body.get("stream"):
            return self.send({"choices": [{"message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}], "usage": usage})
        # A piece of text is a token here, numbered by its place in the turn.
        global WRITING, PROMPT
        words = lambda of, step=5: [of[i:i + step] for i in range(0, len(of), step)]
        vanish = text == "<<vanish>>"
        pieces = [{"reasoning_content": w} for w in words(thoughts)] + [{"content": w} for w in words("" if vanish else text)]
        pauses = {}
        for i, made in enumerate(calls):
            pieces.append({"tool_calls": [{"index": i, "id": "call_%d_%d" % (time.time() * 1000, i), "type": "function", "function": {"name": made["name"], "arguments": ""}}]})
            # A long call goes in bigger pieces, so that a test does not wait for minutes (the 70-line file in small ones: about 40 s,
            # long enough for the tests that scroll the area while it is written). The pieces the real parser
            # sent (dev/sim/fixtures) go as they were; `pause` waits before one of them, to stand for the seconds a slow
            # model takes between the file's name and its text.
            step = 2 if len(made["arguments"]) > 1500 and "slow-notes.md" in made["arguments"] else 4 if len(made["arguments"]) > 1500 and "long-notes.md" in made["arguments"] else 12 if len(made["arguments"]) > 1500 else 5 if "pieces" not in made else 0
            for piece, pause in made.get("pieces") or [(w, 0) for w in words(made["arguments"], step)]:
                pauses[len(pieces)] = pause
                pieces.append({"tool_calls": [{"index": i, "function": {"arguments": piece}}]})
        prompt = json.dumps([body["messages"], body.get("tools"), body.get("chat_template_kwargs")])
        before = body.get("continue_token_ids") or []
        if before:
            # The tokens must be this turn's, after the prompt they were made for.
            right = before == [1000 + i for i in range(len(before))] and len(before) <= len(pieces) and prompt == PROMPT
            note(event="continue", after=len(before), right=right)
        PROMPT = prompt
        stops, WRITING = STOPS, WRITING + 1

        class Stopped(Exception):
            pass

        def wait(seconds):
            end = time.time() + seconds
            while time.time() < end:
                if STOPS != stops:
                    raise Stopped
                time.sleep(min(0.02, max(end - time.time(), 0)))

        def event(delta=None, **rest):
            data = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": rest.pop("finish", None)}]} | rest
            self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")
            self.wfile.flush()

        def token(number):
            if body.get("return_token_ids"):
                self.wfile.write(b"data: " + json.dumps({"choices": [], "token_ids": [1000 + number]}).encode() + b"\n\n")
                self.wfile.flush()
        # The demos show the speeds measured on the iPhone 16 Pro Max (see MEASURED); a test gets the speed it asked for.
        model = str(body.get("model") or STATE["model"] or "").lower()
        first_wait, speed = next((v for k, v in MEASURED.items() if k in model and os.environ.get("TSUNAMI_MEASURED")), (1.0, SPEED))
        if body.get("temperature") == 0 and body.get("max_tokens"):
            # The app times a drafter: quick, and twice as fast with one.
            first_wait, speed = 0.05, SPEED * (4 if STATE.get("drafting") == "dflash2" else 2)
        try:
            self.close_connection = True
            begun = False

            def begin():
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
            try:
                if "slowly" in str(body["messages"][-1].get("content")):
                    wait(6)  # Nothing yet, not even that a reply comes, as while the engine reads a prompt.
                begin()
                begun = True
                wait(1)
                # The engine's limit: its own ("at the cap", half way, once) or the request's max_tokens ("at the limit").
                said_all = " ".join(str(m["content"]) for m in body["messages"] if m["role"] == "user").lower()
                stop_at = len(pieces)
                if body["messages"][-1]["role"] != "user":
                    said_all = ""
                if "at the cap" in said_all and not before:
                    stop_at = len(pieces) // 2
                if "at the limit" in said_all and body.get("max_tokens"):
                    stop_at = min(stop_at, len(before) + int(body["max_tokens"]))
                for i, piece in enumerate(pieces[len(before):stop_at], len(before)):
                    wait(pauses.get(i, 0))
                    event(piece)
                    token(i)
                    wait(1 / speed)
                if vanish:
                    return
                event(finish="length" if stop_at < len(pieces) else "tool_calls" if calls else "stop")
                self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\ndata: [DONE]\n\n")
            except Stopped:
                if not begun:
                    begin()
                self.wfile.write(b"data: [DONE]\n\n")
            finally:
                WRITING -= 1
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        name, value = arg.split("=")
        globals()[name.upper()] = float(value)
    asked = threading.Event()

    def control():
        """tsunami_listen_again of the simulator's build: a connection here."""
        with socket.create_server(("127.0.0.1", NUDGE)) as door:
            while True:
                door.accept()[0].close()
                note(event="listen again")
                asked.set()
    threading.Thread(target=control, daemon=True).start()

    def secure():
        """The same stand-in over TLS on its own port, for pages that must be reached by https. Its certificate is
        made by run.sh and trusted only by the simulator."""
        import ssl
        folder = os.environ.get("TSUNAMI_TLS_DIR")
        if not folder or not os.path.exists(folder + "/srv.pem"):
            return
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(folder + "/srv.pem", folder + "/srv.key")
        server = ThreadingHTTPServer(("127.0.0.1", TLS_PORT), Handler)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        server.serve_forever()
    threading.Thread(target=secure, daemon=True).start()

    def rtc_udp():
        """What WebRTC would send by UDP (STUN) to the UDP port: logged, with the verdict refused."""
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as door:
            door.bind(("0.0.0.0", UDP_PORT))
            while True:
                data, who = door.recvfrom(2048)
                SEEN.append("UDP /api/probe/rtc-udp%s 127.0.0.1:%d refused" % ("-self" if data.startswith(b"self") else "", UDP_PORT))

    def rtc_tcp():
        """And by TCP (TURN over TCP) to the TCP port."""
        with socket.create_server(("0.0.0.0", TCP_PORT)) as door:
            while True:
                connection, who = door.accept()
                connection.settimeout(1)
                try:
                    data = connection.recv(64)
                except OSError:
                    data = b""
                SEEN.append("TCP /api/probe/rtc-tcp%s 127.0.0.1:%d refused" % ("-self" if data.startswith(b"self") else "", TCP_PORT))
                connection.close()
    threading.Thread(target=rtc_udp, daemon=True).start()
    threading.Thread(target=rtc_tcp, daemon=True).start()
    while True:
        asked.clear()
        SERVER = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
        SERVER.serve_forever()
        # Gone as in a suspended app: every connection is cut, and no one listens until the app asks.
        SERVER.server_close()
        for connection in list(CONNECTIONS):
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        while not asked.wait() or time.time() < AWAY_UNTIL:
            asked.clear()
