"""Runs the UI test of each clip while the screen is recorded, then exports (export.py). Called by dev/demo.sh.

How the steps are timed: the test prints `DEMO-PLAN`, `DEMO-STEP` and `DEMO-DONE` lines (client/UITests/DemoSupport.swift).
This script stamps each line with the host clock as xcodebuild relays it, and the recording starts when the plan line
arrives, so a step's time in the video is (its stamp - the recording's start). Relay and recorder start-up lag shift
every step by a fraction of a second; LAG below corrects it (measured in the simulator).

--target phone is UNTESTED. It was written from `xcrun devicectl device capture screen-record --help`:
  devicectl device capture screen-record --device <udid> --destination <file>.mp4 [--codec h264|hevc] [--duration s]
which records until interrupted and saves the file on Ctrl+C (SIGINT). Things to check on the first run: that the
test's printed lines reach xcodebuild's output from the phone (if they do not, no steps are timed and the clip is
refused), that SIGINT finishes the file, and what LAG is.
"""
import argparse, json, os, re, shutil, signal, subprocess, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export as exporter

CLIPS = {
    "chat": "DemoTests/testClip1Chat",
    "tool": "DemoTests/testClip2Tool",
    "artifact": "DemoTests/testClip3Artifact",
    "profiles": "DemoTests/testClip4Profiles",
    "add-model": "DemoTests/testClip5AddingAModel",
    "first-launch": "DemoTests/testClip6FirstLaunch",
}
# Seconds the video runs behind the stamps (recorder start-up) minus how late xcodebuild relays a line.
LAG = {"sim": float(os.environ.get("DEMO_LAG", "0.0")), "phone": float(os.environ.get("DEMO_LAG", "0.0"))}


class Run:
    def __init__(self, args, clip):
        self.args, self.clip = args, clip
        self.plan, self.steps, self.done = None, [], False
        self.started = None
        self.recorder = None
        self.raw = os.path.join(args.work, f"raw-{clip}.mp4")
        self.skipped, self.passed, self.failed = False, False, False
        self.log = []

    def start_recorder(self):
        if os.path.exists(self.raw):
            os.remove(self.raw)
        if self.args.target == "sim":
            cmd = ["xcrun", "simctl", "io", self.args.udid, "recordVideo", "--codec=h264", "--force", self.raw]
        elif os.environ.get("DEMO_RECORD_CMD"):
            # Another way to record the phone's screen, e.g. a QuickTime or AirPlay capture of it: a command with {out}.
            import shlex
            cmd = [part.replace("{out}", self.raw) for part in shlex.split(os.environ["DEMO_RECORD_CMD"])]
        else:
            cmd = ["xcrun", "devicectl", "device", "capture", "screen-record", "--device", self.args.udid, "--destination", self.raw]
        self.recorder = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.started = time.time()

    def stop_recorder(self):
        if not self.recorder:
            return
        self.recorder.send_signal(signal.SIGINT)
        try:
            self.recorder.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.recorder.kill()
        self.recorder = None

    def line(self, text):
        stamp = time.time()
        self.log.append(text)
        m = re.search(r"DEMO-(PLAN|STEP|DONE) (\S+)(?: (.*))?$", text)
        if m:
            what, clip, rest = m.groups()
            if what == "PLAN":
                self.plan = [s for s in (rest or "").split(",") if s]
                if self.started is None:
                    self.start_recorder()
            elif what == "STEP" and self.started is not None:
                kind, _, name = (rest or "").partition(" ")
                self.steps.append((round(stamp - self.started, 3), kind, name))
                print(f"  {stamp - self.started:7.1f}s  {kind:4}  {name}", flush=True)
            elif what == "DONE":
                self.done = True
        if re.search(r"Test Case .* skipped", text) or "Executed 1 test, with 1 test skipped" in text or re.search(r"Test case .* skipped", text):
            self.skipped = True
        if re.search(r"Test Case .* passed", text):
            self.passed = True
        if re.search(r"Test Case .* failed", text):
            self.failed = True


def run_clip(args, clip):
    run = Run(args, clip)
    env = dict(os.environ, TEST_RUNNER_DEMO_PRACTICE=os.environ.get("DEMO_PRACTICE", ""))
    for key in ("DEMO_MODEL", "DEMO_TOOLS", "DEMO_ARTIFACTS", "DEMO_PORT"):
        if os.environ.get(key):
            env["TEST_RUNNER_" + key] = os.environ[key]
    cmd = ["xcodebuild", "test-without-building" if (args.target == "sim" or os.environ.get("DEMO_PREBUILT")) else "test", "-project", os.path.join(args.root, "client/Tsunami.xcodeproj"),
           "-scheme", os.environ.get("DEMO_SCHEME", "Tsunami"), "-configuration", os.environ.get("DEMO_CONFIG", "Debug"), "-destination", f"id={args.udid}", "-derivedDataPath", args.dd,
           f"-only-testing:TsunamiUITests/{CLIPS[clip]}"]
    if args.target == "sim":
        cmd += [f"LIBRARY_SEARCH_PATHS={args.work}", "CODE_SIGN_IDENTITY=-"]
    else:
        import shlex
        cmd += shlex.split(os.environ.get("DEMO_XCODEBUILD_ARGS", ""))
    print(f"== {clip}: {CLIPS[clip]} on the {args.target}", flush=True)
    proc = subprocess.Popen(cmd, cwd=os.path.join(args.root, "client"), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    # A run always ends: the whole clip has a limit too (downloads take longest).
    limit = {"add-model": 3600, "first-launch": 3600}.get(clip, 1500)
    timer = threading.Timer(limit, lambda: (print(f"TIMEOUT {clip}: over {limit} s, stopping", flush=True), proc.terminate()))
    timer.start()
    try:
        for text in proc.stdout:
            run.line(text.rstrip("\n"))
        code = proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        code = 130
    finally:
        timer.cancel()
        run.stop_recorder()
    open(os.path.join(args.work, f"test-{clip}.log"), "w").write("\n".join(run.log))

    if run.skipped:
        reasons = [l for l in run.log if "Not yet runnable" in l]
        print(f"SKIPPED {clip}: {reasons[0].strip() if reasons else 'the test skipped itself'}", flush=True)
        return "skipped"
    problems = []
    if code != 0 or run.failed or not run.passed:
        problems.append(f"the test did not pass (see {os.path.join(args.work, f'test-{clip}.log')}; failures: " +
                        "; ".join(l.strip() for l in run.log if "error:" in l and "xcrun: error" not in l)[:600] + ")")
    if run.plan is None:
        problems.append("the test never printed its plan: no DEMO-PLAN line reached the script")
    else:
        seen = [name for _, _, name in run.steps]
        missing = [s for s in run.plan if s not in seen]
        if missing:
            problems.append("steps missing from the run: " + ", ".join(missing))
        elif seen != run.plan:
            problems.append(f"steps ran out of order: {seen}")
    if not run.done:
        problems.append("the test never reported DEMO-DONE")
    if not os.path.exists(run.raw) or os.path.getsize(run.raw) < 10_000:
        problems.append("the recording is missing or empty")
    else:
        try:
            width, height, seconds, frames = exporter.probe(run.raw)
            if seconds < 2 or (run.steps and seconds < run.steps[-1][0] - 1):
                problems.append(f"the recording is too short ({seconds:.1f} s)")
        except Exception as err:  # noqa: BLE001
            problems.append(f"the recording cannot be read: {err}")
    if problems:
        print(f"REFUSING {clip}: " + " | ".join(problems), file=sys.stderr, flush=True)
        if not args.keep_raw and os.path.exists(run.raw):
            os.remove(run.raw)
        return "refused"

    practice = args.target == "sim"
    folder = os.path.join(args.out, "practice") if practice else args.out
    os.makedirs(folder, exist_ok=True)
    base = os.path.join(folder, ("practice-" if practice else "") + clip)
    result = exporter.export(run.raw, run.steps, base, LAG[args.target])
    json.dump({"steps": run.steps, "segments": result["segments"]}, open(base + ".steps.json", "w"), indent=1)
    if not args.keep_raw:
        os.remove(run.raw)
    print(f"DONE {clip}: {result['mp4']} ({result['seconds']:.1f} s, {result['size'][0]}x{result['size'][1]}) and {result['gif']} ({result['gif_info']})", flush=True)
    return "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["sim", "phone"], required=True)
    parser.add_argument("--udid", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--dd", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument("clips", nargs="+")
    args = parser.parse_args()
    if args.target == "phone" and os.environ.get("DEMO_PRACTICE"):
        sys.exit("REFUSING: DEMO_PRACTICE is set, and clips from the phone must come from the real engine only")
    args.work = os.environ.get("DEMO_WORK") or os.path.join(args.root, ".build", "sim")
    os.makedirs(args.work, exist_ok=True)
    outcomes = {clip: run_clip(args, clip) for clip in args.clips}
    print("\nsummary: " + ", ".join(f"{c} {o}" for c, o in outcomes.items()))
    sys.exit(0 if all(o in ("ok", "skipped") for o in outcomes.values()) else 1)


if __name__ == "__main__":
    main()
