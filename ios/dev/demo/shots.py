"""Runs ScreenshotTests (client/UITests/ScreenshotTests.swift), pulls the pictures out of the result bundle and
checks each is exactly 1320 x 2868. Called by dev/screenshots.sh.

The pictures are XCTAttachments of the device's own screen (XCUIScreen), so they are native size on the simulator
and the phone alike, and no recorder or host screenshot is involved. UNTESTED on the phone (see dev/screenshots.sh)."""
import argparse, glob, json, os, re, shutil, subprocess, sys

from PIL import Image

WANT = (1320, 2868)
NAMES = ["01-ask-to-run-code", "02-marble-game|02-new-session-spare", "03-select-model", "04-profile", "05-hardware-profile",
         "06-sidebar-hold", "07-other-models", "08-chat-search", "09-add-to-chat", "10-tools"]
TESTS = ["testShot01AskToRunCode", "testShot02MarbleGame", "testShot03SelectModel", "testShot04Profile", "testShot05HardwareProfile",
         "testShot06SidebarHold", "testShot07OtherModels", "testShot08ChatSearch", "testShot09AddToChat", "testShot10Tools"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=["sim", "phone"], required=True)
    p.add_argument("--udid", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--dd", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config", default=os.environ.get("DEMO_CONFIG", "Debug"))
    p.add_argument("--preflight", action="store_true", help="run only testPreflight: saves nothing")
    p.add_argument("--work", help="working folder (default .build/sim)")
    p.add_argument("numbers", nargs="*", type=int)
    a = p.parse_args()
    chosen = a.numbers or list(range(1, 11))
    work = a.work or os.path.join(a.root, ".build", "sim")
    os.makedirs(work, exist_ok=True)
    if a.target == "phone" and os.environ.get("DEMO_PRACTICE"):
        sys.exit("REFUSING: DEMO_PRACTICE is set, and pictures from the phone must come from the real engine only")
    bundle = os.path.join(work, "shots.xcresult")
    exported = os.path.join(work, "shots-export")
    for path in (bundle, exported):
        shutil.rmtree(path, ignore_errors=True)
    env = dict(os.environ, TEST_RUNNER_DEMO_PRACTICE=os.environ.get("DEMO_PRACTICE", ""))
    for key in ("DEMO_MODEL", "DEMO_TOOLS", "DEMO_ARTIFACTS", "DEMO_PORT"):
        if os.environ.get(key):
            env["TEST_RUNNER_" + key] = os.environ[key]
    cmd = ["xcodebuild", "test-without-building" if (a.target == "sim" or os.environ.get("DEMO_PREBUILT")) else "test", "-project", os.path.join(a.root, "client/Tsunami.xcodeproj"),
           "-scheme", os.environ.get("DEMO_SCHEME", "Tsunami"), "-configuration", a.config, "-destination", f"id={a.udid}", "-derivedDataPath", a.dd, "-resultBundlePath", bundle]
    if a.preflight:
        cmd += ["-only-testing:TsunamiUITests/ScreenshotTests/testPreflight"]
    else:
        cmd += [f"-only-testing:TsunamiUITests/ScreenshotTests/{TESTS[n - 1]}" for n in chosen]
    if a.target == "sim":
        cmd += [f"LIBRARY_SEARCH_PATHS={work}", "CODE_SIGN_IDENTITY=-"]
    else:
        import shlex
        cmd += shlex.split(os.environ.get("DEMO_XCODEBUILD_ARGS", ""))
    log = os.path.join(work, "shots.log")
    with open(log, "w") as f:
        subprocess.run(cmd, cwd=os.path.join(a.root, "client"), env=env, stdout=f, stderr=subprocess.STDOUT)
    text = open(log, errors="replace").read()
    results = {m.group(1): m.group(2) for m in re.finditer(r"Test Case '-\[\S+ (\w+)\]' (passed|failed|skipped)", text)}
    if a.preflight:
        ok = "DEMO-PREFLIGHT ok" in text
        shutil.rmtree(bundle, ignore_errors=True)
        print("PREFLIGHT " + ("ok: the demo store is isolated and the models are there" if ok else f"FAILED, see {log}"))
        sys.exit(0 if ok else 1)
    subprocess.run(["xcrun", "xcresulttool", "export", "attachments", "--path", bundle, "--output-path", exported],
                   check=True, stdout=subprocess.DEVNULL)
    manifest = json.load(open(os.path.join(exported, "manifest.json")))
    found = {}
    for test in manifest:
        for att in test.get("attachments", []):
            m = re.search(r"SHOT-(\d\d-[a-z-]+)", att.get("suggestedHumanReadableName", ""))
            if m:
                found[m.group(1)] = os.path.join(exported, att["exportedFileName"])
    practice = a.target == "sim"
    folder = os.path.join(a.out, "practice", "screenshots") if practice else os.path.join(a.out, "screenshots")
    os.makedirs(folder, exist_ok=True)
    bad = 0
    for n in chosen:
        names, test = NAMES[n - 1].split("|"), TESTS[n - 1]
        name = next((x for x in names if x in found), names[0])
        outcome = results.get(test, "not run")
        if name not in found:
            reason = "skipped (screens not built yet)" if outcome == "skipped" else f"no picture ({outcome}); see {log}"
            print(f"{'SKIPPED' if outcome == 'skipped' else 'MISSING'} {name}: {reason}")
            bad += outcome != "skipped"
            continue
        size = Image.open(found[name]).size
        if size != WANT:
            print(f"REFUSING {name}: {size[0]} x {size[1]}, not {WANT[0]} x {WANT[1]} (use an iPhone 16/17 Pro Max)")
            bad += 1
            continue
        target = os.path.join(folder, ("practice-" if practice else "") + name + ".png")
        shutil.copyfile(found[name], target)
        print(f"DONE {name}: {target} {size[0]} x {size[1]}")
    if a.target == "phone":
        # The result bundle holds the whole run: keep nothing of it. Only the ten pictures stay.
        shutil.rmtree(bundle, ignore_errors=True)
        shutil.rmtree(exported, ignore_errors=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
