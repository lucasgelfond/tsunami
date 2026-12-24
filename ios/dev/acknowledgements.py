#!/usr/bin/env python3
"""Writes client/Tsunami/Settings.bundle: the "Acknowledgments" page in the iOS Settings app, one child pane
per library, with the licence texts.

    python3 dev/acknowledgements.py [--lock PATH/Cargo.lock] [--registry DIR] [--check]

What goes in:
  * Magnitude (Apache 2.0): dev/licenses/magnitude-LICENSE, from the pinned commit of
    github.com/magnitudedev/magnitude. That repository has no NOTICE file; if dev/licenses/magnitude-NOTICE
    exists it is added.
  * llama.cpp / ggml (MIT), which Magnitude's templates carry: dev/licenses/llama.cpp-LICENSE.
  * The lobe-icons set (MIT): dev/licenses/lobe-icons-LICENSE.
  * Every Rust crate linked into the iOS library: start at `tsunami-ios-bridge` in Cargo.lock, follow each crate's
    own manifest (normal dependencies only, the ones whose `cfg` holds on aarch64-apple-ios; build scripts,
    proc macros and dev dependencies are not shipped), and copy the licence and notice files from
    ~/.cargo/registry. Magnitude's own crates are covered by
    its Apache 2.0 text.

--check lists what was found and what is missing, and writes nothing. Exit status 1 if a crate in the
closure is missing from the registry. A crate with no licence file gets a notice from its manifest.
"""
import argparse, glob, hashlib, os, re, sys, tomllib
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LOCK = next((p for p in (os.path.join(ROOT, "bridge", "Cargo.lock"),
                                 os.path.join(ROOT, "magnitude-inference", "Cargo.lock"),
                                 os.path.join(ROOT, "..", "Cargo.lock"))
                     if os.path.exists(p)), os.path.join(ROOT, "bridge", "Cargo.lock"))
BUNDLE = os.path.join(ROOT, "client", "Tsunami", "Settings.bundle")
LICENSES = os.path.join(ROOT, "dev", "licenses")

# The target the library is built for.
CFG = {"target_os": "ios", "target_vendor": "apple", "target_arch": "aarch64", "target_family": "unix",
       "target_env": "", "target_endian": "little", "target_pointer_width": "64", "panic": "unwind",
       "target_abi": ""}
FLAGS = {"unix", "debug_assertions_off"}
TARGET = "aarch64-apple-ios"


def cfg_holds(expr):
    expr = expr.strip()
    tokens = re.findall(r'"[^"]*"|[A-Za-z_][A-Za-z0-9_]*|[(),=]', expr)
    pos = 0

    def parse():
        nonlocal pos
        name = tokens[pos]; pos += 1
        if name in ("all", "any", "not") and pos < len(tokens) and tokens[pos] == "(":
            pos += 1
            args = []
            while tokens[pos] != ")":
                args.append(parse())
                if tokens[pos] == ",":
                    pos += 1
            pos += 1
            return {"all": all, "any": any}[name](args) if name != "not" else not args[0]
        if pos < len(tokens) and tokens[pos] == "=":
            pos += 1
            value = tokens[pos].strip('"'); pos += 1
            if name == "target_has_atomic":
                return True
            return CFG.get(name) == value
        return name in FLAGS
    return parse()


def target_applies(key):
    if key == TARGET:
        return True
    m = re.fullmatch(r"cfg\((.*)\)", key.strip(), re.S)
    return bool(m) and cfg_holds(m.group(1))


def normal_deps(manifest):
    """Names (as in Cargo.lock) of the dependencies that are linked on iOS, with renames resolved."""
    found = {}

    def add(table):
        for key, spec in table.items():
            found[spec.get("package", key) if isinstance(spec, dict) else key] = True
    add(manifest.get("dependencies", {}))
    for key, table in manifest.get("target", {}).items():
        if target_applies(key):
            add(table.get("dependencies", {}))
    return set(found)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", default=DEFAULT_LOCK)
    ap.add_argument("--registry", default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    lock = tomllib.load(open(args.lock, "rb"))["package"]
    by_name = defaultdict(list)
    for p in lock:
        by_name[p["name"]].append(p)
    registries = [args.registry] if args.registry else glob.glob(os.path.expanduser("~/.cargo/registry/src/*"))
    workspace = os.path.dirname(ROOT)

    path_dirs = {}
    for search_root in (os.path.join(workspace, "crates"), os.path.join(workspace, "vendor"), os.path.join(ROOT, "bridge")):
        if not os.path.isdir(search_root):
            continue
        for dirpath, dirnames, filenames in os.walk(search_root):
            dirnames[:] = [d for d in dirnames if d not in ("target", "node_modules", ".git", ".build")]
            if "Cargo.toml" in filenames:
                try:
                    t = tomllib.load(open(os.path.join(dirpath, "Cargo.toml"), "rb")).get("package", {})
                    if t.get("name"):
                        path_dirs[t["name"]] = dirpath
                except Exception:
                    pass

    def crate_dir(p):
        if p.get("source"):
            for r in registries:
                d = os.path.join(r, f'{p["name"]}-{p["version"]}')
                if os.path.isdir(d):
                    return d
            return None
        return path_dirs.get(p["name"])

    def locate(dep):
        parts = dep.split(" ")
        cands = by_name[parts[0]]
        if len(parts) > 1:
            cands = [c for c in cands if c["version"] == parts[1]] or cands
        return cands[0]

    start = by_name["tsunami-ios-bridge"][0]
    seen, order, missing_dirs = {}, [], []
    stack = [start]
    while stack:
        p = stack.pop()
        k = (p["name"], p["version"])
        if k in seen:
            continue
        seen[k] = p
        d = path_dirs.get(p["name"]) if not p.get("source") else crate_dir(p)
        if d is None:
            missing_dirs.append(k)
            deps = {x.split(" ")[0] for x in p.get("dependencies", [])}  # cannot tell the kind: take all
        else:
            m = tomllib.load(open(os.path.join(d, "Cargo.toml"), "rb"))
            if m.get("lib", {}).get("proc-macro"):
                del seen[k]
                continue
            deps = normal_deps(m)
        p["_dir"] = d
        order.append(p)
        for dep in p.get("dependencies", []):
            if dep.split(" ")[0] in deps:
                stack.append(locate(dep))

    registry_crates = sorted((p for p in order if p.get("source")), key=lambda p: (p["name"], p["version"]))
    own = sorted(p["name"] for p in order if not p.get("source"))

    pattern = re.compile(r"^(licen[cs]e|copying|notice|unlicense|copyright)([-_. ].*)?$", re.I)
    copyright = re.compile(r"^\s*(?:Copyright|\(c\)|\u00a9)\s*(?:\(c\)|\u00a9|\d|\[|by\b).*$", re.M)
    groups = defaultdict(lambda: {"text": None, "crates": {}})  # body -> crate -> copyright lines
    no_license = []
    per_crate = defaultdict(list)  # crate -> [(licence body, copyright lines)]
    for p in registry_crates:
        d = p["_dir"]
        files = []
        if d:
            for dirpath, dirnames, names in os.walk(d):
                depth = dirpath[len(d):].count(os.sep)
                if depth > 1:
                    dirnames[:] = []
                    continue
                for n in sorted(names):
                    if pattern.match(n) and not n.endswith((".rs", ".toml", ".py", ".sh")):
                        files.append(os.path.join(dirpath, n))
        found = 0
        seen_text = set()
        for f in files:
            t = open(f, encoding="utf-8", errors="replace").read().strip()
            if not t or t in seen_text:
                continue
            seen_text.add(t)
            found += 1
            lines = [l.strip() for l in copyright.findall(t)]
            body = copyright.sub("", t)
            key = re.sub(r"\s+", " ", body).strip()
            g = groups[key]
            g["text"] = g["text"] or re.sub(r"\n{3,}", "\n\n", body).strip()
            g["crates"][f'{p["name"]} {p["version"]}'] = (g["crates"].get(f'{p["name"]} {p["version"]}') or []) + lines
            per_crate[f'{p["name"]} {p["version"]}'].append((g["text"], lines))
        if not found:
            no_license.append(p)

    print(f"{len(order)} crates in the closure for {TARGET}: {len(registry_crates)} from crates.io, {len(own)} Magnitude/Seismic/Tsunami",
          file=sys.stderr)
    print(f"{len(seen) and sum(1 for p in lock if p.get('source'))} crates.io packages in Cargo.lock in all, "
          f"{len(registry_crates)} of them linked on iOS", file=sys.stderr)
    for k in missing_dirs:
        print(f"  not found on disk: {k[0]} {k[1]}", file=sys.stderr)
    for p in no_license:
        print(f'  no licence file (manifest notice used): {p["name"]} {p["version"]}', file=sys.stderr)
    print(f"{len(groups)} distinct licence texts", file=sys.stderr)
    if args.check:
        sys.exit(1 if missing_dirs else 0)

    def read(name):
        path = os.path.join(LICENSES, name)
        return open(path, encoding="utf-8").read().strip("\n").rstrip() if os.path.exists(path) else None

    mit_body = read("lobe-icons-LICENSE") or ""
    mit_body = mit_body[mit_body.index("Permission is hereby granted"):] if "Permission is hereby granted" in mit_body else ""

    # (title, text) of every pane: what Tsunami is built from, then the crates.
    built = [
        ("Magnitude", "The inference engine, from https://github.com/magnitudedev/magnitude: the magnitude-* and seismic-* "
         "crates (Apache License 2.0).\n\n" + read("magnitude-LICENSE") + (("\n\nNOTICE\n\n" + read("magnitude-NOTICE")) if read("magnitude-NOTICE") else "")),
        ("llama.cpp and ggml", "Carried by Magnitude's templates (MIT).\n\n" + read("llama.cpp-LICENSE")),
        ("FreeBSD libm", "Adapted in Magnitude's gelu kernel.\n\nCopyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.\n\n"
         "Developed at SunPro, a Sun Microsystems, Inc. business. Permission to use, copy, modify, and distribute this "
         "software is freely granted, provided that this notice is preserved."),
        ("lobe-icons", "The maker logos in the app belong to their makers.\n\nqwen, liquid, meta, gemma, nvidia, deepseek and glm "
         "are drawn by lobe-icons (MIT).\n\n" + read("lobe-icons-LICENSE")),
        ("Rust standard library", "The Rust standard library and the crates it bundles (addr2line, gimli, miniz_oxide, object, "
         "rustc-demangle and others): Copyright (c) The Rust Project Developers, MIT or Apache 2.0. The Apache License 2.0 is "
         "given in full under Magnitude."),
    ]
    crates = []
    for p in registry_crates:
        key = f'{p["name"]} {p["version"]}'
        if per_crate.get(key):
            parts = []
            for body, lines in per_crate[key]:
                parts.append(("\n".join(dict.fromkeys(lines)) + "\n\n" if lines else "") + body)
            crates.append((key, "\n\n----\n\n".join(parts)))
        else:
            m = tomllib.load(open(os.path.join(p["_dir"], "Cargo.toml"), "rb")).get("package", {})
            who = ", ".join(m.get("authors") or []) or f'the {p["name"]} authors'
            crates.append((key, f'This package carries no licence file. Its manifest states: {m.get("license") or "no licence"}.\n\n'
                                f'Copyright (c) {who}' + (f'\n{m["repository"]}' if m.get("repository") else "") +
                                "\n\nMIT License\n\n" + mit_body + "\n\nWhere the licence is Apache-2.0, see the text under Magnitude."))
    write_bundle(built, crates)


def write_bundle(built, crates):
    """Settings.bundle: Root.plist leads to Acknowledgments.plist, which lists one child pane per library."""
    import plistlib, shutil
    if os.path.isdir(BUNDLE):
        shutil.rmtree(BUNDLE)
    os.makedirs(BUNDLE)

    def save(name, data):
        with open(os.path.join(BUNDLE, name + ".plist"), "wb") as f:
            plistlib.dump(data, f)

    def slug(i, title):
        return f"ack-{i:03d}-" + re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")

    rows = []
    for group, items in (("Built with", built), ("Rust crates", crates)):
        rows.append({"Type": "PSGroupSpecifier", "Title": group})
        for title, text in items:
            name = slug(len(rows), title)
            save(name, {"Title": title, "StringsTable": "Root",
                        "PreferenceSpecifiers": [{"Type": "PSGroupSpecifier", "FooterText": text.strip()}]})
            rows.append({"Type": "PSChildPaneSpecifier", "Title": title, "File": name})
    save("Acknowledgments", {"Title": "Acknowledgments", "StringsTable": "Root", "PreferenceSpecifiers": rows})
    save("Root", {"Title": "Settings", "StringsTable": "Root", "PreferenceSpecifiers": [
        {"Type": "PSGroupSpecifier", "FooterText": "Models are large. Off, they wait for Wi-Fi."},
        {"Type": "PSToggleSwitchSpecifier", "Title": "Download over mobile data", "Key": "tsunami_cellular_downloads", "DefaultValue": False},
        {"Type": "PSGroupSpecifier"},
        {"Type": "PSChildPaneSpecifier", "Title": "Acknowledgments", "File": "Acknowledgments"}]})
    os.makedirs(os.path.join(BUNDLE, "en.lproj"))
    with open(os.path.join(BUNDLE, "en.lproj", "Root.strings"), "w") as f:
        f.write("")
    size = sum(os.path.getsize(os.path.join(BUNDLE, n)) for n in os.listdir(BUNDLE) if n.endswith(".plist"))
    print(f"wrote {BUNDLE}: {len(built) + len(crates)} panes, {size // 1024} KB", file=sys.stderr)


main()
