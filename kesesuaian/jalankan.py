#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Run the KISI conformance vectors against one or more readers.

    python3 -I jalankan.py VEKTOR_DIR --reader NAME='COMMAND {}' [--reader ...] [--dump NAME='COMMAND {}']
                           [--json HASIL.json]

A reader is any command that takes a file path in place of {} and exits 0 when it accepts the file and
non-zero when it rejects it. Level 1 (container) = every valid vector accepted and every invalid vector
rejected. Level 2 (values) = a --dump command prints the same JSON as MANIFEST.json "expect" for every valid
vector (shape, dtype, layer and the f32 value digest of every tensor).

--override MANIFEST43 runs this kit for a 4.3 reader: the 4.3 kit (buat_vektor43.py) lists the kit-3
vectors whose verdict, rule or expected dump changes once minor 3 exists ("overrides_kit3"), and those replace the
entries here. Run the 4.3 kit itself the usual way (its MANIFEST has no overrides).

Results are reported per format_minor, because a reader may implement only one minor (spec 2.3): rejecting a
whole minor it does not implement is reported as "out of scope", not as a failure, when every vector of that
minor is rejected.
"""
import argparse
import json
import os
import shlex
import struct
import subprocess
import sys


def run(cmd, path):
    argv = [a.replace("{}", path) for a in shlex.split(cmd)]
    try:
        p = subprocess.run(argv, capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    return p.returncode, (p.stderr or p.stdout).decode("utf-8", "replace").strip().splitlines()[-1:] or [""]


def minor_of(path):
    with open(path, "rb") as f:
        h = f.read(16)
    return struct.unpack_from("<I", h, 12)[0] if len(h) >= 16 and h[:8] == b"KISI0004" else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--reader", action="append", default=[])
    ap.add_argument("--dump", action="append", default=[])
    ap.add_argument("--verify", action="append", default=[],
                    help="NAME=CMD that also hashes the payload (vectors with mode verify, rule D03)")
    ap.add_argument("--override", help="MANIFEST.json of a newer kit: apply its overrides_kit<N> for this kit "
                    "(the 4.3 kit overrides kit 3, the 4.4 kit overrides kit 4)")
    ap.add_argument("--json")
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.dir, "MANIFEST.json")))
    vec = man["vectors"]
    out = {"spec": man["spec"], "kit_version": man["kit_version"], "readers": {}}
    if a.override:
        om = json.load(open(a.override))
        ov = om.get("overrides_kit%d" % man["kit_version"]) or om["overrides_kit3"]
        if ov["kit_version"] != man["kit_version"] or ov["spec"] != man["spec"]:
            raise SystemExit("--override was made for kit %s (spec %s), this is kit %s (spec %s)"
                             % (ov["kit_version"], ov["spec"], man["kit_version"], man["spec"]))
        vec = [dict(v, **{k: x for k, x in ov["vectors"].get(v["id"], {}).items() if k in ("valid", "rule", "expect")})
               for v in vec]
        out["override"] = {"from": a.override, "changed": sorted(ov["vectors"])}
    verifiers = dict(x.split("=", 1) for x in a.verify)
    for spec in a.reader:
        name, cmd = spec.split("=", 1)
        per = {}
        rows = []
        skipped = []
        for v in vec:
            path = os.path.join(a.dir, v["file"])
            mi = v.get("minor", minor_of(path))
            if v.get("mode") == "verify":
                if name not in verifiers:
                    skipped.append(v["id"])
                    continue
                rc, msg = run(verifiers[name], path)
            else:
                rc, msg = run(cmd, path)
            accepted = rc == 0
            ok = accepted == v["valid"]
            rows.append({"id": v["id"], "minor": mi, "valid": v["valid"], "rule": v["rule"], "accepted": accepted,
                         "ok": ok, "msg": msg[0][:160] if isinstance(msg, list) else msg})
        for mi in sorted({r["minor"] for r in rows if r["minor"] >= 0}):
            rs = [r for r in rows if r["minor"] == mi]
            valid = [r for r in rs if r["valid"]]
            scope = not any(r["accepted"] for r in valid) and all(not r["accepted"] for r in rs)
            per[mi] = {"vectors": len(rs), "pass": sum(r["ok"] for r in rs),
                       "false_reject": [r["id"] for r in rs if r["valid"] and not r["accepted"]],
                       "false_accept": [r["id"] for r in rs if not r["valid"] and r["accepted"]],
                       "out_of_scope": scope}
        out["readers"][name] = {"command": cmd, "by_minor": per, "rows": rows, "skipped_need_verify": skipped}
    for spec in a.dump:
        name, cmd = spec.split("=", 1)
        bad = []
        for v in vec:
            if not v["valid"]:
                continue
            argv = [x.replace("{}", os.path.join(a.dir, v["file"])) for x in shlex.split(cmd)]
            p = subprocess.run(argv, capture_output=True, timeout=120)
            try:
                got = json.loads(p.stdout)
            except ValueError:
                got = None
            if got != v["expect"]:
                bad.append(v["id"])
        out["readers"].setdefault(name, {})["level2_mismatch"] = bad
        out["readers"][name]["level2_checked"] = sum(1 for v in vec if v["valid"])

    print("KISI conformance kit v%d (spec %s), %d vectors%s" % (man["kit_version"], man["spec"], len(vec),
          " (overrides for a 4.3 reader applied)" if a.override else ""))
    for name, r in out["readers"].items():
        for mi, s in sorted(r.get("by_minor", {}).items()):
            tag = "OUT OF SCOPE" if s["out_of_scope"] else ("PASS" if s["pass"] == s["vectors"] else "FAIL")
            print("  %-14s minor %d: %3d/%3d  %s" % (name, mi, s["pass"], s["vectors"], tag))
            if not s["out_of_scope"]:
                for vid in s["false_reject"]:
                    print("      wrongly rejects valid %s" % vid)
                for vid in s["false_accept"]:
                    print("      wrongly accepts invalid %s" % vid)
        if r.get("skipped_need_verify"):
            print("  %-14s skipped %d vector(s) that need --verify: %s" % (name, len(r["skipped_need_verify"]),
                                                                          " ".join(r["skipped_need_verify"])))
        if "level2_mismatch" in r:
            print("  %-14s level 2: %d/%d value digests match" % (
                name, r["level2_checked"] - len(r["level2_mismatch"]), r["level2_checked"]))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    sys.exit(main())
