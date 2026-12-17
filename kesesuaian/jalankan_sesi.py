#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Run the KSESI003 session vectors (vektor_sesi/) against a session reader.

    python3 -I jalankan_sesi.py [VEKTOR_SESI_DIR] [--reader 'COMMAND {} {model}']

The reader gets the session path in place of {} and the bound model in place of {model}; it exits 0 when it
accepts and non-zero when it rejects. The default reader is ref/ksesi_ref.py (check --model --verify), and for
it the rule code in the message must match too. A reader that skips the value scan may pass --no-verify, which
reports E10 vectors as out of scope instead of failed.
"""
import json
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv):
    d = argv[0] if argv and not argv[0].startswith("--") else os.path.join(HERE, "vektor_sesi")
    ref = os.path.join(HERE, "..", "ref", "ksesi_ref.py")
    reader = argv[argv.index("--reader") + 1] if "--reader" in argv else \
        "%s -I %s check {} --model {model} --verify" % (shlex.quote(sys.executable), shlex.quote(ref))
    is_ref = "--reader" not in argv
    man = json.load(open(os.path.join(d, "MANIFEST.json")))
    model = os.path.normpath(os.path.join(d, man["model"]))
    ok = bad = skipped = 0
    for v in man["vectors"]:
        if v["needs_verify"] and "--no-verify" in argv:
            skipped += 1
            continue
        args = [a.replace("{model}", model).replace("{}", os.path.join(d, v["file"])) for a in shlex.split(reader)]
        p = subprocess.run(args, capture_output=True, timeout=60)
        msg = (p.stderr or p.stdout).decode("utf-8", "replace").strip()
        accepted = p.returncode == 0
        good = accepted == v["valid"] and (not is_ref or v["valid"] or msg.startswith(v["rule"] + ":"))
        ok += good
        bad += not good
        if not good:
            print("FAIL %-22s expected %s, got %s %s" % (v["file"], "accept" if v["valid"] else "reject " + v["rule"],
                                                         "accept" if accepted else "reject", msg[:80]))
    print("%d/%d session vectors as expected%s" % (ok, ok + bad, ", %d out of scope (E10)" % skipped if skipped else ""))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
