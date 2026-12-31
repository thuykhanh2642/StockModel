"""Download the SEC's quarterly insider-trade files, 2006 to 2024. Files already here are kept.

The SEC asks scripts for a contact email. Type it when asked: it is sent only to sec.gov and never saved."""

import sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/"
out = Path.cwd() / "sec"
out.mkdir(exist_ok=True)
contact = input("Contact email to send to the SEC: ").strip()
if "@" not in contact:
    sys.exit("That does not look like an email address. Nothing was sent.")


def get(q):
    p = out / f"{q}_form345.zip"
    if p.exists() and zipfile.is_zipfile(p):
        return q, p.stat().st_size, "already here"
    why = ""
    for _ in range(3):
        try:
            req = urllib.request.Request(
                f"{BASE}{q}_form345.zip", headers={"User-Agent": f"Personal stock research {contact}"}
            )
            data = urllib.request.urlopen(req, timeout=90).read()
            part = p.with_suffix(".part")
            part.write_bytes(data)
            if not zipfile.is_zipfile(part):
                return q, 0, "the SEC sent something that is not a zip file"
            part.replace(p)
            time.sleep(0.5)
            return q, len(data), "saved"
        except Exception as e:
            why = f"{type(e).__name__}: {e}"
            if "403" in why or "404" in why:
                break
            time.sleep(3)
    return q, 0, why


first = get("2006q1")
print(*first)
if not first[1]:
    sys.exit("Stopped after the first file. Paste this message to Claude.")
with ThreadPoolExecutor(3) as pool:
    done = []
    for r in pool.map(get, [f"{y}q{k}" for y in range(2006, 2025) for k in (1, 2, 3, 4)]):
        done.append(r)
        print(f"{len(done)}/76", r[0], f"{r[1] / 1e6:.1f} MB", r[2], flush=True)
print("Finished:", sum(r[1] > 0 for r in done), "of 76 files,", round(sum(r[1] for r in done) / 1e6), "MB")
