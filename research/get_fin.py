"""Download the SEC's file of reported financials for about 300 companies. Files already here are kept.

The SEC asks scripts for a contact email. Type it when asked: it is sent only to sec.gov and never saved."""

import gzip, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://data.sec.gov/api/xbrl/companyfacts/"
LIMIT = 1_000_000_000  # stop after 1 GB
here = Path.cwd()
out = here / "fin"
out.mkdir(exist_ok=True)
ciks = (here / "fin_ciks.txt").read_text().split()
contact = input("Contact email to send to the SEC: ").strip()
if "@" not in contact:
    sys.exit("That does not look like an email address. Nothing was sent.")
got = 0


def get(cik):
    global got
    p = out / f"{cik}.json.gz"
    if p.exists():
        return cik, p.stat().st_size, "already here"
    if got > LIMIT:
        return cik, 0, "not asked: the 1 GB limit was reached"
    why = ""
    for _ in range(3):
        try:
            req = urllib.request.Request(
                f"{BASE}CIK{int(cik):010d}.json",
                headers={"User-Agent": f"Personal stock research {contact}", "Accept-Encoding": "gzip"},
            )
            with urllib.request.urlopen(req, timeout=90) as r:
                data, packed = r.read(), r.headers.get("Content-Encoding") == "gzip"
            got += len(data)
            if "facts" not in json.loads(gzip.decompress(data) if packed else data):
                return cik, 0, "the SEC sent something unexpected"
            part = p.with_suffix(".part")
            part.write_bytes(data if packed else gzip.compress(data, 5))
            part.replace(p)
            time.sleep(0.5)
            return cik, p.stat().st_size, "saved"
        except Exception as e:
            why = f"{type(e).__name__}: {e}"
            if "403" in why or "404" in why:
                break
            time.sleep(3)
    return cik, 0, why


first = get(ciks[0])
print(*first)
if not first[1]:
    sys.exit("Stopped after the first file. Paste this message to Claude.")
with ThreadPoolExecutor(3) as pool:
    done = []
    for r in pool.map(get, ciks):
        done.append(r)
        if not r[1] or len(done) % 25 == 0:
            print(f"{len(done)}/{len(ciks)}", r[0], r[2], flush=True)
print(
    "Finished:", sum(r[1] > 0 for r in done), "of", len(ciks), "companies,", round(sum(r[1] for r in done) / 1e6), "MB"
)
