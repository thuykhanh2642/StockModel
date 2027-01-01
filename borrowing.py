"""What it costs to borrow shares, saved three times a weekday because the list only says how it is at the moment.

    python borrowing.py      saves the list as it is now

To sell a share short somebody has to lend it. Interactive Brokers publishes which US shares it can lend, how many and at
what yearly fee, and renews the list every quarter of an hour. It is one broker's list, and only an indication. No model
uses it. It is for finding out whether the stocks that did worst after a gap could have been sold short at all.

Estimates/Borrowing/2027-01/2027-01-04_0918.csv.xz is the list made on 4 January 2027 at 09:18 in New York, one row per
share in US dollars, as the broker wrote it:
- fee is what the lender takes, in percent a year. rebate is what is paid on the money from the sale, so below 0 it is a cost
- available is the number of shares. >10000000 means more than that
- a share that is not in the list could not be borrowed, and NA means that no fee was given
Use read() to open one: some shares have names like NA and TRUE, which other programs take for something else.

These files hold no prices and no outcomes, so reading them gives away nothing about the check of March 2027.

The broker allows copies for one's own, non-commercial use, if its notice stays with them (NOTICE.txt). So they must never
go into the app's public repository. The folder is inside Estimates/, which is not in it, and is backed up with it.
"""

import csv
import ftplib
import html
import io
import lzma
import os
import re
import urllib.request
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pandas as pd

WEB = "https://www.interactivebrokers.com/shortstock/usa.txt"
FTP = "ftp2.interactivebrokers.com"  # the same file, with a user name that the broker publishes for everyone
TERMS = "https://www.interactivebrokers.com/en/general/homepage-disclosures.php"
FOLDER = Path(__file__).resolve().parent / "Estimates" / "Borrowing"
COLUMNS = {"symbol": "SYM", "fee": "FEERATE", "rebate": "REBATERATE", "available": "AVAILABLE"}  # ours: the broker's
FEWEST = 10_000  # shares in a list. On 1 January 2027 there were 20,321


def from_web() -> bytes:
    with urllib.request.urlopen(WEB, timeout=60) as answer:
        return answer.read()


def from_ftp() -> bytes:
    found = io.BytesIO()
    with ftplib.FTP(FTP, timeout=60) as server:
        server.login("shortstock", "")
        server.retrbinary("RETR usa.txt", found.write)
    return found.getvalue()


def terms() -> str:
    """The broker's notice, which has to stay with every copy."""
    with urllib.request.urlopen(TERMS, timeout=60) as answer:
        page = answer.read().decode("utf-8")
    text = html.unescape(re.sub(r"<[^>]+>", " ", page[page.index("Proprietary rights") : page.index("</main>")]))
    return f"{TERMS}\n\n" + "\n".join(line for line in (" ".join(x.split()) for x in text.splitlines()) if line) + "\n"


def parse(raw: bytes) -> tuple[datetime, list[dict[str, str]]]:
    """When a list was made, in New York time, and its shares in US dollars. One that is not whole raises ValueError."""
    lines = raw.decode("utf-8").splitlines()
    if len(lines) < 3 or not lines[0].startswith("#BOF|"):
        raise ValueError("this is not a list of shares")
    first, head, *body, last = lines
    if last != f"#EOF|{len(body)}":
        raise ValueError(f"the list is not whole: {len(body)} shares, and its last line is {last[:20]!r}")
    if len(body) < FEWEST:
        raise ValueError(f"only {len(body)} shares")
    names = head.strip("#").split("|")
    rows = [dict(zip(names, line.split("|"), strict=True)) for line in body]
    if missing := {*COLUMNS.values(), "CUR"} - {*names}:
        raise ValueError(f"the list has no {', '.join(sorted(missing))}")
    made = datetime.strptime(first, "#BOF|%Y.%m.%d|%H:%M:%S")
    return made, [{ours: row[theirs] for ours, theirs in COLUMNS.items()} for row in rows if row["CUR"] == "USD"]


def record(note: Callable[[str], None] = lambda text: None) -> Path | None:
    """Save the list as it is now. Returns its file, or None if this very list is saved already."""
    trouble = []
    for source in (from_web, from_ftp):
        try:
            made, rows = parse(source())
            break
        except (OSError, EOFError, ValueError, ftplib.Error) as exc:
            trouble.append(str(exc) or type(exc).__name__)
    else:
        raise ConnectionError(f"no good list from the broker: {'; '.join(trouble)}")
    path = FOLDER / f"{made:%Y-%m}" / f"{made:%Y-%m-%d_%H%M}.csv.xz"
    new = not path.exists()
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = io.StringIO()
        writer = csv.DictWriter(text, list(COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        half = path.with_suffix(".part")  # so that a stopped run leaves no half list under the real name
        half.write_bytes(lzma.compress(text.getvalue().encode("utf-8")))
        os.replace(half, path)
    if not (FOLDER / "NOTICE.txt").exists():
        try:
            (FOLDER / "NOTICE.txt").write_text(terms(), "utf-8")
        except (OSError, ValueError) as exc:
            note(f"The broker's notice could not be saved, the next run tries again: {exc}")
    return path if new else None


def read(path: Path) -> pd.DataFrame:
    """A saved list by symbol, as Yahoo writes it: fee and rebate in percent a year, and the shares available."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    numbers = {name: pd.to_numeric(table[name].str.lstrip(">"), errors="coerce") for name in ("fee", "rebate", "available")}
    return pd.DataFrame(numbers).set_index(table["symbol"].str.replace(" ", "-"))


if __name__ == "__main__":
    print(record(print) or "This list is saved already")
