"""Every company number and ticker in the SEC insider files."""

import zipfile, glob, csv, pandas as pd
from concurrent.futures import ProcessPoolExecutor


def one(p):
    with zipfile.ZipFile(p) as z:
        f = [n for n in z.namelist() if n.upper().endswith("SUBMISSION.TSV")][0]
        s = pd.read_csv(
            z.open(f),
            sep="\t",
            dtype=str,
            usecols=["ISSUERCIK", "ISSUERNAME", "ISSUERTRADINGSYMBOL"],
            quoting=csv.QUOTE_NONE,
            on_bad_lines="skip",
            encoding_errors="replace",
        )
    s["sym"] = s.ISSUERTRADINGSYMBOL.fillna("").str.upper().str.strip().str.replace(r"[./ ]", "-", regex=True)
    s["cik"] = s.ISSUERCIK.str.lstrip("0")
    return (
        s.groupby(["sym", "cik"]).agg(n=("cik", "size"), name=("ISSUERNAME", "last")).reset_index().assign(q=p[-18:-12])
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex:
        a = pd.concat(ex.map(one, sorted(glob.glob("sec/*.zip"))), ignore_index=True)
    a["year"] = a.q.str.extract(r"(\d{4})").astype(int)
    pd.to_pickle(a, "cik_raw.pkl")
    print(a.shape, a.year.min(), a.year.max(), a.sym.nunique(), "symbols")
    print(
        a[a.sym.isin(["GOOG", "DIS", "CI", "MSFT"])]
        .groupby(["sym", "cik", "name"])
        .agg(first=("year", "min"), last=("year", "max"), n=("n", "sum"))
        .to_string()
    )
