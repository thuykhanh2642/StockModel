"""Open-market insider buys and sales per company, from the SEC's quarterly files."""

import sys, zipfile, glob, csv
import pandas as pd
from lists import *
from concurrent.futures import ProcessPoolExecutor

ALIAS = {"FB": "META", "GOOGL": "GOOG", "UTX": "RTX", "KFT": None}


def rd(z, name, cols):
    f = [n for n in z.namelist() if n.upper().endswith(name)][0]
    return pd.read_csv(
        z.open(f),
        sep="\t",
        dtype=str,
        usecols=lambda c: c.upper() in cols,
        quoting=csv.QUOTE_NONE,
        on_bad_lines="skip",
        encoding_errors="replace",
    ).rename(columns=str.upper)


def one(path):
    with zipfile.ZipFile(path) as z:
        s = rd(
            z,
            "SUBMISSION.TSV",
            {"ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERTRADINGSYMBOL"},
        )
        t = rd(z, "NONDERIV_TRANS.TSV", {"ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"})
        t = t[t.TRANS_CODE.isin(["P", "S"])]
        o = rd(z, "REPORTINGOWNER.TSV", {"ACCESSION_NUMBER", "RPTOWNERCIK"}).drop_duplicates("ACCESSION_NUMBER")
    s = s[s.DOCUMENT_TYPE.eq("4")]
    s["sym"] = s.ISSUERTRADINGSYMBOL.fillna("").str.upper().str.strip().replace({k: v for k, v in ALIAS.items() if v})
    t["usd"] = pd.to_numeric(t.TRANS_SHARES, errors="coerce") * pd.to_numeric(t.TRANS_PRICEPERSHARE, errors="coerce")
    g = t.groupby(["ACCESSION_NUMBER", "TRANS_CODE"], as_index=False).usd.sum()
    return s.merge(g, on="ACCESSION_NUMBER").merge(o, on="ACCESSION_NUMBER", how="left")[
        ["ISSUERCIK", "sym", "FILING_DATE", "TRANS_CODE", "usd", "RPTOWNERCIK"]
    ]


def load(folder):
    fs = sorted(glob.glob(folder + "/*_form345.zip"))
    with ProcessPoolExecutor(8) as ex:
        a = pd.concat(ex.map(one, fs), ignore_index=True)
    a["ISSUERCIK"] = a.ISSUERCIK.str.lstrip("0")
    a["day"] = pd.to_datetime(a.FILING_DATE, format="%d-%b-%Y", errors="coerce")
    late = a[a.sym.isin(TUNE)]
    cik = late.sort_values("day").drop_duplicates("ISSUERCIK", keep="last").set_index("ISSUERCIK").sym
    a["symbol"] = a.sym.where(a.sym.isin(TUNE))
    a["symbol"] = a.symbol.fillna(a.ISSUERCIK.map(cik))
    a = a[~a.ISSUERCIK.isin(["1387156", "1201135", "712537"])]
    return a.dropna(subset=["symbol", "day"]), len(fs)


if __name__ == "__main__":
    a, n = load(sys.argv[1])
    a.to_pickle(sys.argv[2])
    c = a.groupby("symbol").size().reindex(TUNE).fillna(0)
    print(
        n,
        "files",
        len(a),
        "filings",
        a.day.min(),
        a.day.max(),
        a.TRANS_CODE.value_counts().to_dict(),
        "fewest:",
        c.nsmallest(8).to_dict(),
    )
    print(a.groupby([a.day.dt.year, "TRANS_CODE"]).size().unstack().T.to_string())
