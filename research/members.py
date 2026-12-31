"""The S&P 500 list of 4 January 2012, from that day's Wikipedia page."""

import io, json, urllib.request, urllib.parse, pandas as pd


def get(u):
    return (
        urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "stock-list-reader/1.0"}), timeout=30)
        .read()
        .decode()
    )


q = urllib.parse.urlencode(
    dict(
        action="query",
        prop="revisions",
        titles="List of S&P 500 companies",
        rvlimit=1,
        rvstart="2012-01-05T00:00:00Z",
        rvdir="older",
        rvprop="ids|timestamp",
        format="json",
        redirects=1,
    )
)
j = json.loads(get("https://en.wikipedia.org/w/api.php?" + q))
p = next(iter(j["query"]["pages"].values()))
v = p["revisions"][0]
print(p["title"], v)
T = pd.read_html(io.StringIO(get(f"https://en.wikipedia.org/w/index.php?oldid={v['revid']}")))
print([(t.shape, list(map(str, t.columns))[:9]) for t in T if len(t) > 50])
t = max(T, key=len)
print(t.head(3).to_string())
pd.to_pickle(t, "wiki2012.pkl")
