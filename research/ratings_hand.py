"""The rating inputs on a tiny made-up case, to check by eye."""

import numpy as np, pandas as pd
from try14 import inputs, NAMES

days = pd.bdate_range("2020-01-01", periods=300)
g = pd.DataFrame({"when": [days[5], days[7], days[7]], "ud": [1, -1, 0], "chg": [0.1, np.nan, -0.2]})
r = np.zeros(300)
r[7] = -3.0
F = pd.DataFrame(inputs(g, days, r), columns=NAMES)
print(F.iloc[[4, 5, 6, 7, 9, 10, 12, 26, 27]].round(3).to_string())
print(
    "late version is the same, one row lower:",
    np.allclose(inputs(g, days, np.r_[0, r[:-1]], 1)[6:], inputs(g, days, r)[5:-1], equal_nan=True),
)
