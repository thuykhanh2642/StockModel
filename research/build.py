"""Build the inputs of the 5-day tests: D.pkl for tries 1 to 12, D2.pkl for tries 13, 14 and 16."""

import pandas as pd

from feats import build
from feats2 import extend
from lists import TUNE

pd.to_pickle(build("TUNE", TUNE), "D.pkl")
pd.to_pickle(extend("ins.pkl"), "D2.pkl")
print("inputs built")
