"""Each industry/date outcome occurs once. Lag windows never cross industries."""

from pathlib import Path

import numpy as np
import pandas as pd

from silicon.data import prepare, read_table

DATA = Path(__file__).resolve().parents[1] / "data"
FILES = {"mroz": "mroz.csv", "sipp": "sipp1991_401k.csv", "ff49": "ff49_daily_2000_2026.csv.gz"}


def make(name):
    frame = read_table(DATA / FILES[name])
    if name == "mroz":
        return prepare(frame, "lwage", "educ", ["exper", "expersq"], "fatheduc")
    if name == "sipp":
        frame["net_tfa"] /= 1000
        return prepare(frame, "net_tfa", "p401", "age inc fsize educ db marr twoearn pira hown".split(), "e401")
    dates = frame.pop("date")
    assert dates.is_monotonic_increasing and dates.is_unique
    returns = frame.to_numpy().T * 100
    windows = np.lib.stride_tricks.sliding_window_view(returns, 13, axis=1)
    panel = pd.DataFrame(windows[:, :, ::-1].reshape(-1, 13), columns=[f"L{i}" for i in range(13)])
    panel["market"] = ((returns.sum(axis=0)[12:] - returns[:, 12:]) / 48).ravel()
    return prepare(panel, "L0", "L1", list(panel.columns[2:]))
