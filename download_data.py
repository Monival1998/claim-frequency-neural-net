"""Download the public data set into data/."""
from pathlib import Path

from sklearn.datasets import fetch_openml

DATA = Path(__file__).resolve().parent / "data"

DATA.mkdir(exist_ok=True)
frame = fetch_openml(data_id=41214, as_frame=True, parser="auto").frame
frame.to_csv(DATA / "freMTPL2freq.csv", index=False)
