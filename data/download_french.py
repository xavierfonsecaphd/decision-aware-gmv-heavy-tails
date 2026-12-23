"""Download the four daily portfolio files used in the paper from the Kenneth R. French Data Library.

Usage (from the repository root):
    python data/download_french.py           # writes data/raw/*.csv
    python code/parse_french.py data/raw data/processed

The data are not redistributed in this repository; they are free to download from
https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
The paper uses the release built from the 202610 CRSP database (first line of each CSV).
The Data Library is updated regularly, so a later download can differ slightly from the
paper's vintage; compare with data/SHA256SUMS.txt.
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/Ken.French/ftp/"
FILES = {  # zip on the Data Library -> canonical CSV name used by the code
    "10_Industry_Portfolios_daily_CSV.zip": "10_Industry_Portfolios_Daily.csv",
    "49_Industry_Portfolios_daily_CSV.zip": "49_Industry_Portfolios_Daily.csv",
    "25_Portfolios_5x5_Daily_CSV.zip": "25_Portfolios_5x5_Daily.csv",
    "100_Portfolios_10x10_Daily_CSV.zip": "100_Portfolios_10x10_Daily.csv",
}

raw = Path(__file__).resolve().parent / "raw"
raw.mkdir(exist_ok=True)
expected = {}
sums = Path(__file__).resolve().parent / "SHA256SUMS.txt"
for line in sums.read_text().splitlines():
    h, name = line.split()
    expected[name] = h

for zname, csv in FILES.items():
    req = urllib.request.Request(BASE + zname, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    member = [m for m in z.namelist() if m.lower().endswith(".csv")][0]
    data = z.read(member)
    (raw / csv).write_bytes(data)
    h = hashlib.sha256(data).hexdigest()
    first = data.decode(errors="replace").splitlines()[0].strip()
    status = "matches the paper's vintage" if expected.get(csv) == h else "differs from the paper's vintage"
    print(f"{csv}: {first} -> {status}")
