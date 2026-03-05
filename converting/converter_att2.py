from __future__ import annotations
import os
os.makedirs("icartt", exist_ok=True)
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import getpass
import requests
from requests.auth import HTTPBasicAuth
import pandas as pd
from zipfile import ZipFile
from datetime import datetime, timedelta
from IPython.display import display


PathLike = Union[str, Path]


@dataclass(frozen=True)
class ICARTTInfo:
    path: Path
    header_length: int
    ffi: str


@dataclass(frozen=True)
class VariableDef:
    name: str
    unit: Optional[str] = None
    description: Optional[str] = None
    missing: Optional[float] = None  # per-variable missing, if known


class ICARTTReader:
    """
    General ICARTT/ICT reader.
    """

    def __init__(self, path: PathLike):
        self.path = Path(path)
        self.info = self._read_info()

    def _read_info(self) -> ICARTTInfo:
        with open(self.path, "r", encoding="utf-8", errors="ignore") as f:
            line1 = f.readline().strip()

        parts = [p.strip() for p in line1.split(",")]
        if len(parts) < 2:
            raise ValueError(f"Unexpected ICARTT first line format: {line1!r}")

        header_length = int(parts[0])
        ffi = parts[1]
        return ICARTTInfo(path=self.path, header_length=header_length, ffi=ffi)

    def read_header_lines(self) -> List[str]:
        n = self.info.header_length
        lines: List[str] = []
        with open(self.path, "r", encoding="utf-8", errors="ignore") as f:
            for _ in range(n):
                line = f.readline()
                if not line:
                    break
                lines.append(line.rstrip("\n"))
        return lines

    def read_table(
        self,
        *,
        na_values: Optional[List[Union[str, float, int]]] = None,
        strip_colnames: bool = True,
    ) -> pd.DataFrame:
        skiprows = max(self.info.header_length - 1, 0)

        if na_values is None:
            na_values = self._guess_missing_values()

        df = pd.read_csv(
            self.path,
            skiprows=skiprows,
            sep=",",
            encoding="latin-1",
            encoding_errors="ignore",
            engine="python",
            na_values=na_values,
        )

        if strip_colnames:
            df.columns = [str(c).strip() for c in df.columns]

        return df

    def read_metadata(self) -> Dict[str, str]:
        lines = self.read_header_lines()
        meta: Dict[str, str] = {}

        def safe(i: int) -> str:
            return lines[i].strip() if 0 <= i < len(lines) else ""

        meta["path"] = str(self.path)
        meta["header_length"] = str(self.info.header_length)
        meta["ffi"] = self.info.ffi
        meta["pi"] = safe(1)
        meta["organization"] = safe(2)
        meta["data_description"] = safe(3)
        meta["mission"] = safe(4)
        meta["volume_info"] = safe(5)
        meta["date_info"] = safe(6)
        meta["data_interval"] = safe(7)
        meta["independent_variable"] = safe(8)
        meta["seconds"] = safe(9)

        return {k: v for k, v in meta.items() if v}

    def read_variable_defs(self) -> List[VariableDef]:
        lines = self.read_header_lines()
        if len(lines) < 11:
            return []

        try:
            n_dep = int(lines[9].strip())
        except Exception:
            return []

        start = 12
        block = lines[start: start + n_dep]
        out: List[VariableDef] = []

        for ln in block:
            parts = [p.strip() for p in ln.split(",")]
            if not parts:
                continue
            name = parts[0]
            unit = parts[1] if len(parts) > 1 else None
            desc = ",".join(parts[2:]).strip() if len(parts) > 2 else None
            out.append(VariableDef(name=name, unit=unit or None, description=desc or None))

        miss_map = self._guess_per_variable_missing()
        if miss_map:
            out = [VariableDef(v.name, v.unit, v.description, miss_map.get(v.name)) for v in out]

        return out

    def _guess_missing_values(self) -> List[Union[str, float, int]]:
        lines = self.read_header_lines()
        candidates: List[Union[str, float, int]] = []

        for ln in lines[: min(len(lines), 200)]:
            for tok in ln.replace(",", " ").split():
                if tok.startswith(("-", "+")) and tok[1:].isdigit():
                    val = int(tok)
                    if abs(val) >= 999:
                        candidates.append(val)

        seen = set()
        ordered = []
        for v in candidates:
            if v not in seen:
                seen.add(v)
                ordered.append(v)

        if not ordered:
            ordered = [-9999, -99999, -8888, 9999, 99999]

        return ordered

    def _guess_per_variable_missing(self) -> Dict[str, float]:
        return {}

    def to_csv(
        self,
        out: Optional[PathLike] = None,
        *,
        na_values: Optional[List[Union[str, float, int]]] = None,
        strip_colnames: bool = True,
    ) -> Path:
        df = self.read_table(na_values=na_values, strip_colnames=strip_colnames)
        out_path = Path(out) if out else self.path.with_suffix(".csv")
        df.to_csv(out_path, index=False)
        return out_path

    def to_parquet(
        self,
        out: Optional[PathLike] = None,
        *,
        na_values: Optional[List[Union[str, float, int]]] = None,
        strip_colnames: bool = True,
    ) -> Path:
        df = self.read_table(na_values=na_values, strip_colnames=strip_colnames)
        out_path = Path(out) if out else self.path.with_suffix(".parquet")
        df.to_parquet(out_path, index=False)
        return out_path


open("icartt/_init_.py", "w").close()


# -----------------------------
# netrc (home) + credentials
# -----------------------------
home = Path.home()
netrc_path = home / ("_netrc" if os.name == "nt" else ".netrc")

username = input("Enter NASA Earthdata username: ")
password = getpass.getpass("Enter NASA Earthdata password: ")

netrc_path.write_text(f"machine urs.earthdata.nasa.gov login {username} password {password}\n")
os.chmod(netrc_path, 0o600)
print(f".netrc file created at {netrc_path}")

file_path = home / ".urs_cookies"
file_path.touch(exist_ok=True)
print(f"Created: {file_path}")

session = requests.Session()
session.auth = None  # .netrc is available if requests needs it

# campaigns
base_url = "https://asdc.larc.nasa.gov/soot-api/campaigns"
response = requests.get(base_url)
response.raise_for_status()
campaign_table = pd.DataFrame(response.json())

with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.max_colwidth', None):
    display(campaign_table[["projectacronym", "description", "projecttitles"]])

campaign = input("Choose Campaign: ")
index = int(campaign_table[campaign_table["projectacronym"] == campaign].index.values)
campaign_specification = campaign_table.iloc[index]["projectacronym"]

# years
url = f'{base_url}/years/{campaign_specification}'
response = requests.get(url)
response.raise_for_status()
years_for_campaign_table = pd.DataFrame(response.json())

with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.max_colwidth', None):
    display(years_for_campaign_table)

year = str(input("Choose Year: "))
index = int(years_for_campaign_table[years_for_campaign_table["year"] == year].index.values)
year_specification = years_for_campaign_table.iloc[index]["year"]

# platforms
url = f'{base_url}/years/{campaign_specification}/{year_specification}'
response = requests.get(url)
response.raise_for_status()
platforms_for_year_table = pd.DataFrame(response.json())

with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.max_colwidth', None):
    display(platforms_for_year_table)

platform = input("Choose Platform (name NOT platformtype - DO NOT CHOOSE SATELLITE): ").strip()
matches = platforms_for_year_table.loc[platforms_for_year_table["name"].astype(str) == platform].copy()

if matches.empty:
    raise ValueError(f"No platform found with name == {platform!r}. Try copying exactly from the table.")
elif len(matches) > 1:
    print(f"\nMultiple platforms match name={platform!r}. Choose one of these rows by index:\n")
    display(matches)
    chosen_idx = int(input(f"Enter one index from the list above {matches.index.tolist()}: ").strip())
    if chosen_idx not in matches.index:
        raise ValueError(f"Index {chosen_idx} is not one of the matching rows.")
    index = chosen_idx
else:
    index = matches.index[0]

platform_specification = platforms_for_year_table.loc[index, "name"]

# PI
url = f'{base_url}/years/{campaign_specification}/{year_specification}/{platform_specification}'
response = requests.get(url)
response.raise_for_status()
pi_for_platform_table = pd.DataFrame(response.json())

with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.max_colwidth', None):
    display(pi_for_platform_table[["investigatorid", "firstname", "lastname"]])

pi = str(input("Choose PI Last Name (Copy Exactly): "))

# UPDATED: avoid deprecated int(np.array) and handle multiple matches safely
pi_matches = pi_for_platform_table.loc[pi_for_platform_table["lastname"].astype(str).eq(pi)]
if pi_matches.empty:
    raise ValueError(f"No PI found with lastname == {pi!r}")
elif len(pi_matches) > 1:
    print(f"\nMultiple PIs match lastname={pi!r}. Choose one of these rows by index:\n")
    display(pi_matches[["investigatorid", "firstname", "lastname"]])
    chosen_idx = int(input(f"Enter one index from the list above {pi_matches.index.tolist()}: ").strip())
    if chosen_idx not in pi_matches.index:
        raise ValueError(f"Index {chosen_idx} is not one of the matching rows.")
    index = chosen_idx
else:
    index = pi_matches.index[0]

pi_specification = pi_for_platform_table.loc[index, "lastname"]

# filenames
url = f'{base_url}/years/{campaign_specification}/{year_specification}/{platform_specification}/{pi_specification}'
response = requests.get(url)
response.raise_for_status()
file_names_for_pi_table = pd.DataFrame(response.json())


# -----------------------------
# DOWNLOAD + UNZIP (UPDATED)
# -----------------------------
session = requests.Session()
session.auth = None

DOWNLOAD_DIR = Path.cwd() / "downloads"
DOWNLOAD_DIR.mkdir(exist_ok=True)

download_url = "https://asdc.larc.nasa.gov/soot-api/data_files/downloadFiles"
auth = HTTPBasicAuth(username, password)

for file in file_names_for_pi_table["filename"]:
    r = session.get(
        download_url,
        params={"filenames": file},   # URL-encoded safely
        auth=auth,                    # Earthdata basic auth
        timeout=(10, 300),
        allow_redirects=True,
    )

    ctype = (r.headers.get("Content-Type") or "").lower()
    print("status:", r.status_code, "ctype:", ctype, "final:", r.url)

    if r.status_code != 200:
        print(f"ERROR: download failed for {file} (status {r.status_code})")
        continue

    if "text/html" in ctype:
        print("ERROR: got HTML instead of a ZIP (auth/redirect issue). First 200 chars:")
        print(r.text[:200])
        continue

    zip_file_name = Path(str(file)).name
    zip_path = DOWNLOAD_DIR / (zip_file_name + ".zip")
    zip_path.write_bytes(r.content)

    # quick ZIP signature check
    if not r.content.startswith(b"PK"):
        print(f"ERROR: response is not a ZIP for {file} (first bytes: {r.content[:8]})")
        zip_path.unlink(missing_ok=True)
        continue

    with ZipFile(zip_path, "r") as z:
        z.extractall(DOWNLOAD_DIR)

    zip_path.unlink(missing_ok=True)


# IMPORTANT: scan the DOWNLOAD_DIR where you extracted ICTs
folder = str(DOWNLOAD_DIR)
if not Path(folder).exists():
    raise FileNotFoundError(f"Download folder not found: {folder}")

file_paths = []
for entry in os.scandir(folder):
    if entry.is_file() and entry.path.lower().endswith(".ict"):
        file_paths.append(entry.path)

format = '%Y,%m,%d'

combined_df = pd.DataFrame()
for file in file_paths:
    r = ICARTTReader(file)
    df = r.read_table()
    meta = r.read_metadata()
    vars_ = r.read_variable_defs()

    s = meta.get("date_info").split(',')
    s = ','.join(s[0:3]).replace(" ", "")

    start_date = datetime.strptime(s, format)
    start_time = timedelta(seconds=int(meta.get("seconds")))
    start_datetime = start_date + start_time

    time_columns = [col for col in df.columns if "UTC" in col.upper()]
    for col in time_columns:
        new_col_name = col.replace("UTC", "Datetime")
        df[new_col_name] = start_datetime + pd.to_timedelta(df[col], unit="s")

    new_time_columns = []
    if len(time_columns) == 0:
        new_time_columns = [col for col in df.columns if "TIME" in col.upper()]

    for col in new_time_columns:
        column = col.title()
        new_col_name = column.replace("Time", "Datetime")
        df[new_col_name] = start_datetime + pd.to_timedelta(df[col], unit="s")

    combined_df = pd.concat([combined_df, df], ignore_index=True)

out_path = Path(f"{Path.cwd()}\\{campaign}_{year}_{platform}_{pi}.csv")
combined_df.to_csv(out_path, index=False)

# remove ICT files we processed (in DOWNLOAD_DIR)
for file in file_paths:
    try:
        os.remove(file)
    except OSError:
        pass