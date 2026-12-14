"""Load tables the way people actually export them.

Handles: UTF-8 (with or without BOM), UTF-16 and Windows cp1252 encodings;
comma, semicolon, tab and pipe delimiters; title rows above the header;
rows with the wrong number of fields; Excel workbooks; files too large to
profile in full.

Every cell is read as text, unchanged. Nothing is dropped without being
counted: malformed rows are recorded in LoadInfo.bad_lines.
"""
from __future__ import annotations

import codecs
import csv
import io
import re
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SNIFF_BYTES = 256 * 1024
SNIFF_RECORDS = 60
CANDIDATE_DELIMITERS = [",", ";", "\t", "|"]
DEFAULT_SAMPLE_ROWS = 100_000
DEFAULT_CHUNK_ROWS = 100_000
EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xls"}
MAX_BAD_LINE_EXAMPLES = 5
BAD_LINE_RE = re.compile(r"Skipping line (\d+): expected \d+ fields")


@dataclass
class LoadInfo:
    path: str
    file_format: str                      # "csv" or "excel"
    encoding: str | None = None
    delimiter: str | None = None
    header_row: int = 0                   # 0-based; rows above it are preamble
    preamble: list[str] = field(default_factory=list)
    sheet: str | None = None
    sheets: list[str] = field(default_factory=list)
    total_rows: int = 0                   # data rows in the whole file
    sampled: bool = False
    sample_rows: int = 0                  # rows in the DataFrame we return
    bad_lines: int = 0                    # rows with too many fields (skipped)
    bad_line_examples: list[list[str]] = field(default_factory=list)
    exact_duplicate_rows: int = 0         # counted over the whole file

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Loaded:
    df: pd.DataFrame
    info: LoadInfo


# ---------- encoding and layout detection ----------

def detect_encoding(raw: bytes) -> str:
    if raw.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    for enc in ("utf-8", "cp1252"):
        try:
            # final=False: a multi-byte character cut off at the end of the sample is fine
            codecs.getincrementaldecoder(enc)().decode(raw, final=False)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"  # decodes any byte sequence; last resort


def _records(text: str, delimiter: str, truncated: bool) -> list[list[str]]:
    rows = []
    for row in csv.reader(io.StringIO(text), delimiter=delimiter):
        rows.append(row)
        if len(rows) > SNIFF_RECORDS:
            break
    if truncated and len(rows) > 1 and len(rows) <= SNIFF_RECORDS:
        rows = rows[:-1]  # last record may be cut off mid-line
    return rows[:SNIFF_RECORDS]


def detect_layout(text: str, truncated: bool = False) -> tuple[str, int]:
    """Return (delimiter, header_row).

    The right delimiter gives the same field count on most rows. The header is
    the first row with that count, so title lines above it get skipped.
    """
    best = (",", 0, (-1.0, 0))
    for d in CANDIDATE_DELIMITERS:
        rows = _records(text, d, truncated)
        counts = [len(r) for r in rows if r]
        if not counts:
            continue
        width, _ = Counter(counts).most_common(1)[0]
        if width < 2:
            continue
        consistency = sum(c == width for c in counts) / len(counts)
        score = (consistency, width)
        if score > best[2]:
            # The header has the full width AND is mostly filled in. Excel pads a title
            # cell with delimiters ("Sales report;;;;;"), which has the width but not the fill.
            header = next((i for i, r in enumerate(rows)
                           if len(r) == width and sum(bool(f.strip()) for f in r) >= max(2, width / 2)),
                          next(i for i, r in enumerate(rows) if len(r) == width))
            best = (d, header, score)
    return best[0], best[1]


def clean_headers(fields: list[str]) -> list[str]:
    """Give blank headers a placeholder and make repeated ones unique, like pandas does."""
    out: list[str] = []
    seen: Counter = Counter()
    for i, name in enumerate(fields):
        name = name if name.strip() else f"Unnamed: {i}"
        if seen[name]:
            unique = f"{name}.{seen[name]}"
            while unique in seen:
                seen[name] += 1
                unique = f"{name}.{seen[name]}"
            seen[unique] += 1
            out.append(unique)
        else:
            out.append(name)
        seen[name] += 1
    return out


def _read_lines(path: Path, encoding: str, delimiter: str, line_numbers: list[int]) -> list[list[str]]:
    """Fetch specific 1-based physical lines, split into fields, for the bad-row report."""
    wanted, found = set(line_numbers), {}
    if not wanted:
        return []
    with open(path, encoding=encoding, errors="replace", newline="") as f:
        for n, line in enumerate(f, start=1):
            if n in wanted:
                found[n] = next(csv.reader([line], delimiter=delimiter), [])
                if len(found) == len(wanted):
                    break
    return [found[n] for n in line_numbers if n in found]


# ---------- sampling ----------

class _Sampler:
    """Uniform random sample of rows across chunks, plus a whole-file duplicate count."""

    def __init__(self, sample_rows: int, seed: int):
        self.sample_rows = sample_rows
        self.rng = np.random.default_rng(seed)
        self.kept: pd.DataFrame | None = None
        self.hashes: list[np.ndarray] = []
        self.total = 0

    def add(self, chunk: pd.DataFrame) -> None:
        self.total += len(chunk)
        self.hashes.append(pd.util.hash_pandas_object(chunk, index=False).to_numpy())
        chunk = chunk.assign(__key=self.rng.random(len(chunk)))
        self.kept = chunk if self.kept is None else pd.concat([self.kept, chunk])
        if len(self.kept) > self.sample_rows:
            self.kept = self.kept.nsmallest(self.sample_rows, "__key")

    def result(self, columns: list[str]) -> tuple[pd.DataFrame, int]:
        if self.kept is None:
            return pd.DataFrame(columns=columns, dtype=str), 0
        df = self.kept.sort_index().drop(columns="__key").reset_index(drop=True)
        all_hashes = np.concatenate(self.hashes)
        return df, int(len(all_hashes) - len(np.unique(all_hashes)))


# ---------- loaders ----------

def _load_csv(path: Path, sample_rows: int, chunk_rows: int, seed: int) -> Loaded:
    with open(path, "rb") as f:
        raw = f.read(SNIFF_BYTES)
    truncated = len(raw) == SNIFF_BYTES
    encoding = detect_encoding(raw)
    text = codecs.getincrementaldecoder(encoding)(errors="replace").decode(raw, final=not truncated)
    delimiter, header_row = detect_layout(text, truncated)
    columns = clean_headers(_records(text, delimiter, truncated)[header_row]) if text.strip() else []

    info = LoadInfo(path=str(path), file_format="csv", encoding=encoding,
                    delimiter=delimiter, header_row=header_row)
    if header_row:
        info.preamble = [ln for ln in text.splitlines()[:header_row] if ln.strip()]

    sampler = _Sampler(sample_rows, seed)
    bad_line_numbers: list[int] = []
    if columns:
        # Passing names explicitly makes pandas report rows with extra fields
        # instead of quietly shifting columns into the index. The C engine reports
        # them as warnings, which we turn into counts.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", pd.errors.ParserWarning)
            reader = pd.read_csv(
                path, encoding=encoding, sep=delimiter, skiprows=header_row + 1, header=None,
                names=columns, dtype=str, keep_default_na=False, engine="c",
                on_bad_lines="warn", chunksize=chunk_rows,
            )
            with reader:
                for chunk in reader:
                    # Rows with too few fields come back padded with "", the same as
                    # trailing empty fields. Both mean "no value", so no separate count.
                    sampler.add(chunk.fillna(""))
        for w in caught:
            found = BAD_LINE_RE.findall(str(w.message))
            if found:
                bad_line_numbers.extend(int(n) for n in found)
            else:
                warnings.warn(w.message, w.category)
    info.bad_lines = len(bad_line_numbers)
    info.bad_line_examples = _read_lines(path, encoding, delimiter,
                                         bad_line_numbers[:MAX_BAD_LINE_EXAMPLES])

    df, dups = sampler.result(columns)
    info.total_rows, info.exact_duplicate_rows = sampler.total, dups
    info.sample_rows, info.sampled = len(df), sampler.total > len(df)
    return Loaded(df, info)


def _excel_header_row(raw: pd.DataFrame) -> int:
    filled = (raw.head(SNIFF_RECORDS) != "").sum(axis=1)
    if filled.empty or filled.max() == 0:
        return 0
    return int((filled >= 0.8 * filled.max()).idxmax())


def _load_excel(path: Path, sheet: str | None, sample_rows: int, seed: int) -> Loaded:
    book = pd.ExcelFile(path)
    sheet = sheet or book.sheet_names[0]
    raw = book.parse(sheet, header=None, dtype=str, keep_default_na=False).fillna("")
    header_row = _excel_header_row(raw)

    headers = clean_headers(list(raw.iloc[header_row]))
    body = raw.iloc[header_row + 1:].reset_index(drop=True)
    body.columns = headers
    body = body.loc[~(body == "").all(axis=1)]  # Excel's used range often has blank rows

    info = LoadInfo(path=str(path), file_format="excel", sheet=sheet,
                    sheets=list(book.sheet_names), header_row=header_row)
    info.preamble = [" ".join(v for v in raw.iloc[i] if v) for i in range(header_row)]

    sampler = _Sampler(sample_rows, seed)
    sampler.add(body)
    df, dups = sampler.result(headers)
    info.total_rows, info.exact_duplicate_rows = sampler.total, dups
    info.sample_rows, info.sampled = len(df), sampler.total > len(df)
    return Loaded(df, info)


def load_table(path: str | Path, sheet: str | None = None,
               sample_rows: int = DEFAULT_SAMPLE_ROWS,
               chunk_rows: int = DEFAULT_CHUNK_ROWS, seed: int = 0) -> Loaded:
    """Load a CSV or Excel file as text. Large files come back as a random sample."""
    path = Path(path)
    if path.suffix.lower() in EXCEL_SUFFIXES:
        return _load_excel(path, sheet, sample_rows, seed)
    return _load_csv(path, sample_rows, chunk_rows, seed)
