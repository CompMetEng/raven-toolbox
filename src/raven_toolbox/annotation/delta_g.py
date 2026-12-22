"""Persist scalar annotations such as the Gibbs free energy as a companion table.

The SBML standard has no slot for thermodynamic ΔG values, so
projects like yeast-GEM keep them in a paired table. This module
provides the generic load and save round trip (the file format is a two
column table ``<id>, <value>`` with a header row, tab-delimited by default)
and exposes the per-call schema so existing projects can configure their
conventions.

The functions operate on cobra ``.notes`` (string round-tripped through
SBML), keeping any other notes untouched.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path

import cobra
import pandas as pd


def _delimiter(path: str | Path, sep: str | None) -> str:
    """The delimiter of a file: ``sep``, else a comma for ``.csv`` and a tab for any other file."""
    if sep is not None:
        return sep
    return "," if Path(path).suffix.lower() == ".csv" else "\t"


def load_delta_g(
    entities: Iterable,
    path: str | Path,
    *,
    sep: str | None = None,
    id_column: str | None = None,
    value_column: str | None = None,
    note_key: str = "deltaG",
    verbose: bool = False,
) -> int:
    """Record ``note_key`` on each entity from a table of ``id → value``.

    Every matched value is recorded as the string of the value read from the file,
    including yeast-GEM's own "no measurement" placeholder (``10000000.0``,
    on 777 of its 4102 reaction rows). This function does not interpret
    values, matching RAVEN's own ``loadDeltaG``; a caller that treats
    a particular value as absent filters it after loading.

    Parameters
    ----------
    entities
        Cobra entities (``model.metabolites`` or ``model.reactions``).
    path
        Path to the table. It has a header row.
    sep
        Delimiter of the file. ``None`` (default) takes a comma for a file with
        the extension ``.csv`` and a tab for any other file.
    id_column, value_column
        Column labels in the file. ``None`` (default) takes the first and the
        second column, as RAVEN's ``loadDeltaG`` does, whatever their labels.
    note_key
        Key under which the value is stored on ``entity.notes``.
        Default ``"deltaG"``.
    verbose
        Print a summary of unmatched entity ids.

    Returns
    -------
    int
        The number of entities that were recorded (that is, matched the file and
        carried a value).
    """
    # as text: an identifier can look like a number (1234) or a missing value (NA)
    df = pd.read_csv(path, sep=_delimiter(path, sep), dtype=str, keep_default_na=False)
    if id_column is None or value_column is None:
        if df.shape[1] < 2:
            raise ValueError(f"{path} has {df.shape[1]} column(s), expected at least 2")
        id_column = df.columns[0] if id_column is None else id_column
        value_column = df.columns[1] if value_column is None else value_column
    if id_column not in df.columns or value_column not in df.columns:
        raise ValueError(
            f"{path} columns {list(df.columns)} do not contain "
            f"both {id_column!r} and {value_column!r}"
        )
    values = pd.to_numeric(df[value_column], errors="coerce").astype(float)
    lookup = dict(zip(df[id_column], values, strict=True))

    stamped = 0
    missing: list[str] = []
    for entity in entities:
        value = lookup.get(entity.id)
        if value is None or math.isnan(value):
            missing.append(entity.id)
            continue
        entity.notes[note_key] = str(value)
        stamped += 1

    if verbose and missing:
        print(
            f"{len(missing)} entity ids were not in {path} "
            f"(e.g. {missing[:3]}); left untouched."
        )
    return stamped


def save_delta_g(
    entities: Iterable,
    path: str | Path,
    *,
    sep: str | None = None,
    id_column: str = "id",
    value_column: str = "deltaG",
    note_key: str = "deltaG",
) -> int:
    """Dump ``entity.notes[note_key]`` for each entity to a table.

    Entities without ``note_key`` set, or with a string value that cannot be converted to a
    float, get ``NaN`` written (a value is written with up to 15 significant digits, as ``121``
    and not ``121.0``), which keeps one row per entity in entity order (mirrors
    MATLAB's ``saveDeltaG`` behaviour). A value of another type that ``float`` rejects
    (for example a list) raises :class:`TypeError`.

    Parameters
    ----------
    entities : Iterable
        Cobra entities (``model.metabolites`` or ``model.reactions``). One row is written
        per entity, in iteration order.
    path : str or Path
        Path of the file to write. An existing file is overwritten. The file has a header
        row and no index column.
    sep : str, optional
        Delimiter of the file. ``None`` (default) writes a comma for a file with the
        extension ``.csv`` and a tab for any other file.
    id_column : str
        Header of the identifier column. Default ``"id"``.
    value_column : str
        Header of the value column. Default ``"deltaG"``.
    note_key : str
        Key read from ``entity.notes``. Default ``"deltaG"``.

    Returns
    -------
    int
        The number of rows written (the number of entities).
    """
    rows: list[tuple[str, float]] = []
    for entity in entities:
        raw = entity.notes.get(note_key)
        if raw is None:
            value: float = math.nan
        else:
            try:
                value = float(raw)
            except ValueError:
                value = math.nan
        rows.append((entity.id, value))
    # Written as RAVEN's saveDeltaG (MATLAB writetable) does: 121 and not 121.0, and NaN for a
    # missing value, so that both languages write the same file
    pd.DataFrame(rows, columns=[id_column, value_column]).to_csv(
        path, sep=_delimiter(path, sep), index=False, lineterminator="\n",
        float_format="%.15g", na_rep="NaN",
    )
    return len(rows)


__all__ = ["load_delta_g", "save_delta_g"]
_ = cobra  # silence "imported but unused" — kept for type-checker/IDE context
