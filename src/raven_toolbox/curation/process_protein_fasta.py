"""Rename protein FASTA headers from a gene-mapping table; port of RAVEN's
``processProteinFastaFile``.

The module reads and writes FASTA itself and has no dependency on a FASTA library such
as Biopython, as ``readFasta.m`` and ``writeFasta.m`` read and write FASTA themselves.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

__all__ = ["process_protein_fasta_file"]


def _read_fasta(path: Path) -> list[dict[str, str]]:
    """Read FASTA as readFasta.m does: header without the leading '>', trimmed;
    sequence with all line breaks removed; blank lines ignored."""
    records: list[dict[str, str]] = []
    header: str | None = None
    sequence: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append({"header": header, "sequence": "".join(sequence)})
                header = line[1:].strip()
                sequence = []
            else:
                sequence.append(line)
        if header is not None:
            records.append({"header": header, "sequence": "".join(sequence)})
    return records


def _write_fasta(path: Path, records: list[dict[str, str]], line_width: int = 80) -> None:
    """Write FASTA as writeFasta.m does: sequences wrap at line_width residues per line."""
    with open(path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(f">{record['header']}\n")
            seq = record["sequence"]
            for i in range(0, len(seq), line_width):
                fh.write(seq[i:i + line_width] + "\n")


def process_protein_fasta_file(
    faa_file: str | Path,
    gene_table: pd.DataFrame | str | Path,
    header_col: str,
    *,
    output_dir: str | Path = ".",
) -> Path:
    """Rename a protein FASTA's headers using a gene mapping table.

    Replaces each sequence header with the value from ``header_col``,
    matched via the ``GenBank_protein`` accession present in the original
    FASTA header (its first whitespace-delimited token). Genes with identical proteins can share
    an accession: the sequence is then written once for each distinct value. Sequences whose
    accession is not found in ``gene_table``, or has no value in ``header_col``,
    keep their original header.

    Parameters
    ----------
    faa_file:
        Path to the protein FASTA file (``.faa``) to process.
    gene_table:
        A DataFrame, or the path of a tab-delimited file that holds one
        (for example from :func:`raven_toolbox.curation.get_gene_data`). It needs the
        columns ``"GenBank_protein"`` and ``header_col``.
    header_col:
        Column whose values replace each FASTA header (for example ``"locus_tag"``).
    output_dir:
        Directory the processed FASTA is saved in. The output file name is
        the original base name with ``"_processed"`` appended before the
        extension.

    Returns
    -------
    Path
        Path to the written processed FASTA file.

    Raises
    ------
    FileNotFoundError
        If ``faa_file`` does not exist.
    ValueError
        If ``gene_table`` is missing ``"GenBank_protein"`` or ``header_col``.

    Notes
    -----
    A row is skipped when its ``GenBank_protein`` or ``header_col`` value is empty or
    missing.
    """
    faa_file = Path(faa_file)
    if not faa_file.is_file():
        raise FileNotFoundError(f"FASTA file not found: {str(faa_file)!r}.")

    if isinstance(gene_table, (str, Path)):
        # As text: a numeric column with an empty cell would become 5723799.0.
        gene_table = pd.read_csv(gene_table, sep="\t", dtype=str, keep_default_na=False)

    for col in ("GenBank_protein", header_col):
        if col not in gene_table.columns:
            raise ValueError(f"gene_table is missing required column: {col!r}.")

    protein_map: dict[str, dict[str, None]] = {}  # the values of an accession, in table order
    for protein_id, header_value in zip(
        gene_table["GenBank_protein"], gene_table[header_col], strict=True
    ):
        if any(pd.isna(v) or not str(v).strip() for v in (protein_id, header_value)):
            continue
        protein_map.setdefault(str(protein_id), {})[str(header_value)] = None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_faa_file = output_dir / f"{faa_file.stem}_processed{faa_file.suffix}"

    records = _read_fasta(faa_file)
    matched = 0
    renamed: list[dict[str, str]] = []
    for record in records:
        tokens = record["header"].split()
        headers = protein_map.get(tokens[0] if tokens else "")
        matched += headers is not None
        renamed.extend({**record, "header": header} for header in headers or [record["header"]])

    _write_fasta(processed_faa_file, renamed)

    print(f"Processed FASTA written to: {processed_faa_file}")
    print(f"  Total sequences  : {len(records)}")
    print(f"  Renamed          : {matched}")
    print(f"  Kept (no match)  : {len(records) - matched}")
    print(f"  Sequences written: {len(renamed)}")

    return processed_faa_file
