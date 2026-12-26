"""The decision file and the review page on which it is made."""
from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from importlib.resources import files
from pathlib import Path

import cobra
import pandas as pd

from raven_toolbox.annotation.metanetx._collect import Compound
from raven_toolbox.annotation.metanetx._decide import Result
from raven_toolbox.annotation.metanetx.mnxref import MNXref

# The columns of the decision file, which MATLAB RAVEN reads and writes too
COLUMNS = ["type", "name", "content", "entry", "decision", "note", "mnxref", "modelChange"]
_LABELS = {
    "chebi": "ChEBI", "kegg": "KEGG", "bigg": "BiGG", "hmdb": "HMDB", "lipidmaps": "LIPID MAPS",
    "metacyc": "MetaCyc", "seed": "SEED", "structure": "structure", "name": "name",
    "similar name": "similar name",
}


def read_decisions(path: str | Path | None) -> pd.DataFrame:
    """Read the decisions of the review pages from a tab-separated file.

    The columns are ``type`` (``met``, ``rxn`` or ``kegg``), ``name`` (the label of the compound or
    the reaction id), ``content`` (the formula or the equation at the time of the decision),
    ``entry``, ``decision`` (``accept``, ``reject``, ``none`` or ``defer``), ``note``, ``mnxref``
    and ``modelChange`` (``yes`` if the model itself should change). The last three can be absent.
    For the type ``kegg``, ``name`` is the KEGG id and ``entry`` the name of the metabolite. Of
    several rows with ``accept``, ``none`` or ``defer`` for the same name and content the last is
    used, and for the type ``kegg`` also if the content differs. ``None`` gives a table without
    rows.
    """
    if path is None:
        return pd.DataFrame(columns=COLUMNS, dtype=str)
    lines = [line for line in re.split(r"\r\n|\n|\r", Path(path).read_text(encoding="utf-8-sig")) if line]
    if not lines:
        return pd.DataFrame(columns=COLUMNS, dtype=str)
    header = [name.strip() for name in lines[0].split("\t")]
    if missing := [name for name in COLUMNS[:5] if name not in header]:
        raise ValueError(f"{path} lacks the columns: {', '.join(missing)}")
    rows: dict[tuple, dict[str, str]] = {}
    for number, line in enumerate(lines[1:], start=2):
        parts = [part.strip() for part in line.split("\t")]
        values = dict(zip(header, parts + [""] * (len(header) - len(parts)), strict=False))
        row = {name: values.get(name, "") for name in COLUMNS}
        if (row["type"] not in ("met", "rxn", "kegg")
                or row["decision"] not in ("accept", "reject", "none", "defer")):
            raise ValueError(f"{path}: row {number} has an unknown type or decision.")
        is_reject = row["decision"] == "reject"
        # an object can have several rejected entries
        key = (row["type"], row["name"], "" if row["type"] == "kegg" else row["content"],
               row["entry"] if is_reject else "", is_reject)
        rows.pop(key, None)
        rows[key] = row
    return pd.DataFrame(list(rows.values()), columns=COLUMNS)


def equation(stoichiometry: Iterable[tuple[str, str, float]], arrow: str) -> str:
    """An equation as text, from (name, compartment, coefficient) in the order of writing."""
    sides: tuple[list[str], list[str]] = ([], [])
    for name, comp, coef in stoichiometry:
        if coef:
            text = f"{abs(coef):.15g}"
            if float(text) != abs(coef):
                text = f"{abs(coef):.17g}"
            sides[coef > 0].append(f"{'' if text == '1' else text + ' '}{name}[{comp}]")
    return f"{' + '.join(sides[0])} {arrow} {' + '.join(sides[1])}"


def decision_equation(rxn: cobra.Reaction) -> str:
    """The equation of a reaction as the decision file has it: without direction, and with the
    metabolites in the order of their names."""
    rows = [(met.name or "", met.compartment or "", coef) for met, coef in rxn.metabolites.items()]
    rows.sort(key=lambda row: f"{row[0]}[{row[1]}]")
    return re.sub(r"[\t\r\n]+", " ", equation(rows, "="))


def write_review_page(
    path: str | Path, model_id: str | None, cards: Sequence[Mapping], decisions: pd.DataFrame, ref: MNXref
) -> None:
    """Write cards to an .html page on which they are decided.

    The page works without a server. It adds the new decisions to the earlier ones and saves them as
    the file that :func:`read_decisions` reads.
    """
    data = {
        "version": ref.version,
        "model": model_id or "model",
        "cards": list(cards),
        "decisions": decisions.to_dict("records"),
    }
    text = json.dumps(data, ensure_ascii=False, allow_nan=False)
    text = text.replace("</", "<\\/").replace("<!--", "<\\u0021--")
    page = files(__package__).joinpath("metanetx_review.html").read_text(encoding="utf-8")
    Path(path).write_text(page.replace("/*DATA*/", text, 1), encoding="utf-8")


def _join(values: Iterable) -> str:
    return ", ".join(f"{v:g}" if isinstance(v, (int, float)) else v for v in values)


def metabolite_cards(
    compounds: Sequence[Compound], equations: Sequence[str], result: Result, mets: pd.DataFrame, ref: MNXref
) -> list[dict]:
    """One card per compound that needs a decision, those that give most reactions an id first."""
    used_in: dict[int, list[int]] = {}
    waiting = {}
    for r, (net, found) in enumerate(zip(result.nets, result.reactions, strict=True)):
        for c in net.compounds:
            used_in.setdefault(c, []).append(r)
        n_open = sum(not result.compounds[c].is_written for c, _, _ in net.core)
        waiting[r] = len(found.match) == 1 and not found.is_written and n_open == 1
    met_ids = mets.groupby("compound")["id"].agg(list)
    cards, weights = [], []
    for row in mets[mets["needs_decision"]].drop_duplicates("compound").itertuples():
        c = int(row.compound)
        compound, chosen = compounds[c], result.compounds[c]
        rxns = used_in.get(c, [])
        current = ref.chem_index.get(row.current.split(";")[0])
        options = [chosen.entry if row.proposed else None, *chosen.candidates[:5], current,
                   *sorted(chosen.evidence["name"])[:2]]
        cards.append({
            "type": "met", "name": compound.label, "content": "|".join(compound.formulas),
            "formula": _join(compound.formulas), "charge": _join(compound.charges),
            "ids": _join(compound.xrefs), "mets": ", ".join(met_ids[c]), "current": row.current,
            "state": row.current_state, "reason": row.detail, "nReactions": int(row.n_reactions),
            "isEqual": _has_equal_entries(ref, chosen.candidates, row.detail),
            "reactions": [{"id": result.nets[r].id, "text": equations[r]} for r in rxns[:3]],
            "entries": [_entry_card(c, e, current, rxns, result, ref)
                        for e in dict.fromkeys(options) if e is not None],
        })
        weights.append((sum(waiting[r] for r in rxns), int(row.n_reactions)))
    order = sorted(range(len(cards)), key=lambda i: (-weights[i][0], -weights[i][1]))
    return [cards[i] for i in order]


def _entry_card(c: int, e: int, current: int | None, rxns: Sequence[int], result: Result, ref: MNXref) -> dict:
    chosen = result.compounds[c]
    charge = float(ref.chem_charge[e])
    card = {
        "id": ref.chem_id[e], "name": ref.chem_name[e], "formula": ref.chem_formula[e],
        "charge": None if math.isnan(charge) else charge,
        "evidence": ", ".join(label for kind, label in _LABELS.items() if e in chosen.evidence[kind]),
        "matches": chosen.votes.get(e, 0) > 0, "inReaction": bool(ref.chem_in_rxn[e]),
        "isCurrent": e == current, "reactionId": "", "reaction": "", "mnxr": "",
    }
    for r in rxns:
        for m in result.reactions[r].match:
            if any(met == e for met, _, _ in ref.participants(m)):
                card |= {"reactionId": result.nets[r].id, "mnxr": ref.rxn_id[m], "reaction": _named_equation(ref, m)}
                return card
    return card


def reaction_cards(equations: Sequence[str], rxns: pd.DataFrame, ref: MNXref) -> list[dict]:
    """One card per reaction that needs a decision."""
    cards = []
    for i, row in zip(rxns.index, rxns.itertuples(), strict=True):
        if not row.needs_decision:
            continue
        candidates = row.candidates.split(";")
        ids = dict.fromkeys([row.proposed, *candidates, row.current.split(";")[0]])
        cards.append({
            "type": "rxn", "name": row.id, "label": row.name, "content": equations[i], "current": row.current,
            "state": row.current_state, "reason": row.detail,
            "isEqual": "MNXref reactions match" in row.detail and _are_equal_reactions(ref, candidates),
            "entries": [{"id": id, "text": _named_equation(ref, ref.rxn_index[id]), "isCurrent": row.current == id}
                        for id in ids if id in ref.rxn_index],
        })
    return cards


def _structure_key(ref: MNXref, entry: int) -> str:
    """The InChIKey without the part for the protonation, empty if there is none."""
    return ref.chem_inchikey[entry][:25]


def _has_equal_entries(ref: MNXref, entries: Sequence[int], reason: str) -> bool:
    """Whether the candidates are one compound that MNXref has more than once: the same structure
    and stereochemistry, or the same name if a structure is missing."""
    if not reason.startswith("several entries fit") or len(entries) < 2:
        return False
    keys = [_structure_key(ref, e) for e in entries]
    return len({key for key in keys if key}) <= 1 and (
        all(keys) or len({ref.chem_name[e].lower() for e in entries}) == 1)


def _are_equal_reactions(ref: MNXref, ids: Sequence[str]) -> bool:
    """Whether the reactions differ only in entries for the same compound."""
    return len({
        tuple(sorted(_structure_key(ref, e) or ref.chem_name[e].lower()
                     for e, _, _ in ref.participants(ref.rxn_index[id])))
        for id in ids}) == 1


def _named_equation(ref: MNXref, r: int) -> str:
    """The equation with the names of the entries instead of their ids."""

    def named(match: re.Match) -> str:
        e = ref.chem_index.get(match[1])
        name = ref.chem_name[e] if e is not None and ref.chem_in_rxn[e] else ""
        return f"{name or match[1]}[{match[2].replace('MNXD1', '1').replace('MNXD2', '2')}]"

    text = re.sub(r"(\S+)@(\S+)", named, ref.rxn_equation[r])
    if "@MNXD2" not in ref.rxn_equation[r]:
        text = text.replace("[1]", "")
    return re.sub(r"(^|= |\+ )1 ", r"\1", text)
