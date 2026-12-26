"""Comparison of the MetaNetX ids of a model with the chosen entries."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import cobra
import pandas as pd

from raven_toolbox.annotation.metanetx._collect import ReactionInput, annotation_values
from raven_toolbox.annotation.metanetx._decide import Result
from raven_toolbox.annotation.metanetx._matching import compare
from raven_toolbox.annotation.metanetx.mnxref import MNXref, resolve

CHEMICAL = "metanetx.chemical"
REACTION = "metanetx.reaction"

_LEVELS = {1: "one exact match", 2: "one match, H+ differs", 3: "one match, water differs"}


def current_ids(annotation: Mapping, key: str) -> list[str]:
    """The different MetaNetX ids of one object."""
    values = [part.strip() for value in annotation_values(annotation, key) for part in value.split(";")]
    return list(dict.fromkeys(value for value in values if value))


def _all_have_successor(ids: Sequence[str], entry: int, known: dict[str, int], deprecated: dict) -> bool:
    return all(entry in resolve(id, known, deprecated)[1] for id in ids)


def _same_skeleton(ref: MNXref, entry: int, other: int) -> bool:
    """Whether two entries have the same first block of the InChIKey, that is the same atoms and
    bonds."""
    return bool(ref.skeleton(other)) and ref.skeleton(entry) == ref.skeleton(other)


def _has_stereo(ref: MNXref, entry: int) -> bool:
    key = ref.chem_inchikey[entry]
    return bool(key) and "-UHFFFAOYSA" not in key


def metabolite_table(
    metabolites: Sequence[cobra.Metabolite],
    reactions: Sequence[cobra.Reaction],
    of_met: Sequence[int],
    result: Result,
    ref: MNXref,
) -> pd.DataFrame:
    """One row per metabolite. ``is_risky`` marks replacements that need a decision."""
    position = {met: c for met, c in zip(metabolites, of_met, strict=True)}
    n_reactions = [0] * len(result.compounds)
    for rxn in reactions:
        for c in {position[met] for met in rxn.metabolites}:
            n_reactions[c] += 1
    rows = []
    for met, c in zip(metabolites, of_met, strict=True):
        chosen = result.compounds[c]
        is_accepted = chosen.reason == "decision"
        ids = current_ids(met.annotation, CHEMICAL)
        state, index, successors = _chemical_state(ids, ref)
        proposed = chosen.entry if chosen.is_written else None
        is_risky = False
        if proposed is not None:
            status, detail = _compare_chemical(ids, state, index, successors, proposed, is_accepted, ref)
            is_risky = detail == "another compound" and not is_accepted
        elif is_accepted:
            status, detail = "none", "decision: no entry fits"
        else:
            status, detail = "open", chosen.reason
            if state == "deprecated" and len(successors) == 1:
                detail += f"; the present id has the successor {ref.chem_id[successors[0]]}"
        named = index if index is not None else successors[0] if len(successors) == 1 else None
        rows.append({
            "id": met.id,
            "name": met.name or "",
            "compartment": met.compartment,
            "formula": met.formula or "",
            "current": ";".join(ids),
            "current_name": "" if named is None else ref.chem_name[named],
            "current_state": state,
            "status": status,
            "detail": detail,
            "proposed": "" if proposed is None else ref.chem_id[proposed],
            "proposed_name": "" if proposed is None else ref.chem_name[proposed],
            "evidence": chosen.reason,
            "candidates": ";".join(ref.chem_id[e] for e in chosen.candidates[:5]),
            "n_reactions": n_reactions[c],
            "compound": c,
            "is_risky": is_risky,
            "is_accepted": is_accepted,
        })
    columns = ["id", "name", "compartment", "formula", "current", "current_name", "current_state", "status",
               "detail", "proposed", "proposed_name", "evidence", "candidates", "n_reactions", "compound",
               "is_risky", "is_accepted"]
    return pd.DataFrame(rows, columns=columns)


def _chemical_state(ids: Sequence[str], ref: MNXref) -> tuple[str, int | None, list[int]]:
    """What the first id is, its entry, and the successors of a deprecated one."""
    if not ids:
        return "none", None, []
    index, successors = resolve(ids[0], ref.chem_index, ref.chem_deprecated)
    if index is not None:
        return "valid" if ref.chem_in_rxn[index] else "in no reaction", index, []
    if ids[0] in ref.chem_deprecated:
        return "deprecated", None, successors
    number = ids[0][4:]
    if ids[0].startswith("MNXM") and number.isdigit() and int(number) in ref.other_ids:
        return "in no reaction", None, []
    return "not in MNXref", None, []


def _compare_chemical(
    ids: Sequence[str], state: str, index: int | None, successors: list[int], proposed: int,
    is_accepted: bool, ref: MNXref,
) -> tuple[str, str]:
    id = ref.chem_id[proposed]
    if not ids:
        return "new", ""
    if list(ids) == [id]:
        return "confirmed", ""
    if id in ids:
        return "replace", "several ids, one is confirmed"
    if proposed in successors:
        if _all_have_successor(ids, proposed, ref.chem_index, ref.chem_deprecated):
            return "update", "successor of a deprecated id"
        return "replace", "several ids, the first has this successor"
    related = successors if index is None else [index]
    if any(_same_skeleton(ref, e, proposed) for e in related):
        if (not is_accepted and state == "valid" and index is not None and _has_stereo(ref, index)
                and not _has_stereo(ref, proposed)):
            return "keep", "the present id is more specific"
        if state == "in no reaction":
            return "replace", "entry for the same compound that is in no reaction"
        return "replace", "other form of the same compound"
    if state == "not in MNXref":
        return "replace", "id is not in MNXref"
    return "replace", "another compound"


def reaction_table(
    reactions: Sequence[cobra.Reaction], inputs: Sequence[ReactionInput], result: Result, ref: MNXref
) -> pd.DataFrame:
    """One row per reaction. ``is_risky`` marks replacements that need a decision."""
    rows = []
    for i, (rxn, given, found) in enumerate(zip(reactions, inputs, result.reactions, strict=True)):
        ids = current_ids(rxn.annotation, REACTION)
        proposed = found.match[0] if found.is_written else None
        state = "none"
        related: list[int] = []
        successors: list[int] = []
        if ids:
            index, successors = resolve(ids[0], ref.rxn_index, ref.rxn_deprecated)
            if index is not None:
                state, related = "valid", [index]
            elif ids[0] in ref.rxn_deprecated:
                state, related = "deprecated", successors
            else:
                state = "not in MNXref"
        is_risky = False
        if not found.is_compared and proposed is None:
            status, detail = "not eligible", given.skipped or "more than 25 participants"
        else:
            relation = _relation(i, related[:5], result, ref)
            if proposed is not None:
                status, detail, is_risky = _compare_reaction(
                    ids, state, successors, proposed, relation, found.level, found.is_decided, ref)
            elif found.is_decided:
                status, detail = "none", "decision: no entry fits"
            else:
                status = "open"
                if found.level is None:
                    detail = "a metabolite has no candidate"
                elif found.level == 0:
                    detail = "no MNXref reaction with this equation"
                elif len(found.match) > 1:
                    detail = f"{len(found.match)} MNXref reactions match"
                elif found.level == 1 or (found.level == 2 and not found.is_transport):
                    detail = "waits for a metabolite"
                else:
                    detail = _LEVELS[found.level]
                if ids and (set(related) & set(found.match) or relation == "same"):
                    detail += "; the present id fits the equation"
                elif ids and relation == "different" and related:
                    detail += "; the present id has another equation"
        evidence = _LEVELS.get(found.level or 0, "")
        if len(found.match) > 1:
            evidence = evidence.replace("one", "several")
        rows.append({
            "id": rxn.id,
            "name": rxn.name or "",
            "current": ";".join(ids),
            "current_state": state,
            "status": status,
            "detail": detail,
            "proposed": "" if proposed is None else ref.rxn_id[proposed],
            "evidence": "decision" if found.is_decided else evidence,
            "candidates": ";".join(ref.rxn_id[r] for r in found.match[:5]),
            "is_risky": is_risky,
            "is_accepted": found.is_decided,
        })
    columns = ["id", "name", "current", "current_state", "status", "detail", "proposed", "evidence",
               "candidates", "is_risky", "is_accepted"]
    return pd.DataFrame(rows, columns=columns)


def _compare_reaction(
    ids: Sequence[str], state: str, successors: list[int], proposed: int, relation: str,
    level: int | None, is_accepted: bool, ref: MNXref,
) -> tuple[str, str, bool]:
    id = ref.rxn_id[proposed]
    if not ids:
        return "new", "", False
    if list(ids) == [id]:
        return "confirmed", "", False
    if id in ids:
        return "replace", "several ids, one is confirmed", False
    if proposed in successors:
        if _all_have_successor(ids, proposed, ref.rxn_index, ref.rxn_deprecated):
            return "update", "successor of a deprecated id", False
        return "replace", "several ids, the first has this successor", False
    if state == "not in MNXref":
        return "replace", "id is not in MNXref", False
    if state == "deprecated" and relation != "different":
        return "replace", "deprecated id of the same reaction", False
    if is_accepted:
        return "replace", "another reaction", False
    if relation == "same":
        return "keep", "same reaction, H+ differs", False
    if relation == "forms":
        if level == 2:
            return "keep", "same reaction with other forms of the compounds", False
        return "replace", "other forms of the same compounds", False
    if relation == "transport":
        return "replace", "the present id moves H+ or its charge differently", True
    return "replace", "another reaction", True


def _relation(i: int, related: Sequence[int], result: Result, ref: MNXref) -> str:
    """The closest relation of a reaction of the model with the MNXref reactions ``related``:
    ``"same"`` (H+ may differ), ``"transport"`` (the same, but H+ differs per compartment),
    ``"forms"`` (other stereochemistry or charge), ``"different"`` or ``"unknown"`` (a compound has
    no entry)."""
    order = ("same", "transport", "forms", "different", "unknown")
    return min((_relation_of(i, r, result, ref) for r in related), key=order.index, default="different")


def _relation_of(i: int, r: int, result: Result, ref: MNXref) -> str:
    net = result.nets[i]
    entries = {c: result.compounds[c].entry for c in net.compounds}
    if not entries or None in entries.values():
        return "unknown"
    present = sorted({met for met, _, _ in ref.participants(r)})
    candidates = {}
    for c, e in entries.items():
        assert e is not None
        name = ref.chem_name[e].lower()
        forms = [p for p in present if p != e and (
            _same_skeleton(ref, p, e) or (name and ref.chem_name[p].lower() == name))]
        candidates[c] = [e] * (e in present) + forms
    level, assigned = compare(net, r, candidates, ref)
    if level in (0, 3):
        return "different"
    if any(entries[c] != e for c, e in assigned.items()):
        return "forms"
    if level == 2 and result.reactions[i].is_transport:
        return "transport"
    return "same"
