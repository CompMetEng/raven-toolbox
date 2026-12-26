"""Assign and check the MetaNetX ids of a model."""
from __future__ import annotations

import logging
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cobra
import pandas as pd

from raven_toolbox.annotation.metanetx._collect import Compound, collect, compartment_names
from raven_toolbox.annotation.metanetx._decide import ReactionResult, decide
from raven_toolbox.annotation.metanetx._review import (
    decision_equation,
    metabolite_cards,
    reaction_cards,
    read_decisions,
    write_review_page,
)
from raven_toolbox.annotation.metanetx._status import (
    CHEMICAL,
    REACTION,
    metabolite_table,
    reaction_table,
)
from raven_toolbox.annotation.metanetx.mnxref import MNXREF_VERSION, MNXref, as_reference

logger = logging.getLogger(__name__)

_STATUSES = ["confirmed", "new", "update", "replace", "keep", "none", "open", "not eligible"]


@dataclass(frozen=True)
class MetaNetXReport:
    """Result of :func:`assign_metanetx_ids`.

    Attributes
    ----------
    metabolites, reactions : pandas.DataFrame
        One row per metabolite and reaction: the present id (``current``) and its state, the chosen
        entry (``proposed``), the ``status``, a ``detail``, the ``evidence``, up to five
        ``candidates`` and the id after the call (``new_id``). ``needs_decision`` marks the rows
        that the review page shows.
    summary : pandas.DataFrame
        The number of rows per type and status.
    ignored_decisions : pandas.DataFrame
        Decisions that do not apply to the model, and the ``problem`` of each.
    model_changes : pandas.DataFrame
        Applied decisions that are marked with "The model should change" on the review page, with
        their notes.
    """

    metabolites: pd.DataFrame
    reactions: pd.DataFrame
    summary: pd.DataFrame
    ignored_decisions: pd.DataFrame
    model_changes: pd.DataFrame


def assign_metanetx_ids(
    model: cobra.Model,
    *,
    write: bool = False,
    update: bool = False,
    directions: bool = True,
    decision_file: str | Path | None = None,
    review_file: str | Path | None = None,
    report_file: str | Path | None = None,
    mnxref: str | MNXref = MNXREF_VERSION,
) -> MetaNetXReport:
    """Assign and check the MetaNetX ids of a model.

    The function chooses a MetaNetX entry for each metabolite and reaction of the model and compares
    it with the id that the model has. By default it only reports the result; the options ``write``
    and ``update`` change the model.

    The entry of a metabolite follows from its name, formula, structure and database identifiers.
    The ids of the metabolites count as identifiers if at least half of them are ids of BiGG, SEED,
    MetaCyc or KEGG. Reactions are compared with those of MNXref over all entries that fit their
    metabolites, and the matches in turn count as evidence for the metabolites. An entry is chosen
    if two kinds of evidence agree, or one kind and a reaction, and the formula is the same. The
    identifiers of all databases together are one kind. Other metabolites and reactions stay open
    for a decision by the user.

    Parameters
    ----------
    model : cobra.Model
        The model. Metabolites with the same name in different compartments get the same id. It is
        changed in place if ``write`` is True.
    write : bool
        Write the ids of metabolites and reactions that have none, replace deprecated ids by their
        successors, and apply decisions. A decision that no entry fits removes the id. The ids are
        in the annotations ``"metanetx.chemical"`` and ``"metanetx.reaction"``.
    update : bool
        Together with ``write``, also replace ids that disagree with the chosen entry. Replacement
        by another compound or reaction needs an accepted decision in addition.
    directions : bool
        Also choose an entry for a metabolite if its name and two other directions of evidence agree
        on it (identifiers, structure, reactions, enzymes or pathways) and none points to another
        entry. If False, these entries are only proposed.
    decision_file : str or pathlib.Path, optional
        File with earlier decisions, as saved by the review page.
    review_file : str or pathlib.Path, optional
        The .html file to write the review page to. The page shows everything that needs a decision
        and works without a server. Default is no page.
    report_file : str or pathlib.Path, optional
        Name for two .tsv files with the report, to which ``_mets`` and ``_rxns`` are added. A third
        file, ``_model_changes``, is written if ``model_changes`` of the report has rows. Default is
        no files.
    mnxref : str or MNXref
        The MNXref release, or a reference of :func:`load_mnxref`.

    Returns
    -------
    MetaNetXReport
        The tables of metabolites and reactions, their summary, the ignored decisions and the
        decisions that ask for a change of the model.

    Raises
    ------
    ValueError
        If ``update`` is set without ``write``, or if the decision file has another format.

    Warns
    -----
    UserWarning
        If decisions do not apply to the model.

    See Also
    --------
    load_mnxref, map_ids_via_mnxref, map_kegg_to_model

    Notes
    -----
    The status is one of:

    - ``confirmed``: the id is the chosen entry.
    - ``new``: the model has no id.
    - ``update``: the id is deprecated, and the chosen entry is a successor.
    - ``replace``: the id differs from the chosen entry; ``detail`` says how.
    - ``keep``: the id differs, but fits equally well or is more specific.
    - ``open``: no entry could be chosen; ``detail`` says why.
    - ``none``: a decision says that no entry fits.
    - ``not eligible``: exchange reactions, pseudoreactions and reactions with more than 25
      participants, which have no counterpart in MNXref.

    A decision states which entry the model describes now: for a reaction the entry with its
    equation, for a metabolite the entry that its name and reactions describe. If the model should
    describe something else, the model is changed first. A decision holds for the name and formula
    of the metabolite or the equation of the reaction. It is ignored, and listed in the report, when
    these have changed, but not when only genes, EC numbers or other identifiers have changed. H+
    and water have fixed entries, for which decisions are ignored too. MATLAB RAVEN
    (``assignMetaNetXIDs``) reads and writes the same decision file.

    Examples
    --------
    >>> from raven_toolbox.annotation import assign_metanetx_ids
    >>> report = assign_metanetx_ids(model)  # doctest: +SKIP
    >>> assign_metanetx_ids(model, review_file="metanetx_review.html")  # doctest: +SKIP
    >>> report = assign_metanetx_ids(
    ...     model, write=True, update=True,
    ...     decision_file="metanetx_decisions.tsv")  # doctest: +SKIP
    """
    if update and not write:
        raise ValueError("The option update has an effect only together with write.")
    decisions = read_decisions(decision_file or None)
    ref = as_reference(mnxref)
    comps = list(compartment_names(model))
    compounds, of_met, inputs = collect(model.metabolites, model.reactions, comps, ref)
    equations = [decision_equation(rxn) for rxn in model.reactions]
    own = decisions[decisions["type"] != "kegg"]  # the others are for map_kegg_to_model
    rxn_decisions, ignored, model_changes = _apply_decisions(own, compounds, equations, model, ref)

    result = decide(compounds, inputs, comps, ref, use_directions=directions)
    for i, (fixed, rejected) in rxn_decisions.items():
        _apply_reaction_decision(result.reactions[i], fixed, rejected)

    mets = metabolite_table(model.metabolites, model.reactions, of_met, result, ref)
    rxns = reaction_table(model.reactions, inputs, result, ref)
    for table in (mets, rxns):
        table["new_id"] = _new_ids(table, write, update)
        table["needs_decision"] = (table["status"] == "open") & (table["candidates"] != "") | table["is_risky"]
    rxns["needs_decision"] &= ~rxns["detail"].str.contains("waits for") | rxns["is_risky"]
    if review_file:
        cards = metabolite_cards(compounds, equations, result, mets, ref) + reaction_cards(equations, rxns, ref)
        write_review_page(review_file, model.id, cards, decisions, ref)
        logger.info("Review page with %d cards: %s", len(cards), review_file)
    if write:
        _write_ids(model.metabolites, CHEMICAL, mets)
        _write_ids(model.reactions, REACTION, rxns)

    logger.info("For a decision: %d compounds and %d reactions",
                mets.loc[mets["needs_decision"], "compound"].nunique(), rxns["needs_decision"].sum())
    report = MetaNetXReport(
        mets.drop(columns=["compound", "is_risky", "is_accepted"]),
        rxns.drop(columns=["is_risky", "is_accepted"]),
        pd.concat([_count("metabolites", mets), _count("reactions", rxns)], ignore_index=True),
        ignored, model_changes,
    )
    for kind, rows in report.summary.groupby("type"):
        counts = zip(rows["number"], rows["status"], strict=True)
        logger.info("MetaNetX ids of %s: %s", kind, ", ".join(f"{n} {status}" for n, status in counts))
    if report_file:
        base = re.sub(r"\.(tsv|txt|csv)$", "", str(report_file))
        report.metabolites.to_csv(f"{base}_mets.tsv", sep="\t", index=False)
        report.reactions.to_csv(f"{base}_rxns.tsv", sep="\t", index=False)
        if len(model_changes):
            model_changes.to_csv(f"{base}_model_changes.tsv", sep="\t", index=False)
    return report


def _apply_decisions(
    decisions: pd.DataFrame, compounds: Sequence[Compound], equations: Sequence[str], model: cobra.Model, ref: MNXref
) -> tuple[dict[int, tuple[int | None, set[int]]], pd.DataFrame, pd.DataFrame]:
    """Set the decisions about compounds, and return those about reactions as the assigned entry
    (-1 for no entry, None without one) and the rejected entries, the ignored decisions and the
    applied ones that are marked as changes of the model."""
    labels: dict[str, list[int]] = {}
    for c, compound in enumerate(compounds):
        labels.setdefault(compound.label, []).append(c)
    rxn_index = {rxn.id: i for i, rxn in enumerate(model.reactions)}
    of_reactions: dict[int, tuple[int | None, set[int]]] = {}
    problems = []
    for d in decisions.itertuples():
        if d.type == "met":
            objects = labels.get(d.name, [])
            fits = [c for c in objects if "|".join(compounds[c].formulas) == d.content]
            entry = _current_entry(d.entry, ref.chem_index, ref.chem_deprecated)
        else:
            objects = [rxn_index[d.name]] if d.name in rxn_index else []
            fits = [i for i in objects if equations[i] == d.content]
            entry = _current_entry(d.entry, ref.rxn_index, ref.rxn_deprecated)
        problem = ""
        if not objects:
            problem = "no metabolite with this name" if d.type == "met" else "no reaction with this id"
        elif not fits:
            problem = "the formula or equation has changed"
        elif d.type == "met" and any(compounds[c].is_proton() or compounds[c].is_water() for c in objects):
            problem = "H+ and water have a fixed entry"
        elif entry is None and d.decision in ("accept", "reject"):
            problem = "the entry is not in this MNXref release"
        problems.append(problem)
        if problem or d.decision == "defer":
            continue
        for i in fits:
            if d.type == "met":
                compound = compounds[i]
                if d.decision == "reject":
                    compound.rejected.add(entry)  # type: ignore[arg-type]
                else:
                    compound.has_none = d.decision == "none"
                    compound.fixed = None if compound.has_none else entry
            else:
                fixed, rejected = of_reactions.get(i, (None, set()))
                if d.decision == "reject":
                    rejected.add(entry)  # type: ignore[arg-type]
                else:
                    fixed = -1 if d.decision == "none" else entry
                of_reactions[i] = (fixed, rejected)
    problem_column = pd.Series(problems, index=decisions.index, dtype=str)
    ignored = decisions.assign(problem=problem_column)[problem_column != ""].reset_index(drop=True)
    is_change = (problem_column == "") & (decisions["modelChange"] != "")
    changes = decisions.loc[is_change, ["type", "name", "content", "entry", "decision", "note"]]
    if len(ignored):
        warnings.warn(
            f"{len(ignored)} of {len(decisions)} decisions do not apply to the model; see "
            "ignored_decisions of the report.", stacklevel=3)
    return of_reactions, ignored, changes.reset_index(drop=True)


def _current_entry(id: str, known: dict[str, int], deprecated: dict[str, list[str]]) -> int | None:
    """Index of an entry, or of its successor if there is one successor only."""
    for _ in range(10):
        if id in known:
            return known[id]
        successors = set(deprecated.get(id, ()))
        if len(successors) != 1:
            break
        id = successors.pop()
    return None


def _apply_reaction_decision(reaction: ReactionResult, fixed: int | None, rejected: set[int]) -> None:
    """Decisions take precedence over the matches of a reaction."""
    if fixed is not None:
        reaction.is_decided = True
        reaction.is_written = fixed >= 0
        reaction.match = [fixed] if fixed >= 0 else []
        return
    if rejected & set(reaction.match):
        reaction.is_written = False
    reaction.match = [r for r in reaction.match if r not in rejected]
    if not reaction.match and reaction.level is not None:
        reaction.level = 0


def _new_ids(table: pd.DataFrame, write: bool, update: bool) -> pd.Series:
    if not write:
        return table["current"]
    is_replaced = table["is_accepted"] | (update & ~table["is_risky"])
    is_written = table["status"].isin(["new", "update"]) | (table["status"] == "replace") & is_replaced
    return table["current"].mask(is_written, table["proposed"]).mask(table["status"] == "none", "")


def _write_ids(objects: Sequence[cobra.core.object.Object], key: str, table: pd.DataFrame) -> None:
    for item, current, new in zip(objects, table["current"], table["new_id"], strict=True):
        if new == current:
            continue
        if new:
            item.annotation[key] = new
        else:
            item.annotation.pop(key, None)


def _count(kind: str, table: pd.DataFrame) -> pd.DataFrame:
    number = table["status"].value_counts()
    statuses = [status for status in _STATUSES if status in number]
    return pd.DataFrame({
        "type": kind, "status": statuses, "number": [int(number[status]) for status in statuses]})
