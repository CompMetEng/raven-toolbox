"""Rewrite KEGG reactions with the metabolites of a model."""
from __future__ import annotations

import copy
import logging
import re
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cobra
import pandas as pd

from raven_toolbox.annotation.metanetx._collect import (
    Compound,
    annotation_values,
    collect,
    compartment_names,
)
from raven_toolbox.annotation.metanetx._decide import Result, decide
from raven_toolbox.annotation.metanetx._review import (
    _join,
    equation,
    read_decisions,
    write_review_page,
)
from raven_toolbox.annotation.metanetx.mnxref import (
    MNXREF_VERSION,
    MNXref,
    as_reference,
    parse_formula,
)
from raven_toolbox.manipulation.merge import _unique_id
from raven_toolbox.utils.gpr import copy_gene, set_gene_rule
from raven_toolbox.utils.ids import generate_new_ids

logger = logging.getLogger(__name__)

_DATABASES = {"C": "kegg.compound", "D": "kegg.drug", "G": "kegg.glycan"}
# What makes a pair the same compound, with the score of each
_SCORES = {"KEGG id": 3, "MetaNetX entry": 3, "structure": 2, "name": 2, "synonym": 1}
_FIRST_ELEMENTS = ("C", "N", "O", "S", "P", "H")
_REACTION_COLUMNS = (
    "id", "name", "status", "detail", "matches", "unmapped", "compartments", "has_compartment", "balance", "equation",
    "gene_reaction_rule", "missing_genes", "is_removed")


@dataclass(frozen=True)
class KeggMappingReport:
    """Report of :func:`map_kegg_to_model`.

    Attributes
    ----------
    metabolites : pandas.DataFrame
        One row per KEGG metabolite (``id``, with its ``kegg_id``): its ``status``, the metabolite
        of the model (``model_id`` and ``model_name``), the ``evidence``, and the ``candidates`` if
        none was chosen. ``is_added`` is True if the model had the compound in other compartments
        only, so that it was added to this one.
    reactions : pandas.DataFrame
        One row per KEGG reaction: its ``status`` and a ``detail``, matching reactions of the model
        (``matches``), the KEGG metabolites that are left (``unmapped``), the ``compartments`` in
        which the model has all its metabolites, whether it came with compartment information
        (``has_compartment``), the elemental ``balance``, the ``equation``, the
        ``gene_reaction_rule``, the genes of a duplicate that the matching reactions of the model
        lack (``missing_genes``) and whether it was removed (``is_removed``).
    ignored_decisions : pandas.DataFrame
        Decisions about KEGG metabolites that do not apply to the model, and the ``problem`` of
        each.
    """

    metabolites: pd.DataFrame
    reactions: pd.DataFrame
    ignored_decisions: pd.DataFrame


@dataclass
class _Rxn:
    """A reaction while it is rewritten: the stoichiometry by row of the metabolite. ``source`` is
    the reaction of the model or, if ``is_new``, of the KEGG model."""

    id: str
    source: cobra.Reaction
    stoichiometry: dict[int, float]
    is_new: bool = False


@dataclass
class _Kegg:
    """One KEGG compound, and the metabolite of the model for it."""

    id: str
    name: str
    inchikeys: set[str]
    pair: int | None = None
    status: str = "not in model"
    evidence: str = ""
    candidates: str = ""
    options: list[tuple[int, str]] = field(default_factory=list)  # compounds of the model, and what agrees

    @property
    def xref(self) -> str:
        return f"{_DATABASES[self.id[0]]}:{self.id}"


def map_kegg_to_model(
    model: cobra.Model,
    kegg_model: cobra.Model | None = None,
    *,
    comp: str | Mapping[str, str] | None = None,
    pairs: Mapping[str, str] | None = None,
    decision_file: str | Path | None = None,
    review_file: str | Path | None = None,
    remove_duplicates: str = "auto",
    balance_protons: bool = True,
    annotate: bool = True,
    mnxref: str | MNXref = MNXREF_VERSION,
) -> tuple[cobra.Model, KeggMappingReport]:
    """Rewrite KEGG reactions with the metabolites of a model.

    Reactions from KEGG, for example those of
    :func:`~raven_toolbox.reconstruction.kegg.get_kegg_model_for_organism`, use the compound ids and
    names of KEGG. The function finds the metabolite of the model that is the same compound and puts
    it in the place of the KEGG metabolite, so that the KEGG reactions are connected to the rest of
    the model. KEGG reactions that the model has already are removed.

    A metabolite is a KEGG metabolite if its id is a KEGG id (C, D or G and five digits, with or
    without a suffix for the compartment). The others are the metabolites of the model. If more than
    half of the metabolites of ``model`` have KEGG ids and ``kegg_model`` is given, only those of
    ``kegg_model`` are KEGG metabolites. A KEGG reaction is one with KEGG metabolites. A pair is the
    same compound according to the KEGG ids in the annotation, the MetaNetX entry, the structure and
    the name. Pairs with different formulas are not replaced. A KEGG metabolite that is left and has
    the name of another metabolite gets its KEGG id added to the name.

    Parameters
    ----------
    model : cobra.Model
        The model, which is not changed. It has the KEGG reactions already, or they are given with
        ``kegg_model``.
    kegg_model : cobra.Model, optional
        A model with KEGG ids that is added to the model first. A metabolite id that the model has
        in another compartment gets the compartment as suffix, and a reaction id that the model has
        gets the id of ``kegg_model``.
    comp : str or dict, optional
        Where to place the KEGG reactions. A string is the id of the compartment for KEGG reactions
        without compartment information, see Notes. A dict has the compartment ids or names of the
        KEGG reactions as keys and the ids of the same compartments in the model as values; it is
        needed if ids and names differ. Default is ``"c"`` if the model has it, otherwise the
        compartment with most metabolites.
    pairs : dict, optional
        Pairs that are used as given, also if their formulas differ, with a KEGG id as key and a
        metabolite name of the model as value. An empty name keeps the KEGG metabolite. They take
        precedence over ``decision_file``.
    decision_file : str or pathlib.Path, optional
        File with earlier decisions, as saved by the review page. Decisions of
        :func:`assign_metanetx_ids` can be in the same file.
    review_file : str or pathlib.Path, optional
        The .html file to write the review page to. The page shows the KEGG metabolites with the
        status open. Default is no page.
    remove_duplicates : str
        Which KEGG reactions to remove because the model has their equation: with ``"comp"`` those
        that the model has in the same compartment, with ``"model"`` those that it has in any
        compartment, and with ``"none"`` none. ``"auto"`` applies ``"comp"`` to a KEGG reaction with
        compartment information and ``"model"`` to one without.
    balance_protons : bool
        Add H+ to KEGG reactions in which only hydrogen and charge are unbalanced, by the same
        number, after the replacement.
    annotate : bool
        Add the KEGG ids to the annotation of the metabolites and reactions of the model that have
        none.
    mnxref : str or MNXref
        The MNXref release, or a reference of :func:`load_mnxref`.

    Returns
    -------
    model : cobra.Model
        A copy of the model with the KEGG reactions in its own metabolites. The id of ``kegg_model``
        is in ``notes["origin"]`` of the metabolites and reactions that were added.
    report : KeggMappingReport
        The tables of KEGG metabolites and reactions and the decisions that were ignored.

    Raises
    ------
    ValueError
        If the model has no KEGG metabolites or only these, if a compartment is not in the model or
        cannot be matched, if a pair does not fit the model, or if ``remove_duplicates`` or the
        decision file has another value or format.

    Warns
    -----
    UserWarning
        If decisions do not apply to the model, or if the compartment given with ``comp`` is not
        used.

    See Also
    --------
    assign_metanetx_ids, load_mnxref

    Notes
    -----
    A KEGG reaction has compartment information if its metabolites are in compartments of the model:
    those with the same id, with the same name, or with an id that is the name in the KEGG model, or
    those that ``comp`` gives. The compartment ``"s"`` without name of the KEGG models, and a single
    compartment that the model does not have, are no information. The function raises an error if
    there are several compartments and the model lacks one of them, unless ``comp`` says where they
    belong.

    The status of a metabolite is ``mapped``, ``open`` (candidates exist, but the evidence is not
    sufficient or contradicts itself) or ``not in model``. The status of a reaction is:

    - ``duplicate``: the model has this equation; ``detail`` says in which compartment.
    - ``mapped``: all metabolites are metabolites of the model. If the model has the equation in
      another compartment only, and that does not count, ``detail`` says so.
    - ``partly mapped``: some KEGG metabolites are left.
    - ``empty``: its KEGG metabolites are one metabolite in the model. The reaction is removed.

    The direction and H+ are not compared when looking for duplicates. The gene rule of a removed
    duplicate is in the report only; ``missing_genes`` shows which duplicates have genes that could
    be added to the model.

    KEGG reactions with a polymer on both sides, such as glycogen, lose the polymer in a KEGG model
    and are then unbalanced. The option ``keep_undefined_stoich=False`` of
    :func:`~raven_toolbox.reconstruction.kegg.get_kegg_model_for_organism` leaves them out.

    Examples
    --------
    >>> from raven_toolbox.annotation import map_kegg_to_model
    >>> new_model, report = map_kegg_to_model(model, kegg_model, comp="c")  # doctest: +SKIP
    >>> new_model, report = map_kegg_to_model(
    ...     model, kegg_model, pairs={"C00031": "D-glucose", "C00288": ""})  # doctest: +SKIP
    >>> new_model, report = map_kegg_to_model(
    ...     model, localised_kegg_model,
    ...     comp={"Cytosol": "c", "Mitochondria": "m"})  # doctest: +SKIP
    """
    if remove_duplicates not in ("auto", "comp", "model", "none"):
        raise ValueError(
            f"remove_duplicates must be 'auto', 'comp', 'model' or 'none', got {remove_duplicates!r}")
    decisions = read_decisions(decision_file or None)
    ref = as_reference(mnxref)
    work = _Mapping(model, kegg_model, comp, ref)
    ignored = work.pair_compounds(decisions, pairs or {})
    if review_file:
        cards = work.cards()
        write_review_page(review_file, model.id, cards, decisions, ref)
        logger.info("Review page with %d cards: %s", len(cards), review_file)
    mets = work.replace_metabolites(annotate)
    rxns = work.compare_reactions(remove_duplicates, balance_protons, annotate)
    result = work.finish(mets, rxns["is_removed"].tolist())
    for kind, table in (("metabolites", mets), ("reactions", rxns)):
        counts = sorted(Counter(table["status"]).items())
        logger.info("KEGG %s: %s", kind, ", ".join(f"{n} {status}" for status, n in counts))
    return result, KeggMappingReport(mets, rxns, ignored)


def _kegg_id(id: str) -> str:
    """The KEGG id in a metabolite id, or "" if it has none."""
    match = re.match(r"([CDG]\d{5})(?:$|[^0-9A-Za-z])", id)
    return match[1] if match else ""


class _Mapping:
    """The model with the KEGG reactions, while these are rewritten.

    ``mets`` has the metabolites by row, ``kegg_of`` the KEGG compound and ``own_of`` the compound
    of the model for each of them (None if it is of the other kind).
    """

    def __init__(
        self, model: cobra.Model, kegg_model: cobra.Model | None, comp: str | Mapping[str, str] | None, ref: MNXref
    ):
        self.ref = ref
        self.model = model.copy()
        for met in self.model.metabolites:  # cobra shares these between the copies
            met.annotation, met.notes = copy.deepcopy(met.annotation), copy.deepcopy(met.notes)
        self.model._compartments = dict(model._compartments)  # noqa: SLF001
        self.comp_names = compartment_names(model)
        self.mets: list[cobra.Metabolite] = list(self.model.metabolites)
        ids = [_kegg_id(met.id) for met in self.mets]
        uses_kegg = kegg_model is not None and sum(map(bool, ids)) > 0.5 * len(ids)
        if uses_kegg:
            ids = [""] * len(ids)
        own_comps = {met.compartment for met, id in zip(self.mets, ids, strict=True) if not id}
        default, given = self._read_comp(comp, [m for m, id in zip(self.mets, ids, strict=True) if not id])

        # One model, in which the KEGG metabolites are in the compartments of the others
        kegg_mets = [met for met, id in zip(self.mets, ids, strict=True) if id]
        places, is_placed = _place(
            [met.compartment for met in kegg_mets], self.comp_names, self.comp_names, own_comps, default,
            given if kegg_model is None else {"": default})
        for met, place in zip(kegg_mets, places, strict=True):
            met.compartment = place
        placed = dict(zip(kegg_mets, is_placed, strict=True))
        self.is_unplaced = [not placed.get(met, True) for met in self.mets]
        position = {met: row for row, met in enumerate(self.mets)}
        self.rxns = [
            _Rxn(rxn.id, rxn, {position[met]: coef for met, coef in rxn.metabolites.items()})
            for rxn in self.model.reactions]
        if kegg_model is not None:
            self._add(kegg_model, own_comps, default, given, uses_kegg)
            ids += [_kegg_id(met.id) for met in self.mets[len(ids):]]
            if not uses_kegg:
                ids = [_kegg_id(met.id) for met in self.mets]
        self.n_given = len(self.mets)
        if not any(ids):
            raise ValueError(
                "The model has no metabolites with KEGG ids. Give the KEGG-based model with kegg_model.")
        if all(ids):
            raise ValueError(
                "All metabolites of the model have KEGG ids, there is no other metabolite to map them to.")
        if not any(self.is_unplaced) and "" in given:
            warnings.warn(
                f"The compartment {default!r} is not used, as all KEGG metabolites are in compartments of "
                "the model.", stacklevel=3)

        # A reaction with a KEGG id but without KEGG metabolites belongs to the model
        self.kegg_rxns = [
            i for i, rxn in enumerate(self.rxns) if rxn.is_new or any(ids[row] for row in rxn.stoichiometry)]
        self._pair(ids)

    # ------------------------------------------------------------------ #
    # Input
    # ------------------------------------------------------------------ #

    def _read_comp(
        self, comp: str | Mapping[str, str] | None, own: Sequence[cobra.Metabolite]
    ) -> tuple[str, dict[str, str]]:
        """The compartment for KEGG reactions without compartment information, and the given pairs.
        A compartment that was given for all has the key ""."""
        given = {"": comp} if isinstance(comp, str) and comp else dict(comp or {})
        if missing := [c for c in given.values() if c not in self.comp_names]:
            raise ValueError(f"The model has no compartment {', '.join(map(repr, missing))}.")
        if "" in given:
            return given[""], given
        if "c" in self.comp_names or not self.comp_names or not own:
            return "c", given
        count = Counter(met.compartment for met in own)
        return max(self.comp_names, key=lambda c: count[c]), given

    def _add(
        self, kegg_model: cobra.Model, own_comps: set[str], default: str, given: dict[str, str], uses_kegg: bool
    ) -> None:
        """Add the reactions of the KEGG model. Metabolites are matched by id, as equal names are
        compared later."""
        origin = kegg_model.id or "KEGG"
        rows = {met.id: row for row, met in enumerate(self.mets)}
        ids = set(rows)
        places, is_placed = _place(
            [met.compartment for met in kegg_model.metabolites], compartment_names(kegg_model), self.comp_names,
            own_comps, default, given)
        row_of = {}
        for met, place, placed in zip(kegg_model.metabolites, places, is_placed, strict=True):
            id = met.id
            if id in ids and self.mets[rows[id]].compartment != place:
                id = f"{id}_{place}"  # an id that the model has in another compartment
            if uses_kegg and id in ids:
                id += "_KEGG"
            if id not in rows:
                new = cobra.Metabolite(id, met.formula, met.name, met.charge, place)
                new.annotation, new.notes = copy.deepcopy(met.annotation), copy.deepcopy(met.notes)
                new.notes.setdefault("origin", origin)
                rows[id] = len(self.mets)
                self.mets.append(new)
                self.is_unplaced.append(False)
            row_of[met] = rows[id]
            self.is_unplaced[rows[id]] |= not placed
        taken = {rxn.id for rxn in self.rxns}
        for rxn in kegg_model.reactions:
            id = _unique_id(taken, rxn.id, origin)
            taken.add(id)
            stoichiometry: dict[int, float] = {}
            for met, coef in rxn.metabolites.items():
                stoichiometry[row_of[met]] = stoichiometry.get(row_of[met], 0) + coef
            self.rxns.append(_Rxn(id, rxn, stoichiometry, is_new=True))
        for gene in kegg_model.genes:
            if gene.id not in self.model.genes:
                copy_gene(gene, self.model)
        self.origin = origin

    def _pair(self, ids: Sequence[str]) -> None:
        """The compounds of the model with their MetaNetX entries, and those of KEGG."""
        own_rows = [row for row, id in enumerate(ids) if not id]
        is_kegg = set(self.kegg_rxns)
        own_mets = [self.mets[row] for row in own_rows]
        self.own_rxns = [i for i in range(len(self.rxns)) if i not in is_kegg]
        comps = list(self.comp_names)
        self.own, of_met, inputs = collect(own_mets, [self.rxns[i].source for i in self.own_rxns], comps, self.ref)
        self.result: Result = decide(self.own, inputs, comps, self.ref, use_directions=False)
        self.own_of: list[int | None] = [None] * len(ids)
        for row, c in zip(own_rows, of_met, strict=True):
            self.own_of[row] = c

        names = sorted(set(ids) - {""})
        kegg_rows = [row for row, id in enumerate(ids) if id]
        compounds, of_met, _ = collect([self.mets[row] for row in kegg_rows], [], comps, self.ref)
        self.kegg: list[_Kegg] = [_Kegg(id, "", set()) for id in names]
        self.kegg_of: list[int | None] = [names.index(id) if id else None for id in ids]
        for row, c in zip(kegg_rows, of_met, strict=True):
            kegg = self.kegg[self._kegg_at(row)]
            kegg.name = kegg.name or compounds[c].name
            kegg.inchikeys |= set(compounds[c].inchikeys)

    def _kegg_at(self, row: int) -> int:
        k = self.kegg_of[row]
        assert k is not None
        return k

    # ------------------------------------------------------------------ #
    # Pairs of compounds
    # ------------------------------------------------------------------ #

    def pair_compounds(self, decisions: pd.DataFrame, pairs: Mapping[str, str]) -> pd.DataFrame:
        """Find the compound of the model for each KEGG compound. Returns the ignored decisions."""
        decided, rejected, ignored = self._read_decisions(decisions)
        entries = [self.ref.chem_xref[kegg.xref] for kegg in self.kegg]
        found = self._evidence(entries)
        tied: dict[int, list[int]] = {}
        for k, kegg in enumerate(self.kegg):
            options = {h: kinds for h, kinds in sorted(found[k].items()) if (kegg.id, self.own[h].label) not in rejected}
            if not options:
                continue
            checks = {h: self._compare_formula(entries[k], self.own[h]) for h in options}
            score = {h: sum(_SCORES[kind] for kind in options[h]) + (checks[h][0] > 0) for h in options}
            ranked = sorted(options, key=lambda h, s=score: -s[h])  # type: ignore[misc]
            kegg.options = [(h, ", ".join(options[h] + ["formula"] * (checks[h][0] > 0))) for h in ranked[:5]]
            kegg.candidates = "; ".join(self.own[h].label for h in ranked[:5])
            kegg.status = "open"
            possible = [h for h in ranked if min(checks[h]) >= 0]
            if not possible:
                what = "hydrogen" if checks[ranked[0]][0] >= 0 else "formula"
                kegg.evidence = f"{', '.join(options[ranked[0]])}, but the {what} differs"
                continue
            best = [h for h in possible if score[h] == score[possible[0]]]
            if score[best[0]] < 3:
                kegg.evidence = f"only {', '.join(options[best[0]])}"
            elif len(best) == 1:
                kegg.pair, kegg.status, kegg.candidates = best[0], "mapped", ""
                kegg.evidence = ", ".join(options[best[0]])
            else:
                kegg.evidence = "several metabolites fit"
                tied[k] = best

        index = {kegg.id: k for k, kegg in enumerate(self.kegg)}
        for id, name in [*decided, *pairs.items()]:
            named = [h for h, compound in enumerate(self.own) if compound.label == name] if name else []
            if id not in index or (name and len(named) != 1):
                raise ValueError(
                    f"The pair {id!r}, {name!r} does not fit the model: the KEGG id or the metabolite name is "
                    "missing or not unique.")
            kegg = self.kegg[index[id]]
            kegg.pair = named[0] if name else None
            kegg.status, kegg.evidence = "mapped" if name else "not in model", "decision"
            kegg.candidates = ""
            tied.pop(index[id], None)
        self._break_ties(tied, found)
        return ignored

    def _read_decisions(self, decisions: pd.DataFrame) -> tuple[list[tuple[str, str]], set[tuple[str, str]], pd.DataFrame]:
        """Pairs of KEGG id and metabolite name. An empty name keeps the KEGG metabolite."""
        decisions = decisions[decisions["type"] == "kegg"]
        ids = {kegg.id for kegg in self.kegg}
        labels = {compound.label for compound in self.own}
        decided, rejected, problems = [], set(), []
        for d in decisions.itertuples():
            if d.name not in ids:
                problems.append("no metabolite with this KEGG id")
                continue
            if d.decision in ("accept", "reject") and d.entry not in labels:
                problems.append("the model has no metabolite with this name")
                continue
            problems.append("")
            if d.decision == "reject":
                rejected.add((d.name, d.entry))
            elif d.decision != "defer":
                decided.append((d.name, "" if d.decision == "none" else d.entry))
        problem = pd.Series(problems, index=decisions.index, dtype=str)
        ignored = decisions.assign(problem=problem)[problem != ""].reset_index(drop=True)
        if len(ignored):
            warnings.warn(
                f"{len(ignored)} of {len(decisions)} decisions do not apply to the model; see "
                "ignored_decisions of the report.", stacklevel=4)
        return decided, rejected, ignored

    def _evidence(self, entries: Sequence[Sequence[int]]) -> list[dict[int, list[str]]]:
        """What says that a KEGG compound and a compound of the model are the same, per pair."""
        by: dict[str, dict[object, list[int]]] = {kind: {} for kind in _SCORES}
        for h, (compound, chosen) in enumerate(zip(self.own, self.result.compounds, strict=True)):
            keys: dict[str, Iterable] = {
                "KEGG id": {*compound.xrefs, compound.name},
                "MetaNetX entry": [chosen.entry] if chosen.is_written else [],
                "structure": {key[:25] for key in compound.inchikeys},
                "name": [compound.name.lower()],
                "synonym": chosen.evidence["name"],
            }
            for kind, values in keys.items():
                for value in values:
                    by[kind].setdefault(value, []).append(h)
        found = []
        for kegg, own_entries in zip(self.kegg, entries, strict=True):
            keys = {
                "KEGG id": [kegg.xref, kegg.id], "MetaNetX entry": own_entries,
                "structure": {key[:25] for key in kegg.inchikeys}, "name": [kegg.name.lower()],
                "synonym": own_entries,
            }
            kinds: dict[int, list[str]] = {}
            for kind, values in keys.items():
                for h in {h for value in values for h in by[kind].get(value, ())}:
                    if kind != "synonym" or "name" not in kinds.get(h, ()):
                        kinds.setdefault(h, []).append(kind)
            found.append(kinds)
        return found

    def _compare_formula(self, entries: Sequence[int], own: Compound) -> tuple[int, int]:
        """1 agrees, -1 differs and 0 unknown, for the formula without hydrogen and for hydrogen
        minus charge, over all entries of the KEGG compound."""
        ref = self.ref
        pairs: list[tuple[set, set]] = [
            ({ref.formula_keys[e][0] for e in entries} - {""}, own.formula_keys()),
            ({ref.h_minus_charge[e] for e in entries} - {None}, own.h_minus_charge()),
        ]
        first, second = (0 if not a or not b else 1 if a & b else -1 for a, b in pairs)
        return first, second

    def _break_ties(self, tied: dict[int, list[int]], found: list[dict[int, list[str]]]) -> None:
        """Choose the compound with which most KEGG reactions are reactions of the model."""
        protons = self._protons()
        known = {_key(self._by_compound(self.rxns[i]), protons) for i in self.own_rxns}
        used_in: dict[int, list[int]] = {}
        for i in self.kegg_rxns if tied else ():
            for k in {self.kegg_of[row] for row in self.rxns[i].stoichiometry} & set(tied):
                used_in.setdefault(k, []).append(i)  # type: ignore[arg-type]
        for k, options in tied.items():
            votes = dict.fromkeys(options, 0)
            for i in used_in.get(k, ()):
                own = self._by_compound(self.rxns[i])
                others: dict[int, float] = {}
                for row, coef in self.rxns[i].stoichiometry.items():
                    if self.kegg_of[row] is not None:
                        at = self._kegg_at(row)
                        others[at] = others.get(at, 0) + coef
                others = {at: coef for at, coef in others.items() if coef}
                if k not in others or any(self.kegg[at].pair is None for at in others if at != k):
                    continue
                for h in options:
                    total = dict(own)
                    for at, coef in others.items():
                        c = h if at == k else self.kegg[at].pair
                        total[c] = total.get(c, 0) + coef  # type: ignore[index, arg-type]
                    key = _key(total, protons)
                    votes[h] += bool(key) and key in known
            best = max(votes.values())
            if best > 0 and list(votes.values()).count(best) == 1:
                kegg = self.kegg[k]
                kegg.pair = max(votes, key=lambda h, v=votes: v[h])  # type: ignore[misc]
                kegg.status, kegg.candidates = "mapped", ""
                kegg.evidence = ", ".join([*found[k][kegg.pair], "reactions"])

    def _protons(self) -> set[int]:
        proton = self.ref.chem_index["MNXM1"]
        return {c for c, chosen in enumerate(self.result.compounds) if chosen.is_written and chosen.entry == proton}

    def _by_compound(self, rxn: _Rxn) -> dict[int, float]:
        """The stoichiometry by compound of the model, without regard to the compartments."""
        total: dict[int, float] = {}
        for row, coef in rxn.stoichiometry.items():
            c = self.own_of[row]
            if c is not None:
                total[c] = total.get(c, 0) + coef
        return total

    def cards(self) -> list[dict]:
        """One card per open KEGG metabolite, those in most reactions first."""
        used: dict[int, list[int]] = {}
        own_used: dict[int, list[int]] = {}
        is_kegg = set(self.kegg_rxns)
        for i, rxn in enumerate(self.rxns):
            for k in {self.kegg_of[row] for row in rxn.stoichiometry} - {None}:
                used.setdefault(k, []).append(i)  # type: ignore[arg-type]
            if i not in is_kegg:
                for c in {self.own_of[row] for row in rxn.stoichiometry} - {None}:
                    own_used.setdefault(c, []).append(i)  # type: ignore[arg-type]
        open_compounds = [k for k, kegg in enumerate(self.kegg) if kegg.status == "open" and kegg.candidates]
        cards = []
        for k in sorted(open_compounds, key=lambda k: -len(used.get(k, ()))):
            kegg = self.kegg[k]
            formulas = sorted({self.ref.chem_formula[e] for e in self.ref.chem_xref[kegg.xref]})
            rxns = used.get(k, [])
            cards.append({
                "type": "kegg", "name": kegg.id, "content": kegg.name, "formula": ", ".join(formulas),
                "reason": "weak evidence" if kegg.evidence.startswith("only ") else kegg.evidence,
                "nReactions": len(rxns), "reactions": self._examples(rxns[:3]),
                "entries": [{
                    "id": self.own[h].label, "formula": _join(self.own[h].formulas),
                    "charge": _join(self.own[h].charges), "evidence": agrees, "ids": _join(self.own[h].xrefs),
                    "nReactions": len(own_used.get(h, ())), "reactions": self._examples(own_used.get(h, [])[:2]),
                } for h, agrees in kegg.options],
            })
        return cards

    def _examples(self, rxns: Iterable[int]) -> list[dict[str, str]]:
        return [{"id": self.rxns[i].id, "text": self._equation(self.rxns[i])} for i in rxns]

    def _equation(self, rxn: _Rxn) -> str:
        arrow = "<=>" if rxn.source.lower_bound < 0 < rxn.source.upper_bound else "=>"
        return equation(((self.mets[row].name or "", self.mets[row].compartment or "", rxn.stoichiometry[row])
                         for row in sorted(rxn.stoichiometry)), arrow)

    # ------------------------------------------------------------------ #
    # Replacement
    # ------------------------------------------------------------------ #

    def replace_metabolites(self, annotate: bool) -> pd.DataFrame:
        """Put the metabolites of the model in the place of the KEGG metabolites."""
        count = Counter(row for rxn in self.rxns for row, coef in rxn.stoichiometry.items() if coef)
        self.target = list(range(len(self.mets)))
        self.has_compartment = {
            i: not any(self.is_unplaced[row] for row in self.rxns[i].stoichiometry) for i in self.kegg_rxns}
        rows_of: dict[int, list[int]] = {}
        for row, own in enumerate(self.own_of):
            if own is not None:
                rows_of.setdefault(own, []).append(row)
        table = []
        for row in range(len(self.mets)):
            if self.kegg_of[row] is None:
                continue
            kegg, met = self.kegg[self._kegg_at(row)], self.mets[row]
            entry = {
                "id": met.id, "kegg_id": kegg.id, "name": met.name, "compartment": met.compartment,
                "status": kegg.status, "model_id": "", "model_name": "", "is_added": False,
                "evidence": kegg.evidence, "candidates": kegg.candidates, "n_reactions": count[row],
            }
            table.append(entry)
            if kegg.pair is None:
                continue
            same = [r for r in rows_of[kegg.pair] if self.mets[r].compartment == met.compartment]
            if same:
                self.target[row] = same[0]
            else:
                # The compound is new in this compartment: the KEGG metabolite becomes that of the model
                self._copy(self.mets[rows_of[kegg.pair][0]], met)
                self.own_of[row] = kegg.pair
                rows_of[kegg.pair] = sorted([*rows_of[kegg.pair], row])
            entry["model_name"] = self.mets[self.target[row]].name
        for i in self.kegg_rxns:
            rxn = self.rxns[i]
            total: dict[int, float] = {}
            for row, coef in rxn.stoichiometry.items():
                total[self.target[row]] = total.get(self.target[row], 0) + coef
            rxn.stoichiometry = {row: coef for row, coef in total.items() if abs(coef) >= 1e-9}

        # A KEGG metabolite that is left does not have the name of another metabolite
        is_unmapped = [k is not None and own is None and self.target[row] == row
                       for row, (k, own) in enumerate(zip(self.kegg_of, self.own_of, strict=True))]
        names = Counter()  # type: ignore[var-annotated]
        for met, own, unmapped in zip(self.mets, self.own_of, is_unmapped, strict=True):
            names[met.name] += unmapped + 2 * (own is not None)
        for row, unmapped in enumerate(is_unmapped):
            if unmapped and names[self.mets[row].name] > 1:
                name, id = self.mets[row].name, self.kegg[self._kegg_at(row)].id
                self.mets[row].name = f"{name} ({id})" if name else id
        if annotate:
            self._annotate(rows_of)
        return pd.DataFrame(table)

    @staticmethod
    def _copy(source: cobra.Metabolite, target: cobra.Metabolite) -> None:
        """Give a metabolite the properties of another one. It keeps its compartment, and gets its
        id later."""
        target.name, target.formula, target.charge = source.name, source.formula, source.charge
        origin = target.notes.get("origin")
        target.annotation, target.notes = copy.deepcopy(source.annotation), copy.deepcopy(source.notes)
        if origin is not None:
            target.notes["origin"] = origin

    def _annotate(self, rows_of: Mapping[int, Sequence[int]]) -> None:
        """Add the KEGG ids to the metabolites of the model that have none."""
        for kegg in self.kegg:
            for row in rows_of[kegg.pair] if kegg.pair is not None else ():
                annotation = self.mets[row].annotation
                if not any(annotation_values(annotation, key) for key in _DATABASES.values()):
                    annotation[_DATABASES[kegg.id[0]]] = kegg.id

    # ------------------------------------------------------------------ #
    # Reactions
    # ------------------------------------------------------------------ #

    def compare_reactions(self, remove_duplicates: str, balance_protons: bool, annotate: bool) -> pd.DataFrame:
        """Balance the KEGG reactions and look for their equations among those of the model."""
        elements = {row: self._elements(row) for row in range(len(self.mets))}
        balance = {i: self._balance(self.rxns[i], elements, balance_protons) for i in self.kegg_rxns}
        rows = self._find_equations(remove_duplicates, annotate)
        by_id = {rxn.id: rxn for rxn in self.rxns}
        for i, entry in zip(self.kegg_rxns, rows, strict=True):
            rxn = self.rxns[i]
            missing: set[str] = set()
            if entry["status"] == "duplicate":
                matched = {g.id for id in entry["matches"].split("; ") for g in by_id[id].source.genes}
                missing = {g.id for g in rxn.source.genes} - matched
            entry |= {
                "has_compartment": self.has_compartment[i], "balance": balance[i], "equation": self._equation(rxn),
                "gene_reaction_rule": rxn.source.gene_reaction_rule,
                "missing_genes": "; ".join(sorted(missing)),
                "is_removed": entry["status"] == "empty"
                or (entry["status"] == "duplicate" and remove_duplicates != "none"),
            }
        return pd.DataFrame(rows, columns=_REACTION_COLUMNS)

    def _elements(self, row: int) -> dict[str, float] | None:
        """The composition of a metabolite of the model, a polymer as its monomer; None if the
        formula or the charge is not known."""
        met = self.mets[row]
        if self.own_of[row] is None or not met.formula or met.charge is None:
            return None
        formula = re.sub(r"^([^()]*)\(([^()]*)\)n([^()]*)$", r"\1\2\3", str(met.formula))
        return parse_formula(re.sub(r"[+-]\d*$", "", formula).replace("+", "").replace("-", ""))

    def _balance(self, rxn: _Rxn, elements: dict[int, dict[str, float] | None], add_protons: bool) -> str:
        """The elemental balance of a reaction with metabolites of the model only, to which H+ is
        added if that balances it."""
        residual: dict[str, float] = {}
        charge = 0.0
        for row, coef in rxn.stoichiometry.items():
            composition = elements[row]
            if composition is None:
                return "unknown"
            charge += coef * self.mets[row].charge
            for element, count in composition.items():
                residual[element] = residual.get(element, 0) + coef * count
        if not rxn.stoichiometry:
            return "unknown"
        is_off = [e for e, value in residual.items() if abs(value) > 1e-6]
        n_h = residual.get("H", 0)
        if not is_off and abs(charge) < 1e-6:
            return "balanced"
        if any(e != "H" for e in is_off):
            is_off.sort(key=lambda e: (_FIRST_ELEMENTS.index(e) if e in _FIRST_ELEMENTS else 6, e))
            return f"unbalanced in {', '.join(is_off)}"
        comps = {self.mets[row].compartment for row in rxn.stoichiometry}
        protons = self._protons()
        if abs(n_h - charge) < 1e-6 and add_protons and protons and len(comps) == 1:
            row = self._proton_row(min(protons), comps.pop())
            elements.setdefault(row, {"H": 1})
            total = rxn.stoichiometry.get(row, 0) - n_h
            rxn.stoichiometry[row] = total
            if abs(total) < 1e-9:
                del rxn.stoichiometry[row]
            return f"balanced with {abs(n_h):g} H+"
        return "unbalanced in hydrogen or charge"

    def _proton_row(self, proton: int, comp: str) -> int:
        """The row of H+ in a compartment, added if it is missing."""
        rows = [row for row, c in enumerate(self.own_of) if c == proton]
        for row in rows:
            if self.mets[row].compartment == comp:
                return row
        new = cobra.Metabolite(f"__added_{len(self.mets)}", compartment=comp)
        self._copy(self.mets[rows[0]], new)
        self.mets.append(new)
        self.own_of.append(proton)
        self.kegg_of.append(None)
        self.target.append(len(self.target))
        return len(self.mets) - 1

    def _find_equations(self, remove_duplicates: str, annotate: bool) -> list[dict]:
        protons = self._protons()
        proton_rows = {row for row, c in enumerate(self.own_of) if c in protons}
        keys = [_key(rxn.stoichiometry, proton_rows) for rxn in self.rxns]
        compound_keys = [_key(self._by_compound(rxn), protons) for rxn in self.rxns]
        own_with: dict[str, list[int]] = {}
        own_like: dict[str, list[int]] = {}  # in any compartment
        for i in self.own_rxns:
            own_with.setdefault(keys[i], []).append(i)
            own_like.setdefault(compound_keys[i], []).append(i)
        kegg_with: dict[str, list[int]] = {}
        for i in self.kegg_rxns:
            kegg_with.setdefault(keys[i], []).append(i)
        annotated = {i: "; ".join(annotation_values(self.rxns[i].source.annotation, "kegg.reaction"))
                     for i in self.own_rxns}
        entry_of = {i: found.match[0] for i, found in zip(self.own_rxns, self.result.reactions, strict=True)
                    if found.is_written}
        comps_of: dict[int, set[str]] = {}
        for met, c in zip(self.mets, self.own_of, strict=True):
            if c is not None:
                comps_of.setdefault(c, set()).add(met.compartment)

        def is_partly_mapped(i: int) -> bool:
            return any(self.own_of[row] is None for row in self.rxns[i].stoichiometry)

        def names(rxns: Iterable[int]) -> str:
            return "; ".join(self.rxns[i].id for i in rxns)

        rows = []
        for i in self.kegg_rxns:
            rxn = self.rxns[i]
            row = {"id": rxn.id, "name": rxn.source.name or "", "status": "mapped", "detail": "", "matches": "",
                   "unmapped": "", "compartments": ""}
            rows.append(row)
            if not keys[i]:
                row["status"] = "empty"
                continue
            used = sorted(rxn.stoichiometry)
            match = re.match(r"R\d{5}", rxn.id)
            kegg_id = match[0] if match else ""
            if is_partly_mapped(i):
                earlier = [j for j in kegg_with[keys[i]] if rxn.is_new and not self.rxns[j].is_new]
                if earlier:
                    row |= {"status": "duplicate", "detail": "same equation", "matches": names(earlier)}
                else:
                    unmapped = "; ".join(self.mets[r].name or self.mets[r].id for r in used if self.own_of[r] is None)
                    row |= {"status": "partly mapped", "unmapped": unmapped}
            else:
                same = own_with.get(keys[i], [])
                elsewhere = own_like.get(compound_keys[i], []) if compound_keys[i] else []  # "" for transport
                if same:
                    row |= {"status": "duplicate", "detail": "same equation", "matches": names(same)}
                elif elsewhere:
                    if remove_duplicates == "model" or (
                            remove_duplicates != "comp" and not self.has_compartment[i]):
                        row["status"] = "duplicate"
                    row |= {"detail": "same equation in another compartment", "matches": names(elsewhere)}
                first = next(iter(same or elsewhere), None)
                if annotate and first is not None and kegg_id and not annotated[first]:
                    self.rxns[first].source.annotation = {
                        **self.rxns[first].source.annotation, "kegg.reaction": kegg_id}
                    annotated[first] = kegg_id
                twins = [j for j in kegg_with[keys[i]] if j != i and not is_partly_mapped(j)]
                if first is None and twins:
                    row |= {"detail": "same equation as another KEGG reaction", "matches": names(twins)}
                places = [comps_of[c] for r in used if (c := self.own_of[r]) is not None and c not in protons]
                row["compartments"] = "; ".join(comp for comp in self.comp_names if all(comp in p for p in places))
            if not row["matches"] and kegg_id:
                entries = self.ref.rxn_xref[f"kegg.reaction:{kegg_id}"]
                related = [j for j in self.own_rxns if kegg_id in annotated[j] or entry_of.get(j) in entries]
                if related:
                    row |= {"detail": "same KEGG id or MetaNetX entry, another equation", "matches": names(related)}
        return rows

    # ------------------------------------------------------------------ #
    # Result
    # ------------------------------------------------------------------ #

    def finish(self, mets: pd.DataFrame, is_removed: Sequence[bool]) -> cobra.Model:
        """Write the result to the model, and the ids of the metabolites to ``mets``."""
        removed = {i for i, r in zip(self.kegg_rxns, is_removed, strict=True) if r}
        kept = [self.rxns[i] for i in self.kegg_rxns if i not in removed]
        used = {row for i, rxn in enumerate(self.rxns) if i not in removed for row in rxn.stoichiometry}
        model = self.model
        n_before = len(model.metabolites)
        genes = {g.id for i in removed for g in self.rxns[i].source.genes}
        kegg_rows = [row for row, k in enumerate(self.kegg_of) if k is not None]
        is_added = [own is not None and (k is not None or row >= self.n_given)
                    for row, (own, k) in enumerate(zip(self.own_of, self.kegg_of, strict=True))]

        model.remove_reactions([self.rxns[i].source for i in removed if not self.rxns[i].is_new])
        model.add_metabolites([met for row, met in enumerate(self.mets)
                               if row >= n_before and (row in used or self.own_of[row] is not None and not is_added[row])])
        new = []
        for rxn in kept:
            if not rxn.is_new:
                continue
            copied = cobra.Reaction(rxn.id, rxn.source.name, rxn.source.subsystem)
            copied.bounds = rxn.source.bounds
            copied.annotation = copy.deepcopy(rxn.source.annotation)
            copied.notes = copy.deepcopy(rxn.source.notes)
            copied.notes.setdefault("origin", self.origin)
            new.append((copied, rxn))
        model.add_reactions([copied for copied, _ in new])
        for copied, rxn in new:
            copied.add_metabolites({self.mets[row]: rxn.stoichiometry[row] for row in sorted(rxn.stoichiometry)})
            set_gene_rule(copied, rxn.source.gpr)
        for rxn in kept:
            if not rxn.is_new:
                change = {met: -coef for met, coef in rxn.source.metabolites.items()}
                for row, coef in rxn.stoichiometry.items():
                    change[self.mets[row]] = change.get(self.mets[row], 0) + coef
                rxn.source.add_metabolites({met: coef for met, coef in change.items() if coef})
        for gene in [g for g in model.genes if g.id in genes and not g.reactions]:
            model.genes.remove(gene)

        self._name_added([row for row, added in enumerate(is_added) if added and row in used])
        for at, row in enumerate(kegg_rows):
            pair = self.kegg[self._kegg_at(row)].pair
            if pair is None:
                continue
            target = self.target[row]
            if (is_added[target] or self.kegg_of[target] is not None) and target not in used:
                target = next(r for r, c in enumerate(self.own_of) if c == pair and not (is_added[r] and r not in used))
            mets.loc[at, "is_added"] = is_added[target]
            mets.loc[at, "model_id"] = self.mets[target].id
        model.remove_metabolites([self.mets[row] for row in kegg_rows if row < n_before and row not in used])
        return model

    def _name_added(self, rows: Sequence[int]) -> None:
        """Ids for the metabolites that were added to a compartment, in the style of the id that the
        compound has in another compartment."""
        added = set(rows)
        for row in rows:
            met = self.mets[row]
            source = self.mets[next(
                r for r, c in enumerate(self.own_of)
                if c == self.own_of[row] and r not in added and self.mets[r] in self.model.metabolites)]
            comp = re.escape(source.compartment or "")
            suffix = re.search(rf"(?<=[_\[(\d]){comp}([\])]?)$", source.id)
            prefix = re.match(r"(.*\D)\d+$", source.id)
            if suffix and source.compartment:
                id = f"{source.id[:suffix.start()]}{met.compartment}{suffix[1]}"
            elif prefix:
                id = generate_new_ids(self.model, "metabolites", prefix[1])[0]
            else:
                id = f"{source.id}_{met.compartment}"
            if id in self.model.metabolites:
                id = generate_new_ids(self.model, "metabolites", f"{id}_")[0]
            met.id = id


def _place(
    comps: Sequence[str],
    names: Mapping[str, str],
    model_names: Mapping[str, str],
    own_comps: set[str],
    default: str,
    given: Mapping[str, str],
) -> tuple[list[str], list[bool]]:
    """The compartment of the model for each KEGG metabolite, and whether its own compartment gives
    it. The others are placed in ``default``."""
    target: dict[str, str] = {}
    missing = []
    used = [comp for comp in names if comp in set(comps)]
    own = [comp for comp in model_names if comp in own_comps]
    for comp in used:
        name = names[comp] or comp
        pairs = [to for key, to in given.items() if key and key in (comp, name)]
        same_name = [c for c in own if c == name or (model_names[c] or c).lower() == name.lower()]
        if pairs:
            target[comp] = pairs[0]
        elif comp == "s" and name.lower() in ("s", "system"):
            continue
        elif comp in own_comps:
            target[comp] = comp
        elif len(same_name) == 1:
            target[comp] = same_name[0]
        else:
            missing.append(comp)
    if missing and len(used) > 1 and "" not in given:
        raise ValueError(
            f"The model has no compartment for {', '.join(map(repr, missing))} of the KEGG reactions. Give the "
            "matching compartments with comp.")
    return [target.get(comp, default) for comp in comps], [comp in target for comp in comps]


def _key(stoichiometry: Mapping[int, float], left_out: set[int]) -> str:
    """Text that is equal for reactions with the same equation, without regard to the direction and
    to the size of the coefficients."""
    rows = sorted(row for row, coef in stoichiometry.items() if abs(coef) > 1e-9 and row not in left_out)
    return ";".join(f"{row}:{stoichiometry[row] / stoichiometry[rows[0]]:.6g}" for row in rows)
