"""Choice of the MNXref entries of the compounds and reactions of a model.

Names, database identifiers and structures propose entries for each compound. The reactions are then
compared with those of MNXref over all proposed entries, and the matches count as evidence for the
compounds.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from raven_toolbox.annotation.metanetx._collect import Compound, ReactionInput
from raven_toolbox.annotation.metanetx._matching import (
    Matches,
    Net,
    candidate_pairs,
    compare,
    match_all,
    reaction_nets,
)
from raven_toolbox.annotation.metanetx.mnxref import MNXref, loose_name

# The kinds of evidence: seven databases, the structure, the name and a name that differs in signs
_WEIGHTS = {"chebi": 2, "kegg": 2, "bigg": 2, "hmdb": 1.5, "lipidmaps": 2, "metacyc": 2, "seed": 1.5,
            "structure": 3, "name": 2, "similar name": 1}
DATABASES = tuple(_WEIGHTS)[:7]
_DIRECTIONS = ("name", "structure", "database ids", "reactions", "enzyme", "pathway")


@dataclass
class ReactionResult:
    """The matches of one reaction: ``level`` is 0 for none, 1 exact, 2 H+ differs, 3 water differs
    and None if a metabolite has no candidate."""

    match: list[int]
    level: int | None
    is_compared: bool
    is_transport: bool
    is_written: bool = False
    is_decided: bool = False


@dataclass
class CompoundResult:
    """The best entry of one compound (None if there is none) and whether the evidence is
    sufficient to write it. ``evidence`` has the entries that each kind proposes, ``candidates`` the
    entries in order of their score and ``votes`` the matched reactions per entry."""

    entry: int | None = None
    is_written: bool = False
    reason: str = "no candidate"
    candidates: list[int] = field(default_factory=list)
    evidence: dict[str, set[int]] = field(default_factory=dict)
    votes: dict[int, float] = field(default_factory=dict)


@dataclass
class Result:
    compounds: list[CompoundResult]
    reactions: list[ReactionResult]
    nets: list[Net]


@dataclass
class _Row:
    """One entry of one compound, with its score."""

    entry: int
    score: float
    agrees: int


class _Checks:
    """Comparison of formulas and charges of the compounds with those of the entries."""

    def __init__(self, compounds: Sequence[Compound], ref: MNXref):
        self._ref = ref
        self._keys = [c.formula_keys() for c in compounds]
        self._h_minus_charge = [c.h_minus_charge() for c in compounds]

    def formula(self, c: int, entry: int) -> int:
        """1 if the formulas agree without hydrogen, -1 if they differ, 0 if one of them is missing
        or cannot be compared."""
        key = self._ref.formula_keys[entry][0]
        if not key or not self._keys[c]:
            return 0
        return 1 if key in self._keys[c] else -1

    def hydrogen(self, c: int, entry: int) -> int:
        """The same for hydrogen minus charge: protonation keeps it, reduction changes it."""
        value = self._ref.h_minus_charge[entry]
        if value is None or not self._h_minus_charge[c]:
            return 0
        return 1 if value in self._h_minus_charge[c] else -1


def decide(
    compounds: Sequence[Compound],
    rxns: Sequence[ReactionInput],
    compartments: Sequence[str],
    ref: MNXref,
    *,
    use_directions: bool,
) -> Result:
    """Choose the entries. With ``use_directions``, compounds on which three directions of evidence
    agree are written too, otherwise they are proposed only."""
    checks = _Checks(compounds, ref)
    results = [CompoundResult(evidence=_propose(compound, ref)) for compound in compounds]
    rows = [_score(c, compounds[c], results[c], checks, ref) for c in range(len(compounds))]

    # Compare the reactions twice; the first round orders the candidates
    nets = reaction_nets(rxns, compounds, compartments)
    scores: list[dict[int, float]] = []
    for compound, ranked in zip(compounds, rows, strict=True):
        if compound.is_decided:
            scores.append({} if compound.fixed is None else {compound.fixed: 0})
            continue
        used = [row for row in ranked if row.agrees >= 0][:40]
        scores.append({row.entry: row.score for row in used if row.score >= used[0].score - 3})
        scores[-1] = dict(list(scores[-1].items())[:8])
    candidates = [list(score) for score in scores]
    pairs, lacks_candidate = candidate_pairs(nets, candidates, ref)
    matches = match_all(nets, pairs, lacks_candidate, candidates, ref)
    ordered = [
        sorted(score, key=lambda e, s=score, v=votes: -(s[e] + min(v.get(e, 0), 4)))  # type: ignore[misc]
        for score, votes in zip(scores, matches.votes, strict=True)
    ]
    matches = match_all(nets, pairs, lacks_candidate, ordered, ref)

    is_special = [compound.is_proton() or compound.is_water() for compound in compounds]
    is_tie = [False] * len(compounds)
    for c, (compound, result) in enumerate(zip(compounds, results, strict=True)):
        result.candidates = ordered[c]
        result.votes = matches.votes[c]
        if compound.is_proton():
            result.entry, result.is_written, result.reason = ref.chem_index["MNXM1"], True, "H+"
        elif compound.is_water():
            result.entry, result.is_written, result.reason = ref.chem_index["WATER"], True, "water"
        elif compound.is_decided:
            result.entry, result.is_written, result.reason = compound.fixed, not compound.has_none, "decision"
        elif rows[c]:
            is_tie[c] = _decide_compound(c, result, rows[c], checks)
    _guard(compounds, results, is_special, checks, ref)

    # Use all directions of evidence for the compounds that are left. Names and formulas that
    # contradict the entry, and ties, still need a decision
    is_tie = [tie and result.is_written for tie, result in zip(is_tie, results, strict=True)]
    proposed = _Directions(compounds, results, is_special, rxns, nets, matches, checks, ref).propose(
        [c for c, result in enumerate(results) if result.entry is not None and not result.is_written])
    for c, (entry, evidence) in proposed.items():
        result = results[c]
        if result.reason not in (
                "several entries fit", "name belongs to another entry", "hydrogen and charge differ"):
            result.entry, result.is_written = entry, use_directions
            result.reason = f"three directions: {evidence}"
    for c, (compound, result) in enumerate(zip(compounds, results, strict=True)):
        if is_tie[c]:
            result.is_written, result.reason = False, "several entries fit"
        if (result.is_written and result.entry is not None and not is_special[c] and not compound.is_decided
                and _labels_clash(compound.name, ref.chem_name[result.entry])):
            result.is_written, result.reason = False, "stereo labels differ"
    return Result(results, _reaction_results(matches, nets, results, ref), nets)


def _propose(compound: Compound, ref: MNXref) -> dict[str, set[int]]:
    """The entries that each kind of evidence proposes for a compound."""
    evidence: dict[str, set[int]] = {
        database: {e for xref in compound.xrefs if xref.startswith(database) for e in ref.chem_xref[xref]}
        for database in DATABASES}
    # the same stereochemistry if possible, otherwise the same skeleton. A structure without
    # stereochemistry supports every form
    skeleton = {e for key in compound.inchikeys for e in ref.skeletons[key[:14]]}
    full = {key[:25] for key in compound.inchikeys if "-UHFFFAOYSA" not in key}
    evidence["structure"] = {e for e in skeleton if ref.chem_inchikey[e][:25] in full} or skeleton
    name = compound.name.lower()
    evidence["name"] = set(ref.names[name])
    loose = loose_name(name)
    evidence["similar name"] = set(ref.loose_names[loose]) if loose and not evidence["name"] else set()
    return evidence


def _score(c: int, compound: Compound, result: CompoundResult, checks: _Checks, ref: MNXref) -> list[_Row]:
    """The proposed entries that are not rejected, best first."""
    score: dict[int, float] = {}
    for kind, weight in _WEIGHTS.items():
        entries = result.evidence[kind]
        for e in entries:
            score[e] = score.get(e, 0) + weight / len(entries)
    rows = []
    for e, s in score.items():
        agrees = checks.formula(c, e)
        s += 1 if agrees > 0 else -3 if agrees < 0 else 0
        if s > 0 and e not in compound.rejected:
            rows.append(_Row(e, s + 0.75 * bool(ref.chem_in_rxn[e]), agrees))
    return sorted(rows, key=lambda row: (-row.score, row.entry))


def _decide_compound(c: int, result: CompoundResult, rows: list[_Row], checks: _Checks) -> bool:
    """Decide on the entry of one compound. Returns whether several entries fit and the one that
    the reactions favour is used as context for the other compounds."""
    best = rows[0]
    is_unique = len(rows) == 1 or rows[0].score - rows[1].score >= 0.5
    lead = _leading_entry(result.votes)
    result.entry = best.entry
    if is_unique and best.agrees > 0:
        # the databases copy ids from each other, so they are one kind of evidence
        n_kinds = sum(best.entry in result.evidence[kind] for kind in ("structure", "name", "similar name"))
        n_kinds += any(best.entry in result.evidence[database] for database in DATABASES)
        if lead is not None and lead != best.entry:
            result.reason = "reactions point to another entry"
        elif n_kinds >= 2:
            result.is_written, result.reason = True, "several kinds of evidence"
        elif lead == best.entry:
            result.is_written, result.reason = True, "one kind of evidence and a reaction"
        else:
            result.reason = "one kind of evidence only"
    elif is_unique and best.agrees < 0:
        result.reason = "formula differs"
    elif is_unique:
        result.reason = "formula cannot be compared"
        if lead == best.entry:
            result.reason += ", a reaction agrees"
    else:
        result.reason = "several entries fit"
        if lead is not None and checks.formula(c, lead) > 0:
            result.entry, result.is_written = lead, True
            return True
    return False


def _leading_entry(votes: dict[int, float]) -> int | None:
    """The entry with at least twice the votes of any other."""
    ranked = sorted(votes, key=lambda e: -votes[e])
    if ranked and (len(ranked) == 1 or votes[ranked[0]] >= 2 * votes[ranked[1]]):
        return ranked[0]
    return None


def _guard(
    compounds: Sequence[Compound],
    results: Sequence[CompoundResult],
    is_special: Sequence[bool],
    checks: _Checks,
    ref: MNXref,
) -> None:
    """Withdraw entries that the hydrogen, the name or another compound contradicts."""
    kegg_ids: dict[int, set[str]] = {}
    for key, entries in ref.chem_xref.with_prefix("kegg.compound:"):
        for e in entries:
            kegg_ids.setdefault(e, set()).add(key)
    for c, (compound, result) in enumerate(zip(compounds, results, strict=True)):
        if not result.is_written or is_special[c] or compound.is_decided:
            continue
        assert result.entry is not None
        named = result.evidence["name"]
        reason = None
        if checks.hydrogen(c, result.entry) < 0:
            reason = "hydrogen and charge differ"
        elif named and result.entry not in named or _is_main_name_of_other(
                compound.name, result.entry, named - compound.rejected, kegg_ids, ref):
            reason = "name belongs to another entry"
        elif not ref.chem_in_rxn[result.entry]:
            reason = "entry is in no reaction"
        if reason:
            result.is_written, result.reason = False, reason
    count = Counter(r.entry for r, special in zip(results, is_special, strict=True) if r.is_written and not special)
    for compound, result, special in zip(compounds, results, is_special, strict=True):
        if result.is_written and not special and not compound.is_decided and count[result.entry] > 1:
            result.is_written, result.reason = False, "two compounds have this entry"


def _is_main_name_of_other(
    name: str, entry: int, others: Iterable[int], kegg_ids: dict[int, set[str]], ref: MNXref
) -> bool:
    """Whether the name is the main name of one of the others with another structure.

    Synonyms and identifiers can be given to the wrong one of two compounds. Only entries with KEGG
    ids of their own count, as MNXref also has several entries for one compound, for example its
    ring and its open form.
    """
    name = name.lower()
    if ref.chem_name[entry].lower() == name:
        return False
    others = [e for e in others if e != entry and ref.chem_name[e].lower() == name and ref.chem_in_rxn[e]]
    skeletons = [ref.skeleton(e) for e in others]
    own = kegg_ids.get(entry, set())
    if not others or not all(skeletons) or ref.skeleton(entry) in ("", *skeletons) or not own:
        return False
    return any(kegg_ids.get(e) and not kegg_ids[e] & own for e in others)


class _Directions:
    """Entries on which three directions of evidence agree, one of them the name, while none points
    to another entry."""

    def __init__(
        self,
        compounds: Sequence[Compound],
        results: Sequence[CompoundResult],
        is_special: Sequence[bool],
        rxns: Sequence[ReactionInput],
        nets: Sequence[Net],
        matches: Matches,
        checks: _Checks,
        ref: MNXref,
    ):
        self.compounds, self.results = compounds, results
        self.rxns, self.nets, self.checks, self.ref = rxns, nets, checks, ref
        self.entries = [result.entry for result in results]
        self.is_known = [r.is_written and not s for r, s in zip(results, is_special, strict=True)]
        self.taken = {e for e, known in zip(self.entries, self.is_known, strict=True) if known}
        # the most common entries say little as reaction partners; transport counts twice
        degree = np.bincount(ref.rxn_met, minlength=len(ref.chem_id))
        self.common = set(np.argsort(-degree, kind="stable")[:40].tolist())
        self.pathways: list[frozenset[str]] = [
            ref.rxn_pathway[match[0]] if len(match) == 1 else frozenset() for match in matches.match]
        self.members: dict[str, set[int]] = {}
        for r, rxn in enumerate(rxns):
            for subsystem in rxn.subsystems:
                self.members.setdefault(subsystem, set()).add(r)
        self.rxns_of: list[list[int]] = [[] for _ in compounds]
        for r, net in enumerate(nets):
            for c in net.compounds if net.is_compared else ():
                self.rxns_of[c].append(r)

    def propose(self, open_compounds: Sequence[int]) -> dict[int, tuple[int, str]]:
        found = {}
        for c in open_compounds:
            if proposal := self._weigh(c):
                found[c] = proposal
        # two compounds cannot have one entry
        count = Counter(entry for entry, _ in found.values())
        return {c: proposal for c, proposal in found.items() if count[proposal[0]] == 1}

    def _options(self, c: int) -> tuple[list[int], dict[int, tuple[bool, bool, bool]]]:
        """The free entries that fit the compound, and whether its name, its structure and its
        database identifiers propose them."""
        evidence = self.results[c].evidence
        named = evidence["name"] | evidence["similar name"]
        by_database = set().union(*(evidence[database] for database in DATABASES))
        options = [
            e for e in sorted(named | evidence["structure"] | by_database)
            if self.checks.formula(c, e) >= 0 and self.checks.hydrogen(c, e) >= 0
            and (not evidence["name"] or e in evidence["name"])
            and e not in self.compounds[c].rejected and e not in self.taken
        ]
        return options, {e: (e in named, e in evidence["structure"], e in by_database) for e in options}

    def _weigh(self, c: int) -> tuple[int, str] | None:
        options, own = self._options(c)
        used_in = self.rxns_of[c][:60]
        if not options or not used_in:
            return None
        ref = self.ref
        mnx_rxns = {e: set(ref.rxns_of_chem[e].tolist()) for e in options}
        partners = {e: {met for r in mnx_rxns[e] for met, _, _ in ref.participants(r)} - self.common for e in options}
        enzymes = {e: {n for r in mnx_rxns[e] for n in ref.rxn_ec[r]} for e in options}
        pathways = {e: {p for r in mnx_rxns[e] for p in ref.rxn_pathway[r]} for e in options}
        by_equation = dict.fromkeys(options, 0.0)
        by_partner = dict.fromkeys(options, 0.0)
        by_enzyme = dict.fromkeys(options, 0.0)
        by_pathway = dict.fromkeys(options, 0.0)
        for r in used_in:
            others = [o for o in self.nets[r].compounds if o != c]
            known = [self.entries[o] for o in others if self.is_known[o]]
            if len(known) == len(others):
                found = self._fits_equation(c, r, options, mnx_rxns)
                for e in found:
                    by_equation[e] += 1 / len(found)
            informative = [e for e in known if e not in self.common]
            ec = self.rxns[r].ec
            for e in options:
                if informative:
                    by_partner[e] += sum(k in partners[e] for k in informative) / len(informative)
                by_enzyme[e] += any(n in enzymes[e] for n in ec)
            for subsystem in dict.fromkeys(self.rxns[r].subsystems):
                members = [m for m in self.members[subsystem] if self.pathways[m] and m not in used_in]
                if len(members) >= 3:
                    share = Counter(p for m in members for p in self.pathways[m])
                    for e in options:
                        value = max((share[p] / len(members) for p in pathways[e]), default=0)
                        by_pathway[e] += value if value >= 0.2 else 0
        # one vote for reactions (equation and partners), enzyme and pathway
        choices = [_pick(by_equation), _pick(by_partner), _pick(by_enzyme), _pick(by_pathway)]
        decided = {e for e in choices if e is not None}
        if len(decided) != 1:
            return None
        entry = decided.pop()
        agree = [*own[entry], entry in choices[:2], choices[2] == entry, choices[3] == entry]
        if (agree[0] and sum(agree) >= 3 and ref.chem_in_rxn[entry]
                and all(sum(kinds) <= sum(own[entry]) for kinds in own.values())):
            return entry, ", ".join(d for d, a in zip(_DIRECTIONS, agree, strict=True) if a)
        return None

    def _fits_equation(self, c: int, r: int, options: list[int], mnx_rxns: dict[int, set[int]]) -> set[int]:
        """The options with which MNXref has the reaction, all other compounds of which are
        known."""
        net = self.nets[r]
        candidates = {o: [self.entries[o]] for o in net.compounds}
        candidates[c] = options  # type: ignore[assignment]
        found = set()
        for hit in sorted(set().union(*mnx_rxns.values())):
            if self.ref.rxn_n_met[hit] == len(net.core):
                level, assigned = compare(net, hit, candidates, self.ref)  # type: ignore[arg-type]
                if level:
                    found.add(assigned[c])
        return found


def _pick(votes: dict[int, float]) -> int | None:
    """The option that leads by a quarter."""
    ranked = sorted(votes, key=lambda e: -votes[e])
    if votes[ranked[0]] <= 0:
        return None
    if len(ranked) > 1 and votes[ranked[1]] > 0 and votes[ranked[0]] < 1.25 * votes[ranked[1]]:
        return None
    return ranked[0]


def _labels_clash(name: str, other: str) -> bool:
    """Whether two names have as many R/S or D/L labels, but not the same ones."""
    for pattern in (r"(?<![A-Za-z])\d*['a-z]?([RS])(?=[,)\]])", r"(?<![A-Za-z])([DL])-"):
        labels, other_labels = sorted(re.findall(pattern, name)), sorted(re.findall(pattern, other))
        if len(labels) == len(other_labels) and labels != other_labels:
            return True
    return False


def _reaction_results(
    matches: Matches, nets: Sequence[Net], results: Sequence[CompoundResult], ref: MNXref
) -> list[ReactionResult]:
    """A reaction is written if one MNXref reaction matches it, H+ differs at most in a conversion,
    and all its compounds are written with the matched entries."""
    found = []
    for net, match, level in zip(nets, matches.match, matches.level, strict=True):
        reaction = ReactionResult(match, level, net.is_compared, net.is_transport)
        if len(match) == 1 and (level == 1 or (level == 2 and not net.is_transport)):
            present = {met for met, _, _ in ref.participants(match[0])}
            reaction.is_written = all(
                results[c].is_written and results[c].entry in present for c in net.compounds)
        found.append(reaction)
    return found
