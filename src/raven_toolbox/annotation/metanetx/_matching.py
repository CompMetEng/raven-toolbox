"""Comparison of the reactions of a model with those of MNXref."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from raven_toolbox.annotation.metanetx._collect import Compound, ReactionInput
from raven_toolbox.annotation.metanetx.mnxref import MNXref

_MAX_PARTICIPANTS = 25


@dataclass
class Net:
    """The net participants of a reaction: ``core`` as (compound, compartment, coefficient),
    ``comps`` with its compartments, and the coefficients of H+ and water per compartment."""

    id: str
    core: list[tuple[int, str, float]]
    comps: list[str]
    proton: dict[str, float]
    water: dict[str, float]
    is_compared: bool
    is_transport: bool

    @property
    def compounds(self) -> list[int]:
        return sorted({c for c, _, _ in self.core})


def reaction_nets(
    rxns: Sequence[ReactionInput], compounds: Sequence[Compound], compartments: Sequence[str]
) -> list[Net]:
    is_proton = [compound.is_proton() for compound in compounds]
    is_water = [compound.is_water() for compound in compounds]
    order = {comp: i for i, comp in enumerate(compartments)}
    nets = []
    for rxn in rxns:
        total: dict[tuple[int, str], float] = {}
        proton: dict[str, float] = {}
        water: dict[str, float] = {}
        for c, comp, coef in rxn.participants:
            if is_proton[c]:
                proton[comp] = proton.get(comp, 0) + coef
            elif is_water[c]:
                water[comp] = water.get(comp, 0) + coef
            else:
                total[c, comp] = total.get((c, comp), 0) + coef
        proton = {comp: coef for comp, coef in proton.items() if abs(coef) > 1e-9}
        water = {comp: coef for comp, coef in water.items() if abs(coef) > 1e-9}
        core = [(c, comp, coef) for (c, comp), coef in total.items() if abs(coef) > 1e-9]
        core.sort(key=lambda row: (row[0], order.get(row[1], -1)))  # "" for a missing compartment
        nets.append(Net(
            rxn.id, core, sorted({comp for _, comp, _ in core}, key=lambda comp: order.get(comp, -1)), proton, water,
            is_compared=not rxn.skipped and len(core) + len(proton) + len(water) <= _MAX_PARTICIPANTS,
            is_transport=len({comp for _, comp, _ in core} | set(proton) | set(water)) > 1,
        ))
    return nets


def candidate_pairs(
    nets: Sequence[Net], candidates: Sequence[Sequence[int]], ref: MNXref
) -> tuple[list[list[int]], list[bool]]:
    """Per reaction the MNXref reactions with as many participants in which every compound has a
    candidate, and whether a compound has no candidate at all."""
    none = np.zeros(0, dtype=np.int64)
    rxns_of = [
        np.unique(np.concatenate([ref.rxns_of_chem[e] for e in entries])) if entries else none
        for entries in candidates
    ]
    pairs: list[list[int]] = []
    lacks_candidate = []
    for net in nets:
        used = net.compounds if net.is_compared else []
        lacks_candidate.append(any(not candidates[c] for c in used))
        if not used or lacks_candidate[-1]:
            pairs.append([])
            continue
        lists = sorted((rxns_of[c] for c in used), key=len)
        found = lists[0][ref.rxn_n_met[lists[0]] == len(net.core)]
        for other in lists[1:]:
            found = found[np.isin(found, other, assume_unique=True)] if len(found) else found
        pairs.append(found.tolist())
    return pairs, lacks_candidate


def compare(
    net: Net, r: int, candidates: Mapping[int, Sequence[int]] | Sequence[Sequence[int]], ref: MNXref
) -> tuple[int, dict[int, int]]:
    """Match a reaction of a model with reaction ``r`` of MNXref.

    The reactions match if each participant of the one can be assigned to another participant of the
    other, with the same compartments and the same ratio of the coefficients. The direction is free.
    ``candidates`` has per compound the entries that it can be assigned to, best first.

    Returns the level (0 no match, 1 exact, 2 H+ differs, 3 water differs; in transport H+ and water
    are compared per compartment) and the entry of each compound.
    """
    participants = ref.participants(r)
    comps = net.comps
    mnx_comps = sorted({comp for _, comp, _ in participants})
    n = len(net.core)
    if n == 0 or n != len(participants) or len(comps) != len(mnx_comps) or len(comps) > 2:
        return 0, {}
    present = {met for met, _, _ in participants}
    options = {c: [e for e in candidates[c] if e in present] for c, _, _ in net.core}
    if not all(options.values()):
        return 0, {}
    # The compounds with the fewest entries in this reaction are assigned first, so that the match
    # does not depend on the order of the metabolites
    core = sorted(net.core, key=lambda row: len(options[row[0]]))
    level, assigned = 0, {}
    for order in ([mnx_comps, mnx_comps[::-1]] if len(comps) == 2 else [mnx_comps]):
        target = dict(zip(comps, order, strict=True))
        for direction in (1, -1):
            entries, ratio = _assign(core, target, direction, options, participants)
            if entries is None:
                continue
            factor = ratio * direction
            found = 1
            if _differs(net.proton, ref.rxn_proton[r], target, factor):
                found = 2
            if _differs(net.water, ref.rxn_water[r], target, factor):
                found = 3
            if level == 0 or found < level:
                level, assigned = found, entries
            if level == 1:
                return level, assigned
    return level, assigned


def _assign(
    core: list[tuple[int, str, float]],
    target: dict[str, int],
    direction: int,
    options: dict[int, list[int]],
    participants: list[tuple[int, int, float]],
) -> tuple[dict[int, int] | None, float]:
    entries: dict[int, int] = {}
    free = {(met, comp): coef for met, comp, coef in participants}
    ratio: float | None = None
    for c, comp, coef in core:
        for e in [entries[c]] if c in entries else options[c]:
            mnx_coef = free.get((e, target[comp]))
            if mnx_coef is None:
                continue
            value = mnx_coef * direction / coef
            if value > 0 and (ratio is None or abs(value - ratio) < 1e-6):
                entries[c], ratio = e, value
                del free[e, target[comp]]
                break
        else:
            return None, 0
    assert ratio is not None
    return entries, ratio


def _differs(model: dict[str, float], mnx: np.ndarray, target: dict[str, int], factor: float) -> bool:
    """Compare H+ or water: per compartment in transport, otherwise in total."""
    if len(target) == 1:
        return bool(abs(sum(model.values()) * factor - mnx.sum()) > 1e-6)
    total = [-mnx[0], -mnx[1], 0.0]
    for comp, coef in model.items():
        total[target.get(comp, 2)] += coef * factor
    return any(abs(value) > 1e-6 for value in total)


@dataclass
class Matches:
    """Per reaction the matching MNXref reactions and their level (None if a compound has no
    candidate), and ``votes``, per compound the entries that the matches assign: each reaction has a
    total weight of 1."""

    match: list[list[int]]
    level: list[int | None]
    votes: list[dict[int, float]]


def match_all(
    nets: Sequence[Net],
    pairs: Sequence[Sequence[int]],
    lacks_candidate: Sequence[bool],
    candidates: Sequence[Sequence[int]],
    ref: MNXref,
) -> Matches:
    """Compare all pairs and keep the best ones per reaction."""
    result = Matches([], [], [{} for _ in candidates])
    for net, options, lacks in zip(nets, pairs, lacks_candidate, strict=True):
        found = [(r, *compare(net, r, candidates, ref)) for r in options]
        best = min((level for _, level, _ in found if level), default=0)
        kept = [(r, assigned) for r, level, assigned in found if best and level == best]
        result.match.append([r for r, _ in kept])
        result.level.append(None if lacks else best)
        for _, assigned in kept:
            for c, e in assigned.items():
                result.votes[c][e] = result.votes[c].get(e, 0) + 1 / len(kept)
    # rounded, so that ties do not depend on the order of the sum
    result.votes = [{e: round(v, 9) for e, v in votes.items()} for votes in result.votes]
    return result
