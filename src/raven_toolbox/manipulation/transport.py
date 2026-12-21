"""Add transport reactions between compartments.

cobra has no transport-reaction function. For each metabolite, the function matches the
species by name across compartments (the source in ``from_compartment`` and the metabolite
with the same name in each target compartment), optionally creates the target metabolite, and
builds a ``-1 from / +1 to`` reaction with a sequential ``tr_0001`` ID. As in RAVEN's
``addTransport``, the subsystem of each reaction names the two compartments:
``Transport between <from> and <to>`` for a reversible reaction and
``Transport from <from> to <to>`` for an irreversible one (the compartment ids are used).
"""
from __future__ import annotations

import warnings
from collections.abc import Iterable

import cobra
from cobra import Metabolite, Reaction

from raven_toolbox.utils.ids import id_sequence
from raven_toolbox.utils.parse import species_name


def _index_by_name(mets: Iterable[Metabolite], compartment: str) -> dict[str, Metabolite]:
    """Index metabolites by name, with a warning when a name is duplicated.

    cobra allows several metabolites with the same name in one compartment. A dict keyed by
    name holds one of them, so the function warns and keeps the first.
    """
    out: dict[str, list[Metabolite]] = {}
    for m in mets:
        out.setdefault(species_name(m), []).append(m)
    chosen: dict[str, Metabolite] = {}
    for name, group in out.items():
        if len(group) > 1:
            warnings.warn(
                f"Multiple metabolites named {name!r} in compartment {compartment!r} "
                f"({[m.id for m in group]}); using {group[0].id!r} for transport.",
                stacklevel=3,
            )
        chosen[name] = group[0]
    return chosen


def add_transport_reactions(
    model: cobra.Model,
    from_compartment: str,
    to_compartments: str | Iterable[str],
    metabolite_names: str | Iterable[str] | None = None,
    *,
    reversible: bool = True,
    only_to_existing: bool = True,
    id_prefix: str = "tr_",
) -> list[Reaction]:
    """Add transport reactions from one compartment to one or more others.

    Parameters
    ----------
    model : cobra.Model
        Model the reactions are added to, in place.
    from_compartment : str
        Source compartment id.
    to_compartments : str or Iterable of str
        Target compartment id(s). ``from_compartment`` among them is skipped with a
        warning.
    metabolite_names : str or Iterable of str or None
        Names of metabolites to transport. Default: every metabolite in
        ``from_compartment``.
    reversible : bool
        If True (default), bounds span the cobra configuration default
        (reversible); otherwise lower bound 0.
    only_to_existing : bool
        If True (default), only transport a metabolite into a target
        compartment where a same-named metabolite already exists. If False,
        create the missing target metabolite (with name, formula, charge and
        annotation of the source) before adding the transport.
    id_prefix : str
        Prefix for the sequential reaction IDs (``tr_0001``, ...). The numbers continue from the
        highest one with this prefix, with the same number of digits.

    Returns
    -------
    list of cobra.Reaction
        The transport reactions added, in creation order.
    """
    # cobra's `model.compartments` only lists compartments that have metabolites;
    # include registered-but-empty ones so transport can target an empty compartment.
    known = set(model.compartments) | set(model._compartments)
    if from_compartment not in known:
        raise ValueError(f"Compartment {from_compartment!r} is not in the model.")
    if isinstance(to_compartments, str):
        to_compartments = [to_compartments]
    else:
        to_compartments = list(to_compartments)
    for comp in to_compartments:
        if comp not in known:
            raise ValueError(f"Compartment {comp!r} is not in the model.")
    if from_compartment in to_compartments:
        warnings.warn(
            f"No transport reactions are added from {from_compartment!r} to itself.", stacklevel=2)
        to_compartments = [comp for comp in to_compartments if comp != from_compartment]

    source = _index_by_name(
        (m for m in model.metabolites if m.compartment == from_compartment),
        from_compartment,
    )
    if metabolite_names is None:
        names = list(source)
    else:
        names = [metabolite_names] if isinstance(metabolite_names, str) else list(metabolite_names)
        missing = [n for n in names if n not in source]
        if missing:
            raise ValueError(
                f"Metabolites not found in compartment {from_compartment!r}: {missing}"
            )

    cfg = cobra.Configuration()
    bounds = (cfg.lower_bound, cfg.upper_bound) if reversible else (0.0, cfg.upper_bound)
    from_name = model.compartments.get(from_compartment) or from_compartment
    rxn_ids = id_sequence((r.id for r in model.reactions), id_prefix)
    met_ids = id_sequence((m.id for m in model.metabolites), "m_")

    new_mets: list[Metabolite] = []
    added: list[Reaction] = []
    pending_coeffs: list[dict[Metabolite, float]] = []
    for to_comp in to_compartments:
        to_name = model.compartments.get(to_comp) or to_comp
        targets = _index_by_name(
            (m for m in model.metabolites if m.compartment == to_comp),
            to_comp,
        )
        for name in names:
            src = source[name]
            dst = targets.get(name)
            if dst is None:
                if only_to_existing:
                    continue
                dst = Metabolite(
                    next(met_ids),
                    name=name,
                    compartment=to_comp,
                    formula=src.formula,
                    charge=src.charge,
                )
                dst.annotation = dict(src.annotation)
                new_mets.append(dst)
                targets[name] = dst

            rxn = Reaction(next(rxn_ids))
            rxn.name = f"{name} transport, {from_name}-{to_name}"
            rxn.bounds = bounds
            rxn.subsystem = (
                f"Transport between {from_compartment} and {to_comp}"
                if reversible
                else f"Transport from {from_compartment} to {to_comp}"
            )
            added.append(rxn)
            pending_coeffs.append({src: -1, dst: 1})

    model.add_metabolites(new_mets)
    model.add_reactions(added)  # one batch — per-reaction adds are super-linear at scale
    for rxn, coeffs in zip(added, pending_coeffs, strict=True):
        rxn.add_metabolites(coeffs)

    return added
