"""Template handling shared by the gap-filling algorithms."""
from __future__ import annotations

from collections.abc import Iterable

import cobra

from raven_toolbox.manipulation.transfer import add_reactions_from_model


def as_models(templates: cobra.Model | Iterable[cobra.Model]) -> list[cobra.Model]:
    """One template model or several, as a list."""
    return [templates] if isinstance(templates, cobra.Model) else list(templates)


def unique_templates(
    model: cobra.Model,
    templates: list[cobra.Model],
    renames: dict[str, str] | None = None,
) -> list[cobra.Model]:
    """Copies of ``templates`` whose reaction ids are unique against ``model`` and each other.

    A colliding id becomes ``<id>_<template id>``, then ``<id>_<template id>_2``, ... as in
    RAVEN's ``mergeModels``. When ``renames`` is given, it receives ``new id -> original id``
    for every renamed reaction.
    """
    taken = {r.id for r in model.reactions}
    out: list[cobra.Model] = []
    for t in templates:
        copy = t.copy()
        own = {r.id for r in copy.reactions}
        for rxn in list(copy.reactions):
            if rxn.id not in taken:
                continue
            new_id = f"{rxn.id}_{t.id}"
            suffix = 2
            while new_id in taken or new_id in own:
                new_id = f"{rxn.id}_{t.id}_{suffix}"
                suffix += 1
            if renames is not None:
                renames[new_id] = rxn.id
            own.discard(rxn.id)
            own.add(new_id)
            rxn.id = new_id
        taken |= own
        out.append(copy)
    return out


def add_from_templates(
    model: cobra.Model,
    templates: list[cobra.Model],
    reactions: Iterable[str] | None = None,
    *,
    note: str | None = None,
) -> tuple[cobra.Model, list[str]]:
    """A copy of ``model`` with reactions of the templates, and the ids of these reactions.

    ``reactions`` gives the ids to add; the default is every template reaction. The templates come
    from :func:`unique_templates`. Metabolites are matched by ``name[compartment]``, genes are
    not copied.
    """
    wanted = None if reactions is None else set(reactions)
    out = model.copy()
    added: list[str] = []
    for template in templates:
        ids = [r.id for r in template.reactions if wanted is None or r.id in wanted]
        if ids:
            added += [r.id for r in add_reactions_from_model(out, template, ids, genes=False, note=note)]
    return out, added
