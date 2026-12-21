"""Small parsing helpers shared across raven_toolbox."""
from __future__ import annotations

import re
from collections.abc import Iterable

import cobra

# A metabolite written as ``name[comp]``. The name is greedy so that, for a
# pathological name that itself contains brackets, the *last* ``[...]`` is taken
# as the compartment (matching RAVEN getIndexes' ``max(strfind('['))`` rule).
_NAME_COMP_RE = re.compile(r"^(?P<name>.+)\[(?P<comp>[^\[\]]+)\]$")


def parse_name_comp(token: str) -> tuple[str, str | None]:
    """Split a ``name[comp]`` token into ``(name, compartment)``.

    This covers the part of the ``metcomps`` mode of RAVEN ``getIndexes`` and of ``addRxns``
    eqnType 3 that cobra lacks: reading a metabolite written as its name plus a compartment
    in square brackets, for example ``"ATP[c]"``.

    Returns ``(name, None)`` when there is no trailing ``[...]``.

    Examples
    --------
    >>> parse_name_comp("ATP[c]")
    ('ATP', 'c')
    >>> parse_name_comp("ATP")
    ('ATP', None)
    >>> parse_name_comp("weird[name][m]")
    ('weird[name]', 'm')
    """
    match = _NAME_COMP_RE.match(token.strip())
    if match:
        return match.group("name").strip(), match.group("comp").strip()
    return token.strip(), None


def as_ids(values: str | Iterable[str] | None) -> set[str]:
    """The given ids as a set; a single string is one id, and ``None`` gives an empty set."""
    if values is None:
        return set()
    return {values} if isinstance(values, str) else set(values)


def base_id(met: cobra.Metabolite) -> str:
    """The metabolite id without a trailing ``_<compartment>`` of its own compartment."""
    if met.compartment and met.id.endswith(f"_{met.compartment}"):
        return met.id[: -(len(met.compartment) + 1)]
    return met.id


def species_name(met: cobra.Metabolite) -> str:
    """What the copies of a metabolite in several compartments share: the name, or the
    :func:`base_id` of a metabolite without a name."""
    return met.name or base_id(met)


def name_compartment(met: cobra.Metabolite) -> tuple[str, str | None]:
    """The ``name[comp]`` of a metabolite as a tuple; the id replaces an empty name, so that
    metabolites without a name stay distinct."""
    return met.name or met.id, met.compartment


def name_compartment_index(
    model: cobra.Model,
) -> dict[tuple[str, str | None], cobra.Metabolite]:
    """Map the :func:`name_compartment` of each metabolite to the metabolite, the first one when
    several share it, as in RAVEN's ``ismember`` on ``name[comp]``."""
    index: dict[tuple[str, str | None], cobra.Metabolite] = {}
    for met in model.metabolites:
        index.setdefault(name_compartment(met), met)
    return index


def subsystem_to_str(value) -> str:
    """Convert a reaction ``subsystem`` to a ``str``.

    cobra defines ``Reaction.subsystem`` as a string. RAVEN, MATLAB and YAML input can supply
    a list or tuple of subsystem names, since a reaction can belong to several. A list or
    tuple becomes one string of its non-blank parts joined by ``;``. ``None`` gives ``""``;
    any other value is converted with ``str``. The modules that render or compare subsystems
    call this function, so they handle subsystems identically.

    Examples
    --------
    >>> subsystem_to_str("glycolysis")
    'glycolysis'
    >>> subsystem_to_str(["glycolysis", "TCA cycle"])
    'glycolysis;TCA cycle'
    >>> subsystem_to_str(None)
    ''
    """
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ";".join(str(s) for s in value if str(s).strip())
    return str(value)


def eccodes_to_list(value) -> list[str]:
    """Normalise a RAVEN ``eccodes`` value to a list of trimmed code strings.

    Accepts a ``;``-joined string (RAVEN MATLAB's ``getECstring`` form) or an
    already-split list; drops empty tokens.
    """
    if value is None:
        return []
    items = value if isinstance(value, list) else str(value).split(";")
    return [str(s).strip() for s in items if str(s).strip()]
