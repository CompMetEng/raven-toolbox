"""Configuration types for the biomass module."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

#: Strategies for computing a component's mass contribution from the
#: stoichiometry of its pseudoreaction. See :func:`sum_biomass`.
#:
#: ``"mw"``                 multiply each substrate coefficient by the
#:                          molecular weight derived from its
#:                          ``formula`` (g/mol), divide by 1000 to get
#:                          g/gDW. Used for carbohydrate, ion and cofactor.
#: ``"mw_minus_2h"``        as ``"mw"`` but with each MW reduced by
#:                          2.016 g/mol (two protons released per
#:                          charged tRNA on protein-pseudoreaction
#:                          substrates).
#: ``"mw_minus_water"``     as ``"mw"`` but with each MW reduced by
#:                          18.015 g/mol (one water released per
#:                          polymerisation step; RNA and DNA).
#: ``"grams"``              substrate coefficients are already in
#:                          g/gDW (for example the lipid-backbone
#:                          pseudoreaction), except those of the metabolites in
#:                          ``BiomassConfig.metabolite_mass``, which are in
#:                          mmol/gDW. No MW comes from a formula.
#:
#: A molar mass in ``BiomassConfig.metabolite_mass`` replaces the one from the formula in the
#: first three strategies; the offset of the strategy is still applied to it.
MassStrategy = Literal["mw", "mw_minus_2h", "mw_minus_water", "grams"]


@dataclass(frozen=True)
class LinkedPseudoreaction:
    """A pseudoreaction that is rescaled together with a biomass component.

    Attributes
    ----------
    pseudoreaction_name
        ``model.reactions[*].name`` of the pseudoreaction.
    metabolite_name
        ``model.metabolites[*].name`` of the metabolite that the pseudoreaction produces. Its
        coefficient is not rescaled.
    """

    pseudoreaction_name: str
    metabolite_name: str


@dataclass(frozen=True)
class BiomassComponent:
    """One component of the biomass equation (protein, carbohydrate, and so on).

    Attributes
    ----------
    name
        Short name of the component. It is also the ``model.metabolites`` name of
        the metabolite that the pseudoreaction produces, which
        :func:`rescale_pseudoreaction` uses to identify the product, unless
        ``metabolite_name`` is given.
    pseudoreaction_name
        ``model.reactions[*].name`` of the pseudoreaction. The reaction is
        looked up by ``name``, not by ``id``, following the yeast-GEM naming
        convention.
    mass_strategy
        How to convert the pseudoreaction's substrates into a mass
        fraction. :data:`MassStrategy` lists the choices and their
        offsets.
    metabolite_name
        Name of the metabolite that the pseudoreaction produces, if it is not ``name`` (for
        example ``"lipid backbone"`` for the component ``"lipid_backbone"``).
    scale_with
        Pseudoreactions (:class:`LinkedPseudoreaction`) that :func:`rescale_pseudoreaction`
        rescales by the same factor as this one but that do not count in the mass fractions,
        such as the lipid chain next to the lipid backbone.
    """

    name: str
    pseudoreaction_name: str
    mass_strategy: MassStrategy = "mw"
    metabolite_name: str | None = None
    scale_with: tuple[LinkedPseudoreaction, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.scale_with, tuple):
            object.__setattr__(self, "scale_with", tuple(self.scale_with))

    @property
    def product_name(self) -> str:
        """Name of the metabolite that the pseudoreaction produces."""
        return self.metabolite_name or self.name


@dataclass(frozen=True)
class BiomassConfig:
    """Container for the per-organism biomass layout.

    Attributes
    ----------
    biomass_rxn
        ``model.reactions[*].id`` of the top-level biomass
        pseudoreaction (the one whose flux is the growth rate).
    proton_met
        ``model.metabolites[*].id`` of the cytosolic H+ metabolite.
        :func:`rescale_pseudoreaction` sets its coefficient so that each
        pseudoreaction is charge-balanced after rescaling. It does not count in the mass
        fractions of :func:`sum_biomass`.
    components
        Ordered tuple of :class:`BiomassComponent` describing every
        non-top-level pseudoreaction that contributes to mass.
    metabolite_mass
        Molar mass (g/mol) by ``model.metabolites[*].id``, for metabolites whose mass the
        formula does not give, such as a lipid class with R groups in its formula (R counts as
        zero mass). :func:`sum_biomass`, and so :func:`scale_biomass`, use the mass here instead of
        the one from the formula. In a component with the ``"grams"`` strategy an entry marks a
        metabolite whose coefficient is in mmol/gDW, such as a sterol among lipid backbones.
        The mapping is copied; every mass must be finite and above zero.
    """

    biomass_rxn: str
    proton_met: str
    components: tuple[BiomassComponent, ...] = field(default_factory=tuple)
    metabolite_mass: Mapping[str, float] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        # Freeze the components into a tuple even if a list was passed.
        if not isinstance(self.components, tuple):
            object.__setattr__(self, "components", tuple(self.components))
        masses = dict(self.metabolite_mass)
        for met_id, mass in masses.items():
            if not (math.isfinite(mass) and mass > 0):
                raise ValueError(
                    f"metabolite_mass of {met_id!r} is {mass!r}; a molar mass must be finite "
                    "and above zero."
                )
        object.__setattr__(self, "metabolite_mass", masses)

    @classmethod
    def from_components(
        cls,
        biomass_rxn: str,
        proton_met: str,
        components: Iterable[BiomassComponent],
        metabolite_mass: Mapping[str, float] | None = None,
    ) -> BiomassConfig:
        """Build a :class:`BiomassConfig` from any iterable of components.

        The result equals the one from calling the class directly."""
        return cls(biomass_rxn=biomass_rxn, proton_met=proton_met,
                   components=tuple(components), metabolite_mass=metabolite_mass or {})

    def get(self, component_name: str) -> BiomassComponent:
        """Return the component with the given name; raise ``KeyError`` if there is none."""
        for c in self.components:
            if c.name == component_name:
                return c
        raise KeyError(f"BiomassConfig has no component named {component_name!r}")
