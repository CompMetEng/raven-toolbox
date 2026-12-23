"""Convert genome-scale models between the pooled and the SLIME lipid formulation.

In a pooled model each lipid class is one metabolite with generic acyl chains (``R``). In a
SLIME model each class has one metabolite per chain combination, and pseudoreactions
for the backbone and the chains merge them into the lipid biomass.

:func:`slimer` builds a SLIME model from a pooled model and a :class:`LipidConfig`, which is
read from the ``lipids:`` section of a ``config.yml`` and the tables beside it.
:func:`chain_balance` compares the chains that the chain abundances supply with those the class abundances need, and :func:`slimer` warns when they differ; :func:`balance_chain_abundance` scales the chain abundances of a condition to the chains the classes need. :func:`set_lipid_composition` sets the lipid composition of the pooled model from the
measured class and chain abundances of one condition. :func:`unslimer` converts a SLIME
model into a pooled model and writes the config; :func:`validate_config` checks a config
against a pooled model. The names that ``unslimer`` reads in the SLIME model are an
:class:`UnslimerProfile`.

.. code-block:: python

    config = read_config("config.yml")
    set_lipid_composition(pooled, config, "REF")
    slime = slimer(pooled, config, "REF")
"""
from raven_toolbox.lipids.collapse import UnslimerError, unslimer
from raven_toolbox.lipids.composition import (
    CompositionError,
    balance_chain_abundance,
    chain_balance,
    set_lipid_composition,
)
from raven_toolbox.lipids.config import LipidConfig, read_config, write_config
from raven_toolbox.lipids.expand import AmbiguousExpansion, SlimerError, slimer
from raven_toolbox.lipids.profile import UnslimerProfile, read_profile, write_profile
from raven_toolbox.lipids.validate import validate_config

__all__ = [
    "AmbiguousExpansion",
    "CompositionError",
    "LipidConfig",
    "SlimerError",
    "UnslimerError",
    "UnslimerProfile",
    "balance_chain_abundance",
    "chain_balance",
    "read_config",
    "read_profile",
    "set_lipid_composition",
    "slimer",
    "unslimer",
    "validate_config",
    "write_config",
    "write_profile",
]
