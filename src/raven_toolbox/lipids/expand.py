"""Build a SLIME model from a pooled model and the lipid config.

The model is changed in place. Usage::

    python -m raven_toolbox.lipids.expand <pooled model.yml> <SLIME model.yml> <config.yml> [--condition REF] [--first-match]

Steps (see ``docs/slimer-v2-design.md``, section "Functions"):

1. Refuse to run when the model already holds an id that the config creates.
2. Remove the pooling reactions and the pooled acyl-CoA and fatty acid metabolites.
3. Expand every reaction that touches a configured lipid class: the chain-specific
   participants of the expanded reactions are found by chain-multiset balance, and each
   lipid participant takes one of the configurations listed in ``species.tsv``.
4. Add the species, the SLIME split reactions and the pseudoreactions, and write the
   abundances of the condition.

Chain balance and ambiguity
---------------------------
A reaction touches *participants* with a chain content: lipid class metabolites (one
configuration of ``species.tsv`` each) and pooled acyl-CoA and fatty acid metabolites (one
chain each). An *assignment* gives every participant a configuration so that the chains of
the substrates equal the chains of the products. All assignments are expanded, with these
rules to choose between them:

* Assignments that share the substrate configurations are compared by the number of
  substrate/product pairs of lipid classes whose chains do not keep their positions (a lyso
  lipid keeps the chain of position 1, a diacylglycerol made from a triacylglycerol keeps
  positions 1 and 2); only those with the fewest violations remain.
* When several remaining assignments differ only in the order of chains in a configuration,
  the expansion is ambiguous. ``ambiguity="strict"`` raises an error that names the
  reaction; ``"first"`` takes the first configuration in the order of ``species.tsv``.

``lipids/exceptions.tsv`` resolves what the rule gets wrong. ``skip`` leaves the reaction as
it is in the pooled model. ``map`` restricts the expansion to the configurations given in
``mapping``: ``<class metabolite or pool id>=<chains>`` pairs separated by commas, for
example ``s_1346=16:0;18:1,s_4419=18:1``. Several ``map`` rows for one reaction give
several expansions; participants that are not named are found by chain balance.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cobra

from . import formula as F
from .composition import chain_balance
from .config import LipidConfig, ReactionRow, read_config
from .species import (
    Chain,
    LipidClass,
    Species,
    build_species_name,
    chains_from_text,
    chains_to_text,
)

FATTY_ACID_CLASS = "fatty acid"
CHAIN_BALANCE_TOLERANCE = 0.005    # relative difference of the chains supplied and needed
SPLIT_NOTE = "pseudo-reaction part of the SLIMEr formalism (PR #112); units in mg/gDWh"
SBO_SPECIES, SBO_PSEUDO_MET = "SBO:0000247", "SBO:0000649"
SBO_PSEUDO_RXN, SBO_EXCHANGE = "SBO:0000395", "SBO:0000632"


class SlimerError(RuntimeError):
    pass


class AmbiguousExpansion(SlimerError):
    pass


# ---------------------------------------------------------------------------
# Participants of a reaction
# ---------------------------------------------------------------------------
@dataclass
class _Option:
    chains: tuple[str, ...]                  # positional; "" marks an unoccupied position
    vector: tuple[tuple[str, int], ...]      # signed chain counts, sorted

    @property
    def occupied(self) -> tuple[str, ...]:
        return tuple(c for c in self.chains if c)


@dataclass
class _Part:
    met: cobra.Metabolite
    coeff: float
    kind: str                                # "lipid", "acyl_coa" or "fatty_acid"
    cls: LipidClass | None
    comp: str
    options: list[_Option] = field(default_factory=list)
    members: dict[str, str] = field(default_factory=dict)   # pools: chain label -> met id


def _vector(chains: tuple[str, ...], coeff: int) -> tuple[tuple[str, int], ...]:
    counts = Counter(c for c in chains if c)
    return tuple(sorted((k, v * coeff) for k, v in counts.items()))


def _as_int(value: float, rxn_id: str) -> int:
    if abs(value - round(value)) > 1e-9:
        raise SlimerError(f"reaction {rxn_id} has the non-integer coefficient {value} on a lipid")
    return int(round(value))


def _number(obj_id: str) -> str:
    return obj_id.split("_", 1)[1]


def _compatible(x: tuple[str, ...], y: tuple[str, ...]) -> bool:
    """Whether the shorter configuration keeps its chains at their positions in the longer."""
    if sum(1 for c in x if c) > sum(1 for c in y if c):
        x, y = y, x
    return all(i < len(y) and y[i] == c for i, c in enumerate(x) if c)


# ---------------------------------------------------------------------------
# The builder
# ---------------------------------------------------------------------------
class _Builder:
    def __init__(self, model: cobra.Model, config: LipidConfig, condition: str,
                 ambiguity: str, log):
        if ambiguity not in ("strict", "first"):
            raise ValueError("ambiguity must be 'strict' or 'first'")
        self.model, self.config, self.condition = model, config, condition
        self.ambiguity, self.log = ambiguity, log
        self.classes = {c.name: c for c in config.classes}
        self.chains = {c.label: c for c in config.chains}
        self.species_by_key: dict[tuple[str, str, tuple[str, ...]], Species] = {}
        self.domain: dict[tuple[str, str], list[Species]] = defaultdict(list)
        for s in config.species:
            if s.lipid_class == FATTY_ACID_CLASS:
                continue
            self.species_by_key[(s.lipid_class, s.comp, s.chains)] = s
            self.domain[(s.lipid_class, s.comp)].append(s)
        self.class_met: dict[str, tuple[LipidClass, str]] = {}
        for (cls, comp), members in self.domain.items():
            self.class_met[members[0].parent_met] = (self.classes[cls], comp)
        self.layer_rxns = {c.transport_rxn for c in config.classes if c.transport_rxn}
        self.layer_rxns.add(config.pooled_biomass_rxn)
        self.errors: list[str] = []
        self.failed: set[str] = set()          # reactions that could not be expanded

    # --- ids -------------------------------------------------------------------------
    def code(self, chains: tuple[str, ...]) -> str:
        def one(label: str) -> str:
            if not label:
                return "0"
            chain = self.chains.get(label)
            return chain.id_code if chain else Chain(label=label, formula="").id_code
        return "_".join(one(c) for c in chains)

    def species_id(self, s: Species) -> str:
        return s.met_id or f"slm_{_number(s.parent_met)}_{self.code(s.chains)}"

    def split_id(self, s: Species) -> str:
        if s.split_rxn_id:
            return s.split_rxn_id
        return f"sls_{_number(s.parent_met)}_{self.code(s.chains)}"

    # --- step 1: refuse when created ids exist --------------------------------------------
    def check_ids(self) -> None:
        cfg, model = self.config, self.model
        created_mets = [self.species_id(s) for s in cfg.species if s.lipid_class != FATTY_ACID_CLASS]
        created_mets += [c.chain_met for c in cfg.chains if c.chain_met]
        created_mets += [cfg.slime_layer[k] for k in ("backbone_met", "chain_met") if k in cfg.slime_layer]
        created_rxns = [self.split_id(s) for s in cfg.species if self.is_split(s)]
        created_rxns += [r.rxn_id for r in cfg.reactions if r.rxn_id != r.parent_rxn]
        created_rxns += [cfg.slime_layer[k] for k in ("backbone_rxn", "chain_rxn", "backbone_exchange",
                                                       "chain_exchange") if k in cfg.slime_layer]
        present = [i for i in created_mets if i in model.metabolites]
        present += [i for i in created_rxns if i in model.reactions]
        if present:
            raise SlimerError(f"the model already contains ids that the config creates: "
                              f"{sorted(set(present))[:10]}")

    def is_split(self, s: Species) -> bool:
        cls = self.classes[s.lipid_class]
        return bool(cls.split_comp) and s.comp == cls.split_comp and bool(cls.biomass_met)

    # --- step 2: pools ---------------------------------------------------------------------
    def read_pools(self) -> None:
        model = self.model
        label_of: dict[str, dict[str, str]] = {"acyl_coa": {}, "fatty_acid": {}}
        for chain in self.config.chains:
            for m in chain.acyl_coa:
                label_of["acyl_coa"][m] = chain.label
            for m in chain.fatty_acid:
                label_of["fatty_acid"][m] = chain.label
        self.pool: dict[str, tuple[str, str, dict[str, str]]] = {}   # pooled met -> (kind, comp, members)
        self.pool_rxns: list[str] = []
        self.fixed: dict[str, str] = {}                              # chain-specific met -> label
        for kind, by_comp in self.config.pools.items():
            for comp, entry in by_comp.items():
                rxn = model.reactions.get_by_id(entry["rxn"])
                members = {label_of[kind][m.id]: m.id for m, c in rxn.metabolites.items()
                           if c < 0 and m.id in label_of[kind]}
                self.pool[entry["met"]] = (kind, comp, members)
                self.pool_rxns.append(entry["rxn"])
        for kind in label_of:
            for met_id, label in label_of[kind].items():
                self.fixed[met_id] = label

    # --- step 3: expansion ----------------------------------------------------------------
    def parts_of(self, rxn: cobra.Reaction) -> list[_Part] | None:
        parts, touches_class = [], False
        for met, coeff in rxn.metabolites.items():
            if met.id in self.class_met:
                cls, comp = self.class_met[met.id]
                n = _as_int(coeff, rxn.id)
                part = _Part(met, n, "lipid", cls, comp)
                for s in self.domain[(cls.name, comp)]:
                    part.options.append(_Option(s.chains, _vector(s.chains, n)))
                touches_class = True
            elif met.id in self.pool:
                kind, comp, members = self.pool[met.id]
                n = _as_int(coeff, rxn.id)
                part = _Part(met, n, kind, None, comp, members=members)
                for label in sorted(members):
                    part.options.append(_Option((label,), _vector((label,), n)))
            elif met.id in self.fixed:
                n = _as_int(coeff, rxn.id)
                label = self.fixed[met.id]
                part = _Part(met, n, "fixed", None, met.compartment)
                part.options.append(_Option((label,), _vector((label,), n)))
            else:
                continue
            parts.append(part)
        return parts if touches_class else None

    @staticmethod
    def balanced(parts: list[_Part]):
        """All assignments (option index per part) whose chains balance."""
        fixed: Counter = Counter()
        free = []
        for i, p in enumerate(parts):
            if len(p.options) == 1 and p.kind == "fixed":
                fixed.update(dict(p.options[0].vector))
            else:
                free.append(i)
        if not free:
            return
        free.sort(key=lambda i: len(parts[i].options))
        *rest, last = free
        index: dict[tuple, list[int]] = defaultdict(list)
        for j, option in enumerate(parts[last].options):
            index[option.vector].append(j)
        for combo in itertools.product(*[range(len(parts[i].options)) for i in rest]):
            total = Counter(fixed)
            for i, j in zip(rest, combo, strict=True):
                for chain, count in parts[i].options[j].vector:
                    total[chain] += count
            need = tuple(sorted((k, -v) for k, v in total.items() if v))
            for j in index.get(need, ()):
                assignment = [0] * len(parts)
                for i, c in zip(rest, combo, strict=True):
                    assignment[i] = c
                assignment[last] = j
                yield tuple(assignment)

    @staticmethod
    def violations(parts: list[_Part], assignment: tuple[int, ...]) -> int:
        count = 0
        for i, p in enumerate(parts):
            if p.kind != "lipid" or p.coeff >= 0 or p.cls is None or p.cls.name_style == "metabolite":
                continue
            x = p.options[assignment[i]].chains
            for k, q in enumerate(parts):
                if q.kind != "lipid" or q.coeff <= 0 or q.cls is None or q.cls.name_style == "metabolite":
                    continue
                if not _compatible(x, q.options[assignment[k]].chains):
                    count += 1
        return count

    def key_of(self, parts: list[_Part], assignment: tuple[int, ...]) -> frozenset:
        """The chain configurations of the participants with the most chains."""
        width, configs = 0, []
        for p, j in zip(parts, assignment, strict=True):
            if p.kind not in ("lipid", "fatty_acid"):
                continue
            chains = p.options[j].chains
            n = sum(1 for c in chains if c)
            if n > width:
                width, configs = n, [chains]
            elif n == width and chains not in configs:
                configs.append(chains)
        return frozenset(configs)

    def select(self, rxn: cobra.Reaction, parts: list[_Part], solutions: list[tuple[int, ...]],
               rows_by_key: dict) -> list[tuple[int, ...]]:
        """One expansion per configuration of the widest participant, the fewest violations first.

        ``reactions.tsv`` can list several rows for one configuration (the two cardiolipin
        phospholipases); that many expansions are then kept.
        """
        # Stage 1: for the same substrates, keep the products that keep chain positions best.
        by_inputs: dict[tuple, list[tuple[int, ...]]] = defaultdict(list)
        for sol in solutions:
            by_inputs[tuple(sol[i] for i, p in enumerate(parts) if p.coeff < 0)].append(sol)
        kept = []
        for sols in by_inputs.values():
            scored = [(self.violations(parts, s), s) for s in sols]
            best = min(v for v, _ in scored)
            kept += [s for v, s in scored if v == best]
        # Stage 2: one expansion per configuration of the widest participant.
        groups: dict[frozenset, list[tuple[int, ...]]] = defaultdict(list)
        for sol in kept:
            groups[self.key_of(parts, sol)].append(sol)
        chosen = []
        for key, sols in groups.items():
            scored = [(self.violations(parts, s), s) for s in sols]
            best = min(v for v, _ in scored)
            # the order of the equal solutions is that of the search, which follows the order of the
            # model; sorting them by their chains makes "first" the same for every ordering
            same = sorted((s for v, s in scored if v == best),
                          key=lambda s: "|".join(sorted(
                              f"{p.met.id}={chains_to_text(p.options[j].chains)}"
                              for p, j in zip(parts, s, strict=True))))
            allowed = max(1, len(rows_by_key.get((rxn.id, key), [])))
            if len(same) > allowed:
                if self.ambiguity == "strict":
                    shown = "; ".join(" | ".join(chains_to_text(parts[i].options[j].chains)
                                                 for i, j in enumerate(s)) for s in same[:3])
                    raise AmbiguousExpansion(
                        f"{rxn.id} ({rxn.name}): {len(same)} expansions for the configuration "
                        f"{sorted(chains_to_text(c) for c in key)}, for example {shown}; "
                        f"resolve it in exceptions.tsv or use first-match")
                same = same[:allowed]
            chosen += same
        return chosen

    def mapped(self, rxn: cobra.Reaction, parts, solutions, rows) -> list[tuple[int, ...]]:
        chosen: list[tuple[int, ...]] = []
        for row in rows:
            wanted = {}
            for item in row.mapping.split(","):
                met_id, _, chains = item.strip().partition("=")
                wanted[met_id.strip()] = chains_from_text(chains.strip())
            matches = [s for s in solutions
                       if all(parts[i].options[j].chains == wanted[parts[i].met.id]
                              for i, j in enumerate(s) if parts[i].met.id in wanted)]
            if not matches:
                raise SlimerError(f"the mapping of {rxn.id} in exceptions.tsv matches no "
                                  f"balanced configuration: {row.mapping}")
            chosen += [m for m in matches if m not in chosen]
        return chosen

    def expand(self, rxn: cobra.Reaction, parts, assignment, rows_by_key) -> dict:
        """The data of one expanded reaction."""
        stoich: dict[str, float] = {m.id: c for m, c in rxn.metabolites.items()
                                    if m not in {p.met for p in parts}}
        for p, j in zip(parts, assignment, strict=True):
            chains = p.options[j].chains
            if p.kind == "lipid":
                met_id = self.species_id(self.species_by_key[(p.cls.name, p.comp, chains)])
            elif p.kind in ("acyl_coa", "fatty_acid"):
                met_id = p.members[chains[0]]
            else:
                met_id = p.met.id
            stoich[met_id] = stoich.get(met_id, 0.0) + rxn.metabolites[p.met]
        key = self.key_of(parts, assignment)
        items = [f"{p.met.id}={chains_to_text(p.options[j].chains)}"
                 for p, j in zip(parts, assignment, strict=True) if p.kind != "fixed"]
        return {"stoich": stoich, "key": key, "participants": ",".join(sorted(items)),
                "chains_text": "|".join(sorted(chains_to_text(c) for c in key))}

    def expand_all(self) -> tuple[list[cobra.Reaction], list[dict]]:
        by_key: dict[tuple[str, frozenset], list[ReactionRow]] = defaultdict(list)
        unmatched: dict[tuple[str, frozenset], list[ReactionRow]] = defaultdict(list)
        by_participants: dict[tuple[str, str], ReactionRow] = {}
        for rxn_row in self.config.reactions:
            configs = frozenset(chains_from_text(t) for t in rxn_row.chains.split("|"))
            by_key[(rxn_row.parent_rxn, configs)].append(rxn_row)
            if rxn_row.participants:
                text = ",".join(sorted(rxn_row.participants.split(",")))
                by_participants.setdefault((rxn_row.parent_rxn, text), rxn_row)
            else:
                unmatched[(rxn_row.parent_rxn, configs)].append(rxn_row)
        exceptions: dict[str, list] = defaultdict(list)
        for exc_row in self.config.exceptions:
            exceptions[exc_row.parent_rxn].append(exc_row)

        parents, new = [], []
        for rxn in list(self.model.reactions):
            if rxn.id in self.layer_rxns or rxn.id in self.pool_rxns:
                continue
            parts = self.parts_of(rxn)
            if parts is None:
                continue
            rows = exceptions.get(rxn.id, [])
            if any(r.action == "skip" for r in rows):
                continue
            solutions = list(self.balanced(parts))
            if not solutions:
                self.failed.add(rxn.id)
                self.errors.append(f"{rxn.id} ({rxn.name}): the chains do not balance; "
                                   f"add it to exceptions.tsv")
                continue
            try:
                maps = [r for r in rows if r.action == "map"]
                chosen = (self.mapped(rxn, parts, solutions, maps) if maps
                          else self.select(rxn, parts, solutions, by_key))
            except SlimerError as err:
                self.failed.add(rxn.id)
                self.errors.append(str(err))
                continue
            parents.append(rxn)
            expansions = [self.expand(rxn, parts, a, by_key) for a in chosen]
            used: Counter = Counter()
            for e in expansions:
                # a row with participants belongs to the expansion with those participants; the
                # other rows of the key go to the remaining expansions in the order of the table
                row = by_participants.get((rxn.id, e["participants"]))
                if row is None:
                    candidates = unmatched.get((rxn.id, e["key"]), [])
                    row = candidates[used[e["key"]]] if used[e["key"]] < len(candidates) else None
                    used[e["key"]] += 1
                e["row"] = row
                e["parent"] = rxn
                e["id"] = row.rxn_id if row else f"slr_{_number(rxn.id)}_{self.code_of_key(e)}"
            # expansions without a row that share a chain key differ only in their participants:
            # they are told apart by the rank of their participants, which does not depend on order
            free = [e for e in expansions if e["row"] is None]
            for key in {e["key"] for e in free}:
                group = sorted((e for e in free if e["key"] == key), key=lambda e: e["participants"])
                if len(group) > 1:
                    for rank, e in enumerate(group, 1):
                        e["id"] += f"_{rank}"
            new += expansions
        return parents, new

    def code_of_key(self, e: dict) -> str:
        return "_".join(self.code(c) for c in sorted(e["key"], key=chains_to_text))

    # --- species and layer ------------------------------------------------------------------
    def make_species(self) -> dict[str, cobra.Metabolite]:
        model, made = self.model, {}
        for s in self.config.species:
            if s.lipid_class == FATTY_ACID_CLASS:
                continue
            cls = self.classes[s.lipid_class]
            parent = model.metabolites.get_by_id(s.parent_met)
            met = cobra.Metabolite(self.species_id(s), compartment=s.comp, charge=parent.charge or 0)
            met.name = s.name or build_species_name(cls, s.chains)
            met.formula = s.formula or F.to_specific(cls.formula, s.acyl_chains)
            met.annotation = {"sbo": SBO_SPECIES}
            made[met.id] = met
        model.add_metabolites(list(made.values()))
        return made

    def backbone_name_and_formula(self, cls: LipidClass) -> tuple[str, str | None]:
        return f"{cls.name} backbone", cls.backbone_formula or None

    def make_backbones(self) -> None:
        model = self.model
        for u in self.config.unexpanded:
            cls = self.classes[u.lipid_class]
            met = model.metabolites.get_by_id(u.met)
            met.name, met.formula = self.backbone_name_and_formula(cls)
            met.charge = 0
            met.annotation = {"sbo": SBO_PSEUDO_MET}
        for cls in self.config.classes:
            if not cls.backbone_met:
                continue
            for met_id in dict.fromkeys([cls.backbone_met, cls.biomass_met]):
                met = model.metabolites.get_by_id(met_id)
                met.name, met.formula = self.backbone_name_and_formula(cls)
                met.charge = 0
                met.annotation = {"sbo": SBO_PSEUDO_MET}

    def split_reactions(self, species_mets) -> list[cobra.Reaction]:
        model, cfg = self.model, self.config
        hplus = {m.compartment: m for m in model.metabolites if m.name == "H+"}
        comp_name = model.compartments
        out = []
        for s in cfg.species:
            if not self.is_split(s):
                continue
            cls = self.classes[s.lipid_class]
            met = species_mets[self.species_id(s)] if s.lipid_class != FATTY_ACID_CLASS \
                else model.metabolites.get_by_id(s.met_id)
            backbone = model.metabolites.get_by_id(cls.backbone_met)
            stoich = {met: -1.0, backbone: round(F.mass(F.parse(met.formula)) / 1000, 9)}
            for label, n in Counter(s.acyl_chains).items():
                chain = self.chains[label]
                stoich[model.metabolites.get_by_id(chain.chain_met)] = \
                    n * round(F.mass(F.parse(chain.formula)) / 1000, 9)
            if met.charge:
                if met.compartment not in hplus:
                    raise SlimerError(f"no H+ in [{met.compartment}] for the split of {met.id}")
                stoich[hplus[met.compartment]] = float(met.charge)
            rxn = cobra.Reaction(self.split_id(s), name=f"{met.name} [{comp_name.get(met.compartment, met.compartment)}] SLIME rxn",
                                 subsystem="SLIME reaction", lower_bound=0.0, upper_bound=1000.0)
            rxn.annotation = {"sbo": SBO_PSEUDO_RXN}
            rxn.notes = {"confidence_score": 1.0, "note": SPLIT_NOTE}
            out.append((rxn, stoich))
        return out

    def pseudo_reactions(self) -> list[tuple[cobra.Reaction, dict]]:
        model, cfg, layer = self.model, self.config, self.config.slime_layer
        cond = self.condition
        backbone = cobra.Metabolite(layer["backbone_met"], name="lipid backbone", compartment="c")
        chain = cobra.Metabolite(layer["chain_met"], name="lipid chain", compartment="c")
        chain_mets = {}
        for c in cfg.chains:
            m = cobra.Metabolite(c.chain_met, name=f"C{c.label} chain", compartment="c",
                                 formula=c.formula, charge=0)
            chain_mets[c.label] = m
        for m in [backbone, chain, *chain_mets.values()]:
            m.annotation = {"sbo": SBO_PSEUDO_MET}
            m.charge = 0
        model.add_metabolites([backbone, chain, *chain_mets.values()])

        backbone_stoich: dict[cobra.Metabolite, float] = {backbone: 1.0}
        for cls in cfg.classes:
            if not cls.biomass_met:
                continue
            if cond not in cfg.class_abundance.get(cls.name, {}):
                raise SlimerError(f"no abundance of {cls.name!r} for condition {cond!r}")
            grams = cfg.class_abundance[cls.name][cond]
            met = model.metabolites.get_by_id(cls.biomass_met)
            if cls.positions == 0:
                # A real metabolite in mmol: the coefficient is the abundance as it is written
                # in the SLIME model (g/gDW divided by the molar mass, in mmol).
                backbone_stoich[met] = -grams / (F.mass(F.parse(cls.formula)) / 1000)
            else:
                backbone_stoich[met] = -grams
        chain_stoich: dict[cobra.Metabolite, float] = {chain: 1.0}
        for label, m in chain_mets.items():
            chain_stoich[m] = -cfg.chain_abundance[label][cond]

        def pseudo(rid, name, subsystem, stoich, bounds, sbo, notes):
            rxn = cobra.Reaction(rid, name=name, subsystem=subsystem,
                                 lower_bound=bounds[0], upper_bound=bounds[1])
            rxn.annotation = {"sbo": sbo}
            rxn.notes = notes
            return rxn, stoich

        full = {"confidence_score": 1.0, "note": SPLIT_NOTE}
        return [
            pseudo(layer["backbone_rxn"], "lipid backbone pseudoreaction", "SLIME reaction",
                   backbone_stoich, (0.0, 1000.0), SBO_PSEUDO_RXN, full),
            pseudo(layer["chain_rxn"], "lipid chain pseudoreaction", "SLIME reaction",
                   chain_stoich, (0.0, 1000.0), SBO_PSEUDO_RXN, dict(full)),
            pseudo(layer["backbone_exchange"], "lipid backbone exchange", "Exchange reaction",
                   {backbone: -1.0}, (0.0, 0.0), SBO_EXCHANGE, {"note": SPLIT_NOTE}),
            pseudo(layer["chain_exchange"], "lipid chain exchange", "Exchange reaction",
                   {chain: -1.0}, (0.0, 0.0), SBO_EXCHANGE, {"note": SPLIT_NOTE}),
        ]

    # --- run ----------------------------------------------------------------------------------
    def run(self) -> cobra.Model:
        model, cfg, layer = self.model, self.config, self.config.slime_layer
        self.log(f"Input: {len(model.reactions)} reactions, {len(model.metabolites)} metabolites")
        self.check_ids()
        supply, demand = chain_balance(cfg, self.condition)
        if demand > 0:
            difference = supply / demand - 1
            self.log(f"  chains supplied by the chain abundances: {difference:+.2%} of those the classes need")
            if abs(difference) > CHAIN_BALANCE_TOLERANCE:
                warnings.warn(
                    f"the chain abundances of {self.condition!r} supply {supply:.4g} mmol/gDW of chains "
                    f"and the class abundances need {demand:.4g} ({difference:+.2%}); the SLIME "
                    f"model can only grow when the two agree within a few tenths of a percent "
                    f"(balance_chain_abundance scales the chain abundances to the classes)",
                    stacklevel=3)
        self.read_pools()
        parents, expansions = self.expand_all()
        if self.errors:
            raise SlimerError(f"{len(self.errors)} reactions cannot be expanded:\n  "
                              + "\n  ".join(self.errors))
        self.log(f"  expanded {len(parents)} reactions into {len(expansions)}")

        # Attributes of the parents are read before they are removed.
        snapshot = {r.id: (r.name, r.subsystem, copy.deepcopy(dict(r.annotation)),
                           copy.deepcopy(dict(r.notes)), r.gene_reaction_rule, r.bounds)
                    for r in parents}

        species_mets = self.make_species()
        species_mets.update({m.id: m for m in model.metabolites
                             if m.id in {s.met_id for s in cfg.species
                                         if s.lipid_class == FATTY_ACID_CLASS}})
        self.make_backbones()

        model.remove_reactions(parents + [model.reactions.get_by_id(i) for i in self.pool_rxns])

        added = []
        taken = set()
        for e in expansions:
            if e["id"] in model.reactions or e["id"] in taken:
                raise SlimerError(f"expanded reaction id {e['id']} of {e['parent'].id} is not unique")
            taken.add(e["id"])
            name, subsystem, annotation, notes, gpr, bounds = snapshot[e["parent"].id]
            row = e["row"]
            rxn = cobra.Reaction(e["id"], name=(row.name if row else f"{name} ({e['chains_text']})"),
                                 subsystem=subsystem, lower_bound=bounds[0], upper_bound=bounds[1])
            rxn.annotation = copy.deepcopy(annotation)
            rxn.notes = copy.deepcopy(notes)
            if row and row.note:
                rxn.notes["note"] = row.note
            added.append((rxn, {model.metabolites.get_by_id(m): c for m, c in e["stoich"].items()},
                          row.gpr if row and row.gpr else gpr))
        for rxn, stoich, gpr in added:
            model.add_reactions([rxn])
            rxn.add_metabolites(stoich)
            rxn.gene_reaction_rule = gpr

        pseudo = self.pseudo_reactions()       # creates the backbone and chain metabolites
        for rxn, stoich in self.split_reactions(species_mets) + pseudo:
            model.add_reactions([rxn])
            rxn.add_metabolites(stoich)

        merge = model.reactions.get_by_id(cfg.pooled_biomass_rxn)
        merge.subtract_metabolites(dict(merge.metabolites))
        merge.add_metabolites({model.metabolites.get_by_id(layer["lipid_met"]): 1.0,
                               model.metabolites.get_by_id(layer["backbone_met"]): -1.0,
                               model.metabolites.get_by_id(layer["chain_met"]): -1.0})
        merge.name = "lipid pseudoreaction - merge"
        merge.bounds = (0.0, 1000.0)

        # Pool metabolites and class metabolites that no reaction uses any more.
        pool_ids = set(self.pool)
        class_ids = set(self.class_met)
        keep = ({c.backbone_met for c in cfg.classes} | {c.biomass_met for c in cfg.classes}
                | {u.met for u in cfg.unexpanded})
        orphans = [m for m in model.metabolites
                   if (m.id in pool_ids or m.id in class_ids) and not m.reactions and m.id not in keep]
        model.remove_metabolites(orphans)
        stale = [m.id for m in model.metabolites if m.id in pool_ids or
                 (m.id in class_ids and m.id not in keep)]
        if stale:
            self.log(f"  NOTE: pooled metabolites kept because a reaction still uses them: {stale[:10]}")
        self.log(f"  removed {len(self.pool_rxns)} pooling reactions and {len(orphans)} metabolites; "
                 f"added {len(species_mets)} species and "
                 f"{sum(1 for s in cfg.species if self.is_split(s))} split reactions")
        self.log(f"Output: {len(model.reactions)} reactions, {len(model.metabolites)} metabolites")
        return model


def slimer(model: cobra.Model, config: LipidConfig, condition: str | None = None, *,
           ambiguity: str = "strict", log=print) -> cobra.Model:
    """Convert the pooled ``model`` in place into the SLIME model and return it."""
    return _Builder(model, config, condition or config.default_condition, ambiguity, log).run()


def main(argv: list[str]) -> None:
    from raven_toolbox.io import read_yaml_model, write_yaml_model
    parser = argparse.ArgumentParser(prog="python -m raven_toolbox.lipids.expand",
                                     description="Build a SLIME model from a pooled model.")
    parser.add_argument("model_in", type=Path, help="pooled model (YAML)")
    parser.add_argument("model_out", type=Path, help="SLIME model to write (YAML)")
    parser.add_argument("config_yml", type=Path, help="config.yml with the lipids section")
    parser.add_argument("--condition", help="condition of the abundance tables "
                                            "(default: default_condition of the config)")
    parser.add_argument("--first-match", action="store_true",
                        help="use the first of several equal expansions instead of raising")
    args = parser.parse_args(argv[1:])
    model = read_yaml_model(str(args.model_in))
    slimer(model, read_config(args.config_yml), args.condition,
           ambiguity="first" if args.first_match else "strict")
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    write_yaml_model(model, str(args.model_out))


if __name__ == "__main__":
    main(sys.argv)
