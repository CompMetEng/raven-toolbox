"""The model-specific conventions that ``unslimer`` needs to read a SLIME model.

They are kept in the ``lipid_conversion:`` section of ``config.yml``, next to the
``lipids:`` section that ``unslimer`` generates. ``write_config`` keeps this section
when it rewrites the file.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.scalarstring import DoubleQuotedScalarString

SECTION = "lipid_conversion"
_LAYER_KEYS = ("backbone_rxn", "chain_rxn", "merge_rxn", "backbone_exchange", "chain_exchange",
               "backbone_met", "chain_met", "lipid_met")


def _flow(items) -> CommentedSeq:
    seq = CommentedSeq(items)
    seq.fa.set_flow_style()
    return seq


class ProfileError(ValueError):
    pass


@dataclass
class UnslimerProfile:
    """How a SLIME model names its parts.

    slime_layer: ids of the backbone and chain pseudoreactions, the exchanges, the merge
        reaction and the backbone, chain and total lipid metabolites.
    excluded_classes: lipid classes that stay chain-specific in the pooled model.
    chain_names: chain label -> (free fatty acid name, acyl-CoA names).
    lookup_classes: class -> species name template (``{fatty_acid}`` is filled in) for
        classes whose species names do not carry the chain annotation.
    merge_names: name of a merged reaction -> names of the reactions that become identical
        in the pooled model although they differ by more than the chain annotation.
    """
    slime_layer: dict[str, str]
    excluded_classes: list[str] = field(default_factory=list)
    chain_names: dict[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)
    lookup_classes: dict[str, str] = field(default_factory=dict)
    merge_names: dict[str, set[str]] = field(default_factory=dict)


def read_profile(config_yml: str | Path) -> UnslimerProfile:
    with Path(config_yml).open(encoding="utf-8") as fh:
        document = YAML(typ="safe").load(fh) or {}
    raw = document.get(SECTION)
    if not raw:
        raise ProfileError(f"{config_yml} has no '{SECTION}' section")
    layer = {str(k): str(v) for k, v in (raw.get("slime_layer") or {}).items()}
    missing = [k for k in _LAYER_KEYS if k not in layer]
    if missing:
        raise ProfileError(f"{SECTION}.slime_layer lacks {missing}")
    chain_names = {}
    for entry in raw.get("chain_names") or ():
        chain_names[str(entry["label"])] = (str(entry["fatty_acid"]),
                                            tuple(str(n) for n in entry.get("acyl_coa") or ()))
    return UnslimerProfile(
        slime_layer=layer,
        excluded_classes=[str(c) for c in raw.get("excluded_classes") or ()],
        chain_names=chain_names,
        lookup_classes={str(e["class"]): str(e["template"])
                        for e in raw.get("lookup_classes") or ()},
        merge_names={str(e["name"]): {str(n) for n in e["members"]}
                     for e in raw.get("merge_names") or ()})


def write_profile(profile: UnslimerProfile, config_yml: str | Path) -> None:
    """Write the profile into ``config_yml`` and keep the other sections."""
    yaml = YAML()
    yaml.width = 100
    yaml.indent(mapping=2, sequence=4, offset=2)
    section = CommentedMap()
    section["slime_layer"] = CommentedMap((k, profile.slime_layer[k]) for k in _LAYER_KEYS)
    section["excluded_classes"] = list(profile.excluded_classes)
    # Lists of entries, not mappings keyed by name, so that a reader that turns keys into
    # variable names (RAVEN's parseYAML) keeps the chain labels and class names.
    names = CommentedSeq()
    for label, (fatty_acid, acyl_coa) in profile.chain_names.items():
        names.append(CommentedMap(label=DoubleQuotedScalarString(label), fatty_acid=fatty_acid,
                                  acyl_coa=_flow(acyl_coa)))
    section["chain_names"] = names
    section["lookup_classes"] = [CommentedMap(**{"class": k}, template=v)
                                 for k, v in profile.lookup_classes.items()]
    section["merge_names"] = [CommentedMap(name=k, members=sorted(v))
                              for k, v in profile.merge_names.items()]
    buffer = io.StringIO()
    yaml.dump({SECTION: section}, buffer)
    # Splice the text, so that the other sections stay byte for byte as they are.
    path = Path(config_yml)
    kept = []
    if path.exists():
        skipping = False
        for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
            if line.startswith(f"{SECTION}:"):
                skipping = True
            elif skipping and line.strip() and not line[0].isspace() and not line.startswith("#"):
                skipping = False
            if not skipping:
                kept.append(line)
    if kept and not kept[-1].endswith("\n"):
        kept[-1] += "\n"
    path.write_text("".join(kept) + buffer.getvalue(), encoding="utf-8")
