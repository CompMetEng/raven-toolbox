"""Prune low-scoring genes from a model, the last ftINIT step.

Removes negative-scoring genes from each reaction's GPR according to the enzyme
structure. Genes joined by OR (isozymes) are candidates for removal, and at least
one remains (the least negative if all are negative). Genes joined by AND (complex
subunits) are not removed individually. A whole complex is dropped as one isozyme
alternative if its aggregated score is negative. The function walks cobra's GPR AST
recursively, so a nested rule such as ``G1 and (G2 or G3) and G4`` has its inner
isozyme group pruned.
"""
from __future__ import annotations

import ast
import math
from collections.abc import Mapping

import cobra
from cobra.manipulation import remove_genes

from raven_toolbox.utils.gpr import resolve_aggregators, set_gene_rule, unique_operands


def _prune(node, scores, iso, cplx, ties: list) -> tuple[str | None, float | None]:
    """Return (pruned GPR string, aggregate score) for an AST node, or (None, None).

    Appends to ``ties`` each time an OR node with only negative alternatives keeps
    one of several alternatives that share the best score.
    """
    if isinstance(node, ast.Name):
        score = scores.get(node.id)
        return node.id, None if score is None or math.isnan(score) else score  # None = unscored
    if not isinstance(node, ast.BoolOp):
        return None, None

    pruned = [_prune(v, scores, iso, cplx, ties) for v in unique_operands(node)]
    children: list[tuple[str, float | None]] = [(s, sc) for s, sc in pruned if s is not None]

    if isinstance(node.op, ast.And):  # complex: keep every subunit, prune nested ORs
        kept = children
    else:  # OR / isozymes: drop negative-scoring alternatives, keep at least one
        kept = [(s, sc) for s, sc in children if sc is None or sc >= 0]
        if not kept:  # all negative → keep the least-negative (every sc is non-None here)
            kept = [max(children, key=lambda c: c[1] if c[1] is not None else float("-inf"))]
            if sum(sc == kept[0][1] for _, sc in children) > 1:
                ties.append(node)

    parts = [s for s, _ in kept]
    score_vals = [sc for _, sc in kept if sc is not None]
    agg = (cplx if isinstance(node.op, ast.And) else iso)
    score = agg(score_vals) if score_vals else None
    op = " and " if isinstance(node.op, ast.And) else " or "
    text = parts[0] if len(parts) == 1 else "(" + op.join(parts) + ")"
    return text, score


def remove_low_score_genes(
    model: cobra.Model,
    gene_scores: Mapping[str, float],
    *,
    isozyme_scoring: str = "max",
    complex_scoring: str = "min",
    tied_reactions: list[str] | None = None,
) -> tuple[cobra.Model, list[str]]:
    """Remove negative-scoring genes from GPRs (RAVEN ``removeLowScoreGenes``).

    Genes joined by OR are alternatives: the negative-scoring ones are removed, and when
    all alternatives are negative the least-negative one is kept. Genes joined by AND
    are subunits of a complex and are not removed individually.

    Parameters
    ----------
    model : cobra.Model
        The model to prune. It is not changed.
    gene_scores : Mapping[str, float]
        Gene id to score. Genes absent from it or scored NaN are unscored and never removed.
    isozyme_scoring, complex_scoring : str
        How the scores of OR alternatives and of complex subunits are aggregated
        (``"max"`` and ``"min"`` by default). A gene that is named twice counts once.
    tied_reactions : list of str, optional
        When a list is given, the ids of the reactions in which an OR rule with only
        negative alternatives was cut to one of several alternatives with the same
        best score are appended to it, once per reaction. In such a rule the first of
        the tied alternatives in the rule is kept, so the result depends on the order
        of the rule. RAVEN keeps the first one too (CompMetEng/RAVEN#11).

    Returns
    -------
    tuple of (cobra.Model, list of str)
        The pruned copy of the model, and the sorted ids of the genes that no
        reaction of the pruned copy uses; these genes are removed from the copy.
    """
    iso, cplx = resolve_aggregators(isozyme_scoring, complex_scoring)

    out = model.copy()
    for rxn in out.reactions:
        body = rxn.gpr.body
        if body is None or not rxn.genes:
            continue
        ties: list = []
        pruned, _ = _prune(body, gene_scores, iso, cplx, ties)
        if ties and tied_reactions is not None:
            tied_reactions.append(rxn.id)
        if pruned is not None:
            set_gene_rule(rxn, pruned)

    used = {g.id for rxn in out.reactions for g in rxn.genes}
    removed = sorted(g.id for g in out.genes if g.id not in used)
    if removed:
        remove_genes(out, removed, remove_reactions=False)
    return out, removed
