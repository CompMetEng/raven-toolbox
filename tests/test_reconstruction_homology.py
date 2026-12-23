"""Tests for homology reconstruction core (make_ortholog_hits + get_model_from_homology)."""
import cobra
import pandas as pd
import pytest

from raven_toolbox.manipulation import add_reactions_from_equations
from raven_toolbox.reconstruction.homology import (
    HIT_COLUMNS,
    get_model_from_homology,
    make_ortholog_hits,
)

# --- make_ortholog_hits ----------------------------------------------------

def test_make_ortholog_hits_bidirectional():
    hits = make_ortholog_hits([("tA", "nA"), ("tB", "nB")], "template", "neworg")
    assert list(hits.columns) == HIT_COLUMNS
    assert len(hits) == 4  # 2 pairs x 2 directions
    fwd = hits[(hits.from_id == "template") & (hits.from_gene == "tA")]
    assert fwd.iloc[0].to_gene == "nA"
    rev = hits[(hits.from_id == "neworg") & (hits.from_gene == "nA")]
    assert rev.iloc[0].to_gene == "tA"


def test_make_ortholog_hits_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        make_ortholog_hits([], "t", "n")


# --- template model fixture ------------------------------------------------

def _template():
    m = cobra.Model("templateGEM")
    m.compartments = {"c": "cytoplasm"}
    m.add_metabolites([cobra.Metabolite(x, name=x.upper(), compartment="c") for x in ("a", "b", "d")])
    add_reactions_from_equations(
        m,
        [
            {"id": "R_single", "equation": "a --> b", "gene_reaction_rule": "tg1"},
            {"id": "R_iso", "equation": "b --> d", "gene_reaction_rule": "tg2 or tg3"},
            {"id": "R_cplx", "equation": "a --> d", "gene_reaction_rule": "tg4 and tg5"},
        ],
        allow_new_mets=True, allow_new_genes=True,
    )
    return m


# --- one-to-one transfer ---------------------------------------------------

def test_single_gene_reaction_transferred():
    t = _template()
    hits = make_ortholog_hits([("tg1", "ng1")], "templateGEM", "bug")
    res = get_model_from_homology([t], hits, "bug")
    assert res.model.id == "bug"
    assert "R_single" in {r.id for r in res.model.reactions}
    assert res.model.reactions.get_by_id("R_single").gene_reaction_rule == "ng1"


def test_unsupported_reaction_dropped():
    t = _template()
    hits = make_ortholog_hits([("tg1", "ng1")], "templateGEM", "bug")  # only tg1 mapped
    res = get_model_from_homology([t], hits, "bug")
    # R_iso (tg2/tg3) and R_cplx (tg4/tg5) have no ortholog -> dropped
    assert {r.id for r in res.model.reactions} == {"R_single"}


def test_one_to_many_orthologs_become_or():
    t = _template()
    hits = make_ortholog_hits([("tg1", "ngA"), ("tg1", "ngB")], "templateGEM", "bug")
    res = get_model_from_homology([t], hits, "bug")
    assert res.model.reactions.get_by_id("R_single").gene_reaction_rule == "ngA or ngB"


# --- isozyme (OR) handling -------------------------------------------------

def test_isozyme_branch_without_ortholog_dropped():
    t = _template()
    hits = make_ortholog_hits([("tg2", "ng2")], "templateGEM", "bug")  # only one isozyme maps
    res = get_model_from_homology([t], hits, "bug")
    assert res.model.reactions.get_by_id("R_iso").gene_reaction_rule == "ng2"


# --- complex (AND) policies ------------------------------------------------

def _complex_hits():
    # only tg4 of the tg4-and-tg5 complex has an ortholog
    return make_ortholog_hits([("tg4", "ng4")], "templateGEM", "bug")


def test_complex_policy_flag_keeps_old_marker():
    res = get_model_from_homology([_template()], _complex_hits(), "bug", complex_policy="flag")
    gpr = res.model.reactions.get_by_id("R_cplx").gene_reaction_rule
    assert "ng4" in gpr and "OLD_templateGEM_tg5" in gpr and " and " in gpr


def test_complex_policy_keep_drops_unmapped_subunit():
    res = get_model_from_homology([_template()], _complex_hits(), "bug", complex_policy="keep")
    assert res.model.reactions.get_by_id("R_cplx").gene_reaction_rule == "ng4"


def test_complex_policy_drop_removes_reaction():
    res = get_model_from_homology([_template()], _complex_hits(), "bug", complex_policy="drop")
    assert "R_cplx" not in {r.id for r in res.model.reactions}


def _one_rule_template(model_id, rxn_id, rule):
    m = cobra.Model(model_id)
    m.add_metabolites([cobra.Metabolite(x, name=x, compartment="c") for x in ("a_c", "b_c")])
    add_reactions_from_equations(m, [{"id": rxn_id, "equation": "a_c --> b_c", "gene_reaction_rule": rule}],
        allow_new_mets=True, allow_new_genes=True)
    return m


def _rules(res):
    return {r.id: r.gene_reaction_rule for r in res.model.reactions}


def _policy_draft(rule, mapped, policy):
    hits = make_ortholog_hits([(g, f"n{g}") for g in mapped], "T", "N")
    return _rules(get_model_from_homology([_one_rule_template("T", "R1", rule)], hits, "N", complex_policy=policy))


def test_isozymes_without_ortholog_leave_one_flagged_subunit():
    assert _policy_draft("(A or B) and C", ["C"], "flag") == {"R1": "OLD_T_B and nC"}
    assert _policy_draft("(A or B) and C", ["C"], "keep") == {"R1": "nC"}
    assert _policy_draft("(A or B) and C", ["C"], "drop") == {}


def test_flagged_subunit_stays_beside_a_complete_isozyme_branch():
    flag = _policy_draft("A or (B and C)", ["A", "C"], "flag")
    assert flag == {"R1": "nA or (OLD_T_B and nC)"}
    assert _policy_draft("A or (B and C)", ["A", "C"], "keep") == {"R1": "nA or nC"}


def test_complex_policy_drop_removes_each_complex_with_a_flagged_subunit():
    assert _policy_draft("A or (B and C)", ["A", "C"], "drop") == {"R1": "nA"}
    assert _policy_draft("(A and B) or C", ["C"], "drop") == {"R1": "nC"}
    assert _policy_draft("A and B", ["A"], "drop") == {}
    assert _policy_draft("(A and B) or (C and D)", ["A", "C", "D"], "drop") == {"R1": "nC and nD"}


def test_complex_policy_drop_keeps_complete_complexes_of_a_shared_subunit():
    rule = "(A and B) or (A and C) or (D and E) or (A and B and F)"
    assert _policy_draft(rule, ["A", "B", "C", "D", "F"], "drop") == {
        "R1": "(nA and nB) or (nA and nC) or (nA and nB and nF)"}
    assert _policy_draft("(A and B) or B", ["B"], "drop") == {"R1": "nB"}
    assert _policy_draft("(A and B) or B", ["A", "B"], "drop") == {"R1": "(nA and nB) or nB"}


def test_complex_policy_drop_keeps_isozyme_groups_inside_a_complex():
    hits = make_ortholog_hits([("A", "n1"), ("A", "n2"), ("B", "n3")], "T", "N")
    draft = get_model_from_homology([_one_rule_template("T", "R1", "A and B")], hits, "N", complex_policy="drop")
    assert _rules(draft) == {"R1": "(n1 or n2) and n3"}


def test_complex_policy_flag_and_keep_on_an_incomplete_complex_beside_an_isozyme():
    assert _policy_draft("(A and B) or C", ["C"], "flag") == {"R1": "(OLD_T_A and OLD_T_B) or nC"}
    assert _policy_draft("(A and B) or C", ["C"], "keep") == {"R1": "nC"}


# --- strictness ------------------------------------------------------------

def test_strictness_bidirectional_and_best_hits():
    t = _template()
    hits = make_ortholog_hits([("tg1", "ng1")], "templateGEM", "bug")
    res = get_model_from_homology([t], hits, "bug", strictness=3)  # bidir + best-hits
    assert "R_single" in {r.id for r in res.model.reactions}


def test_strictness_3_keeps_tied_best_hits():
    hits = make_ortholog_hits([("tg1", "ng1"), ("tg2", "ng1")], "templateGEM", "bug")
    res = get_model_from_homology([_template()], hits, "bug", strictness=3)
    assert {r.id for r in res.model.reactions} == {"R_single", "R_iso"}

    weaker = (hits.from_gene == "ng1") & (hits.to_gene == "tg2")
    hits.loc[weaker, "bitscore"] = 500.0
    res = get_model_from_homology([_template()], hits, "bug", strictness=3)
    assert {r.id for r in res.model.reactions} == {"R_single"}


def test_max_evalue_is_exclusive():
    hits = make_ortholog_hits([("tg1", "ng1")], "templateGEM", "bug")
    hits["evalue"] = 1e-30
    assert not get_model_from_homology([_template()], hits, "bug").model.reactions
    res = get_model_from_homology([_template()], hits, "bug", max_evalue=1e-29)
    assert "R_single" in {r.id for r in res.model.reactions}


def test_evalue_at_the_cutoff_is_parsed_exactly():
    from raven_toolbox.reconstruction.homology.blast import _parse_tabular

    hits = _parse_tabular("ng1\ttg1\t1e-30\t100\t1000\t300\t100\n", "bug", "templateGEM", "\t")
    assert hits.evalue.iloc[0] == 1e-30


def test_only_genes_in_models_uses_the_template_gene():
    # A new-organism gene that shares its id with a template gene ("tg2") must not
    # keep a hit to a gene the template lacks, which would be its best hit.
    hits = make_ortholog_hits([("tg1", "tg2"), ("tgX", "tg2")], "templateGEM", "bug")
    hits.loc[hits.to_gene == "tgX", "bitscore"] = 2000.0
    res = get_model_from_homology([_template()], hits, "bug", strictness=3,
                                  only_genes_in_models=True)
    assert res.model.reactions.get_by_id("R_single").gene_reaction_rule == "tg2"


def test_only_genes_in_models_rejects_an_emptied_direction():
    hits = make_ortholog_hits([("tgX", "ng1"), ("tg1", "ng2")], "templateGEM", "bug")
    hits.loc[hits.to_gene.isin(["tg1", "ng2"]), "identity"] = 10.0
    assert not get_model_from_homology([_template()], hits, "bug").model.reactions
    with pytest.raises(ValueError, match="No genes in matching from"):
        get_model_from_homology([_template()], hits, "bug", only_genes_in_models=True)


def test_miscased_organism_ids_are_rejected():
    hits = make_ortholog_hits([("tg1", "ng1")], "templateGEM", "bug")
    with pytest.raises(ValueError, match=r"only when case is ignored: \['bug'\]"):
        get_model_from_homology([_template()], hits, "Bug")
    other = make_ortholog_hits([("tg1", "ng1")], "otherGEM", "bug")
    res = get_model_from_homology([_template()], pd.concat([hits, other]), "bug")
    assert "R_single" in {r.id for r in res.model.reactions}


def test_one_directional_non_reciprocal():
    # build hits with only the new->old direction present
    hits = make_ortholog_hits([("tg1", "ng1")], "templateGEM", "bug")
    one_way = hits[hits.from_id == "bug"]  # drop the template->new rows
    t = _template()
    # bidirectional default would find nothing; one-directional should map
    assert "R_single" not in {r.id for r in get_model_from_homology([t], one_way, "bug").model.reactions}
    res = get_model_from_homology([t], one_way, "bug", strictness=2, map_direction="new_to_old")
    assert "R_single" in {r.id for r in res.model.reactions}


# --- preferred order -------------------------------------------------------

def test_preferred_order_routes_gene_to_one_model():
    t1 = _template()
    t1.id = "modelA"
    t2 = _template()
    t2.id = "modelB"
    hits1 = make_ortholog_hits([("tg1", "ng1")], "modelA", "bug")
    hits2 = make_ortholog_hits([("tg1", "ng1")], "modelB", "bug")
    hits = pd.concat([hits1, hits2], ignore_index=True)
    res = get_model_from_homology([t1, t2], hits, "bug", preferred_order=["modelA", "modelB"])
    # ng1's reaction comes only from modelA
    sources = {r.notes.get("homology_source") for r in res.model.reactions if r.id.startswith("R_single")}
    assert sources == {"modelA"}


def _two_templates(pairs1, pairs2, rxn1="R_T1", rxn2="R_T2"):
    t1 = _one_rule_template("T1", rxn1, "Y")
    t2 = _one_rule_template("T2", rxn2, "X")
    hits = pd.concat(
        [make_ortholog_hits(pairs1, "T1", "N"), make_ortholog_hits(pairs2, "T2", "N")], ignore_index=True
    )
    return [t1, t2], hits


def test_templates_are_used_in_the_given_order_by_default():
    """Both templates map N1; a gene gives reactions from one template unless all are combined."""
    templates, hits = _two_templates([("Y", "N1")], [("X", "N1")])
    assert _rules(get_model_from_homology(templates, hits, "N")) == {"R_T1": "N1"}
    assert _rules(get_model_from_homology(templates[::-1], hits, "N")) == {"R_T2": "N1"}
    assert _rules(get_model_from_homology(templates, hits, "N", preferred_order="all")) == {"R_T1": "N1", "R_T2": "N1"}


def test_preferred_order_removes_a_gene_that_maps_to_a_taken_gene():
    templates, hits = _two_templates([("Y", "N1")], [("X", "N1"), ("X", "N2")])
    first = get_model_from_homology(templates, hits, "N", preferred_order=["T1", "T2"])
    assert _rules(first) == {"R_T1": "N1"}
    assert "X" not in first.gene_map.get("T2", {})
    second = get_model_from_homology(templates, hits, "N", preferred_order=["T2", "T1"])
    assert _rules(second) == {"R_T2": "N1 or N2"}
    assert _rules(get_model_from_homology(templates, hits, "N", preferred_order="all")) == {"R_T1": "N1", "R_T2": "N1 or N2"}


def test_preferred_order_without_shared_genes_merges_in_given_order():
    templates, hits = _two_templates([("Y", "N1")], [("X", "N2")], rxn1="R1", rxn2="R1")
    plain = _rules(get_model_from_homology(templates, hits, "N"))
    ordered = _rules(get_model_from_homology(templates, hits, "N", preferred_order=["T2", "T1"]))
    assert ordered == plain
    assert plain["R1"] == "N1"


def test_preferred_order_retains_the_orphan_subunit_of_a_complex():
    t1 = _one_rule_template("T1", "R_T1", "Y")
    t2 = _one_rule_template("T2", "R_T2", "X or Z")
    add_reactions_from_equations(t2, [{"id": "R_T3", "equation": "b_c --> a_c", "gene_reaction_rule": "X and Z"}],
        allow_new_mets=True, allow_new_genes=True)
    hits = pd.concat(
        [make_ortholog_hits([("Y", "N1")], "T1", "N"),
         make_ortholog_hits([("X", "N1"), ("Z", "N3")], "T2", "N")],
        ignore_index=True,
    )
    flag = get_model_from_homology([t1, t2], hits, "N", preferred_order=["T1", "T2"])
    assert _rules(flag) == {"R_T1": "N1", "R_T2": "N3", "R_T3": "OLD_T2_X and N3"}
    keep = get_model_from_homology([t1, t2], hits, "N", preferred_order=["T1", "T2"], complex_policy="keep")
    assert _rules(keep) == {"R_T1": "N1", "R_T2": "N3", "R_T3": "N3"}
    drop = get_model_from_homology([t1, t2], hits, "N", preferred_order=["T1", "T2"], complex_policy="drop")
    assert _rules(drop) == {"R_T1": "N1", "R_T2": "N3"}


def test_preferred_order_follows_the_policy_for_a_taken_gene_in_a_complex_beside_an_isozyme():
    t1 = _one_rule_template("T1", "R_T1", "Y")
    t2 = _one_rule_template("T2", "R_T2", "(a and b) or x")
    hits = pd.concat(
        [make_ortholog_hits([("Y", "N1")], "T1", "N"),
         make_ortholog_hits([("a", "N1"), ("b", "Nb"), ("x", "Nx")], "T2", "N")],
        ignore_index=True,
    )
    rules = {
        policy: _rules(get_model_from_homology([t1, t2], hits, "N", preferred_order=["T1", "T2"],
                                               complex_policy=policy))["R_T2"]
        for policy in ("flag", "keep", "drop")
    }
    assert rules == {"flag": "(OLD_T2_a and Nb) or Nx", "keep": "Nb or Nx", "drop": "Nx"}


def test_preferred_order_chains_the_conflicts_of_three_templates():
    t1 = _one_rule_template("T1", "R_T1", "Y")
    t2 = _one_rule_template("T2", "R_T2", "X")
    t3 = _one_rule_template("T3", "R_T3", "(p and q) or r")
    hits = pd.concat(
        [make_ortholog_hits([("Y", "N1")], "T1", "N"), make_ortholog_hits([("X", "N2")], "T2", "N"),
         make_ortholog_hits([("p", "N1"), ("q", "N2"), ("r", "N3")], "T3", "N")],
        ignore_index=True,
    )
    flag = get_model_from_homology([t1, t2, t3], hits, "N", preferred_order=["T1", "T2", "T3"])
    assert _rules(flag)["R_T3"] == "(OLD_T3_p and OLD_T3_q) or N3"
    keep = get_model_from_homology([t1, t2, t3], hits, "N", preferred_order=["T1", "T2", "T3"],
                                   complex_policy="keep")
    assert _rules(keep)["R_T3"] == "N3"


def test_preferred_order_does_not_transfer_a_reaction_whose_genes_were_all_taken():
    t1 = _one_rule_template("T1", "R_T1", "Y")
    t2 = _one_rule_template("T2", "R_T2", "a and b")
    hits = pd.concat(
        [make_ortholog_hits([("Y", "N1")], "T1", "N"), make_ortholog_hits([("a", "N1")], "T2", "N")],
        ignore_index=True,
    )
    res = get_model_from_homology([t1, t2], hits, "N", preferred_order=["T1", "T2"])
    assert _rules(res) == {"R_T1": "N1"}


# --- gene-free reactions, notes, duplicate genes, metadata ------------------------

def _template_with_extras():
    m = _template()
    m.add_metabolites(cobra.Metabolite("e", name="E", compartment="c"))
    add_reactions_from_equations(
        m, [{"id": "R_free", "equation": "d --> e"}], allow_new_mets=False,
        allow_new_genes=True,
    )
    m.reactions.R_single.notes = {"references": "PMID:1", "confidence_score": 4}
    m.notes = {"metaData": {"id": "templateGEM", "version": "9.9.9"}, "version": "9.9.9", "keep": "me"}
    return m


def test_gene_free_reactions_dropped_by_default():
    hits = make_ortholog_hits([("tg1", "ng1")], "templateGEM", "bug")
    res = get_model_from_homology([_template_with_extras()], hits, "bug")
    assert "R_free" not in {r.id for r in res.model.reactions}


def test_keep_gene_free_transfers_reactions_without_a_gpr():
    hits = make_ortholog_hits([("tg1", "ng1")], "templateGEM", "bug")
    res = get_model_from_homology([_template_with_extras()], hits, "bug", keep_gene_free=True)
    ids = {r.id for r in res.model.reactions}
    assert {"R_single", "R_free"} <= ids
    assert res.model.reactions.get_by_id("R_free").gene_reaction_rule == ""


def test_preserve_notes_keeps_template_notes_and_adds_source():
    hits = make_ortholog_hits([("tg1", "ng1")], "templateGEM", "bug")
    kept = get_model_from_homology([_template_with_extras()], hits, "bug", preserve_notes=True)
    notes = kept.model.reactions.R_single.notes
    assert notes["references"] == "PMID:1" and notes["confidence_score"] == 4
    assert notes["homology_source"] == "templateGEM"
    default = get_model_from_homology([_template_with_extras()], hits, "bug")
    assert default.model.reactions.R_single.notes["note"] == "Included by get_model_from_homology"


def test_duplicate_orthologs_are_not_repeated_in_a_rule():
    hits = make_ortholog_hits([("tg2", "ng"), ("tg3", "ng")], "templateGEM", "bug")
    res = get_model_from_homology([_template()], hits, "bug")
    assert res.model.reactions.R_iso.gene_reaction_rule == "ng"


def test_isozymes_mapping_to_shared_orthologs_are_deduplicated():
    hits = make_ortholog_hits([("tg2", "na"), ("tg2", "nb"), ("tg3", "nb")], "templateGEM", "bug")
    res = get_model_from_homology([_template()], hits, "bug")
    assert res.model.reactions.R_iso.gene_reaction_rule == "na or nb"


def test_draft_does_not_inherit_template_version_and_date():
    hits = make_ortholog_hits([("tg1", "ng1")], "templateGEM", "bug")
    res = get_model_from_homology([_template_with_extras()], hits, "bug")
    assert res.model.notes == {"keep": "me"}


def _one_gene_template(model_id, genes):
    """A template with the reaction ``R_<gene>`` for each gene."""
    model = cobra.Model(model_id)
    model.add_metabolites([cobra.Metabolite(x, name=x, compartment="c") for x in ("a", *genes)])
    add_reactions_from_equations(
        model, [{"id": f"R_{g}", "equation": f"a --> {g}", "gene_reaction_rule": g} for g in genes],
        allow_new_mets=True, allow_new_genes=True)
    return model


def test_preferred_order_leaves_a_gene_to_the_third_template_when_the_second_loses_it():
    """b1 of B maps to N1, taken by A, and to N2. B loses b1, so N2 is free for C."""
    templates = [_one_gene_template("A", ["a1"]), _one_gene_template("B", ["b1"]),
                 _one_gene_template("C", ["c1"])]
    hits = pd.concat([make_ortholog_hits([("a1", "N1")], "A", "N"),
                      make_ortholog_hits([("b1", "N1"), ("b1", "N2")], "B", "N"),
                      make_ortholog_hits([("c1", "N2")], "C", "N")], ignore_index=True)
    result = get_model_from_homology(templates, hits, "N", preferred_order=["A", "B", "C"])
    assert _rules(result) == {"R_a1": "N1", "R_c1": "N2"}


def test_preferred_order_without_a_template_raises():
    templates = [_one_gene_template("A", ["a1"]), _one_gene_template("B", ["b1"])]
    hits = pd.concat([make_ortholog_hits([("a1", "N1")], "A", "N"),
                      make_ortholog_hits([("b1", "N2")], "B", "N")], ignore_index=True)
    with pytest.raises(ValueError, match=r"does not contain the templates \['B'\]"):
        get_model_from_homology(templates, hits, "N", preferred_order=["A"])


def test_templates_with_the_same_id_raise():
    with pytest.raises(ValueError, match="different model ids"):
        get_model_from_homology([_one_gene_template("A", ["a1"]), _one_gene_template("A", ["b1"])],
                                make_ortholog_hits([("a1", "N1")], "A", "N"), "N")


def test_only_genes_in_models_compares_with_the_template_of_the_hit():
    """Two versions of one species: x is in the hits of both and only in the model of B."""
    templates = [_one_gene_template("A", ["a1"]), _one_gene_template("B", ["x"])]
    rows = [("A", "a1", 90), ("A", "x", 200), ("B", "x", 200)]
    hits = pd.concat([make_ortholog_hits([(gene, "N1")], mid, "N").assign(bitscore=score)
                      for mid, gene, score in rows], ignore_index=True)
    result = get_model_from_homology(templates, hits, "N", strictness=3, only_genes_in_models=True,
                                     preferred_order="all")
    assert _rules(result) == {"R_a1": "N1", "R_x": "N1"}


def test_template_with_other_gene_ids_raises():
    with pytest.raises(ValueError, match="less than 5 %"):
        get_model_from_homology(_one_gene_template("A", ["a1"]),
                                make_ortholog_hits([("sp|a1", "N1")], "A", "N"), "N")


def test_references_are_kept_and_other_notes_replaced():
    template = _one_gene_template("A", ["a1"])
    template.reactions.R_a1.notes = {"references": "PMID:1", "note": "of A", "confidence_score": 4}
    hits = make_ortholog_hits([("a1", "N1")], "A", "N")
    assert get_model_from_homology(template, hits, "N").model.reactions.R_a1.notes == {
        "references": "PMID:1", "note": "Included by get_model_from_homology",
        "confidence_score": 2, "homology_source": "A"}


def test_placeholder_gene_of_a_model_id_with_spaces():
    template = _template()
    template.id = "yeast GEM (v9)"
    hits = make_ortholog_hits([("tg4", "N4")], template.id, "N")
    rxn = get_model_from_homology(template, hits, "N").model.reactions.R_cplx
    assert {g.id for g in rxn.genes} == {"N4", "OLD_yeast_GEM__v9__tg5"}
