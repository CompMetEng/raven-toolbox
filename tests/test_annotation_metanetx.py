"""Tests for the functions that use MNXref.

They read a small synthetic reference in the format of MNXref, in ``data/mnxref``. Its MNXM and MNXR
numbers are not those of MetaNetX.
"""
from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path

import cobra
import pandas as pd
import pytest

from raven_toolbox.annotation import (
    assign_metanetx_ids,
    load_mnxref,
    map_ids_via_mnxref,
    map_kegg_to_model,
)

SOURCE = Path(__file__).parent / "data" / "mnxref"
METS = [  # name, formula, charge, KEGG id, MetaNetX id
    ("H+", "H", 1, "C00080", "MNXM1"), ("H2O", "H2O", 0, "C00001", "WATER"),
    ("ATP", "C10H12N5O13P3", -4, "C00002", "MNXM101"), ("ADP", "C10H12N5O10P2", -3, "C00008", ""),
    ("phosphate", "HO4P", -2, "C00009", "MNXM901"), ("D-glucose", "C6H12O6", 0, "C00031", "MNXM105"),
    ("D-glucose 6-phosphate", "C6H11O9P", -2, "C00092", "MNXM999"),
    ("pyruvate", "C3H3O3", -1, "C00022", "MNXM108"), ("(S)-lactate", "C3H5O3", -1, "C00186", ""),
    ("NAD(+)", "C21H26N7O14P2", -1, "C00003", ""), ("NADH", "C21H27N7O14P2", -2, "C00004", ""),
    ("succinate", "C4H2O4", -2, "C00042", ""), ("malate", "C4H4O5", -2, "C00149", ""),
    ("citrate", "C6H5O7", -3, "C00158", ""), ("Gly", "C2H5NO2", 0, "C00037", ""),
    ("unused compound", "C2H6O", 0, "C00469", ""), ("unknown", "C50H50", 0, "", ""),
    ("D-glucose", "C6H12O6", 0, "C00031", "MNXM105"),
]
RXNS = [
    ("HEX", {3: -1, 6: -1, 4: 1, 7: 1, 1: 1}, "MNXR101"), ("LDH", {9: -1, 10: -1, 8: 1, 11: 1, 1: 1}, "MNXR901"),
    ("GLCt", {18: -1, 6: 1}, ""), ("EX_glc", {18: -1}, ""), ("biomass", {3: -1, 2: 1}, ""),
    ("ATPM", {3: -1, 2: -1, 4: 1, 5: 1, 1: 1}, "MNXR999"),
    ("REST", {12: -1, 13: -1, 14: -1, 15: 1, 16: 1, 17: 1}, ""),
]
KEGG_IDS = ["C00080", "C00001", "C00002", "C00008", "C00009", "C00031", "C00092", "C00022", "C00186", "C00003",
            "C00004", "C00042", "C00149", "C00158", "C00037", "C00469", "x1", "C00031"]
KEGG_METS = {
    "C00002": "ATP", "C00008": "ADP", "C00031": "D-Glucose", "C00092": "D-Glucose 6-phosphate", "C00022": "Pyruvate",
    "C00186": "(S)-Lactate", "C00003": "NAD+", "C00004": "NADH", "C00009": "Orthophosphate", "C00001": "H2O",
    "C09999": "unknown"}
HEXOKINASE = {"C00002": -1, "C00031": -1, "C00008": 1, "C00092": 1}
KEGG_RXNS = {
    "R00299": (HEXOKINASE, "k1"),
    "R90001": ({"C00002": -1, "C00001": -1, "C00186": -1, "C00003": -1,  # not in the model
                "C00008": 1, "C00009": 1, "C00022": 1, "C00004": 1}, "k2"),
    "R90002": ({"C00002": -1, "C09999": 1}, "k2"),  # has a metabolite that is not in the model
    "R90003": ({"C00186": -2, "C00003": -2, "C00022": 2, "C00004": 2}, "k2"),  # LDH, other coefficients
}
COLUMNS = ["type", "name", "content", "entry", "decision", "note", "mnxref", "modelChange"]
STATUSES = ["duplicate", "mapped", "partly mapped", "duplicate"]
INCHI_LACTATE = "InChI=1S/C3H6O3/c1-2(4)3(5)6/h2,4H,1H3,(H,5,6)/p-1/t2-/m0/s1"
INCHI_MALATE = "InChI=1S/C4H6O5/c5-2(4(8)9)1-3(6)7/h2,5H,1H2,(H,6,7)(H,8,9)/p-2/t2-/m0/s1"


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("mnxref")
    load_mnxref("test", source_dir=SOURCE, data_dir=folder)
    return folder


@pytest.fixture(scope="module")
def ref(data_dir):
    return load_mnxref("test", data_dir=data_dir)


def _make(mets, rxns, comps, id=None):
    model = cobra.Model(id)
    model.add_metabolites(mets)
    model.compartments = comps
    model.add_reactions([cobra.Reaction(name, name, lower_bound=-1000) for name in rxns])
    for name, (stoichiometry, gene) in rxns.items():
        rxn = model.reactions.get_by_id(name)
        rxn.add_metabolites(stoichiometry)
        rxn.gene_reaction_rule = gene
    return model


def small_model(ids=None):
    """The rows of METS and RXNS; the last metabolite is in the compartment e."""
    mets = []
    for i, (name, formula, charge, kegg, mnx) in enumerate(METS, start=1):
        met = cobra.Metabolite(ids[i - 1] if ids else f"s_{i:04d}", formula, name, charge, "c" if i < 18 else "e")
        met.annotation = {k: v for k, v in (("kegg.compound", kegg), ("metanetx.chemical", mnx)) if v}
        mets.append(met)
    rxns = {name: ({mets[i - 1].id: c for i, c in met.items()}, "g1") for name, met, _ in RXNS}
    model = _make(mets, rxns, {"c": "cytosol", "e": "extracellular"}, "small")
    for name, _, mnx in RXNS:
        if mnx:
            model.reactions.get_by_id(name).annotation = {"metanetx.reaction": mnx}
    return model


def model_with_open_glucose():
    model = small_model()
    for i in (5, 17):
        model.metabolites[i].annotation = {}
        model.metabolites[i].formula = "C5H10O5"
    return model


def kegg_model(id="KEGG"):
    return _make([cobra.Metabolite(i, name=name, compartment="s") for i, name in KEGG_METS.items()], KEGG_RXNS,
                 {"s": ""}, id)


def kegg_in_two_compartments(inner="y", outer="x", names=("Cytosol", "Extracellular")):
    """Hexokinase in both compartments, and transport of glucose and pyruvate."""
    mets = [cobra.Metabolite(i + suffix, name=name, compartment=comp)
            for suffix, comp in (("", inner), ("_x", outer)) for i, name in KEGG_METS.items()]
    rxns = {
        "R00299": (HEXOKINASE, "k1"), "R00299_x": ({f"{i}_x": c for i, c in HEXOKINASE.items()}, "k2"),
        "R90010": ({"C00031": 1, "C00031_x": -1}, "k2"), "R90011": ({"C00022": 1, "C00022_x": -1}, "k2")}
    return _make(mets, rxns, {inner: names[0], outer: names[1]}, "KEGG")


def state(model):
    """Everything of a model that the functions could change."""
    return (
        [(m.id, m.name, m.formula, m.charge, m.compartment, m.annotation, m.notes) for m in model.metabolites],
        [(r.id, r.reaction, r.bounds, r.gene_reaction_rule, r.annotation, r.notes) for r in model.reactions],
        [g.id for g in model.genes], dict(model.compartments))


def mnx_ids(model):
    return [m.annotation.get("metanetx.chemical", "") for m in model.metabolites]


def cards_of(page):
    text = re.search(r'<script type="application/json" id="data">(.*?)</script>', page.read_text(), re.S)[1]
    return json.loads(text)["cards"]


def balance_of(model, id):
    """Coefficients of the first five metabolites in a reaction."""
    rxn = model.reactions.get_by_id(id)
    return [rxn.metabolites.get(met, 0) for met in model.metabolites[:5]]


@pytest.fixture
def decisions(tmp_path):
    def write(*rows):
        file = tmp_path / f"decisions{len(list(tmp_path.iterdir()))}.tsv"
        n = max(7, *(len(row) for row in rows))
        file.write_text("".join("\t".join(row) + "\n" for row in [COLUMNS[:n], *rows]))
        return file
    return write


class TestLoad:
    def test_reference_has_entries_and_lookup_tables(self, ref):
        assert ref.version == "test"
        assert len(ref.rxn_id) == 9
        # The entry without a supported source is listed by number only
        assert "MNXM500" not in ref.chem_id
        assert ref.other_ids == {500}
        assert ref.chem_xref["hmdb:HMDB0000122"][0] == ref.chem_index["MNXM104"]
        # An obsolete identifier links to the entry, but its text is no name
        assert "bigg.metabolite:glc__D" in ref.chem_xref
        assert "dextrose" in ref.names
        assert not any("fantasy" in name for name in ref.names.keys)
        # H+ and water are apart from the other participants
        r = ref.rxn_index["MNXR104"]
        assert (ref.rxn_n_met[r], ref.rxn_water[r, 0], ref.rxn_proton[r, 0]) == (3, -1, 1)
        # Overview maps are left out
        assert frozenset().union(*ref.rxn_pathway) == {"00010", "00620"}

    def test_reference_is_read_from_stored_file(self, ref, data_dir, monkeypatch):
        monkeypatch.setattr("raven_toolbox.annotation.metanetx.mnxref._loaded", {})
        stored = load_mnxref("test", data_dir=data_dir)
        assert stored is not ref
        assert stored.chem_id == ref.chem_id
        assert stored.chem_deprecated == ref.chem_deprecated
        assert stored.rxn_ec == ref.rxn_ec
        assert stored.names.keys == ref.names.keys

    def test_reference_is_built_only_from_complete_tables(self, tmp_path):
        source = tmp_path / "source"
        shutil.copytree(SOURCE, source)
        (source / "chem_depr.tsv").write_text("")
        with pytest.raises(ValueError, match="chem_depr"):
            load_mnxref("test", source_dir=source, data_dir=tmp_path / "target")
        assert not list((tmp_path / "target").rglob("*.npz"))


class TestAssign:
    def test_check_leaves_model_unchanged(self, ref):
        model = small_model()
        report = assign_metanetx_ids(model, mnxref=ref)
        assert state(model) == state(small_model())
        assert report.metabolites["new_id"].tolist() == report.metabolites["current"].tolist()

    def test_metabolite_statuses(self, ref):
        mets = assign_metanetx_ids(small_model(), mnxref=ref).metabolites
        first = mets.drop_duplicates("name").set_index("name")
        assert first["status"][["ATP", "ADP", "phosphate"]].tolist() == ["confirmed", "new", "update"]
        assert mets["proposed"][4] == "MNXM103"  # the successor over two steps
        expected = {
            "D-glucose": "other form of the same compound", "D-glucose 6-phosphate": "id is not in MNXref",
            "pyruvate": "another compound", "succinate": "hydrogen and charge differ",
            "malate": "several entries fit", "citrate": "several entries fit", "Gly": "one kind of evidence only",
            "unused compound": "entry is in no reaction", "unknown": "no candidate"}
        assert first["detail"][list(expected)].to_dict() == expected
        assert (mets["status"][11:17] == "open").all()

    def test_reaction_statuses(self, ref):
        rxns = assign_metanetx_ids(small_model(), mnxref=ref).reactions
        assert rxns["status"].tolist() == [
            "confirmed", "update", "new", "not eligible", "not eligible", "replace", "open"]
        assert rxns["proposed"][:3].tolist() == ["MNXR101", "MNXR102", "MNXR103"]
        assert rxns["detail"][3:5].tolist() == ["exchange", "pseudoreaction"]
        assert rxns["detail"][6] == "a metabolite has no candidate"

    def test_write_adds_and_updates_only(self, ref):
        model = small_model()
        report = assign_metanetx_ids(model, write=True, mnxref=ref)
        ids = mnx_ids(model)
        assert [ids[i] for i in (2, 3, 4, 5, 7)] == ["MNXM101", "MNXM102", "MNXM103", "MNXM105", "MNXM108"]
        assert ids == report.metabolites["new_id"].tolist()
        assert model.metabolites[3].annotation["kegg.compound"] == "C00008"

    def test_update_replaces_except_other_compounds(self, ref):
        model = small_model()
        assign_metanetx_ids(model, write=True, update=True, mnxref=ref)
        ids = mnx_ids(model)
        assert [ids[i] for i in (5, 6, 17)] == ["MNXM104", "MNXM106", "MNXM104"]
        assert ids[7] == "MNXM108"  # another compound is written after a decision only
        before = copy.deepcopy(state(model))
        assign_metanetx_ids(model, write=True, update=True, mnxref=ref)
        assert state(model) == before

    def test_update_needs_write(self, ref):
        with pytest.raises(ValueError, match="write"):
            assign_metanetx_ids(small_model(), update=True, mnxref=ref)

    def test_decisions_are_applied(self, ref, decisions):
        file = decisions(
            ("met", "pyruvate", "C3H3O3", "MNXM107", "accept", "", "test"),
            ("met", "citrate", "C6H5O7", "MNXM116", "reject", "", "test"),
            ("met", "ATP", "C10H12N5O13P3", "", "none", "", "test"),
            ("met", "Gly", "C2H5NO2", "", "defer", "", "test"),
            ("rxn", "ATPM", "", "MNXR104", "accept", "", "test"),
            ("met", "ADP", "C1", "MNXM101", "accept", "", "test"),
            ("met", "absent", "C1", "MNXM101", "accept", "", "test"))
        model = small_model()
        with pytest.warns(UserWarning, match="3 of 7 decisions"):
            report = assign_metanetx_ids(model, write=True, decision_file=file, mnxref=ref)
        ids = mnx_ids(model)
        assert (ids[7], ids[2], ids[3]) == ("MNXM107", "", "MNXM102")
        assert report.metabolites["status"][2] == "none"
        assert report.metabolites["proposed"][13] == "MNXM117"  # one of two equal entries is left
        assert report.ignored_decisions["problem"].tolist() == [
            "the formula or equation has changed", "the formula or equation has changed",
            "no metabolite with this name"]

    def test_reaction_decisions_are_applied(self, ref, decisions):
        file = decisions(
            ("rxn", "ATPM", "ATP[c] + H2O[c] = ADP[c] + H+[c] + phosphate[c]", "MNXR104", "accept", "", "test"),
            ("rxn", "GLCt", "D-glucose[e] = D-glucose[c]", "MNXR103", "reject", "", "test"),
            ("rxn", "HEX", "ATP[c] + D-glucose[c] = ADP[c] + D-glucose 6-phosphate[c] + H+[c]", "", "none", "", "test"))
        model = small_model()
        report = assign_metanetx_ids(model, write=True, decision_file=file, mnxref=ref)
        assert report.ignored_decisions.empty
        assert report.reactions["status"].tolist() == [
            "none", "update", "open", "not eligible", "not eligible", "replace", "open"]
        ids = [r.annotation.get("metanetx.reaction", "") for r in model.reactions]
        assert ids == ["", "MNXR102", "", "", "", "MNXR104", ""] == report.reactions["new_id"].tolist()

    def test_model_changes_are_listed(self, ref, decisions, tmp_path):
        # The first is marked, the second not, the third does not apply
        file = decisions(
            ("met", "pyruvate", "C3H3O3", "MNXM107", "accept", "should be lactate", "test", "yes"),
            ("met", "Gly", "C2H5NO2", "MNXM118", "accept", "", "test", ""),
            ("met", "ADP", "C1", "MNXM101", "accept", "", "test", "yes"))
        with pytest.warns(UserWarning, match="decisions"):
            report = assign_metanetx_ids(
                small_model(), decision_file=file, report_file=tmp_path / "changes", mnxref=ref)
        assert report.model_changes[["name", "note"]].values.tolist() == [["pyruvate", "should be lactate"]]
        assert (tmp_path / "changes_model_changes.tsv").is_file()
        assert assign_metanetx_ids(small_model(), mnxref=ref).model_changes.empty

    def test_decision_file_is_checked(self, ref, decisions):
        with pytest.raises(ValueError, match="row 2 has an unknown type or decision"):
            assign_metanetx_ids(
                small_model(), decision_file=decisions(("met", "ATP", "", "MNXM101", "yes", "", "")), mnxref=ref)

    def test_review_page_has_open_cards(self, ref, tmp_path):
        report = assign_metanetx_ids(small_model(), review_file=tmp_path / "review.html", mnxref=ref)
        cards = cards_of(tmp_path / "review.html")
        names = {card["name"] for card in cards}
        assert names == set(report.metabolites["name"][report.metabolites["needs_decision"]])
        assert {"pyruvate", "malate", "citrate"} <= names
        assert "unknown" not in names
        # MNXref has two equal entries for citrate; malate has a form without stereochemistry
        assert [card["name"] for card in cards if card["isEqual"]] == ["citrate"]

    def test_review_page_has_reactions(self, ref, tmp_path):
        model = small_model()
        model.reactions.HEX.annotation["metanetx.reaction"] = "MNXR104"
        report = assign_metanetx_ids(model, review_file=tmp_path / "review.html", mnxref=ref)
        assert report.reactions["needs_decision"].tolist() == [True] + 6 * [False]
        card, = (card for card in cards_of(tmp_path / "review.html") if card["type"] == "rxn")
        assert card["name"] == "HEX"
        assert {"MNXR101", "MNXR104"} >= {entry["id"] for entry in card["entries"]} >= {"MNXR101"}

    def test_report_files_are_written(self, ref, tmp_path):
        assign_metanetx_ids(small_model(), report_file=tmp_path / "report.tsv", mnxref=ref)
        assert len(pd.read_csv(tmp_path / "report_mets.tsv", sep="\t")) == 18
        assert (tmp_path / "report_rxns.tsv").is_file()

    def test_database_ids_are_one_kind_of_evidence(self, ref):
        model = small_model()
        met = model.metabolites[16]
        met.formula, met.charge = "C4H2O4", -2
        met.annotation = {"kegg.compound": "C00122", "chebi": "CHEBI:29806"}
        row = assign_metanetx_ids(model, mnxref=ref).metabolites.iloc[16]
        assert (row["status"], row["detail"], row["candidates"]) == ("open", "one kind of evidence only", "MNXM113")

    def test_structures_are_evidence(self, ref):
        model = small_model()
        model.metabolites[8].annotation = {"inchi": INCHI_LACTATE}
        row = assign_metanetx_ids(model, mnxref=ref).metabolites.iloc[8]
        assert (row["proposed"], row["evidence"]) == ("MNXM108", "several kinds of evidence")

    def test_three_directions_are_an_option(self, ref):
        # Without a formula (S)-lactate has its name, KEGG id and reaction
        model = small_model()
        model.metabolites[8].formula = ""
        assert assign_metanetx_ids(model, mnxref=ref).metabolites["status"][8] == "new"
        row = assign_metanetx_ids(model, directions=False, mnxref=ref).metabolites.iloc[8]
        assert (row["status"], row["candidates"]) == ("open", "MNXM108")

    def test_antiport_is_evidence(self, ref):
        # ATP is in both compartments of the reaction
        model = small_model()
        for i, name in ((15, "ATP"), (16, "(S)-lactate")):
            model.metabolites[i].name, model.metabolites[i].compartment = name, "e"
            model.metabolites[i].annotation = {}
        model.metabolites[15].formula = METS[2][1]
        model.metabolites[8].formula = model.metabolites[16].formula = ""
        model.remove_reactions(["LDH", "REST"])
        rxn = cobra.Reaction("antiport")
        model.add_reactions([rxn])
        rxn.add_metabolites({model.metabolites[i]: c for i, c in ((2, -1), (16, -1), (15, 1), (8, 1))})
        report = assign_metanetx_ids(model, mnxref=ref)
        assert report.metabolites["proposed"][8] == "MNXM108"
        assert report.reactions["proposed"].iloc[-1] == "MNXR109"

    def test_name_of_another_entry_needs_decision(self, ref):
        # KEGG id and structure are of (S)-malate, the name is of the entry malate
        model = small_model()
        model.metabolites[12].annotation["inchi"] = INCHI_MALATE
        row = assign_metanetx_ids(model, mnxref=ref).metabolites.iloc[12]
        assert (row["status"], row["detail"]) == ("open", "name belongs to another entry")

    def test_decisions_about_protons_are_listed(self, ref, decisions):
        with pytest.warns(UserWarning, match="decisions"):
            report = assign_metanetx_ids(
                small_model(), decision_file=decisions(("met", "H+", "H", "", "none", "", "test")), mnxref=ref)
        assert report.metabolites["status"][0] == "confirmed"
        assert report.ignored_decisions["problem"].tolist() == ["H+ and water have a fixed entry"]

    def test_decision_replaces_more_specific_id(self, ref, decisions):
        # The present id has the stereochemistry that the decided entry lacks
        file = decisions(("met", "malate", "C4H4O5", "MNXM115", "accept", "", "test"))
        model = small_model()
        model.metabolites[12].annotation["metanetx.chemical"] = "MNXM114"
        changed = copy.deepcopy(ref)
        changed.chem_inchikey[changed.chem_index["MNXM115"]] = "BJEPYKJPYRNKOW-UHFFFAOYSA-L"
        report = assign_metanetx_ids(model, write=True, decision_file=file, mnxref=changed)
        assert report.metabolites["new_id"][12] == "MNXM115"

    def test_several_ids_need_update(self, ref):
        # MNXM901 has the successor MNXM103, and MNXM104 is another compound
        def model():
            model = small_model()
            model.metabolites[4].annotation["metanetx.chemical"] = ["MNXM901", "MNXM104"]
            return model
        first, second = model(), model()
        row = assign_metanetx_ids(first, write=True, mnxref=ref).metabolites.iloc[4]
        assert row["status"] == "replace"
        assert row["new_id"] == row["current"]
        assert mnx_ids(first)[4] == ["MNXM901", "MNXM104"]
        assign_metanetx_ids(second, write=True, update=True, mnxref=ref)
        assert mnx_ids(second)[4] == "MNXM103"

    def test_metabolite_ids_are_identifiers(self, ref):
        # Without annotations, only the KEGG id leads from Gly to glycine
        candidates = []
        for ids in (None, [f"{id}_{'e' if i == 17 else 'c'}" for i, id in enumerate(KEGG_IDS)]):
            model = small_model(ids)
            for met in model.metabolites:
                met.annotation = {}
            candidates.append(assign_metanetx_ids(model, mnxref=ref).metabolites["candidates"][14])
        assert candidates == ["", "MNXM118"]

    def test_charges_that_are_all_zero_are_ignored(self, ref):
        reports = []
        for charge in (None, 0):
            model = small_model()
            for met in model.metabolites:
                met.charge = charge
            reports.append(assign_metanetx_ids(model, mnxref=ref).metabolites)
        pd.testing.assert_frame_equal(*reports)
        assert reports[0]["proposed"][2] == "MNXM101"

    def test_missing_values(self, ref):
        # NaN as charge, no compartments, and pairs of qualifier and identifier
        expected = assign_metanetx_ids(small_model(), mnxref=ref)
        model = small_model()
        model.metabolites[16].charge = float("nan")
        for met in model.metabolites[:17]:
            met.compartment = None
            met.annotation = {key: [["is", value]] for key, value in met.annotation.items()}
        report = assign_metanetx_ids(model, mnxref=ref)
        assert report.metabolites["status"].tolist() == expected.metabolites["status"].tolist()
        assert report.reactions["status"].tolist() == expected.reactions["status"].tolist()

    def test_main_name_of_another_structure_needs_decision(self, ref):
        # The id and the structure are those of (S)-lactate; two entries have the name
        model = small_model()
        model.metabolites[8].name = "lactic acid"
        model.metabolites[8].annotation = {"kegg.compound": "C00186", "inchikey": "JVTAAEKCZFNVCJ-REOHCLBHSA-M"}
        assert assign_metanetx_ids(model, mnxref=ref).metabolites["proposed"][8] == "MNXM108"
        # It is the main name of the other entry, which has another structure
        changed = copy.deepcopy(ref)
        other = changed.chem_index["MNXM109"]
        changed.chem_name[other] = "lactic acid"
        changed.chem_inchikey[other] = "AAAAAAAAAAAAAA-UHFFFAOYSA-N"
        report = assign_metanetx_ids(model, mnxref=changed)
        assert report.metabolites["detail"][8] == "name belongs to another entry"

    def test_order_of_metabolites_does_not_matter(self, ref):
        model = small_model()
        expected = assign_metanetx_ids(model, mnxref=ref)
        model.metabolites.reverse()
        report = assign_metanetx_ids(model, mnxref=ref)
        columns = ["id", "status", "proposed"]
        assert report.metabolites[columns].values.tolist() == expected.metabolites[columns].values.tolist()[::-1]
        assert report.reactions[columns].values.tolist() == expected.reactions[columns].values.tolist()

    def test_decisions_distinguish_equal_names(self, ref, decisions):
        # Two compounds with one name in a compartment: the id is part of the name
        model = small_model()
        model.metabolites[16].name, model.metabolites[16].formula = "pyruvate", "C3H3O3"
        file = decisions(("met", "pyruvate (s_0008)", "C3H3O3", "MNXM107", "accept", "", "test"))
        report = assign_metanetx_ids(model, decision_file=file, mnxref=ref)
        assert report.metabolites["evidence"][7] == "decision"
        assert report.metabolites["evidence"][16] != "decision"
        assert report.ignored_decisions.empty

    def test_empty_strings_are_no_files(self, ref, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assign_metanetx_ids(small_model(), decision_file="", review_file="", report_file="", mnxref=ref)
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize("formulas", [("H1", "H2O1"), ("", "")])
    def test_protons_and_water_are_found_without_plain_formula(self, ref, formulas):
        expected = assign_metanetx_ids(small_model(), mnxref=ref)
        model = small_model()
        for met, formula in zip(model.metabolites, formulas, strict=False):
            met.formula = formula
        report = assign_metanetx_ids(model, mnxref=ref)
        assert report.reactions["status"].tolist() == expected.reactions["status"].tolist()


def test_identifiers_are_translated(ref):
    def translate(*args):
        return map_ids_via_mnxref(*args, mnxref=ref)
    assert translate("metabolites", ["C00031", "C99999"], "kegg.compound", "chebi") == [["4167"], []]
    assert translate("metabolites", "CHEBI:4167", "chebi", "metanetx.chemical") == [["MNXM104"]]
    assert translate("metabolites", "MNXM903", "metanetx.chemical", "kegg.compound") == [["C00002", "C00008"]]
    assert translate("reactions", "MNXR901", "metanetx.reaction", "kegg.reaction") == [["R00703"]]
    # The reference has no identifiers of this database
    assert translate("metabolites", "C00031", "kegg.compound", "kegg.drug") == [[]]
    with pytest.raises(ValueError, match="source and target"):
        translate("reactions", "R00299", "kegg.reaction", "chebi")


class TestKegg:
    def map(self, ref, model=None, kegg=None, **options):
        return map_kegg_to_model(model or small_model(), kegg or kegg_model(), mnxref=ref, **options)

    def test_kegg_reactions_get_model_metabolites(self, ref):
        model, kegg = small_model(), kegg_model()
        before = copy.deepcopy((state(model), state(kegg)))
        mapped, report = self.map(ref, model, kegg)
        assert (state(model), state(kegg)) == before
        rxns = report.reactions
        assert rxns["status"].tolist() == STATUSES
        assert rxns["matches"][[0, 3]].tolist() == ["HEX", "LDH"]
        assert [r.id for r in mapped.reactions[-2:]] == ["R90001", "R90002"]
        # Only the unknown compound is added
        assert len(mapped.metabolites) == len(model.metabolites) + 1
        assert (mapped.metabolites[-1].id, mapped.metabolites[-1].name) == ("C09999", "unknown (C09999)")
        assert mapped.compartments == model.compartments
        # Hydrolysis of ATP and oxidation of lactate release one H+ each
        assert balance_of(mapped, "R90001") == [2, -1, -1, 1, 1]
        # The gene of the removed duplicate is not used elsewhere
        assert sorted(g.id for g in mapped.genes) == ["g1", "k2"]
        assert rxns["gene_reaction_rule"][0] == "k1"
        assert mapped.reactions.HEX.annotation["kegg.reaction"] == "R00299"
        assert mapped.reactions.R90001.notes["origin"] == "KEGG"
        # The objects belong together and the solver has the same equations
        for met in mapped.metabolites:
            assert met.model is mapped
            assert met.reactions == {r for r in mapped.reactions if met in r.metabolites}
        proton = mapped.constraints["s_0001"]
        variable = mapped.reactions.R90001.forward_variable
        assert proton.get_linear_coefficients([variable])[variable] == 2

    def test_models_with_kegg_ids_are_matched(self, ref):
        ids = [*KEGG_IDS[:-1], "C00031_e"]
        mapped, report = self.map(ref, small_model(ids))
        assert report.reactions["status"].tolist() == STATUSES
        assert [m.id for m in mapped.metabolites[:len(ids)]] == ids

    def test_genes_missing_in_the_model_are_reported(self, ref):
        # HEX gets the gene of R00299, LDH has g1 only
        model = small_model()
        model.reactions.HEX.gene_reaction_rule = "g1 or k1"
        assert self.map(ref, model)[1].reactions["missing_genes"].tolist() == ["", "", "", "k2"]

    def test_kegg_duplicates_can_stay(self, ref):
        mapped, _ = self.map(ref, remove_duplicates="none", balance_protons=False)
        assert len(mapped.reactions) == 11
        assert balance_of(mapped, "R90001")[0] == 0

    def test_kegg_metabolites_are_added_to_compartment(self, ref):
        mapped, report = self.map(ref, comp="e", remove_duplicates="comp")
        first = report.reactions.iloc[0]
        assert (first["detail"], first["status"]) == ("same equation in another compartment", "mapped")
        assert not first["is_removed"]
        mets = report.metabolites.set_index("kegg_id")
        assert mets["is_added"]["C00002"]
        assert re.fullmatch(r"s_00(19|2\d)", mets["model_id"]["C00002"])
        added = mapped.metabolites.get_by_id(mets["model_id"]["C00002"])
        assert (added.compartment, added.formula, added.annotation["kegg.compound"]) == ("e", METS[2][1], "C00002")
        # Glucose is in this compartment already
        assert mets["model_id"]["C00031"] == "s_0018"

    def test_kegg_compartments_are_kept(self, ref):
        # The names of the compartments agree, their ids do not
        mapped, report = self.map(ref, kegg=kegg_in_two_compartments())
        rxns = report.reactions.set_index("id")
        assert rxns["has_compartment"].all()
        assert rxns["status"]["R00299"] == "duplicate"
        # The model has this reaction in the cytosol only
        assert rxns.loc["R00299_x", ["status", "detail", "matches", "is_removed"]].tolist() == [
            "mapped", "same equation in another compartment", "HEX", False]
        assert {m.compartment for m in mapped.reactions.R00299_x.metabolites} == {"e"}
        # Transport of glucose is in the model, that of pyruvate is not
        assert rxns["matches"]["R90010"] == "GLCt"
        assert rxns.loc["R90011", ["status", "matches", "balance"]].tolist() == ["mapped", "", "balanced"]

    def test_kegg_duplicates_in_any_compartment_can_be_removed(self, ref):
        rxns = self.map(ref, kegg=kegg_in_two_compartments(), remove_duplicates="model")[1].reactions
        assert rxns["is_removed"][rxns["id"].str.startswith("R00299")].all()

    def test_kegg_compartments_can_be_named(self, ref):
        kegg = kegg_in_two_compartments(names=("Cyto", "Outside"))
        with pytest.raises(ValueError, match="no compartment for 'y', 'x'"):
            self.map(ref, kegg=kegg)
        report = self.map(ref, kegg=kegg, comp={"Cyto": "c", "x": "e"})[1]
        assert report.reactions["has_compartment"].all()
        assert set(report.metabolites["compartment"]) == {"c", "e"}
        # One compartment for all is accepted too, and is no information
        assert not self.map(ref, kegg=kegg, comp="c")[1].reactions["has_compartment"].any()
        with pytest.raises(ValueError, match="no compartment 'z'"):
            self.map(ref, kegg=kegg, comp="z")

    def test_kegg_compartments_without_names(self, ref):
        # The ids of the compartments are the names of those in the model
        kegg = kegg_in_two_compartments("Cytosol", "Extracellular", names=("", ""))
        report = self.map(ref, kegg=kegg)[1]
        assert report.reactions["has_compartment"].all()
        assert set(report.metabolites["compartment"]) == {"c", "e"}

    def test_model_without_compartments_and_names(self, ref):
        model, kegg = small_model(), kegg_model()
        for met in model.metabolites:
            met.compartment = None
        model._compartments = {}
        for met in kegg.metabolites:
            met.name = None
        mapped, report = self.map(ref, model, kegg)
        assert set(report.metabolites["compartment"]) == {"c"}
        assert mapped.metabolites.C09999.compartment == "c"

    def test_kegg_models_with_mixed_information(self, ref):
        # One compartment is that of the model, the other is the placeholder of KEGG models
        rxns = self.map(ref, kegg=kegg_in_two_compartments("s", names=("", "Extracellular")))[1].reactions
        rxns = rxns.set_index("id")
        assert not rxns["has_compartment"]["R00299"]
        assert rxns["has_compartment"]["R00299_x"]
        assert not rxns["is_removed"]["R00299_x"]

    def test_kegg_reactions_in_the_model_keep_their_compartment(self, ref):
        # The KEGG reactions were merged into the model before
        model = small_model()
        model.merge(kegg_in_two_compartments("c", "e"))
        before = copy.deepcopy(state(model))
        mapped, report = map_kegg_to_model(model, mnxref=ref)
        assert state(model) == before
        rxns = report.reactions.set_index("id")
        assert rxns["has_compartment"].all()
        assert rxns["is_removed"]["R00299"]
        assert not rxns["is_removed"]["R00299_x"]
        assert set(mapped.compartments) == {"c", "e"}
        assert "R00299" not in mapped.reactions
        assert not any(m.id.startswith("C0") for m in mapped.metabolites)
        for met in mapped.metabolites:
            assert met.reactions == {r for r in mapped.reactions if met in r.metabolites}

    def test_kegg_model_can_be_added_twice(self, ref):
        # C09999 is not in the model and gets one metabolite per compartment
        first, _ = self.map(ref, comp="c")
        second, _ = self.map(ref, first, comp="e", remove_duplicates="comp")
        assert sorted(m.compartment for m in second.metabolites if m.id.startswith("C09999")) == ["c", "e"]

    def test_repeated_kegg_model_adds_nothing(self, ref):
        first, _ = self.map(ref)
        second, report = self.map(ref, first)
        assert [r.id for r in second.reactions] == [r.id for r in first.reactions]
        assert [m.id for m in second.metabolites] == [m.id for m in first.metabolites]
        assert (report.reactions["status"] == "duplicate").sum() == 4

    def test_own_reaction_with_kegg_id_is_kept(self, ref):
        # R00200 has the equation of HEX and only metabolites of the model
        model = small_model()
        rxn = model.reactions.ATPM
        rxn.subtract_metabolites(rxn.metabolites)
        rxn.add_metabolites(model.reactions.HEX.metabolites)
        rxn.id = "R00200"
        mapped, _ = self.map(ref, model)
        assert {r.id for r in model.reactions} <= {r.id for r in mapped.reactions}

    def test_unused_compartment_is_reported(self, ref):
        with pytest.warns(UserWarning, match="'c' is not used") as warned:
            self.map(ref, kegg=kegg_in_two_compartments(), comp="c")
        assert warned[0].filename == __file__

    def test_open_kegg_metabolites_are_on_the_review_page(self, ref, tmp_path):
        # Glucose without KEGG id and another formula is open
        _, report = self.map(ref, model_with_open_glucose(), review_file=tmp_path / "kegg.html")
        assert report.metabolites.set_index("kegg_id")["status"]["C00031"] == "open"
        cards = cards_of(tmp_path / "kegg.html")
        # C09999 has the name of a metabolite of the model, but nothing else
        assert [(c["name"], c["type"]) for c in cards] == [("C00031", "kegg"), ("C09999", "kegg")]
        assert cards[0]["entries"][0]["id"] == "D-glucose"

    def test_kegg_decisions_are_applied(self, ref, decisions):
        file = decisions(
            ("kegg", "C00031", "D-Glucose", "D-glucose", "accept", "", "test"),
            ("kegg", "C00022", "Pyruvate", "", "none", "", "test"),
            ("kegg", "C00008", "ADP", "ADP", "reject", "", "test"),
            ("kegg", "C09999", "unknown", "absent", "accept", "", "test"),
            ("met", "ATP", "C10H12N5O13P3", "MNXM101", "accept", "", "test"))
        model = model_with_open_glucose()
        with pytest.warns(UserWarning, match="1 of 4 decisions"):
            _, report = self.map(ref, model, decision_file=file)
        status = report.metabolites.set_index("kegg_id")["status"]
        assert status[["C00031", "C00022", "C00008"]].tolist() == ["mapped", "not in model", "not in model"]
        assert report.ignored_decisions["problem"].tolist() == ["the model has no metabolite with this name"]
        # The same file is read by assign_metanetx_ids, which uses its own decisions
        report = assign_metanetx_ids(model, decision_file=file, mnxref=ref)
        assert report.ignored_decisions.empty
        assert report.metabolites["evidence"][2] == "decision"

    def test_last_kegg_decision_is_used(self, ref, decisions):
        accept = ("kegg", "C00031", "D-Glucose", "D-glucose", "accept", "", "test")
        keep = ("kegg", "C00031", "Glucose", "", "none", "", "test")
        later = ("kegg", "C00031", "D-Glucose", "", "defer", "", "test")

        def status(*rows, **options):
            report = self.map(ref, model_with_open_glucose(), decision_file=decisions(*rows), **options)[1]
            return report.metabolites.set_index("kegg_id")["status"]["C00031"]
        assert status(accept, keep) == "not in model"
        assert status(keep, accept) == "mapped"
        assert status(accept, later) == "open"
        assert status(accept, pairs={"C00031": ""}) == "not in model"  # pairs take precedence

    def test_localised_kegg_models_are_matched(self, ref):
        # Numbered compartments that have the ids as names
        report = self.map(ref, kegg=kegg_in_two_compartments("1", "2", names=("c", "e")))[1]
        assert report.reactions["has_compartment"].all()
        assert set(report.metabolites["compartment"]) == {"c", "e"}

    def test_kegg_pairs_can_be_decided(self, ref):
        report = self.map(ref, pairs={"C09999": "Gly", "C00002": ""})[1]
        mets = report.metabolites.set_index("kegg_id")
        assert mets["model_name"]["C09999"] == "Gly"
        assert mets["status"]["C00002"] == "not in model"
        with pytest.raises(ValueError, match="'absent' does not fit"):
            self.map(ref, pairs={"C09999": "absent"})

    def test_kegg_models_need_no_id(self, ref):
        mapped, report = self.map(ref, kegg=kegg_model(None))
        assert report.reactions["status"].tolist() == STATUSES
        assert mapped.reactions.R90001.notes["origin"] == "KEGG"

    def test_model_with_kegg_metabolites_in_no_reaction(self, ref):
        model = small_model()
        model.add_metabolites([cobra.Metabolite("C00118", compartment="c")])
        mapped, report = map_kegg_to_model(model, mnxref=ref)
        assert report.reactions.empty
        assert len(mapped.metabolites) == len(METS)

    def test_kegg_model_can_have_other_metabolites(self, ref):
        # Some KEGG equations have a participant without KEGG id
        kegg = kegg_model()
        kegg.reactions.R90002.add_metabolites({cobra.Metabolite("n", compartment="s"): 1})
        kegg.reactions.R00299.add_metabolites({cobra.Metabolite("n2", name="n2", compartment="s"): 1e-12})
        mapped, _ = self.map(ref, kegg=kegg)
        assert "n2" in mapped.metabolites
        assert mapped.metabolites.n in mapped.reactions.R90002.metabolites

    def test_kegg_model_is_required(self, ref):
        with pytest.raises(ValueError, match="no metabolites with KEGG ids"):
            map_kegg_to_model(small_model(), mnxref=ref)
        with pytest.raises(ValueError, match="All metabolites"):
            map_kegg_to_model(kegg_model(), mnxref=ref)
        with pytest.raises(ValueError, match="remove_duplicates"):
            self.map(ref, remove_duplicates="all")
