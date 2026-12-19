# Cross-language parity checks

These tests answer one question: **does raven-toolbox still agree with MATLAB
RAVEN?** Cross-language agreement is otherwise only reported in study documents,
where nothing fails if it stops being true.

Run them with:

```bash
pytest -m parity
```

They are marked so the default suite stays fast and self-contained; nothing here
is required for raven-toolbox to be correct on its own terms.

## What "agree" means

"Identical output" is achievable for some functions and meaningless for others,
so the checks are written in three tiers. Putting a function in the wrong tier
produces either a flaky test or a vacuous one.

### Tier 1 — exact

Deterministic transformations of a model or a file: I/O round-trips, task-list
parsing, gene-association normalisation, elemental balance, identifier sorting,
model merging, reversibility splitting, KEGG table parsing. Values must match.
A disagreement means one implementation is wrong.

*Exact* means semantically exact, not byte-identical. RAVEN and
raven-toolbox both write valid YAML but differ in key order and quoting style,
which carries no meaning; comparing bytes would test the serialiser's habits
rather than the model.

### Tier 2 — set-level

Mixed-integer results: ftINIT extraction, gap-filling, compartment assignment.
These problems have many optima of equal objective value, so a different
answer is not a wrong answer. What can be checked is *drift*: today's result
against the result that was last inspected and accepted.

Nothing records an ftINIT extraction baseline this way yet. An ftINIT
drift check (baseline + recording script) is open work; see
`docs/reference/todo.md`.

### Tier 3 — statistical

Flux and random sampling. Two runs of the *same* implementation differ. Compare
distributions at a fixed seed, never individual samples.

## Where the reference values come from

Two sources, with different trade-offs:

1. **RAVEN's own artefacts** (`test_yaml_interop.py`). RAVEN's repository
   contains models written by MATLAB RAVEN itself. Reading them with
   raven-toolbox is a genuine cross-language check that needs no MATLAB
   installation — but it does need a RAVEN checkout, so these tests skip unless
   `RAVEN_ROOT` points at one:

   ```bash
   git clone --depth 1 -b develop https://github.com/CompMetEng/RAVEN
   RAVEN_ROOT=$PWD/RAVEN pytest -m parity
   ```

   RAVEN is a separate repository, so those files are **read where they
   are** and never copied into this repository.

2. **Recorded oracles** (`test_oracles.py`). For behaviour that cannot be
   inferred from a file — what `checkTasks` reports, how `getElementalBalance`
   grades a reaction — MATLAB has to be run once and its answers recorded.
   `scripts/parity/generate_oracles.m` does that, reading the fixtures in
   `tests/data/parity/` (authored here, so no GPL material is involved) and
   writing JSON into `tests/data/parity/oracles/`. Those tests skip when the
   oracle file is absent, so a checkout without them still passes.

   To regenerate, in MATLAB with RAVEN on the path:

   ```matlab
   cd scripts/parity
   generate_oracles
   ```

   Commit the resulting JSON, and note the RAVEN commit it came from in
   `oracles/PROVENANCE.md`.

## Lipid conversion (`test_lipids_parity.py`)

The lipid conversion (`raven_toolbox.lipids`, RAVEN's `src/lipids`) is tier 1: `slimer` and
`setLipidComposition` are deterministic, so both implementations must give the same model from
the same config and pooled model. The checks run in both directions, because neither side
should be the reference by default:

1. **MATLAB oracle** (`lipids_composition.json`, `lipids_slime.json`). The fixture is a toy
   pooled model with its config and tables in `tests/data/parity/lipids/` (authored here).
   `generate_oracles('lipids')` runs MATLAB's `setLipidComposition` (condition `HIGH`) and
   `slimer` (condition `REF`) on it and records ids, bounds, stoichiometry, names and formulas.
   The Python tests assert that this package gives the same. The oracles have their own
   `oracles/PROVENANCE_lipids.md`, so regenerating them does not change the provenance of the
   others:

   ```matlab
   addpath(genpath('<RAVEN checkout>/src'))
   cd scripts/parity
   generate_oracles('lipids')
   ```

2. **Fixture copies in RAVEN** (`test_raven_fixtures_agree`, needs `RAVEN_ROOT` and a RAVEN
   that has the lipid functions). RAVEN's `tests/function_tests/test_data/lipids/` holds copies
   of the fixture, plus `pooled_high.yml` and `slime.yml`, which this package wrote. The test
   asserts that the copies are byte-identical to the fixture here and that this package still
   writes the same models. RAVEN's `tLipids` then compares its own result with those two
   files. A change to the Python conversion that RAVEN does not follow fails in one of the
   two places; a change to the fixture has to be made in both repositories.

3. **yeast-GEM** (`test_yeast_gem_agrees_with_matlab`, needs `LIPIDS_PARITY_DIR`). The toy
   model has no split reactions and four expansions, so it does not exercise the search over
   the chain combinations of a genome-scale model. The same comparison on yeast-GEM needs a
   directory with `config.yml` (and its `lipids/` tables), `pooled.yml`, and `slime.yml`. The
   first two come from `unslimer` on yeast-GEM; `slime.yml` must be written by *MATLAB*
   (`writeYAMLmodel(slimer(readYAMLmodel('pooled.yml'), readLipidConfig('config.yml')),
   'slime.yml')`), otherwise the test compares this package with itself. RAVEN's `tLipids`
   runs the opposite comparison when `LIPIDS_PARITY_DIR` holds a `slime.yml` written by
   Python. Both runs are not part of CI; they were run when the functions were written and
   agree on all 3,978 reactions and 2,725 metabolites: `diff_models` (coefficients, bounds,
   gene rules, formulas, charges, compartments) and also names, subsystems, notes and
   annotations (SBO terms), which `diff_models` does not compare.

Two things that look like differences are not. RAVEN's `addRxns` writes coefficients through
an equation text that keeps only some digits, so MATLAB's `slimer` sets the coefficients of the
reactions it adds afterwards; a comparison that fails at 1e-5 on the split reactions means that
step is missing. And `readYAMLmodel` of a model whose last metabolite has no reaction needs
`S` at the full size of the model (fixed in RAVEN together with the lipid functions).

## Biomass with given molar masses (`test_biomass_parity.py`)

`sum_biomass` and RAVEN's `getBiomassFractions` are tier 1. The fixture `biomass_lipid.yml` has a
lipid pseudoreaction with a class that has R groups in its formula. `generate_oracles('biomass')`
runs `getBiomassFractions` on it with four settings (the mass from the formula, a given molar
mass, a given mass with the offset of `mw_minus_water`, and the strategy `grams`, which ignores
given masses) and records the fractions in `biomass_metabolite_mass.json`, with the RAVEN commit
in `oracles/PROVENANCE_biomass.md`. The test gives Python the same four settings and compares at
a relative 1e-9.

## Determinism

`test_determinism.py` is not cross-language: it checks that raven-toolbox gives
the *same* answer twice — including in a second process. Python randomises
string hashing per process, so a set iterated to build constraint rows gives a
stable answer within one run and a different one in the next; repeating the call
in-process cannot see that, so one test runs the computation under three
`PYTHONHASHSEED` values through `_hashseed_worker.py` and compares digests.

It lives here because it protects the same property the parity tiers do.

## What is enforced today

- Every RAVEN-authored model loads and round-trips without losing RAVEN's own
  fields (tier 1).
- The deterministic paths return the same answer twice.
- The lipid conversion gives the same toy model as MATLAB RAVEN, from recorded oracles and
  from the fixture copies in RAVEN (tier 1); the yeast-GEM comparison is run by hand.
- `test_genome_scale.py`, on a licensed nightly runner, checks that a
  genome-scale ftINIT extraction (`run_ftinit`) has not drifted from its
  recorded baseline (tier 2) — once a baseline exists; see
  `test_extraction_overlaps_the_recorded_baseline`'s skip message until the
  first successful nightly run produces one.

Still only *reported*, not enforced: the genome-scale Human-GEM, yeast and
multi-organism *comparisons against MATLAB RAVEN* in raven-gecko-parity and
raven-docs (the nightly job above is a regression guard on this package, not a
cross-language check — same distinction as tier 1's baseline), and any small-model
extraction drift check; an ftINIT drift check is open, see
`docs/reference/todo.md`. Tier 3 has a stated contract and no tests yet.
