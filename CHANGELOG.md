# Changelog

## Unreleased

### MetaNetX identifiers

* New: `annotation.assign_metanetx_ids` chooses a MetaNetX entry for the metabolites and reactions of a model and compares it with the ids that the model has. It changes the model only with `write` (missing and deprecated ids) and `update` (ids that disagree). Metabolite ids of BiGG, SEED, MetaCyc or KEGG count as identifiers
* Add the option `review_file` to `assign_metanetx_ids`: it writes an HTML page on which the open cases are decided and saved to a file. RAVEN reads and writes the same file
* Add the option `decision_file` to `assign_metanetx_ids`: it applies the saved decisions, as long as the formula or equation is the same as at the time of the decision
* Add the option `directions` to `assign_metanetx_ids`: it also chooses an entry if the name and two other directions of evidence (identifiers, structure, reactions, enzymes or pathways) agree on it and none points to another entry (on by default). With `False` these entries are only proposed
* Add the field `model_changes` to the report of `assign_metanetx_ids`: it lists the decisions that are marked on the review page with "The model should change"
* New: `annotation.map_kegg_to_model` rewrites reactions with KEGG ids, for example from `get_kegg_model_for_organism`, with the metabolites of a model, and removes the reactions that the model has already
* Add the option `comp` to `map_kegg_to_model`: KEGG reactions keep their compartments if these match those of the model by id or name; `comp` pairs compartments that differ, or gives the compartment for reactions without compartment information
* Add the option `remove_duplicates` to `map_kegg_to_model`: `"auto"` compares a KEGG reaction with compartment information within its compartment, and one without in all compartments; `"comp"` and `"model"` apply one of the two to all reactions, and `"none"` removes none
* Add the column `missing_genes` to the reaction report of `map_kegg_to_model`: the genes of a duplicate KEGG reaction that the matching reactions of the model lack
* Add the option `review_file` to `map_kegg_to_model`: it writes an HTML page on which the KEGG metabolites with an uncertain match are paired with metabolites of the model
* Add the option `decision_file` to `map_kegg_to_model`: it applies the pairs saved on that page. One file can hold the decisions of both functions
* New: `annotation.map_ids_via_mnxref` translates identifiers between databases with MNXref
* New: `annotation.load_mnxref` downloads the tables of one MNXref release (4.5 by default) from metanetx.org on first use and stores them as one file

### Fixes

* Close the other uptakes in `set_exchange_bounds` when the exchange reactions are not all written in the same direction, as in an ecModel (was: `close_others` was set to False, with a warning) (CompMetEng/RAVEN#82)
* Keep the exchange reaction of `prot_pool` open in `set_exchange_bounds` with `close_others`, unless the metabolite is selected

## 3.0.0 (2026-12-23)

First stable release of raven-toolbox 3, the counterpart of RAVEN 3, with CRHMC flux sampling, HiGHS as the free default solver, the `lipids` package and defaults that match RAVEN. Changes are relative to 3.0.0b3; the sections 3.0.0b1 to 3.0.0b3 of `CHANGELOG.md` list the earlier changes since 0.4.0.

### Breaking changes

#### Solvers

* Set the default solver of cobra to Gurobi if licensed, otherwise HiGHS, when raven_toolbox is imported (was: GLPK); `RAVEN_PYTHON_SOLVER` overrides it
* Set the default tolerance of cobra to 1e-9 when raven_toolbox is imported (was: 1e-7)
* Limit the default number of processes of cobra to the CPUs that the process may use (was: the CPUs of the machine less one)
* Use HiGHS in `run_ftinit` for every model that is not on the Gurobi interface (was: GLPK or an error); `backend="glpk"` selects GLPK
* Require `highspy` 1.10 and cobra 0.29.1 or later (was: no `highspy`, cobra 0.29)

#### Analysis

* Use `"crhmc"` as the default method of `random_sampling`, and `None` as `thinning` and `warmup` (was: `"achr"`, 100, 1000) (#220)
* Change the default `thinning` of `random_sampling(..., method="achr")` to 1000 (was: 100)
* Change `method="random_objective"` of `random_sampling`: a seed gives the same samples for every `n_proc`, and other samples than before
* Replace the largest bounds with infinity by default in `method="random_objective"` (`replace_max_bound=True`, was: `False`)
* Rename the modules `analysis.fseof`, `compare_fluxes` and `trace_flux_path` to `flux_scanning`, `flux_comparison` and `flux_path` (#221)
* Load the names of `raven_toolbox.analysis` when first used (was: at import) (#221)

#### Reconstruction and localization

* Use the order of `models` in `get_model_from_homology` without `preferred_order`; `preferred_order="all"` combines all templates (was: the default)
* Raise `ValueError` in `get_model_from_homology` if less than 5 % of the genes of a template are in its hits (was: a warning and an empty draft)
* Raise `ValueError` in `get_model_from_homology` for a template that `preferred_order` leaves out and for two templates with one id (was: ignored)
* Change the default `min_score_ratio_g` of `assign_kos` and `get_kegg_model_from_sequences` to 1.0, so that a gene keeps its best KO (was: 0.9)
* Name the metabolites of `apply_assignment` and `relocate_reactions` `<base id>_<compartment>` (was: `<id>__<compartment>`)
* Name the transports of `apply_assignment` and `relocate_reactions` `tr_<key>_<compartment>` (was: `tr_<number>_<compartment>`)
* Count a transport in `predict_localization` for a metabolite used in several compartments (was: for every one outside the default compartment)
* Assign a gene in `predict_localization` only to compartments with one of its reactions (was: to any compartment with a score)

#### Context-specific models

* Compare expression with 1 TPM in `ftinit`, `score_for_init` and `rna_gene_scores` without a threshold or reference (was: the mean of each gene)
* Change the default `prod_weight` of `ftinit` and `run_ftinit` to 5 (was: 0.5)
* Raise `ValueError` in `run_ftinit` and `ftinit` for a score that is NaN or infinite, and for an essential reaction that cannot carry flux
* Raise `ValueError` in `prep_init_model` for an external compartment that is not in the model (was: no reaction was classified as import)

#### Manipulation and gap-filling

* Refuse unknown metabolites and genes by default in `add_reactions_from_equations` (`allow_new_mets=False`, `allow_new_genes=False`, was: `True`)
* Refuse unknown metabolites by default in `change_reaction_equations` (`allow_new_mets=False`, was: `True`)
* Name new metabolites `m_0001`, `m_0002`, ... in the functions that add reactions or change equations (was: `m1`, `m2`)
* Test the current exchange bounds by default in `remove_no_flux_reactions` and `simplify_model` (`open_exchanges=False`, was: `True`)
* Merge metabolites by name in `merge_compartments` (was: by id without the compartment suffix), and leave out metabolites without a reaction
* Merge duplicates in `merge_compartments` with `contract_model`: the widest bounds and all genes (was: the values of the first one)
* Mirror the bounds and the objective coefficient of a reaction that `sort_model` reverses (was: only the stoichiometry)
* Raise `ValueError` for a lower bound above the upper bound in `set_reaction_bounds` and `apply_condition` (was: stored on the reaction)
* Remove the option `variant` of `fill_gaps_fast_lp`; the method `"fast"` remains

#### Biomass, annotation and files

* Leave `proton_met` out of the mass fractions of `sum_biomass` and `scale_biomass` (was: each balancing proton counted)
* Convert a metabolite in `metabolite_mass` from mmol/gDW to g/gDW with `mass_strategy="grams"` (was: ignored)
* Replace `load_delta_g_csv` and `save_delta_g_csv` with `load_delta_g` and `save_delta_g` (was: comma-delimited files) (#211)
* Write metabolites by name in `equations` and `equations_no_compartments` of `compare_models` (was: by id)
* Name the struct in the `.mat` file of `export_for_git` `model` (was: the model id)

### Analysis

* New: `sample_crhmc` samples the flux space with CRHMC, also as `random_sampling(..., method="crhmc")` (#220)
* Warn when `random_sampling` gets `thinning` or `warmup` without a method (#220)
* Add the field `info` to `FluxSamplingResult` (#220)
* Fix `random_sampling(..., method="random_objective")` for unbounded objectives, infinite bounds and genome-scale models
* Raise `SamplingError` for infinite bounds in `random_sampling` with `"achr"` and `"chrr"` (was: `TypeError` or `OptimizationError`)
* Fix `analyze_sampling` for a flux that changes direction, and for a reverse flux that starts or stops
* Fix `fseof` for a model whose objective is minimised, and leave out reactions with a constant flux
* Fix `trace_flux_path` in cycles, and recognise currency metabolites named with their compartment, as `ATP [cytoplasm]`
* Fix the Z-score of a p-value of 0 in `reporter_metabolites` (was: 15, below the Z-score of a p-value of 1e-60)
* Accept one metabolite name in `compare_fluxes` (was: each letter was a name)

### Solvers

* New: `utils.highs_interface` is an optlang interface to HiGHS for LP and MILP (`model.solver = "highs"`)
* New: `set_default_solver` sets the default solver of cobra as raven_toolbox does when it is imported
* New: `utils.milp.solve_milp` solves an LP or MILP of a model on any interface with Gurobi, HiGHS or GLPK (#219)
* New: `utils.solver.keep_infeasible` prevents a second solve of an infeasible problem with the presolver of GLPK, which accepts violations of up to 1e-3
* Apply `mip_gap_abs` in `run_ftinit` and `ftinit` on every solver (was: Gurobi only) (#223)
* Report `feasible` in `FtInitResult.status` for a solution that optlang reports as `suboptimal` (#223)
* Fix the copy of a model on the Gurobi interface: names such as `St` or `end`, the order of the variables, and every digit of the coefficients
* Raise `TypeError` for an unknown keyword in `optimize_model`

### Lipids

* New: the `lipids` package converts between pooled and SLIME lipid models with `slimer`, `unslimer` and `set_lipid_composition` (#216)
* New: `chain_balance` and `balance_chain_abundance` expand chain-specific reactions in `slimer` (#217)

### Biomass

* Add the optional fields `metabolite_name`, `scale_with` and `metabolite_mass` to `BiomassComponent` and `BiomassConfig` (#213, #215)
* Raise `ValueError` in `sum_biomass` for a formula with parentheses, decimals or other signs (was: these parts were left out of the mass)
* Raise `ValueError` in `scale_biomass` and `rescale_pseudoreaction` when a pseudoreaction does not produce the metabolite of the config
* Fix `fit_parameters` for infeasible parameter values, measured values of 0 and NaN
* Minimise the uptake in `min_uptake` whatever the objective direction of the model
* Accept an iterator in `study_weights`
* Warn in `set_gam` when a cofactor name is not in the biomass reaction, and accept one name as a string

### Annotation

* Assign SBO:0000243 (gene) to genes in `add_sbo_terms` (#212)
* Read identifiers as text in `load_delta_g` (was: `0012` or `NA` was read as a number or a missing value)

### Model I/O

* Write the group members and annotations of `export_for_git` in a fixed order (was: changed between processes) (#210)
* Keep metabolite notes, the gene order and genes without a reaction in `write_matlab_model` and `read_matlab_model`
* Write a missing charge or confidence score as NaN in `write_matlab_model` (was: 0), and read whole-number charges as `int`
* Read reactions with both bounds above 1000 in `read_yaml_model` and `read_matlab_model` (was: `ValueError`)
* Write a minimised objective as the maximisation of its negative in the YAML, MATLAB, Excel and git exports (was: read back as a maximisation)

### Curation

* Store EC codes as a list in `batch_curate` (was: one string joined by `;`)
* Update the first of several reactions with the same stoichiometry in `batch_curate` (was: the last)
* Raise `ValueError` in `batch_curate` for a metabolite that `mets_df` lists twice
* Read gene tables as text in `rename_model_genes` and `process_protein_fasta_file` (was: `5723799` could become `5723799.0`)
* Fix `process_protein_fasta_file` for genes with identical proteins and for sequences without a value in `header_col`
* Fix an endless loop of `guess_composition`, formulas that it replaced and compositions with a negative number of atoms
* Raise `ValueError` for a NaN score in `ConfidenceEntry`, and do not count an empty `pubmed` annotation as a citation

### Conditions and experiments

* New: `copies: true` in a `bounds` entry of `apply_condition` also sets the split copies of the reaction in an enzyme-constrained model
* Fix `apply_condition` for exchange reactions with a negative upper bound and for the charge of `charge_balance_met`
* Report an infeasible condition on every solver in `simulate_conditions` (was: `TypeError` with scipy)
* Set both bounds at once in `apply_flux_data_constraints` and `simulate_conditions` (was: `ValueError` for some bounds)
* Leave the bounds of the biomass reaction unchanged for an unmeasured growth rate in `apply_flux_data_constraints` (was: bounds of NaN)
* Leave unmeasured growth rates and fluxes of -1000 and 1000 out of `dataset_rmse`, and treat a simulated flux of at most 1e-9 as 0
* Raise `ValueError` for a condition without a weight or without a measured uptake of its carbon source in `simulate_conditions`
* Find the oxygen column by `oxygen`, `dioxygen` or `O2` in any case in `simulate_conditions`, and warn when it is missing
* Use the first value of a reaction with two columns in `simulate_conditions` and `dataset_rmse` (was: the last)
* Raise `ValueError` for a number with a comma in `load_flux_data` (was: read as not measured)

### Manipulation

* Fix `contract_model` for duplicates in opposite directions, for minimised objectives and for the EC codes of duplicates
* Sort the clauses of a merged gene rule in `contract_model`, `merge_compartments` and `replace_metabolite`
* Fix `convert_to_irreversible` for negative upper bounds and objectives, and raise `ValueError` when the id `<id>_REV` exists
* Keep bounds outside the default range in `expand_model`
* Fix `set_exchange_bounds` for forced fluxes and with `close_others=True`, and accept NumPy scalars, also in `set_variance_bounds`
* Use the metabolite with the same name in the target compartment in `copy_to_compartment` (was: only one with a matching id)
* Keep reaction annotations and gene names in `merge_compartments` and `copy_to_compartment`
* Match the metabolites of a model only with those of the models before it in `merge_models`, and keep the solver of the first model
* Leave the model unchanged when an equation of `add_reactions_from_equations` or `change_reaction_equations` is invalid
* Sum the coefficients of metabolites with one name and compartment in `add_reactions_from_model` and `merge_models` (was: the last one)
* Identify metabolites without a name by their id where metabolites are matched by name (was: as one metabolite)
* Continue the transport ids of the model in `add_transport_reactions`, and add no transport from a compartment to itself
* Leave out metabolites and reactions that cancel in `group_linear_reactions` and `copy_to_compartment`
* Fix `constrain_reversible_reactions` for infinite bounds, apply its tolerance on every solver, and change `eps` to 1e-7 (was: 1e-10)
* Fix `remove_dead_end_reactions` for reactions that only run backwards
* Reverse the only reversible reaction of a subsystem in `sort_model(sort_reaction_order=True)`
* Keep the gene rule when `change_gene_reaction_rules(..., replace=False)` gets an empty rule (was: removed)
* Reverse the sign of the `deltaG` note of a reaction whose direction is reversed
* Keep reactions with a trace flux in `remove_no_flux_reactions` and `simplify_model(delete_no_flux=True)`

### Gap-filling

* Solve the MILPs of `connect_blocked_reactions`, `fill_gaps_milp`, `fill_tasks` and `get_min_nr_fluxes` on every solver interface
* Use reactions that run backwards, minimise the flux of all reactions and add reactions with a small flux in `fill_gaps_fast_lp`
* Speed up `fill_gaps_fast_lp` (iIT341 without 20 reactions: 5.0 s to 1.5 s) and the search for blocked reactions (yeast-GEM: 146 s to 55 s), with HiGHS
* Raise `ValueError` in the gap-filling functions for a model without a feasible flux distribution
* Widen the bounds to find blocked reactions in `connect_blocked_reactions`, and warn when its optimum is not proven
* Replace only infinite bounds with `big_m` in `get_min_nr_fluxes` and `fill_gaps_milp` (was: also larger finite bounds)
* New: `time_limit` in `get_min_nr_fluxes`
* Do not produce metabolites with a backward-only reaction in `analyse_topology`
* Accept models with infinite bounds in `gap_report` and `remove_no_flux_reactions`
* List every metabolite that cannot be produced in `needed_for_production` of `gap_report`, and cover all of them in `min_to_connect`
* Accept one id as a string for `ignore_mets`, `seeds` and `targets` (was: read as a list of characters)

### Reconstruction

* Fix `assign_kos` for an E-value of 0 (was: a related KO with an E-value of 1e-290 replaced it)
* Report up to 500 targets per query in `run_diamond` (was: 25)
* Leave a gene to the next template of `preferred_order` in `get_model_from_homology` when the template before it loses the mapping
* Compare the template gene with the model of its own template for `only_genes_in_models` in `get_model_from_homology`
* Keep the references of the template reactions in `get_model_from_homology` (was: only with `preserve_notes=True`)
* Replace the characters of a model id that a gene rule cannot hold by `_` in the placeholder genes of `get_model_from_homology`

### Localization

* Solve the MILPs of `predict_localization` and `assign_compartments` on every solver interface
* Maximise the growth in `assign_compartments` and `relocate_reactions` for a model whose objective is minimised
* New: argument `base_metabolite` in `predict_localization` and `apply_localization`
* Add the transports of a pathway that `predict_localization` splits, and keep a reaction in its compartment when scores are equal
* Accept a NumPy number as `transport_cost` in `predict_localization`
* Copy annotation, notes and subsystem to the metabolites and reactions that `apply_assignment` adds
* Skip transport reactions in `relocate_reactions`, and add no transport that the model already has
* Fix `assign_compartments` for gap-filling candidates with other metabolite ids and for `multi_localize=True` with infinite bounds
* Keep the first of several rows with one gene id in `LocalizationScores`, with a warning
* Keep the raw confidence and join columns that get the same name in `LocalizationScores.with_compartments`
* Read numeric gene ids as text in `load_deeploc` and `load_mulocdeep`
* Read every name of a UniProt entry in `load_uniprot` and `fetch_uniprot_localization`
* Read the text-mining files of COMPARTMENTS in `load_compartments`, and add the map `COMPARTMENTS_COMPARTMENT_MAP` for them

### Tasks

* Report a compartment that the model does not have in `ALLMETSIN[...]` as a task error (was: ignored)
* Find the essential reactions of a task in a model with infinite bounds (was: the task was reported as failed)
* Fail a task in `check_tasks` with GLPK when it is infeasible by less than 1e-3 (was: passed)
* Ignore the changed bounds of a reaction that is not in the model, with a warning (was: the task failed)
* Fail a task whose changed bounds exclude each other (was: `ValueError`, which ended the whole task list)

### Data

* Add BLAST+, DIAMOND and HMMER for macOS on Intel and the BRENDA data to the registries
* New: `binaries.ensure_bundle` downloads and unpacks bundles of shared libraries (#220)
* Merge the manifest of `RAVEN_PYTHON_MANIFEST` into the registries of data files and binaries (was: not read)
* Fix the download of a data file by several processes at the same time
* Raise `OSError` in `fetch_kegg_files` for an incomplete download and leave no partial file

### Context-specific models

* Continue with the next run of a step in `ftinit` when a run has no solution (was: `OptimizationError`)
* Warn in `ftinit` about an unproven gap only when the schedule of the step does not accept the gap
* Remove isolated loops with a negative summed score in `ftinit` (was: every loop was kept)
* Keep the metabolites that the tasks use in the model of `ftinit`, so that `check_tasks` finds them
* Open the exchange reactions while `prep_init_model` and `ftinit` select reactions, and return the bounds of the template
* Count a producer of a detected metabolite in `ftinit(..., metabolomics=...)` only in a direction that its bounds allow
* Leave out reactions with score 0 from `FtInitResult.on_reactions`
* Fix `merge_linear`: it merges in the order of the model, and keeps the objective and the direction of backward reactions
* Treat a gene with score NaN as unscored in `remove_low_score_genes` (was: it could be removed)
* Count a gene that a rule names twice once in `score_reactions_from_genes` and `remove_low_score_genes`
* Leave out rows with a level that has no score in `hpa_gene_scores`, with a warning (was: `ValueError`)
* Keep the highest level of repeated rows of a gene, tissue and cell type in `parse_hpa` (was: all rows)
* Raise `ValueError` in `score_for_init` for a cell type that is not in the tissue and for a threshold of the wrong length
* Accept expression of several cell types of one tissue without a threshold in `score_for_init` (was: `ValueError`)

### Comparison

* Compare gene rules by logic in `diff_models`: `a or (a and b)` equals `a` (was: reported as a difference)
* Compare and show coefficients with 15 digits in `diff_models` and `compare_models` (was: 6)

## 3.0.0b3 (2026-11-22)

Third beta toward 3.0, with the `experiments` package, scipy solver support and a closer match of `export_for_git`, `get_model_from_homology` and `contract_model` to RAVEN. Changes are relative to 3.0.0b2.

### Breaking changes

* Change how `get_model_from_homology` handles genes of earlier templates and `complex_policy="drop"` (was: removed the gene or the whole reaction)
* Rename `manipulation.remove_duplicate_reactions` to `contract_model` and add `dist_reverse` (default `True`)
* Change the SBML and `dependencies.txt` of `export_for_git` for protein names, notes, version and date (was: version and date always written)

### Model I/O

* Write valid model ids, escaped model notes and gene SBO terms in the SBML of `export_for_git` (was: no `id` for an invalid SId)
* Sort the compartments by abbreviation in `export_to_excel`, `write_matlab_model` and `export_for_git` (was: in order of first mention)

### Experiments

* New: the `experiments` package scores a model against growth rates and exchange fluxes, with `simulate_conditions` and `experiment_distance`

### Solver

* New: `utils.solver` supports the optlang scipy (HiGHS) interface with `switch_to_scipy` and `repair_scipy_problem`
* Return a solution with its status from `optimize_model` for an infeasible or unbounded LP (was: raised)

### Tasks

* Add `solve_time_limit` and progress output to `find_task_essential_reactions`, and set the RAVEN tolerance on every solver (was: Gurobi only)

### Biomass

* New: `biomass.fit_maintenance` fits NGAM and GAM from maintenance and chemostat data
* New: `get_gam` returns the GAM of a model, and `set_gam` gets `keep_offsets_of`

### Proteins and annotation

* New: `utils.protein.calculate_mw` computes the molecular weight of a protein sequence
* New: `annotation.find_met_smiles` and `met_smiles` fill and read the SMILES of metabolites

### Data

* Use the `kegg120` release of `toolbox-assets` for the KEGG assets (was: `kegg118`)

## 3.0.0b2 (2026-11-01)

Second beta toward 3.0, with RAVEN-format model export, SuppOrth homology input and a closer match to RAVEN in homology, gap-filling, curation tables and `ftinit`.

### Breaking changes

* Rename `fill_gaps_kumar_milp` to `fill_gaps_milp` and `eps` of `connect_blocked_reactions` to `threshold`
* Move `omics.hpa` to `init.hpa` and remove the rest of the `omics` package
* Take `rxn_scores` of `ftinit` as a keyword and default to `big_m=1000` (was: 100)
* Change the defaults of `manipulation.remove_genes` and `merge_compartments` (was: `blocked_reactions="remove"`, `drop_single_metabolite_reactions=True`)
* Write the `.mat` file of `export_for_git` in the RAVEN structure (was: COBRA Toolbox layout)

### Model I/O

* New: `io.write_matlab_model` and `read_matlab_model` write and read the RAVEN model structure
* New: `get_model_metadata` and `set_model_metadata`, and `version` and `date` in `export_for_git`
* Change the SBML of `export_for_git`: subsystems as groups and notes under the labels RAVEN parses
* Fix the reading of SBO terms and charges in `read_yaml_model` and the duplicate InChI in the Excel export

### Homology and curation

* New: `reconstruction.homology.hits_from_supporth` and `run_supporth` read SuppOrth orthologs
* Match the hit filtering and the complex policy of `get_model_from_homology` to RAVEN
* Add `keep_gene_free` and `preserve_notes` to `get_model_from_homology`
* Store notes, references, confidence score and InChI in `curation.batch_curate` under the keys of the YAML layer

### Gap-filling and analysis

* Change `fill_gaps_milp` to add template reactions only, with integrality tolerance 1e-9 and `exit_status="not_restored"`
* Fix the crash of `fill_gaps_milp` on an infeasible MILP with Gurobi
* Raise a `ValueError` naming the forced reactions in `gap_report` for an infeasible model (was: a bare cobra `Infeasible`)
* Add `target_total` to `biomass.scale_biomass` and check the balancing component before the model changes

### Context-specific models

* Add solver tolerances and `presolve` to `init.ftinit` and `run_ftinit`
* Change the tie-break phases of `init.ftinit` and `init.fill_tasks` and add `mutate_in_place` to `fill_tasks`
* Keep the solver of the source model in `init.merge_linear` and `manipulation.merge_compartments`

### Alignment with MATLAB RAVEN

* Match the reading and writing of usage reactions, enzymes, notes and quoted scalars in `read_yaml_model` and `write_yaml_model` to RAVEN
* New: `utils.parse_gr_rule` reads a grRule as RAVEN does, and `read_yaml_model`, `batch_curate` and `gpr_to_dnf` use it (was: cobra's reading)
* Set `model.tolerance` to 1e-9 for models read with `read_yaml_model` and `read_matlab_model`, and add `utils.solver.set_raven_tolerance`
* Keep a reaction whose rule loses its last enzyme in `manipulation.remove_genes` with bounds `(0, 0)` (was: removed)
* Match the merged ids, annotations and ordering of `merge_compartments` and `init.merge_linear` to RAVEN
* Use the stored base id of merged metabolites in `assign_compartments`, `relocate_reactions` and related functions
* Take the seeds and targets of `analyse_topology` from the reactions and objective as `gapFillTopological` does
* Match `analysis.fseof` to RAVEN in the scan, the classification and the order of targets, and add `equality`
* Give each scored reaction its own big-M in `init.ftinit` and `run_ftinit`, and add `rank_keys`
* Change the tie handling of `init.ftinit` with `resolve_ties` to take fluxes from the least-total-flux solution
* Write the `cache_path` of `find_task_essential_reactions` as JSON (was: pickle) and re-solve a knock-out from a cold start when needed
* Change the edge cases of `init.hpa_gene_scores`, `rna_gene_scores`, `assign_compartments` and `predict_localization`
* Use every available CPU when `threads` is not given in `run_blast`, `run_diamond` and `run_supporth` (was: CPU count minus one)

### Further changes

* Follow `curateModelFromTables` in `curation.batch_curate` and `batch_curate_from_tsv`, and add `overwrite_with_empty`
* Keep all metabolites, genes and compartments and concatenate the objectives in `manipulation.merge_models` (was: dropped)
* Follow `simplify_model` and `contractModel` in `simplify_model` and `remove_duplicate_reactions`
* Set the subsystem of `add_transport_reactions` to the transported route (was: empty)
* New: `utils.sort_model` and `utils.ids.next_ids`
* Store the exact GAM value in `biomass.set_gam` and check the NGAM reaction first
* Add scoring options to `init.ftinit` and follow `scoreModel` in its scoring
* Change `init.prep_init_model` to prune unused genes, keep task metabolites and reset bounds, as `prepINITModel` does
* Validate task tables in `tasks.parse_task_list` and `check_tasks`, and keep a bound for an empty CHANGED LB or UB cell
* Add `min_flux=0.1` to `connect_blocked_reactions` and rename template reactions with draft ids
* Run FVA and blocked-reaction searches of gap-filling in the calling process (was: a worker process, which hung on Python 3.14)
* Raise `ValueError` in `analysis.reporter_metabolites` for p-values outside [0, 1] (was: dropped)
* Write YAML 1.1 booleans, single annotations and default bounds in `io.write_yaml_model` as RAVEN expects
* Write the formats `yml`, `xml`, `mat`, `xlsx` and `txt` and a `dependencies.txt` by default in `io.export_for_git`
* Make the output order deterministic in `find_task_essential_reactions` and `add_reactions_from_equations`
* Fix the parsing of UniProt locations, HPA RNA tables and empty sequences in `localization`, `init.parse_hpa_rna` and `write_fasta`
* Support Python 3.14 and 3.15 and test both in CI

### Packaging and docs

* Download assets from `CompMetEng/toolbox-assets` and rename `publish_to_raven_data.py` to `publish_to_toolbox_assets.py`
* Name the GPL-3.0 licence in the package metadata and the README (was: MIT)
* Remove the `docs/` tree; the documentation is on CompMetEng/raven-docs
* Point the project URLs to `CompMetEng` and leave `data/deeploc` out of the source distribution

## 3.0.0b1 (2026-09-07)

First beta toward 3.0, matching the upcoming MATLAB RAVEN 3.0 beta.

* Keep `ftinit()` as the only extraction pipeline
* Replace `follow_changed` with `analysis.compare_fluxes`, after `compareFluxes`
* Add EC-code, metabolite-name and equation overlap matrices to `comparison.compare_models`
* New: `curation.rename_model_genes`, `get_gene_data`, `download_genome_data` and `process_protein_fasta_file`
* New: `manipulation.replace_metabolite` and `remove_bad_reactions`
* New: `gapfilling.find_leak_metabolite` and `gap_report`
* New: `analysis.trace_flux_path`, `get_flux_z`, `analyze_sampling`, `fit_parameters`, `walk_fluxes` and `get_min_nr_fluxes`
* New: `utils.guess_composition` and `utils.generate_new_ids`
* Add the metabolomics production bonus (`metabolomics=`, `prod_weight=`) to `init.ftinit`
* Rename `strict_gap` and `canonical` of `init.ftinit` to `prove_abs_gap` and `resolve_ties`
* Edit the reference model in place in ftINIT task gap-filling (was: a copy; about 23% faster)
* Fix a task-essential boundary default, a checkpoint file-handle leak and a non-finite tie-break objective in ftINIT
* Match `manipulation.close_model` and `remove_dead_end_reactions` to RAVEN in the detection of boundary reactions and dead ends
* Change `convert_to_irreversible` to split exchange reactions, carry negative objective coefficients and accept `rxns`
* Raise in `conditions.apply_condition` on unknown charge during charge balancing (was: silently miscalculated)
* Record CSV values literally in `annotation.load_delta_g_csv`, as `deltaGCSV` does
* Fix the `GurobiError` of `analysis.get_min_nr_fluxes` when reading fluxes from an infeasible solve
* Add `min_target` to `analysis.fseof`
* Run `random_sampling` and `fill_gaps_fast_lp` in parallel with `ProcessPool`
* Fix the `io.write_yaml_model` and `read_yaml_model` handling of infinite bounds, `!!omap` tags, unknown `metaData` and empty keys
* Unify the defaults of BLAST, DIAMOND and HMMER threading, homology `min_align_len` and `evalue`, and `get_init_model.allow_excretion`
* Remove `io.export_model_to_sif`, a port of a MATLAB function that does not exist

## 0.4.0 (2026-08-28)

Six MATLAB-parity divergences closed, byte-parity of the YAML writer, and opt-in deterministic ftINIT extraction.

* Carry the annotations, subsystem and notes of a reaction onto its `_REV` half in `convert_to_irreversible`, as `convertToIrrev` does
* Add opt-in deterministic extraction to `ftinit` (`strict_gap`, `canonical`), off by default
* Place reactions deterministically in `assign_compartments` with a flux-based gap-fill (was: a solver tie-break and an indicator-MILP gapfill)
* Compare GPRs in `diff_models` as logic, DNF-normalised (was: as text)
* Stamp every matched value literally in `load_delta_g_csv`, as `deltaGCSV` does
* Run every applicable scorer in `confidence.annotate_confidence` in one call
* Let `curation_priority` drop curator-settled placements from the review queue
* New: `thiele_palsson_score` derives the Thiele and Palsson 2010 confidence score
* Make `merge_compartments` and `copy_to_compartment` public API, keeping single-metabolite reactions and the objective
* Match `check_tasks`, `apply_condition`, `remove_duplicate_reactions`, `add_reactions_from_equations` and `export_to_excel` to RAVEN
* Bring `write_yaml_model` to byte-parity with `writeYAMLmodel.m`
* Fix the crash of `read_yaml_model` on a model with no genes
* Match the BLAST and homology defaults to RAVEN (`run_blast.evalue` 1e-4, `min_align_len` 100)
* New: `review_identity` surfaces near-miss homology candidates
* New: `set_exchange_bounds`, after RAVEN's `setExchangeBounds`
* New: the parity tests in `tests/parity/` compare results with MATLAB RAVEN output
* Fix the non-executable files of a downloaded binary bundle

## 0.3.0 (2026-07-16)

Compartment localisation and confidence tracking, new gap-filling and flux-sampling algorithms, and ftINIT brought to parity with RAVEN.

* Add the `varname` option to `export_for_git` for the MATLAB `.mat` variable name
* Match the model preparation, solver parameters and gap schedule of `ftinit` and `prep_init_model` to RAVEN
* New: `manipulation.simplify_model`
* New: the confidence facets `equation` and `gene_association`, and `facet_summary`
* Fix `get_elemental_balance` and `score_localization_confidence` on unparseable formulas and unmeasurable reactions
* Fix the gap-fill of `assign_compartments` using the wrong compartment metabolite
* New: `localization.transport_evidence` and `triage_localization` rank the transport cost and the least certain calls
* Consolidate `assign_compartments`, `apply_assignment` and `AssignmentProposal` from the `assignCompartments` repo
* Retune `DEEPLOC_COMPARTMENT_TRUST` and the `min_confidence` and `membrane_threshold` gates, and add `normalise=False` to `load_deeploc`
* New: `combine_scores`, `prepare_deeploc_input`, `fetch_protein_sequences` and `write_fasta`
* New: `load_mulocdeep`, `load_compartments`, `load_uniprot` and `fetch_uniprot_localization`
* Remove `load_wolfpsort`
* Unify CHRR and ACHR under `random_sampling(method=...)` and use ACHR as default (was: `random_objective`)
* New: `fill_gaps_fast_lp` (with a SWIFTCORE variant), `fill_gaps_kumar_milp` and `analyse_topology`
* Move the KEGG artefacts to the `raven-data` repository and refresh the `kegg118` set
* Split the binary provisioning into `runtime` and `build` sets with the `raven-toolbox-binaries` fetch CLI
* Support HMMER on native Windows and add the `RAVEN_PYTHON_AUTOFETCH=0` toggle
* Make the KEGG artefact build resumable and report progress via `tqdm`
* Write `model.ec` data to the ENZYMES and ENZRXNS sheets in `export_to_excel`
* Run CI on macOS and Windows as well as Linux

## 0.2.0 (2026-06-14)

Project rename, KEGG reconstruction and CI improvements.

* Rename the project from `raven-python` to `raven-toolbox` and the import package to `raven_toolbox`
* Use `hmmsearch` instead of `hmmscan` in `get_kegg_model_from_sequences`
* Resolve the taxonomy artefact automatically in `get_kegg_model_for_organism_from_artefacts`
* Generate the KEGG test records at runtime (was: real records shipped)
* Remove the unimplemented `visualization` stub and its extra
* Update CI to Node 24, `actions/checkout@v5` and `actions/setup-python@v6`

## 0.1.0 (2026-06-10)

First release with downloadable KEGG artefacts and a hardening pass.

* Publish the `kegg116` KEGG artefacts with SHA256-verified, version-pinned download in `ensure_kegg_data` and `ensure_kegg_hmm_library`
* Use gzip instead of xz for the artefacts, so MATLAB and Windows read them
* New: `reconstruction.kegg.phyl_dist` (`PhylDist`), after RAVEN's `getPhylDist`
* Derive `raven_toolbox.__version__` from the installed package metadata
* Raise `cobra.exceptions.OptimizationError` consistently on solver and feasibility failures
* Guard ZIP extraction against path traversal
* Guard `random_sampling` against NaN and `connect_blocked_reactions` against non-positive penalties
* Re-verify the SHA256 of the cache
* Fix a handful of edge-case crashes, each with a regression test

## 0.1.0a1 (2026-05-30)

First alpha release, covering the functional scope of RAVEN built on cobrapy. Validated against MATLAB RAVEN on Human-GEM (Jaccard 0.975 to 0.980).

* Change the licence to MIT (was: GPL-3.0-or-later)
* Add a Sphinx and MyST documentation site
