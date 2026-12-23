# Changelog

## Unreleased

### Breaking changes

* Use `"crhmc"` as the default method of `random_sampling` and `None` as `thinning` and `warmup` (was: `"achr"`, 100, 1000) (#220)
* Warn when `random_sampling` gets `thinning` or `warmup` without a method (#220)
* Rename the modules `analysis.fseof`, `analysis.compare_fluxes` and `analysis.trace_flux_path` to `flux_scanning`, `flux_comparison` and `flux_path` (#221)
* Load the names of `raven_toolbox.analysis` when first used (was: at import) (#221)
* Change the default backend of `solve_milp` and `run_ftinit` to `"highs"` for every model that is not on the gurobi interface (was: GLPK for the glpk interface, an error for other interfaces); `backend="glpk"` selects GLPK
* Set the default solver of cobra to Gurobi when it is installed and licensed, and to HiGHS otherwise, when cobra is imported with raven_toolbox (was: GLPK); `RAVEN_PYTHON_SOLVER` or `cobra.Configuration().solver` selects another one
* New: `raven_toolbox.utils.highs_interface`, an optlang interface to HiGHS through `highspy` for LP and MILP (`model.solver = "highs"`)
* New: `set_default_solver` sets the default solver of cobra as raven_toolbox does when it is imported
* Start every sample of `random_sampling(..., method="random_objective")` from scratch, so that the samples of a seed are the same for every `n_proc` with HiGHS, GLPK and Gurobi (was: on a model with alternative optima a sample depended on the samples drawn before it)
* Treat a flux range that equals `min_flux_width` up to a relative 1e-6 as below it in `sample_crhmc`, so the result does not depend on the last digit of the solver
* Add `highspy` as a required dependency; the highs backend of `solve_milp` runs on it and applies every setting (was: `scipy.optimize.milp`, which applied three)
* Add the BLAST+, DIAMOND and HMMER bundles for macOS on Intel and the BRENDA data to the registries, from the manifest of 2026-12-21; the registry leaves out the MATLAB-only bundles of the manifest
* Replace `load_delta_g_csv` and `save_delta_g_csv` with `load_delta_g` and `save_delta_g` (was: comma-delimited files) (#211)
* Write the metabolites of `equations` and `equations_no_compartments` in `compare_models` by name, as RAVEN does (was: by id)
* Name the struct in the `.mat` file of `export_for_git` `model`, as RAVEN does (was: the model id)
* Raise `ValueError` for a lower bound above the upper bound in `set_reaction_bounds` and `apply_condition` (was: stored on the reaction, while the solver kept the previous bounds)
* Mirror the bounds and the objective coefficient of a reaction that `sort_model` reverses (was: only the stoichiometry was reversed, which changed the solutions of the model)
* Merge metabolites with the same name by default in `merge_compartments`, as RAVEN does (was: with the same id without the compartment suffix)
* Merge duplicates in `merge_compartments` with `contract_model`: the widest bounds and the genes of all of them (was: the values of the first one), and leave out metabolites without a reaction
* Name new metabolites `m_0001`, `m_0002`, ... in `add_reactions_from_equations`, `change_reaction_equations`, `add_reactions_from_model` and `add_transport_reactions`, as RAVEN does (was: `m1`, `m2`)
* Raise `ValueError` in `get_model_from_homology` for a template of which less than 5 % of the genes are in its hits, as in RAVEN (was: a warning and an empty draft)
* Raise `ValueError` in `get_model_from_homology` for a template that `preferred_order` leaves out (was: the template contributed nothing) and for two templates with the same id (was: the first was ignored)
* Name the metabolites that `apply_assignment` and `relocate_reactions` add `<base id>_<compartment>` (was: `<id>__<compartment>`, for example `A_c__m`) and the transports `tr_<key>_<compartment>` (was: `tr_<number>_<compartment>`)
* Count a transport in `predict_localization` for a metabolite that the placement uses in several compartments (was: for every metabolite outside the default compartment, so a pathway with evidence for one compartment was moved to the default compartment)
* Assign a gene in `predict_localization` only to compartments with one of its reactions (was: the score of a compartment counted without a reaction there)
* Reward each detected metabolite with 5 in `ftinit`, as RAVEN does (`prod_weight`, was: 0.5)
* Raise `ValueError` in `run_ftinit` and `ftinit` for a reaction score that is NaN or infinite (was: an error of the solver), and in `run_ftinit` for an essential reaction whose bounds allow no flux in the forced direction (was: the flux was fixed at 0)
* Test the current bounds of the exchange reactions by default in `remove_no_flux_reactions` and `simplify_model(delete_no_flux=True)`, as RAVEN does (`open_exchanges=False`, was: `True`); `prep_init_model` opens them itself
* Raise `ValueError` for an unknown metabolite in `add_reactions_from_equations` and `change_reaction_equations` by default, as RAVEN does (`allow_new_mets=False`, was: `True`)
* Raise `ValueError` for an unknown gene in `add_reactions_from_equations` by default, as RAVEN does (`allow_new_genes=False`, was: `True`)
* Replace the largest bounds of the model with infinity by default in `random_sampling(..., method="random_objective")`, as RAVEN does (`replace_max_bound=True`, was: `False`); with HiGHS, samples of yeast-GEM had 383 reactions in loops at 900 or more with the finite bounds and none with infinite bounds
* Leave `proton_met` out of the mass fractions of `sum_biomass` and `scale_biomass`, as RAVEN does (was: each proton that balances the charge counted, with the offset of the strategy, so the fractions of yeast-GEM added up to 1 and now add up to 1.007 until the biomass is scaled again)
* Convert a metabolite in `metabolite_mass` from mmol/gDW to g/gDW in a component with `mass_strategy="grams"`, as RAVEN does (was: the entry was ignored)
* Remove the option `variant` of `fill_gaps_fast_lp` with the variant `"swift"`, as RAVEN does (was: `"fast"`, now the only method, or `"swift"`, which maximised the flux of the template reactions and could return a different set in each run)
* Change the default `min_score_ratio_g` of `assign_kos` and `get_kegg_model_from_sequences` to 1.0, so that a gene keeps its best KO, as in RAVEN (was: 0.9)
* Use the order of `models` in `get_model_from_homology` when `preferred_order` is not given, so that a gene gives reactions from one template, as in RAVEN; `preferred_order="all"` combines all templates (was: the default)
* Set the default tolerance of cobra to 1e-9 when it is imported with raven_toolbox (was: 1e-7); `cobra.Configuration().tolerance` changes it
* Change the default `thinning` of `random_sampling(..., method="achr")` to 1000 (was: 100) and `max_time` of `sample_crhmc` to 8 hours (was: 1 hour), as in RAVEN
* Fix `sample_crhmc`: blocked reactions stay fixed when a loss of flux range is an error of the solver, as in RAVEN (was: all could be freed and `fixed_rxns` was empty)
* Compare expression with 1 TPM in `ftinit`, `score_for_init` and `rna_gene_scores` when no threshold or reference is given, the standard for ftINIT, as in RAVEN (was: the mean of each gene over all samples)

### Analysis

* New: `sample_crhmc` samples the flux space with CRHMC, also as `random_sampling(..., method="crhmc")` (#220)
* Add the field `info` to `FluxSamplingResult` (#220)
* New: `binaries.ensure_bundle` downloads and unpacks bundles of shared libraries for the samplers (#220)
* Report sampler errors as `SamplingError`, with a fallback and a time limit for the workers of `sample_crhmc` (#220)
* Fix the flux variability analysis and the freeing of blocked reactions in `sample_crhmc` (#220)
* Score a flux that changes direction in `analyze_sampling` as a change that does not agree with the expression (was: compared with the sign of the expression change)
* Compare a reverse flux that starts or stops by its magnitude in `analyze_sampling` (was: a reverse flux that stops counted as an increase)
* Maximise the target and the growth in `fseof` for a model whose objective is minimised (was: minimised)
* Accept one metabolite name in `compare_fluxes` (was: each letter was a name)
* Recognise currency metabolites named with their compartment, as `ATP [cytoplasm]`, in `trace_flux_path`
* Draw a random objective again in `random_sampling(..., method="random_objective")` when it is unbounded (was: `OptimizationError`, so `replace_max_bound=True` failed on a model with a loop), and accept models with infinite bounds or an unbounded objective
* Raise `SamplingError` for infinite bounds in `random_sampling` with `"achr"` and `"chrr"`, as with `"crhmc"` (was: `TypeError` or `OptimizationError`)
* Give a p-value of 0 the Z-score of the smallest double in `reporter_metabolites`, 37.5 (was: 15, below the Z-score of a p-value of 1e-60)
* Leave out reactions in `fseof` whose flux changes by less than 1e-5 of its maximum (was: a constant flux was reported as a target because of the tolerance of the pFBA)
* Divide the flux in `trace_flux_path` over all consumers of a metabolite (was: without those already on the path, so `cumulative_fraction` was too high in a cycle)
* Return from the search for good reactions of `random_sampling(..., method="random_objective")` on genome-scale models (was: with the tolerance of the models that raven_toolbox reads, the loopless flux variability analysis did not end on yeast-GEM and Human-GEM); `assign_compartments(multi_localize=True)` uses the same analysis
* Draw the samples of `random_sampling(..., method="random_objective")` with the bounds of the model, with a warning, when the random objectives are unbounded without its largest bounds, as on Human-GEM with open exchange reactions (was: `OptimizationError`)

### Solvers

* New: `utils.milp` with `solve_milp`, `MilpSettings` and `MilpResult` solves LPs and MILPs of an optlang model (#219)
* New: `backend="highs"` and `default_backend` solve a model of any interface with HiGHS (#219)
* Solve every MILP of `run_ftinit` and `ftinit` through `solve_milp` and apply `mip_gap_abs` on every backend (was: Gurobi only) (#223)
* Report `feasible` in `FtInitResult.status` for a solution that optlang reports as `suboptimal` (#223)
* Solve on the solver that `backend` names in `solve_milp` and `run_ftinit`, on a copy when the model is on another interface (was: `backend="glpk"` solved a model of another interface with its own solver)
* Restore the solver settings of the model after `solve_milp` (was: the settings of the MILP stayed on the model)
* Return no values from the glpk backend when GLPK holds no solution (was: a flux of 0 for every variable at a time limit without a solution)
* New: `RAVEN_MILP_SETTINGS`, `integer_model`, `add_indicators` and `backend_interface` in `utils.milp`
* Copy a model on the highs interface in which reactions lost a metabolite (was: `AssertionError` in `model.copy()`)
* Remove a reaction from a model on the highs interface after a metabolite that it had lost (was: `KeyError` in the next solve)
* Change coefficients of a model on the highs interface without rewriting the expression of the metabolite each time (`unslimer` on yeast-GEM takes 2.4 s, was: 23 s)
* Raise `TypeError` for an unknown keyword in `optimize_model`
* Limit the default number of processes of cobra to the CPUs that the process may use when raven_toolbox is imported (was: the CPUs of the machine less one, for example 63 processes in a batch job with 2 CPUs); a number set in `cobra.Configuration().processes` stays
* New: `utils.solver.keep_infeasible` stops optlang from solving an infeasible problem again with the presolver of GLPK, which accepts violations of up to 1e-3 at any tolerance; `set_raven_tolerance` applies it
* Solve again from scratch in the HiGHS interface when a solve that continues from the previous basis takes more iterations than the model has rows, and more than 1000 (was: no limit; some solves of a flux variability analysis of Human-GEM did not end in 100 minutes)
* Solve a linear program in the HiGHS interface with the interior-point method when the simplex method from scratch takes more than ten iterations per row, and more than 10000 (was: no limit)
* Start from scratch in the HiGHS interface when both the objective or a coefficient and the bounds or constraints changed since the last solve, when that solve gave no optimum and left no usable basis, or when the interior-point method made it (was: continued from the previous basis, which crashed HiGHS 1.16.1 in the removal of loops from Human-GEM)
* Use HiGHS as the default solver when Gurobi has only the licence that `pip install gurobipy` includes, which is limited to 2000 variables (was: Gurobi, so a genome-scale model failed with "Model too large for size-limited license")
* Solve again without presolve in the HiGHS interface when a linear program ends without a verdict, or with presolve when the model has it switched off, before the interior-point method (was: status `undefined` in a flux variability analysis of ecYeastGEM)
* Do not solve a problem without an optimum a second time with presolve on the highs interface (was: twice, by optlang)
* Solve again in the HiGHS interface when the optimum exceeds the feasibility tolerance in the units of the model, because HiGHS applies the tolerance to the scaled problem (was: the growth of yeast-GEM stayed the same after the deletion of the heme gene YOR278W, with a violation of 8e-8 at a tolerance of 1e-9)
* Keep the tolerances, the time limit and the presolve setting in a copy of a model on the highs interface (was: the copy was solved at 1e-7, and 1e-6 for integers, while `model.tolerance` gave the value of the original)
* Keep the options that `solver.problem.set_option` has set in a copy of a model on the highs interface, and in the model after a solve of an infeasible problem (was: the defaults of HiGHS)
* Copy a model on the Gurobi interface with a reaction, metabolite or constraint named like a keyword of the LP format, for example `St`, `Bounds` or `end`, with `model.copy()`, `pickle` and worker processes (was: an error, or for `end` a copy without the bounds after it)
* Keep the order of the variables, every digit of the coefficients and the constant of the objective in a copy of a model on the Gurobi interface (was: the order and the rounded numbers of the LP format, without the constant)
* Keep the status `infeasible` of the simplex method in the HiGHS interface when the interior-point method ends without a verdict (was: `undefined`)
* Solve models with different numbers of threads in turn on the highs interface (was: status `undefined` for the model with a set number)
* Copy a model on the highs interface without rewriting its expressions (Human-GEM takes 1.9 s, was: 11.4 s)
* Solve again in the HiGHS interface when the row values of HiGHS differ from those of the variables by more than the feasibility tolerance (was: fluxes that violated the mass balances by 3e-3 in a flux variability analysis of iJO1366, for which HiGHS reported no violation)

### Lipids

* New: the `lipids` package converts between pooled and SLIME lipid models with `slimer`, `unslimer` and `set_lipid_composition` (#216)
* New: `chain_balance` and `balance_chain_abundance` expand chain-specific reactions in `slimer` (#217)
* Give each expansion of `reactions.tsv` its own row with the `participants` column (was: the row order decided) (#217)
* Accept `--condition O400` in `python -m raven_toolbox.lipids.expand` (was: only `--condition=O400`, the other form was ignored)
* Write NumPy abundances as plain numbers in `write_config`
* Read the members of a pool from the config in `set_lipid_composition` and `slimer` (was: from the pooling reaction, so a chain with abundance 0 in one condition stayed out in the next)
* Raise `CompositionError` for a pool in which every chain has abundance 0 (was: `ZeroDivisionError`)
* Count the chains of a class from its formula in `chain_balance` (was: from its positions, which gave monolysocardiolipin 4 chains)
* Accept a number of positions such as `2.0` in `classes.tsv` (was: `ValueError`)

### Biomass

* Add the optional fields `metabolite_name`, `scale_with` and `metabolite_mass` to `BiomassComponent` and `BiomassConfig` (#213, #215)
* Raise `ValueError` in `sum_biomass` for a formula with parentheses, decimals or other signs (was: these parts were left out of the mass)
* Scale the linked pseudoreactions of `scale_with` in `scale_biomass` with `balance_out` (was: `KeyError`)
* Treat parameter values without a solution as a bad fit in `fit_parameters`, and raise `ValueError` when the initial guess has none (was: the fluxes of an infeasible solve could be scored as a fit)
* Minimise the uptake in `min_uptake` whatever the objective direction of the model (was: maximised for a model with direction `min`)
* Accept an iterator in `study_weights`
* Warn in `set_gam` when a cofactor name is not in the biomass reaction (was: only the other cofactors changed), and accept one name as a string
* Use the absolute difference for a measured value of 0 and leave out NaN in `fit_parameters` (was: a residual of infinity or NaN for every parameter value, so the initial guess came back)
* Raise `ValueError` in `rescale_pseudoreaction` and `scale_biomass` when a pseudoreaction does not produce the metabolite that the config names, as RAVEN does (was: the product was scaled like a substrate)

### Annotation

* Assign SBO:0000243 (gene) to genes in `add_sbo_terms` (#212)
* Skip exchange reactions in `guess_composition` (was: an endless loop, or no formula for a metabolite with an exchange reaction)
* Read identifiers as text in `load_delta_g` (was: an identifier such as `0012` or `NA` was read as a number or a missing value and matched nothing)

### Model I/O

* Write the group members and annotations of `export_for_git` in a fixed order (was: changed between processes) (#210)
* Write a missing charge or confidence score as NaN in `write_matlab_model`, as RAVEN does (was: 0)
* Keep metabolite notes, the gene order and genes without a reaction in `write_matlab_model` and `read_matlab_model`
* Read whole-number charges as `int` in `read_matlab_model` (was: `float`)
* Read reactions with both bounds above 1000 in `read_yaml_model` and `read_matlab_model` (was: `ValueError`)
* Write a minimised objective as the maximisation of its negative in `write_yaml_model`, `write_matlab_model`, `export_to_excel` and `export_for_git`, whose formats store no direction (was: read back as a maximisation of the same objective)

### Curation

* Store EC codes as a list in `batch_curate` (was: one string joined by `;`)
* Read gene tables as text in `rename_model_genes` and `process_protein_fasta_file` (was: `5723799` could become `5723799.0`)
* Keep the header of a sequence without a value in `header_col` in `process_protein_fasta_file` (was: an empty header)
* Raise `ValueError` for a NaN score in `ConfidenceEntry` (was: score 1)
* Do not count an empty `pubmed` annotation as a citation in `score_gene_association_confidence`
* Update the first of several reactions with the same stoichiometry in `batch_curate`, as RAVEN does (was: the last)
* Keep the formulas of the model in `guess_composition` and copy them to metabolites with the same name (was: a guess from an unbalanced reaction replaced them)
* Refuse a composition with a negative number of atoms in `guess_composition` (was: the sign was dropped)
* Write a sequence once per distinct value of `header_col` in `process_protein_fasta_file`, as RAVEN does (was: genes with identical proteins were lost, except the last one)
* Raise `ValueError` in `batch_curate` for a metabolite that `mets_df` lists twice, as RAVEN does (was: two metabolites with the same name and compartment)

### Conditions

* New: `copies: true` in a `bounds` entry of `apply_condition` also sets the split copies of the reaction in an enzyme-constrained model, as in RAVEN
* Reset exchange reactions with a negative upper bound in `apply_condition` (was: `ValueError`)
* Divide by the charge of `charge_balance_met` in `apply_condition`, and raise `ValueError` if it is 0 or unknown (was: a charge of 1 was assumed)

### Experiments

* Report an infeasible condition on every solver in `simulate_conditions` (was: `TypeError` with scipy)
* Set both bounds at once in `apply_flux_data_constraints` and `simulate_conditions` (was: `ValueError` when the new lower bound was above the previous upper bound)
* Leave unmeasured growth rates, and fluxes of -1000 and 1000, out of `dataset_rmse` (was: an error of NaN, and a difference of up to 1000 mmol/gDW/h)
* Treat a simulated flux of at most 1e-9 as 0 for a zero-flux reaction in `dataset_rmse` (was: rounding of the solver counted as a value and lowered the error)
* Raise `ValueError` for a condition without a weight in `simulate_conditions` and `dataset_rmse` (was: a distance of NaN)
* Raise `ValueError` for a condition without a measured uptake of its carbon source in `simulate_conditions` (was: a bound of NaN, or forced secretion for a positive value)
* Use the first value of a reaction with two columns in `simulate_conditions` and `dataset_rmse` (was: the last column, also when it was empty)
* Find the oxygen column by `oxygen`, `dioxygen` or `O2` in any case in `simulate_conditions`, and warn when `make_anaerobic` is given without such a column (was: `oxygen` only)
* Leave the bounds of the biomass reaction unchanged for an unmeasured growth rate in `apply_flux_data_constraints` (was: bounds of NaN)
* Raise `ValueError` for a number with a comma in `load_flux_data` (was: read as not measured)

### Manipulation

* Mirror the bounds and the objective coefficient of duplicates written in opposite directions in `contract_model` (was: combined as stored)
* Keep the flux range of a reaction with a negative upper bound in `convert_to_irreversible`, and raise `ValueError` when the model already has the id `<id>_REV`
* Keep bounds outside the default range in `expand_model` (was: `ValueError` for a lower bound above 1000)
* Set both bounds at once in `set_exchange_bounds` (was: `ValueError` for an exchange reaction with a forced flux)
* Accept NumPy scalars in `set_variance_bounds` and `set_exchange_bounds`
* Use the metabolite with the same name in the target compartment in `copy_to_compartment`, as RAVEN does (was: only one with a matching id)
* Keep reaction annotations and gene names in `merge_compartments` and `copy_to_compartment`
* Match the metabolites of a model only with those of the models before it in `merge_models`, as RAVEN does (was: also with each other)
* Keep the solver of the first model in `merge_models`
* Leave the model unchanged when a specification of `add_reactions_from_equations` is invalid (was: the metabolites of the specifications before it stayed in the model)
* Leave the model unchanged when an equation of `change_reaction_equations` is invalid (was: the reactions before it were changed)
* Sum the coefficients of metabolites with one name and compartment in `add_reactions_from_model` and `merge_models` (was: the last one)
* Identify metabolites without a name by their id where metabolites are matched by name (was: all of them were the same metabolite)
* Continue the transport ids of the model with the same number of digits in `add_transport_reactions`
* Give the reverse reaction the negative of the objective coefficient in `convert_to_irreversible` (was: 0 for a positive coefficient, so a cycle of a reaction and its reverse could raise the objective without limit)
* Skip `from_compartment` among the target compartments in `add_transport_reactions` (was: a transport from a metabolite to itself, which cobra writes as ` <=> A`)
* Leave out reactions whose metabolites all cancel in `copy_to_compartment`, with a warning (was: a reaction without metabolites)
* Remove metabolites that cancel up to rounding in `group_linear_reactions` (was: a coefficient of about 1e-17 stayed)
* Accept infinite bounds in `constrain_reversible_reactions`, and with that in `prep_init_model` (was: `RuntimeError`)
* Apply the tolerance of RAVEN in `constrain_reversible_reactions` on every solver and restore that of the model (was: Gurobi only, and it stayed on the model)
* `contract_model` sorts the clauses of a merged gene rule, as RAVEN does (was: in the order of the duplicates); `merge_compartments` and `replace_metabolite` use it
* `contract_model` keeps the EC codes of all duplicates (was: of the first one)
* Compare the objective coefficients of duplicates in `contract_model` for maximisation, as RAVEN does (was: as stored, also in a minimised objective)
* Count a reaction that only runs backwards in that direction alone in `remove_dead_end_reactions` (was: in both directions, so metabolites that nothing consumes were kept)
* Let `sort_model(sort_reaction_order=True)` reverse the reversible reaction of a subsystem with only one (was: only in subsystems with two or more)
* Keep the gene rule when an empty rule is appended with `change_gene_reaction_rules(..., replace=False)` (was: the rule was removed)
* Keep a forced export in `set_exchange_bounds(..., close_others=True)` (was: its bound was set to 0)
* Reverse the sign of the `deltaG` note of a reaction that `sort_model` or `constrain_reversible_reactions` reverses and of the reverse reactions of `convert_to_irreversible`, as RAVEN does (was: the value of the original direction)
* Count a flux below 1e-7 as zero by default in `constrain_reversible_reactions` (`eps`, was: 1e-10), so that HiGHS and Gurobi constrain the same reactions of Human-GEM (was: 18 differed)
* Keep reactions with a trace flux in `remove_no_flux_reactions` and `simplify_model(delete_no_flux=True)`, as RAVEN does: the bounds are widened for the test (was: the reactions of a nutrient with an uptake near the tolerance of the solver were removed)

### Gap filling

* Solve the MILPs of `connect_blocked_reactions`, `fill_gaps_milp`, `fill_tasks` and `get_min_nr_fluxes` through `solve_milp`, so they run on every solver interface (was: an error on the scipy interface)
* Add template reactions that run in reverse, and connect draft reactions that can only run in reverse, in `fill_gaps_fast_lp`, as RAVEN does (was: only forward fluxes were counted)
* Minimise the flux of all reactions in `fill_gaps_fast_lp`, as RAVEN does (was: of the template reactions only)
* Raise `ValueError` in the gap-filling functions for a model without a feasible flux distribution
* Warn in `connect_blocked_reactions` when the optimum of the MILP is not proven
* Replace only infinite bounds with `big_m` in `get_min_nr_fluxes` and `fill_gaps_milp` (was: `big_m` also limited reactions with a larger finite bound)
* New: `time_limit` in `get_min_nr_fluxes`; a solution found at the limit is returned with the status `"time_limit"`
* Do not produce metabolites with a backward-only reaction in `analyse_topology`
* Accept models with infinite bounds in `gap_report` and `remove_no_flux_reactions` (was: an error when a flux was unbounded)
* Run the flux variability analysis of the whole model twice in `gap_report` (was: once per blocked metabolite)
* Accept one id as a string for `ignore_mets`, `seeds` and `targets` (was: read as a list of characters)
* Maximise and minimise a reaction in the search for blocked reactions (`gap_report`, `connect_blocked_reactions`, `fill_gaps_fast_lp`) only when no earlier solution has a flux in it (yeast-GEM: 55 s with HiGHS, was: 146 s)
* Repeat a problem that the solver calls infeasible in the search for blocked reactions, and continue with a warning when the verdict stays (was: `Infeasible`, although the model has a solution; GLPK on ecYeastGEM)
* List every metabolite that cannot be produced in `needed_for_production` (each includes itself) and cover all of them in `min_to_connect` of `gap_report` (was: a metabolite that is consumed only with other missing metabolites was left out)
* Set the objective of `fill_gaps_fast_lp` once instead of for every blocked reaction (was: more than 2000 s for iJO1366 without 200 of its reactions)
* Widen the bounds to find and connect blocked reactions in `connect_blocked_reactions`, as RAVEN does (was: a reaction with a largest flux below `threshold` counted as blocked on a growth medium)
* Add a needed template reaction with a small flux in `fill_gaps_fast_lp`, as RAVEN does (was: left out below half of `epsilon`)
* Leave out the LP of a blocked reaction in `fill_gaps_fast_lp` that already carries flux in the solution for an earlier one, as RAVEN does (iIT341 without 20 reactions, HiGHS: 1.5 s with 25 LPs, was: 5.0 s with 200)
* Try the forward direction of a blocked reaction first in `fill_gaps_fast_lp`, and the reverse direction when that has no solution, as RAVEN does (was: a flux variability analysis of the blocked reactions to choose the direction)
* Give a reaction without its own LP in `candidates_per_reaction` of `fill_gaps_fast_lp` the template reactions of the first solution that connects it

### Reconstruction

* Replace an E-value of 0 in `assign_kos` by the smallest other E-value when that is below 1e-250 (was: always 1e-250, so a related KO with an E-value of 1e-290 replaced the KO with 0)
* Report up to 500 targets per query in `run_diamond`, as BLAST+ does (was: 25, the default of DIAMOND)
* Leave a gene to the next template of `preferred_order` in `get_model_from_homology` when the template before it loses the mapping (was: the gene could end in no template)
* Compare the template gene with the model of its own template for `only_genes_in_models` in `get_model_from_homology` (was: with the genes of all templates)
* Keep the references of the template reactions in `get_model_from_homology`, as in RAVEN (was: only with `preserve_notes=True`)
* Replace the characters of a model id that a gene rule cannot hold by `_` in the placeholder genes of `get_model_from_homology`

### Localization

* Maximise the growth in `assign_compartments` and `relocate_reactions` for a model whose objective is minimised (was: minimised)
* Solve the MILPs of `predict_localization` and `assign_compartments` with `solve_milp`, on every solver interface (was: `ValueError` on scipy; `mip_gap` was used by Gurobi only; a time limit below 1 s became 0)
* New: argument `base_metabolite` in `predict_localization` and `apply_localization` for models with a different metabolite id per compartment
* Add the transports of a pathway that `predict_localization` splits (was: not added when the metabolite was already in the other compartment)
* Keep a reaction in its compartment in `predict_localization` when another placement has the same score
* Accept a numpy number as `transport_cost` in `predict_localization` (was: `AttributeError`)
* Copy annotation, notes and subsystem to the metabolites and reactions that `apply_assignment` adds
* Skip a transport reaction in `relocate_reactions`, with a warning (was: turned into a source of the metabolite)
* Add no transport in `relocate_reactions` for a metabolite that a reaction of the model transports
* Match the gap-filling candidates of `assign_compartments` to the model by `base_metabolite` (was: by metabolite id)
* Keep the first of several rows with one gene id in `LocalizationScores`, with a warning, as in RAVEN (was: `ValueError` in `predict_localization`)
* Read numeric gene ids as text in `load_deeploc` and `load_mulocdeep` (was: numbers that match no gene of the model)
* Keep the raw confidence and join columns that get the same name in `LocalizationScores.with_compartments`
* Test the copies of a reaction in several compartments in `assign_compartments(..., multi_localize=True)` for models with infinite bounds (was: a loop with an unlimited flux ended the test, and every copy was left out)
* Read every name of a UniProt entry in `load_uniprot` and `fetch_uniprot_localization` (was: `b0720 JW0710` was one gene, which matched no gene of a model)
* Read the text-mining files of COMPARTMENTS in `load_compartments`, as RAVEN does (was: no scores, because the last column is a web address)
* New: `COMPARTMENTS_COMPARTMENT_MAP`, the compartment map for `load_compartments` without "cytoplasm", which ties proteins of organelles with the cytosol

### Tasks

* Report a compartment that the model does not have in `ALLMETSIN[...]` as a task error (was: ignored)
* Find the essential reactions of a task in a model with infinite bounds in `find_task_essential_reactions` (was: the task was reported as failed)
* Fail a task in `check_tasks` with GLPK when it is infeasible by less than 1e-3 (was: passed, or failed for a `should_fail` task)
* Ignore the changed bounds of a reaction that is not in the model, with a warning, as RAVEN does (was: the task failed)
* Fail a task whose changed bounds exclude each other, for example a lower bound above the upper bound of the model (was: `ValueError`, which ended the whole task list)

### Data

* Merge the manifest of `RAVEN_PYTHON_MANIFEST` into the registries of data files and binaries (was: read only when the registry was empty, which it never is)
* Download a data file in several processes at the same time (was: they wrote to the same partial file, with `SHA256 mismatch` or `FileNotFoundError`)
* Raise `OSError` in `fetch_kegg_files` for an incomplete download and leave no partial file (was: the partial file was used by the next run)

### Context-specific models

* Change the default `prod_weight` of `run_ftinit` to 5, as in `ftinit` (was: 0.5)
* Continue with the next run of a step in `ftinit` when a run has no solution, as RAVEN does (was: `OptimizationError` when the first run of the last step found none in its 5 s)
* Warn in `ftinit` about an unproven gap only when the schedule of the step does not accept the gap (was: also for an accepted gap)
* Leave out reactions with score 0 from `FtInitResult.on_reactions` (was: a producer of a detected metabolite was included and the next step forced it to carry flux)
* Treat a gene with score NaN as unscored in `remove_low_score_genes` (was: it could be removed)
* Count a gene that a rule names twice once in `score_reactions_from_genes` and `remove_low_score_genes`
* Merge the metabolites of a linear pathway in the order of the model in `merge_linear`, as RAVEN does (was: in the order in which the reactions name them, so another reaction of a group could remain; on yeast-GEM the result equals that of RAVEN)
* Keep the objective in `merge_linear`: a merged reaction has the summed coefficients of its reactions (was: no objective)
* Merge a reaction that only runs backwards in `merge_linear` as an irreversible one, as RAVEN does (was: as a reversible one)
* Leave out rows with a level that has no score in `hpa_gene_scores` with a warning, for example `N/A` and `Not representative` in HPA files, as RAVEN does (was: `ValueError`, also for a level of another tissue)
* Count a reaction as a producer of a detected metabolite in `ftinit(..., metabolomics=...)` only in a direction that its bounds allow (was: also the products of a reaction that can only run backwards)
* Keep the metabolites that the tasks use in the model of `ftinit`, as RAVEN does, so that `check_tasks` finds them (was: removed when no reaction was left)
* Raise `ValueError` in `prep_init_model` for an external compartment that is not in the model, as RAVEN does (was: no reaction was classified as import or extracellular)
* Raise `ValueError` in `score_for_init` for a cell type that does not occur in the chosen tissue (was: every gene was left out when the cell type occurred in another tissue)
* Accept expression of several cell types of one tissue without a threshold in `score_for_init` (was: `ValueError`)
* Raise `ValueError` in `score_for_init` for a per-gene threshold whose length differs from the number of genes (was: the values were read in order and the remaining genes got the lowest score)
* Keep the highest level of repeated rows of a gene, tissue and cell type in `parse_hpa`, as RAVEN does (was: all rows, which changed the average)
* Remove reactions that form an isolated loop with a negative summed score in `ftinit`, as RAVEN does (was: every loop was kept)
* Open the exchange reactions while `prep_init_model` and `ftinit` select reactions, and return the bounds of the template, as RAVEN does (was: the reactions of a nutrient outside the medium of the template were left out of the model or removed whatever their score)

### Comparison

* Compare gene rules by logic in `diff_models`: `a or (a and b)` equals `a` (was: reported as a difference)
* Show coefficients with 15 digits in `diff_models` (was: 6, so a small difference was shown as `A=1 B=1`)
* Compare the coefficients of equations in `compare_models` with 15 digits (was: 6, so equations with a small difference counted as shared)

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
