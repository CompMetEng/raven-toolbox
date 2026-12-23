function generate_oracles(only)
% generate_oracles  Record MATLAB RAVEN's answers for the parity checks.
%
% Runs a set of RAVEN functions on the fixtures in tests/data/parity/ and
% writes what they return as JSON into tests/data/parity/oracles/. The Python
% side (tests/parity/test_oracles.py) then asserts that raven-toolbox returns
% the same, without needing MATLAB at test time.
%
% Only tier-1 behaviour belongs here: deterministic answers that both
% implementations should agree on exactly. Anything solved by MILP has
% alternate optima and is compared as an overlap band instead -- see
% tests/parity/README.md.
%
% Usage, with RAVEN on the MATLAB path:
%
%     cd scripts/parity
%     generate_oracles
%
% Commit the resulting JSON together with the RAVEN commit it came from, which
% is recorded in oracles/PROVENANCE.md by this function.
%
% generate_oracles('lipids') writes only the oracles of the lipid conversion
% (tests/parity/test_lipids_parity.py) and records their RAVEN commit in
% oracles/PROVENANCE_lipids.md, so that the other oracles keep their recorded
% provenance. The lipid functions are in RAVEN's src/lipids.
%
% generate_oracles('biomass') writes only the biomass mass fractions with given
% molar masses (tests/parity/test_biomass_parity.py) and records their RAVEN
% commit in oracles/PROVENANCE_biomass.md.

here = fileparts(mfilename('fullpath'));
repoRoot = fileparts(fileparts(here));
fixtureDir = fullfile(repoRoot, 'tests', 'data', 'parity');
oracleDir = fullfile(fixtureDir, 'oracles');
if ~exist(oracleDir, 'dir')
    mkdir(oracleDir);
end

if nargin < 1
    only = 'all';
end

if strcmp(only, 'all')
    model = readYAMLmodel(fullfile(fixtureDir, 'tiny.yml'));

    writeOracle(oracleDir, 'model_structure', modelStructure(model));
    writeOracle(oracleDir, 'elemental_balance', elementalBalance(model));
    writeOracle(oracleDir, 'gpr_dnf', gprDnf(model));
    writeOracle(oracleDir, 'reporter_fold_changes', reporterFoldChanges(model));
    writeOracle(oracleDir, 'empty_condition', emptyCondition(model));
    writeProvenance(oracleDir, 'PROVENANCE.md', 'readYAMLmodel');
end
if any(strcmp(only, {'all', 'lipids'}))
    lipidOracles(fixtureDir, oracleDir);
    writeProvenance(oracleDir, 'PROVENANCE_lipids.md', 'slimer');
end
if any(strcmp(only, {'all', 'biomass'}))
    biomassOracles(fixtureDir, oracleDir);
    writeProvenance(oracleDir, 'PROVENANCE_biomass.md', 'getBiomassFractions');
end
fprintf('Oracles written to %s\n', oracleDir);
end


function biomassOracles(fixtureDir, oracleDir)
% Mass fractions of the lipid pseudoreaction of tests/data/parity/biomass_lipid.yml: the mass
% from the formula (R groups count as zero), with given molar masses, with a given mass and
% the offset of a strategy, and with the strategy 'grams', where a given mass marks a
% metabolite in mmol/gDW. The proton of the pseudoreaction does not count.
model = readYAMLmodel(fullfile(fixtureDir, 'biomass_lipid.yml'));
cases = struct('name', {'formula', 'given', 'given_minus_water', 'grams'}, ...
    'strategy', {'mw', 'mw', 'mw_minus_water', 'grams'}, ...
    'ids', {{}, {'pc_c'}, {'pc_c', 'erg_c'}, {'pc_c'}}, ...
    'masses', {[], 760, [760 400], 760});
out = struct();
for i = 1:numel(cases)
    config = struct('biomass_rxn', 'r_biomass', 'proton_met', 'h_c');
    config.components = {struct('name', 'lipid', 'pseudoreaction_name', 'lipid pseudoreaction', ...
        'mass_strategy', cases(i).strategy)};
    if ~isempty(cases(i).ids)
        config.metabolite_mass = struct('id', cases(i).ids, 'mass', num2cell(cases(i).masses));
    end
    fractions = getBiomassFractions(model, config);
    out.(cases(i).name) = struct('strategy', cases(i).strategy, 'ids', {cases(i).ids}, ...
        'masses', reshape(cases(i).masses, 1, []), 'lipid', fractions.lipid);
end
writeOracle(oracleDir, 'biomass_metabolite_mass', out);
end


function lipidOracles(fixtureDir, oracleDir)
% The lipid conversion on the toy model in tests/data/parity/lipids: the lipid composition of
% the condition HIGH, and the SLIME model of the condition REF.
dir = fullfile(fixtureDir, 'lipids');
config = readLipidConfig(fullfile(dir, 'config.yml'));
pooled = readYAMLmodel(fullfile(dir, 'pooled.yml'));

composed = setLipidComposition(pooled, config, 'HIGH');
writeOracle(oracleDir, 'lipids_composition', lipidModel(composed));

slime = slimer(pooled, config, 'REF', 'verbose', false);
writeOracle(oracleDir, 'lipids_slime', lipidModel(slime));
end


function out = lipidModel(model)
% Ids, bounds, stoichiometry, and the names and formulas that the lipid functions set.
out = struct();
out.rxns = reshape(model.rxns, 1, []);
out.mets = reshape(model.mets, 1, []);
out.lb = reshape(model.lb, 1, []);
out.ub = reshape(model.ub, 1, []);
out.metNames = reshape(model.metNames, 1, []);
out.metFormulas = reshape(model.metFormulas, 1, []);
out.rxnNames = reshape(model.rxnNames, 1, []);
[metIdx, rxnIdx, coeff] = find(model.S);
entries = cell(1, numel(coeff));
for k = 1:numel(coeff)
    entries{k} = struct('rxn', model.rxns{rxnIdx(k)}, 'met', model.mets{metIdx(k)}, ...
        'coefficient', coeff(k));
end
out.stoichiometry = entries;
end


function out = modelStructure(model)
% What the reader saw: ids, bounds, stoichiometry, gene rules.
out = struct();
out.rxns = reshape(model.rxns, 1, []);
out.mets = reshape(model.mets, 1, []);
out.genes = reshape(model.genes, 1, []);
out.lb = reshape(model.lb, 1, []);
out.ub = reshape(model.ub, 1, []);
out.grRules = reshape(model.grRules, 1, []);

% Stoichiometry as a list of {rxn, met, coefficient}, so the comparison does
% not depend on either side's matrix layout.
[metIdx, rxnIdx, coeff] = find(model.S);
entries = cell(1, numel(coeff));
for k = 1:numel(coeff)
    entries{k} = struct( ...
        'rxn', model.rxns{rxnIdx(k)}, ...
        'met', model.mets{metIdx(k)}, ...
        'coefficient', coeff(k));
end
out.stoichiometry = entries;
end


function out = elementalBalance(model)
% getElementalBalance grades each reaction: 1 balanced, 0 unbalanced,
% -1 undecidable (a participating metabolite has no formula).
balance = getElementalBalance(model);
out = struct();
out.rxns = reshape(model.rxns, 1, []);
out.balanceStatus = reshape(balance.balanceStatus, 1, []);
end


function out = gprDnf(model)
% Gene rules normalised to disjunctive normal form.
rules = cell(1, numel(model.grRules));
for i = 1:numel(model.grRules)
    if isempty(model.grRules{i})
        rules{i} = '';
    else
        rules{i} = grRuleToDNF(model.grRules{i});
    end
end
out = struct();
out.rxns = reshape(model.rxns, 1, []);
out.grRules = reshape(model.grRules, 1, []);
out.dnf = rules;
end


function out = reporterFoldChanges(model)
% Reporter metabolites for the full gene set and for the up- and
% down-regulated subsets, with one fold change per gene.
pvalues = [0.01 0.2 0.7];
foldChanges = [2 -1 3];
if numel(model.genes) ~= numel(pvalues)
    error('generate_oracles:fixture', 'tiny.yml must have %d genes.', numel(pvalues));
end
rep = reporterMetabolites(model, model.genes, pvalues, 'geneFoldChanges', foldChanges);
tests = cell(1, numel(rep));
for k = 1:numel(rep)
    tests{k} = struct('test', rep(k).test, 'mets', {reshape(rep(k).mets, 1, [])}, ...
        'metZScores', reshape(rep(k).metZScores, 1, []));
end
out = struct();
out.genes = reshape(model.genes, 1, []);
out.pvalues = pvalues;
out.foldChanges = foldChanges;
out.tests = tests;
end


function out = emptyCondition(model)
% An empty condition file: how many fields parseYAML returns and whether
% applyCondition changes the bounds.
file = [tempname '.yml'];
fid = fopen(file, 'w');
fclose(fid);
cleanup = onCleanup(@() delete(file));
cond = parseYAML(file);
changed = applyCondition(model, file);
out = struct();
out.nFields = numel(fieldnames(cond));
out.modelChanged = ~isequal(model.lb, changed.lb) || ~isequal(model.ub, changed.ub);
end


function writeOracle(oracleDir, name, data)
target = fullfile(oracleDir, [name '.json']);
fid = fopen(target, 'w');
if fid == -1
    error('generate_oracles:cannotWrite', 'Could not open %s', target);
end
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s', jsonencode(data, 'PrettyPrint', true));
end


function writeProvenance(oracleDir, fileName, probe)
% Record which RAVEN produced these answers, so a stale oracle is visible.
commit = 'unknown';
try
    ravenDir = fileparts(which(probe));
    [status, out] = system(sprintf('git -C "%s" rev-parse HEAD', ravenDir));
    if status == 0
        commit = strtrim(out);
    end
catch
    % Leave as unknown -- provenance is best-effort, not a hard requirement.
end

text = sprintf([ ...
    '# Oracle provenance\n\n' ...
    'Generated by `scripts/parity/generate_oracles.m`.\n\n' ...
    '- RAVEN commit: `%s`\n' ...
    '- MATLAB: %s\n' ...
    '- Generated: %s\n\n' ...
    'Regenerate after changing a fixture or after a RAVEN change that could\n' ...
    'affect these functions, and commit the result.\n'], ...
    commit, version, datestr(now, 'yyyy-mm-dd'));

fid = fopen(fullfile(oracleDir, fileName), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s', text);
end
