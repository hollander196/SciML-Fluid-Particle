% =========================================================================
%  A Script that Implements a Single-Objective Constrained Genetic Algorithm 
%  (Deb's constrained-dominance NSGA-II-style GA) using Second Degree (Quadratic) 
%  Polynomial Regression surrogates.
%
%  Excel file loaded from the same directory as this script.
%  Excel file: first 4 cols = factors, last 4 = responses.
%  Surrogate models (Polynomial / RSM Regression).
%
%  Objective:            minimize Y3
%  Constraints:          Y1 >= 0.03   (functional constraint, not an objective)
%                         Y4 >= 2      (functional constraint, not an objective)
%
%  Constrained-dominance rule (Deb et al., 2002):
%    - any feasible solution dominates any infeasible solution, regardless
%      of objective value
%    - between two infeasible solutions, the one with lower (normalized)
%      total constraint violation dominates
%    - between two feasible solutions, the one with the lower objective
%      (Y3) dominates
%
%  Requires: Statistics and Machine Learning Toolbox (for kfoldConfig via
%  cvpartition). Everything else uses base MATLAB.
% =========================================================================

function MOGA_optimisation_with_polynomial_directory
    main();
end

function main()
    % Reproducibility
    rng(42);

    % Input file (same directory as this script)
    scriptDir = get_base_dir();
    filePath = fullfile(scriptDir, "Mixing_tank_multiple_responses.xlsx");

    % Read and clean data
    data = readtable(filePath, 'VariableNamingRule', 'preserve');
    origNames = data.Properties.VariableNames;
    validNames = cellfun(@make_valid_name, origNames, "UniformOutput", false);
    data.Properties.VariableNames = validNames;
    data = rmmissing(data);

    predictors = validNames(1:4);
    responses  = validNames(5:8);
    y1_col = responses{1};
    y3_col = responses{3};
    y4_col = responses{4};

    X = table2array(data(:, predictors));
    X_rsm = build_rsm_matrix(X);

    % Fit one surrogate model per response; report both training-set and
    % 5-fold cross-validated R2/MSE. Training metrics alone can look
    % excellent while the surrogate overfits (14 RSM terms + intercept),
    % which the GA would then happily exploit.
    models = struct();
    nResp = numel(responses);
    responseNames = responses(:);
    trainR2Arr = zeros(nResp, 1);
    trainMSEArr = zeros(nResp, 1);
    cvR2Arr = zeros(nResp, 1);
    cvMSEArr = zeros(nResp, 1);

    for k = 1:nResp
        r = responses{k};
        y = table2array(data(:, r));

        coeffs = fit_linear_regression(X_rsm, y);
        yPred = predict_linear(X_rsm, coeffs);
        trainMSE = mean((y - yPred).^2);
        ssRes = sum((y - yPred).^2);
        ssTot = sum((y - mean(y)).^2);
        trainR2 = 1 - ssRes / ssTot;

        [cvR2, cvMSE] = kfold_r2_mse(X_rsm, y, 5, 42);

        models.(r) = coeffs;
        trainR2Arr(k) = trainR2;
        trainMSEArr(k) = trainMSE;
        cvR2Arr(k) = cvR2;
        cvMSEArr(k) = cvMSE;
    end

    metricsRows = table(responseNames, trainR2Arr, trainMSEArr, cvR2Arr, cvMSEArr, ...
        'VariableNames', {'Response', 'Train_R2', 'Train_MSE', 'CV_R2', 'CV_MSE'});

    disp("Surrogate model metrics (training vs. 5-fold CV):");
    disp(metricsRows);

    if any(metricsRows.Train_R2 - metricsRows.CV_R2 > 0.1)
        disp(" ");
        disp("WARNING: large gap between training R2 and CV R2 for at least " + ...
             "one response -- surrogate may be overfitting the RSM terms. " + ...
             "Treat optimizer output with caution / consider fewer terms or " + ...
             "more DOE points.");
    end

    % GA parameters
    POP_SIZE = 100;
    NGEN     = 80;
    CXPB     = 0.9;
    MUTPB    = 0.2;
    ETA_C    = 20.0;
    ETA_M    = 20.0;

    low = min(X, [], 1)';
    up  = max(X, [], 1)';

    y1_lb = 0.03;
    y4_lb = 2.0;

    nVars = numel(low);

    % Initialize population
    pop = cell(POP_SIZE, 1);
    fitness = zeros(POP_SIZE, 2);   % columns: [y3, viol]
    predsAll = cell(POP_SIZE, 1);
    for i = 1:POP_SIZE
        ind = low + (up - low) .* rand(nVars, 1);
        pop{i} = ind;
        [fit, p] = evaluate_solution(ind, models, y1_col, y3_col, y4_col, y1_lb, y4_lb);
        fitness(i, :) = fit;
        predsAll{i} = p;
    end

    % Evolution loop (single-objective constrained GA with elitist
    % replacement based on constrained-dominance ranking)
    for gen = 1:NGEN
        offspring = cell(POP_SIZE, 1);
        nOff = 0;
        while nOff < POP_SIZE
            p1 = tournament_selection(pop, fitness);
            p2 = tournament_selection(pop, fitness);

            if rand() < CXPB
                [c1, c2] = sbx_crossover(p1, p2, low, up, ETA_C);
            else
                c1 = p1; c2 = p2;
            end

            c1 = polynomial_mutation(c1, low, up, ETA_M, MUTPB);
            c2 = polynomial_mutation(c2, low, up, ETA_M, MUTPB);

            nOff = nOff + 1;
            offspring{nOff} = c1;
            if nOff < POP_SIZE
                nOff = nOff + 1;
                offspring{nOff} = c2;
            end
        end

        offFitness = zeros(POP_SIZE, 2);
        offPreds = cell(POP_SIZE, 1);
        for i = 1:POP_SIZE
            [fit, p] = evaluate_solution(offspring{i}, models, y1_col, y3_col, y4_col, y1_lb, y4_lb);
            offFitness(i, :) = fit;
            offPreds{i} = p;
        end

        combined = [pop; offspring];
        combinedFitness = [fitness; offFitness];
        combinedPreds = [predsAll; offPreds];

        % Elitist selection: rank the combined pool by constrained-dominance
        % (feasible-by-Y3 first, then infeasible-by-violation) and keep the
        % top POP_SIZE. No crowding distance is needed since there is only
        % one true objective once feasibility is enforced as a gate.
        order = rank_by_constrained_dominance(combinedFitness);
        order = order(1:POP_SIZE);

        pop = combined(order);
        fitness = combinedFitness(order, :);
        predsAll = combinedPreds(order);
    end

    % Final ranking of the last population
    order = rank_by_constrained_dominance(fitness);

    nFinal = numel(order);
    nPred = numel(predictors);
    nResp = numel(responses);
    predictorsMat = zeros(nFinal, nPred);
    y3Arr = zeros(nFinal, 1);
    violArr = zeros(nFinal, 1);
    predsMat = zeros(nFinal, nResp);

    for idx = 1:nFinal
        i = order(idx);
        predictorsMat(idx, :) = pop{i}';
        y3Arr(idx) = fitness(i, 1);
        violArr(idx) = fitness(i, 2);
        p = predsAll{i};
        for f = 1:nResp
            predsMat(idx, f) = p.(responses{f});
        end
    end

    resultRows = array2table([predictorsMat, y3Arr, violArr, predsMat], ...
        'VariableNames', [predictors, {'Y3_obj', 'total_violation'}, responses]);

    feasibleMask = resultRows.total_violation <= 1e-9;
    feasible = resultRows(feasibleMask, :);

    if isempty(feasible)
        disp(" ");
        disp("WARNING: no feasible solution found after " + NGEN + ...
             " generations -- showing the 10 least-infeasible candidates " + ...
             "instead. Consider relaxing constraints, widening factor " + ...
             "bounds, or increasing NGEN/POP_SIZE.");
        sortedByViol = sortrows(resultRows, "total_violation");
        nShow = min(10, height(sortedByViol));
        feasible = sortedByViol(1:nShow, :);
    end

    feasibleSorted = sortrows(feasible, "Y3_obj");
    best = feasibleSorted(1, :);

    % Save outputs to Excel (same directory as this script)
    outFile = fullfile(scriptDir, "MOGA_Poly_Optimisation_results.xlsx");

    writetable(resultRows, outFile, 'Sheet', 'Final_population_ranked');
    writetable(feasible, outFile, 'Sheet', 'Feasible');
    writetable(metricsRows, outFile, 'Sheet', 'Model_Metrics');

    % Print surrogate model statistics and the best feasible solution
    disp(" ");
    disp("Best feasible solution (minimizes Y3 subject to Y1>=0.03, Y4>=2):");
    displayCols = [predictors, responses, {'total_violation'}];
    displayCols = displayCols(ismember(displayCols, best.Properties.VariableNames));
    disp(best(:, displayCols));
    disp("Results saved to " + outFile);
end


% -------------------------------------------------------------------
% Utilities
% -------------------------------------------------------------------

function scriptDir = get_base_dir()
    try
        scriptDir = fileparts(mfilename("fullpath"));
        if isempty(scriptDir)
            scriptDir = pwd;
        end
    catch
        scriptDir = pwd;
    end
end

% Sanitise column names to valid MATLAB identifiers
function s = make_valid_name(name)
    s = strtrim(name);
    s = strrep(s, " ", "_");
    s = regexprep(s, "[^0-9a-zA-Z_]", "_");
    if ~isempty(regexp(s, "^\d", "once"))
        s = "x_" + s;
    end
    s = char(s);
end

function feat = make_rsm_features(v)
    v = v(:)';   % row vector
    n = numel(v);
    linearTerms = v;
    quadTerms = v .^ 2;
    interTerms = [];
    for i = 1:(n - 1)
        for j = (i + 1):n
            interTerms(end + 1) = v(i) * v(j); %#ok<AGROW>
        end
    end
    feat = [linearTerms, quadTerms, interTerms];
end

function Xrsm = build_rsm_matrix(X)
    [~, n] = size(X);
    linearTerms = X;
    quadTerms = X .^ 2;
    interCols = [];
    for i = 1:(n - 1)
        for j = (i + 1):n
            interCols = [interCols, X(:, i) .* X(:, j)]; %#ok<AGROW>
        end
    end
    Xrsm = [linearTerms, quadTerms, interCols];
end

% Ordinary least squares with intercept, returned as a coefficient vector
% where coeffs(1) is the intercept and coeffs(2:end) multiply X_rsm's
% columns (mirrors sklearn's LinearRegression(fit_intercept=True)).
function coeffs = fit_linear_regression(Xrsm, y)
    designMat = [ones(size(Xrsm, 1), 1), Xrsm];
    coeffs = designMat \ y;
end

function yPred = predict_linear(Xrsm, coeffs)
    designMat = [ones(size(Xrsm, 1), 1), Xrsm];
    yPred = designMat * coeffs;
end

function [r2, mse] = kfold_r2_mse(Xrsm, y, nSplits, seed)
    n = size(Xrsm, 1);
    k = min(nSplits, n);
    if k < 2
        r2 = NaN; mse = NaN;
        return;
    end
    rngState = rng();
    rng(seed);
    cvp = cvpartition(n, 'KFold', k);
    rng(rngState);

    yTrueAll = [];
    yPredAll = [];
    for fold = 1:k
        trainIdx = training(cvp, fold);
        testIdx = test(cvp, fold);
        coeffs = fit_linear_regression(Xrsm(trainIdx, :), y(trainIdx));
        pred = predict_linear(Xrsm(testIdx, :), coeffs);
        yTrueAll = [yTrueAll; y(testIdx)]; %#ok<AGROW>
        yPredAll = [yPredAll; pred]; %#ok<AGROW>
    end

    mse = mean((yTrueAll - yPredAll) .^ 2);
    ssRes = sum((yTrueAll - yPredAll) .^ 2);
    ssTot = sum((yTrueAll - mean(yTrueAll)) .^ 2);
    if ssTot > 0
        r2 = 1 - ssRes / ssTot;
    else
        r2 = NaN;
    end
end


% -------------------------------------------------------------------
% Constrained-dominance (Deb's rule) -- single objective (Y3) + constraints
% -------------------------------------------------------------------

% fitA, fitB: [y3, viol] rows. Returns true if A constrained-dominates B.
function tf = constrained_dominates(fitA, fitB)
    y3A = fitA(1); violA = fitA(2);
    y3B = fitB(1); violB = fitB(2);
    feasA = violA <= 1e-9;
    feasB = violB <= 1e-9;

    if feasA && ~feasB
        tf = true;
    elseif ~feasA && feasB
        tf = false;
    elseif ~feasA && ~feasB
        tf = violA < violB;
    else
        tf = y3A < y3B;
    end
end

function ind = tournament_selection(pop, fitness)
    n = numel(pop);
    i1 = randi(n);
    i2 = randi(n);
    if constrained_dominates(fitness(i1, :), fitness(i2, :))
        ind = pop{i1};
    elseif constrained_dominates(fitness(i2, :), fitness(i1, :))
        ind = pop{i2};
    else
        lo = min(i1, i2);
        hi = max(i1, i2);
        pick = lo + randi(hi - lo + 1) - 1;
        ind = pop{pick};
    end
end

% Returns indices sorted best-to-worst under the constrained-dominance
% rule: all feasible (ascending Y3) before all infeasible (ascending
% violation).
function order = rank_by_constrained_dominance(fitness)
    n = size(fitness, 1);
    feasible = fitness(:, 2) <= 1e-9;
    key1 = double(~feasible);                 % 0 = feasible first
    key2 = fitness(:, 1);                      % Y3 for feasible rows
    key2(~feasible) = fitness(~feasible, 2);   % violation for infeasible rows
    [~, order] = sortrows([key1, key2], [1, 2]);
end


% -------------------------------------------------------------------
% Simulated Binary Crossover (SBX)
% -------------------------------------------------------------------

function [c1, c2] = sbx_crossover(p1, p2, low, up, etaC)
    c1 = p1;
    c2 = p2;
    n = numel(p1);
    for i = 1:n
        if rand() <= 0.5
            if abs(p1(i) - p2(i)) > 1e-14
                x1 = min(p1(i), p2(i));
                x2 = max(p1(i), p2(i));
                randBeta = rand();

                beta = 1 + 2 * (x1 - low(i)) / (x2 - x1);
                alpha = 2 - beta ^ (-(etaC + 1));
                if randBeta <= 1 / alpha
                    betaq = (randBeta * alpha) ^ (1 / (etaC + 1));
                else
                    betaq = (1 / (2 - randBeta * alpha)) ^ (1 / (etaC + 1));
                end
                c1(i) = 0.5 * ((x1 + x2) - betaq * (x2 - x1));

                beta = 1 + 2 * (up(i) - x2) / (x2 - x1);
                alpha = 2 - beta ^ (-(etaC + 1));
                if randBeta <= 1 / alpha
                    betaq = (randBeta * alpha) ^ (1 / (etaC + 1));
                else
                    betaq = (1 / (2 - randBeta * alpha)) ^ (1 / (etaC + 1));
                end
                c2(i) = 0.5 * ((x1 + x2) + betaq * (x2 - x1));

                c1(i) = min(max(c1(i), low(i)), up(i));
                c2(i) = min(max(c2(i), low(i)), up(i));
            end
        end
    end
end

% Polynomial mutation
function out = polynomial_mutation(child, low, up, etaM, mutProb)
    out = child;
    n = numel(child);
    for i = 1:n
        if rand() < mutProb
            x = out(i);
            delta1 = (x - low(i)) / (up(i) - low(i));
            delta2 = (up(i) - x) / (up(i) - low(i));
            randMut = rand();
            mutPow = 1 / (etaM + 1);

            if randMut < 0.5
                xy = 1 - delta1;
                val = 2 * randMut + (1 - 2 * randMut) * (xy ^ (etaM + 1));
                deltaq = val ^ mutPow - 1;
            else
                xy = 1 - delta2;
                val = 2 * (1 - randMut) + 2 * (randMut - 0.5) * (xy ^ (etaM + 1));
                deltaq = 1 - val ^ mutPow;
            end

            x = x + deltaq * (up(i) - low(i));
            out(i) = min(max(x, low(i)), up(i));
        end
    end
end


% -------------------------------------------------------------------
% Evaluation: single objective (Y3) + normalized constraint violation
% -------------------------------------------------------------------

function [fit, preds] = evaluate_solution(x, models, y1_col, y3_col, y4_col, y1_lb, y4_lb)
    feat = make_rsm_features(x);

    fn = fieldnames(models);
    preds = struct();
    for k = 1:numel(fn)
        name = fn{k};
        coeffs = models.(name);
        preds.(name) = predict_linear(feat, coeffs);
    end

    y3 = preds.(y3_col);

    % Normalized (relative) violation so Y1 (bound 0.03) and Y4 (bound 2.0)
    % contribute on comparable scales instead of the raw absolute sum,
    % which would be dominated by whichever response has larger units.
    y1_viol = max(0.0, (y1_lb - preds.(y1_col)) / y1_lb);
    y4_viol = max(0.0, (y4_lb - preds.(y4_col)) / y4_lb);
    viol = y1_viol + y4_viol;

    fit = [y3, viol];
end
