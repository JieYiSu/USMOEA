classdef USM_NoPareto < UncertaintyAwareSurrogateMOEA % < ALGORITHM>
% <2026> <multi> <real> <expensive/none>
% Ablation without additional Pareto-front guidance. Shared objective
% quality, uncertainty gating and the convergence weight are retained.
% SPDX-License-Identifier: Apache-2.0
    methods
        function main(Algorithm,Problem)
            Algorithm.runMode(Problem,'no_pareto');
        end
    end
end
