classdef USM_NoGroupSearch < UncertaintyAwareSurrogateMOEA % < ALGORITHM>
% <2026> <multi> <real> <expensive/none>
% Ablation variant without interchangeable-variable detection and group search.
% SPDX-License-Identifier: Apache-2.0
    methods
        function main(Algorithm,Problem)
            Algorithm.runMode(Problem,'no_group_search');
        end
    end
end
