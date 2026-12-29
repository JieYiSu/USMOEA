classdef USM_NoUncertainty < UncertaintyAwareSurrogateMOEA % < ALGORITHM>
% <2026> <multi> <real> <expensive/none>
% Single-kernel control without the guard or uncertainty-guided infill.
% SPDX-License-Identifier: Apache-2.0
    methods
        function main(Algorithm,Problem)
            Algorithm.runMode(Problem,'no_uncertainty');
        end
    end
end
