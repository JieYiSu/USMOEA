classdef USM_NSGAII_Baseline < ALGORITHM
% <2002> <multi> <real> <large/none> <constrained/none> <expensive/none> <multimodal/none> <sparse/none> <dynamic/none> <multitask/none> <bilevel/none> <robust/none>
% Reproducible NSGA-II baseline using the same PlatEMO interface and seed
% parameter as the surrogate-assisted variants.
% SPDX-License-Identifier: Apache-2.0
    methods
        function main(Algorithm,Problem)
            seed = Algorithm.ParameterSet([]);
            if ~isempty(seed) && isfinite(seed)
                rng(seed,'twister');
            end
            Population = Problem.Initialization();
            Population = USM_EnvironmentalSelection(Population,Problem.N);
            while Algorithm.NotTerminated(Population)
                [FrontNo,CrowdDis] = USM_NSGAII_Rank(Population);
                MatingPool = TournamentSelection(2,Problem.N,FrontNo,-CrowdDis);
                Offspring = OperatorGA(Problem,Population(MatingPool));
                Population = USM_EnvironmentalSelection([Population,Offspring],Problem.N);
            end
        end
    end
end

function [FrontNo,CrowdDis] = USM_NSGAII_Rank(Population)
    [FrontNo,~] = NDSort(Population.objs,Population.cons,length(Population));
    CrowdDis = CrowdingDistance(Population.objs,FrontNo);
end
