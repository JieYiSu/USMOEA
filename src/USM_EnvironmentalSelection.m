function Population = USM_EnvironmentalSelection(Population,N)
%USM_EnvironmentalSelection NSGA-II environmental selection used by the
%surrogate-assisted algorithm.
% SPDX-License-Identifier: Apache-2.0

    if length(Population) <= N
        return;
    end
    [FrontNo,MaxFNo] = NDSort(Population.objs,Population.cons,N);
    Next = FrontNo < MaxFNo;
    CrowdDis = CrowdingDistance(Population.objs,FrontNo);
    Last = find(FrontNo == MaxFNo);
    [~,Rank] = sort(CrowdDis(Last),'descend');
    Need = N-sum(Next);
    Next(Last(Rank(1:min(Need,length(Rank))))) = true;
    Population = Population(Next);
end
