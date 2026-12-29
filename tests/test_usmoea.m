function test_usmoea
%TEST_USMOEA Exercise budget accounting, reproducibility and the controls.
% SPDX-License-Identifier: Apache-2.0
    state = rng;
    cleanup = onCleanup(@()rng(state));
    first = demo_usmoea('DTLZ4',20,7,213);
    second = demo_usmoea('DTLZ4',20,7,213);
    assert(isequal(first,second),'Repeated seeded runs differ.');
    assert(first.evaluations == 213 && isequal(size(first.objectives),[50,3]));
    assert(all(isfinite(first.objectives(:))) && isfinite(first.IGDplus) && isfinite(first.HV));
    assert(all(first.decisions(:) >= 0 & first.decisions(:) <= 1));
    names = {'USM_NoGroupSearch','USM_NoUncertainty','USM_NoPareto','USM_NSGAII_Baseline'};
    for k = 1:numel(names)
        rng(2,'twister');
        P = DTLZ2('N',50,'D',10,'M',3,'maxFE',150);
        A = feval(names{k},'save',0,'outputFcn',@(~,~)[]);
        A.Solve(P);
        Y = A.result{end,2}.objs;
        assert(P.FE == 150 && isequal(size(Y),[50 3]) && all(isfinite(Y(:))));
    end
    route = demo_auv(1);
    assert(route.evaluations == 600 && size(route.archiveObjectives,1) == 600);
    assert(size(route.archiveDecisions,2) == 20 && size(route.objectives,2) == 2);
    assert(all(isfinite(route.clearanceMeters)) && ~isempty(route.clearanceMeters));
    assert(isequal(route.meetsMargin,route.clearanceMeters >= 35));
    disp('USMOEA tests passed.');
end
