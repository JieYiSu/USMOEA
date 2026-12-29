function test_usmoea_r3
%TEST_USMOEA_R3 Check guard scaling, switches and hard route constraints.
% SPDX-License-Identifier: Apache-2.0
    state = rng;
    options = struct('useGroupSearch',false,'adaptiveGuard',true,'tauE',0.25);
    run = demo_usmoea_r3('DTLZ4',1,options,113);
    assert(isequal(state,rng),'Demo changed the caller random stream.');
    assert(run.evaluations == 113 && numel(run.lambdaHistory) == 3);
    assert(all(isfinite(run.looHistory)) && all(run.looHistory >= 0));
    base = 0.30 + 0.25*[100,105,110]/113;
    expected = base.*min(1,sqrt(run.looHistory)/options.tauE);
    assert(max(abs(expected-run.lambdaHistory)) < 1e-12);
    assert(abs(mean(run.looHistory)-run.meanLOO) < 1e-12);
    for key = {'equalWeights','frozenCoverage','unshiftedEscape'}
        run = demo_usmoea_r3('DTLZ4',1,struct(key{1},true),113);
        assert(run.evaluations == 113 && all(isfinite(run.objectives(:))));
        assert(max(abs(run.lambdaHistory-base)) < 1e-12);
    end
    run = demo_usmoea_r3('DTLZ4',1,struct('useGuard',false),113);
    assert(all(run.lambdaHistory == 0));

    route = demo_auv_constrained(1);
    assert(route.evaluations == 600 && route.probeEvaluations == 0);
    assert(isequal(size(route.archiveConstraints),[600,3]));
    assert(isequal(size(route.archiveDecisions),[600,20]));
    assert(isequal(size(route.archiveObjectives),[600,2]));
    assert(all(isfinite(route.archiveConstraints(:))) && all(isfinite(route.archiveObjectives(:))));
    assert(~isempty(route.decisions) && all(route.constraints(:) <= 0));
    assert(all(route.clearanceMeters >= 35-1e-10));
    assert(all(route.maxTurnDegrees <= 45+1e-10));
    assert(all(route.maxPitchDegrees <= 35+1e-10));
    assert(all(NDSort(route.objectives,1) == 1));
    disp('USMOEA R3 tests passed.');
end
