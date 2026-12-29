function out = demo_usmoea_r3(problemName,seed,cfg,budget)
%DEMO_USMOEA_R3 Run a three-objective benchmark and inspect the guard.
%   out = demo_usmoea_r3('DTLZ4',1,struct('adaptiveGuard',true));
% SPDX-License-Identifier: Apache-2.0
    if nargin < 1, problemName = 'DTLZ4'; end
    if nargin < 2, seed = 1; end
    if nargin < 3, cfg = struct(); end
    if nargin < 4, budget = 600; end
    validateattributes(budget,{'numeric'},{'scalar','integer','>',100});
    state = rng;
    cleanup = onCleanup(@()rng(state));
    rng(seed,'twister');
    P = feval(problemName,'M',3,'D',20,'N',50,'maxFE',budget);
    A = USM_ConfigurableR3('parameter',{cfg},'save',0,'outputFcn',@(~,~)[]);
    A.Solve(P);
    pop = A.result{end,2};
    out = struct('decisions',pop.decs,'objectives',pop.objs,'evaluations',P.FE, ...
        'IGDplus',P.CalMetric('IGDp',pop),'HV',P.CalMetric('HV',pop), ...
        'meanLOO',A.MeanLOO,'looHistory',A.LOOHistory,'lambdaHistory',A.LambdaHistory, ...
        'probeEvaluations',A.GroupProbeFEs,'acceptedTransfer',A.GroupTriggered);
end
