function out = demo_usmoea(problemName,D,seed,budget)
%DEMO_USMOEA Run a three-objective DTLZ or WFG benchmark in memory.
%   out = demo_usmoea('DTLZ4',20,1,600)
% SPDX-License-Identifier: Apache-2.0
    if nargin < 1, problemName = 'DTLZ4'; end
    if nargin < 2, D = 20; end
    if nargin < 3, seed = 1; end
    if nargin < 4, budget = 600; end
    validateattributes(budget,{'numeric'},{'scalar','integer','>=',100});
    state = rng;
    cleanup = onCleanup(@()rng(state));
    rng(seed,'twister');
    problem = feval(problemName,'M',3,'D',D,'N',50,'maxFE',budget);
    solver = UncertaintyAwareSurrogateMOEA('save',0,'outputFcn',@(~,~)[]);
    solver.Solve(problem);
    pop = solver.result{end,2};
    out = struct('decisions',pop.decs,'objectives',pop.objs,'evaluations',problem.FE, ...
        'IGDplus',problem.CalMetric('IGDp',pop),'HV',problem.CalMetric('HV',pop));
end
