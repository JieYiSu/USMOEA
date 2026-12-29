function out = demo_auv(seed,cfg)
%DEMO_AUV Extract an empirical front and check continuous clearance.
%   out = demo_auv(1,struct('useGroupSearch',false))
% SPDX-License-Identifier: Apache-2.0
    if nargin < 1, seed = 1; end
    if nargin < 2, cfg = struct(); end
    state = rng;
    cleanup = onCleanup(@()rng(state));
    rng(seed,'twister');
    problem = AUV_Tracked('M',2,'D',20,'N',50,'maxFE',600);
    solver = USM_Configurable('parameter',{cfg},'save',0,'outputFcn',@(~,~)[]);
    solver.Solve(problem);
    [obj,idx] = unique(problem.LogObj,'rows');
    front = NDSort(obj,1) == 1;
    X = problem.LogDec(idx(front),:);
    clearance = zeros(size(X,1),1);
    for j = 1:size(X,1)
        clearance(j) = 1000*problem.Clearance(problem.DecodePath(X(j,:)));
    end
    out = struct('decisions',X,'objectives',obj(front,:),'clearanceMeters',clearance, ...
        'meetsMargin',clearance >= 35,'evaluations',problem.FE, ...
        'probeEvaluations',solver.GroupProbeFEs,'acceptedTransfer',solver.GroupTriggered, ...
        'archiveDecisions',problem.LogDec,'archiveObjectives',problem.LogObj);
end
