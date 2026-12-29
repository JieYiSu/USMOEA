function out = demo_auv_constrained(seed)
%DEMO_AUV_CONSTRAINED Run USMOEA-C and return strictly feasible front members.
%   out = demo_auv_constrained(1);
% SPDX-License-Identifier: Apache-2.0
    if nargin < 1, seed = 1; end
    state = rng;
    cleanup = onCleanup(@()rng(state));
    rng(seed,'twister');
    P = UnderwaterRobotPathPlanningConstrained('M',2,'D',20,'N',50,'maxFE',600);
    cfg = struct('useConstraints',true,'useGroupSearch',false);
    A = USM_ConfigurableR3('parameter',{cfg},'save',0,'outputFcn',@(~,~)[]);
    A.Solve(P);

    % Filter the complete measured archive before computing dominance.
    ids = find(all(A.FullArchiveCon <= 0,2));
    if ~isempty(ids)
        [~,keep] = unique(round(A.FullArchiveObj(ids,:),10),'rows','stable');
        ids = ids(keep);
        front = NDSort(A.FullArchiveObj(ids,:),1);
        ids = ids(front == 1);
    end
    X = A.FullArchiveDec(ids,:);
    clearance = zeros(numel(ids),1);
    turn = zeros(numel(ids),1);
    pitch = zeros(numel(ids),1);
    for i = 1:numel(ids)
        path = P.DecodePath(X(i,:));
        clearance(i) = 1000*P.Clearance(path);
        [turn(i),pitch(i)] = P.KinematicAngles(path);
    end
    out = struct('decisions',X,'objectives',A.FullArchiveObj(ids,:), ...
        'constraints',A.FullArchiveCon(ids,:),'clearanceMeters',clearance, ...
        'maxTurnDegrees',rad2deg(turn),'maxPitchDegrees',rad2deg(pitch), ...
        'evaluations',P.FE,'probeEvaluations',A.GroupProbeFEs, ...
        'archiveDecisions',A.FullArchiveDec,'archiveObjectives',A.FullArchiveObj, ...
        'archiveConstraints',A.FullArchiveCon);
end
