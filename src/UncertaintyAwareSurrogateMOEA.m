classdef UncertaintyAwareSurrogateMOEA < ALGORITHM
% <2026> <multi> <real> <expensive/none>
% UncertaintyAwareSurrogateMOEA
% Surrogate-assisted multi-objective evolutionary optimization with
% robust log-transformed Kriging surrogate, portfolio LCB uncertainty
% exploration, Pareto-front guidance, and variable-group search.
%
% Parameters
%   initSize            number of initial exact evaluations (LHS)
%   batchSize           number of exact evaluations per iteration
%   candidateMultiplier number of offspring candidates per batch
%   ridge               ridge regularization used by the surrogate kernel
%   seed                random seed used inside the algorithm
% SPDX-License-Identifier: Apache-2.0

    methods
        function main(Algorithm,Problem)
            Algorithm.runMode(Problem,'full');
        end
    end

    methods
        function runMode(Algorithm,Problem,mode)
            % An empty seed preserves PlatEMO GUI's independent runs. Batch
            % scripts can still pass an explicit seed as the fifth parameter.
            [initSize,batchSize,candidateMultiplier,ridge,seed] = ...
                Algorithm.ParameterSet(100,5,20,1e-6,[]);

            if ~isempty(seed) && isfinite(seed)
                rng(seed,'twister');
            end

            validateattributes(batchSize,{'numeric'},{'scalar','positive','integer'});
            initN = min(Problem.maxFE,max(Problem.N,round(initSize)));

            % A Latin hypercube is used for real variables (100 points by default).
            if all(Problem.encoding==1)
                P = UniformPoint(initN,Problem.D,'Latin');
                InitDec = Problem.lower + P.*(Problem.upper - Problem.lower);
                Initial = Problem.Evaluation(InitDec);
            else
                Initial = Problem.Initialization(initN);
            end
            ArchiveDec = Initial.decs;
            ArchiveObj = Initial.objs;
            Population = USM_EnvironmentalSelection(Initial,Problem.N);
            Algorithm.NotTerminated(Population);

            % Uniform reference vectors in objective space (for Pareto guidance).
            [RefV,~] = UniformPoint(Problem.N,Problem.M);
            RefV = RefV./max(sqrt(sum(RefV.^2,2)),1e-12);

            % Optional variable-group search. Enabled in all modes except
            % NoGroupSearch so its contribution can be isolated fairly.
            group = [];
            values = [];
            allowance = floor(Problem.maxFE-Problem.FE-4*batchSize);
            useGroupSearch = ~strcmpi(mode,'no_group_search');
            if useGroupSearch && size(ArchiveDec,1)>=2 && all(Problem.encoding==1) && ...
                    all(all(Initial.cons==0)) && isfinite(allowance)
                [group,values] = USM_GroupSearch(ArchiveDec,ArchiveObj,...
                    Problem.lower,Problem.upper,allowance,@observe);
            end

            useUncertainty = ~strcmpi(mode,'no_uncertainty');
            usePareto      = ~strcmpi(mode,'no_pareto');
            adaptiveWeight = true;
            wmax = 12;
            maxTrain = 260;
            recentKeep = 180;

            while Problem.FE < Problem.maxFE
                progress = Problem.FE/Problem.maxFE;

                % Select a balanced, bounded training set: current elite
                % population + recent observations + uniformly sampled history.
                nArch = size(ArchiveDec,1);
                if nArch > maxTrain
                    recStart = max(1,nArch - recentKeep + 1);
                    fitX = [Population.decs; ArchiveDec(recStart:end,:)];
                    fitY = [Population.objs; ArchiveObj(recStart:end,:)];
                    [fitX,keep] = unique(fitX,'rows','stable');
                    fitY = fitY(keep,:);
                    need = maxTrain - size(fitX,1);
                    if need > 0 && recStart > 1
                        earlyIdx = round(linspace(1,recStart-1,min(need,recStart-1)));
                        fitX = [fitX; ArchiveDec(earlyIdx,:)];
                        fitY = [fitY; ArchiveObj(earlyIdx,:)];
                        [fitX,keep] = unique(fitX,'rows','stable');
                        fitY = fitY(keep,:);
                    end
                    if size(fitX,1) > maxTrain
                        fitX = fitX(1:maxTrain,:);
                        fitY = fitY(1:maxTrain,:);
                    end
                else
                    fitX = ArchiveDec;
                    fitY = ArchiveObj;
                end

                % Fit surrogate once per outer iteration.
                [~,~,Model] = USM_PredictEnsemble(...
                    fitX,fitY,zeros(0,Problem.D),ridge,useUncertainty,Population.objs);

                % Surrogate-assisted inner evolutionary search (wmax generations).
                Nsur = max(60,Problem.N);
                hasGroup = ~isempty(group) && numel(group) < Problem.D;
                SurDec = Population.decs;
                if size(SurDec,1) < Nsur
                    nAdd = Nsur - size(SurDec,1);
                    AddDec = Problem.lower + rand(nAdd,Problem.D).*(Problem.upper - Problem.lower);
                    if hasGroup
                        AddDec(:,group) = repmat(values,nAdd,1);
                    end
                    SurDec = [SurDec; Problem.CalDec(AddDec)];
                end

                PopObjRef = Population.objs;
                pMinRef = min(PopObjRef,[],1);
                pScaleRef = max(max(PopObjRef,[],1) - pMinRef,1e-6);

                for w = 1:wmax
                    parentN = 2*ceil(size(SurDec,1)/2);
                    pIdx = randi(size(SurDec,1),parentN,1);
                    OffDec = OperatorGA(Problem,SurDec(pIdx,:));
                    OffDec = Problem.CalDec(OffDec);
                    if hasGroup
                        nFix = floor(size(OffDec,1)/2);
                        OffDec(1:nFix,group) = repmat(values,nFix,1);
                        OffDec = Problem.CalDec(OffDec);
                    end
                    CombDec = [SurDec; OffDec];
                    [CombPred,CombTilde,CombStd] = USM_PredictEnsemble(Model,CombDec);
                    if useUncertainty
                        lambdaGuard = 0.30 + 0.25*progress;
                        GuardTilde = CombTilde + lambdaGuard*CombStd;
                        EvalObj = Model.ymin + Model.s.*expm1(min(max(GuardTilde,-0.5),20));
                    else
                        EvalObj = CombPred;
                    end
                    if usePareto
                        SurDec = USM_InnerSelectPareto(CombDec,EvalObj,Nsur);
                    else
                        SurDec = USM_InnerSelectScalar(CombDec,EvalObj,pMinRef,pScaleRef,Nsur);
                    end
                end

                % Build final candidate pool: evolved surrogate population +
                % 1-gen GA offspring from real Population + optional group exploration.
                directN = max([2*Problem.N,batchSize,round(candidateMultiplier*batchSize)]);
                parentN = 2*ceil(directN/2);
                Parent = Population(randi(length(Population),parentN,1));
                DirectDec = OperatorGA(Problem,Parent.decs);
                DirectDec = Problem.CalDec(DirectDec(1:directN,:));
                if hasGroup
                    nTransfer = floor(directN/3);
                    transfer = Problem.lower + rand(nTransfer,Problem.D).*(Problem.upper-Problem.lower);
                    transfer(:,group) = repmat(values,nTransfer,1);
                    DirectDec(1:nTransfer,:) = Problem.CalDec(transfer);

                    nExtra = 40;
                    extraDec = Problem.lower + UniformPoint(nExtra,Problem.D,'Latin').*(Problem.upper-Problem.lower);
                    extraDec(:,group) = repmat(values,nExtra,1);
                    extraDec = Problem.CalDec(extraDec);
                    CandidateDec = [SurDec; DirectDec; extraDec];
                else
                    CandidateDec = [SurDec; DirectDec];
                end

                % Remove near-duplicates of already evaluated designs.
                CandN = (CandidateDec - Model.xmin)./Model.xscale;
                ArchN = (ArchiveDec - Model.xmin)./Model.xscale;
                d2Min = min(max(sum(CandN.^2,2) + sum(ArchN.^2,2)' - 2*(CandN*ArchN'),0),[],2);
                keepCand = d2Min > 1e-18;
                if any(keepCand)
                    CandidateDec = CandidateDec(keepCand,:);
                end
                % Deduplicate inside CandidateDec as well.
                [~,uIdx] = unique(round(CandidateDec,10),'rows','stable');
                CandidateDec = CandidateDec(uIdx,:);

                % One-shot prediction on the final candidate pool.
                [PredObj,PredTilde,StdTilde] = USM_PredictEnsemble(Model,CandidateDec);
                if useUncertainty && ~isempty(StdTilde)
                    Uncertainty = sqrt(mean(StdTilde.^2,2));
                    umax = max(Uncertainty);
                    if umax > 0
                        Uncertainty = Uncertainty/umax;
                    end
                else
                    Uncertainty = zeros(size(CandidateDec,1),1);
                end

                Extra = struct();
                Extra.PopObj = Population.objs;
                Extra.PredTilde = PredTilde;
                Extra.StdTilde = StdTilde;
                Extra.Model = Model;
                Extra.RefV = RefV;

                remaining = Problem.maxFE - Problem.FE;
                q = min([batchSize,remaining,size(CandidateDec,1)]);
                Selected = USM_SelectInfill(CandidateDec,PredObj,Uncertainty,...
                    ArchiveDec,ArchiveObj,q,progress,...
                    useUncertainty,usePareto,adaptiveWeight,Extra);

                observe(CandidateDec(Selected,:));
            end

            function F = observe(X)
                F = zeros(size(X,1),Problem.M);
                for first = 1:batchSize:size(X,1)
                    left = ceil(Problem.maxFE-Problem.FE);
                    last = min(size(X,1),first+min(batchSize,left)-1);
                    if last<first
                        return
                    end
                    ids = first:last;
                    children = Problem.Evaluation(X(ids,:));
                    F(ids,:) = children.objs;
                    archiveRows = Problem.FE-numel(ids)+1:Problem.FE;
                    ArchiveDec(archiveRows,:) = children.decs;
                    ArchiveObj(archiveRows,:) = F(ids,:);
                    Population = USM_EnvironmentalSelection([Population,children],Problem.N);
                    Algorithm.NotTerminated(Population);
                end
            end
        end
    end
end

function NextDec = USM_InnerSelectPareto(CombDec,EvalObj,Nsur)
    n = size(CombDec,1);
    if n <= Nsur
        NextDec = CombDec;
        return
    end
    [FrontNo,MaxFNo] = NDSort(EvalObj,Nsur);
    Next = FrontNo < MaxFNo;
    Last = find(FrontNo == MaxFNo);
    need = Nsur - sum(Next);
    if need > 0 && ~isempty(Last)
        CrowdDis = CrowdingDistance(EvalObj,FrontNo);
        [~,rank] = sort(CrowdDis(Last),'descend');
        Next(Last(rank(1:min(need,numel(Last))))) = true;
    end
    NextDec = CombDec(Next,:);
end

function NextDec = USM_InnerSelectScalar(CombDec,EvalObj,pMin,pScale,Nsur)
    n = size(CombDec,1);
    if n <= Nsur
        NextDec = CombDec;
        return
    end
    ObjN = min(max((EvalObj - pMin)./pScale,0),1);
    Q = prod(max(1 - ObjN,0),2);
    [~,ord] = sort(Q,'descend');
    % Light decision-space diversity guard among top candidates.
    DecMin = min(CombDec,[],1);
    DecScale = max(max(CombDec,[],1) - DecMin,1e-12);
    DecN = (CombDec - DecMin)./DecScale;
    picked = zeros(1,Nsur);
    used = false(n,1);
    count = 0;
    for t = 1:n
        cand = ord(t);
        if used(cand)
            continue
        end
        if count > 0
            d2 = min(sum((DecN(picked(1:count),:) - DecN(cand,:)).^2,2));
            if d2 < 1e-4 && (n - sum(used)) > (Nsur - count)
                used(cand) = true;
                continue
            end
        end
        count = count + 1;
        picked(count) = cand;
        used(cand) = true;
        if count == Nsur
            break
        end
    end
    if count < Nsur
        remIdx = find(~used);
        take = min(Nsur - count,numel(remIdx));
        picked(count+1:count+take) = remIdx(1:take);
        count = count + take;
    end
    NextDec = CombDec(picked(1:count),:);
end
