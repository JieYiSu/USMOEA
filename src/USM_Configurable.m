classdef USM_Configurable < ALGORITHM
% <2026> <multi> <real> <expensive/none>
% Configurable version of USMOEA for decoupled ablation, hyperparameter
% sensitivity, asymmetric-benchmark verification, and AUV diagnostics.
% Pass one options struct in the PlatEMO parameter cell. The optional
% freeze and center switches control two coverage and escape-score tests.
% SPDX-License-Identifier: Apache-2.0

    properties
        GroupTriggered = false
        GroupSize      = 0
        GroupProbeFEs  = 0
        FullArchiveDec = []
        FullArchiveObj = []
    end

    methods
        function main(Algorithm,Problem)
            % Options struct passed as ParameterSet(cfg)
            cfg = Algorithm.ParameterSet(struct());
            useGroupSearch = getOpt(cfg,'useGroupSearch',true);
            useEnsemble    = getOpt(cfg,'useEnsemble',true);
            useGuard       = getOpt(cfg,'useGuard',true);
            useInfillUnc   = getOpt(cfg,'useInfillUnc',true);
            useLCB         = getOpt(cfg,'useLCB',true);
            usePareto      = getOpt(cfg,'usePareto',true);
            batchSize      = getOpt(cfg,'batchSize',5);
            maxTrain       = getOpt(cfg,'maxTrain',260);
            lambda0        = getOpt(cfg,'lambda0',0.30);
            kappa0         = getOpt(cfg,'kappa0',0.75);
            initSize       = getOpt(cfg,'initSize',100);
            candMult       = getOpt(cfg,'candidateMultiplier',20);
            ridge          = getOpt(cfg,'ridge',1e-6);

            initN = min(Problem.maxFE,max(Problem.N,round(initSize)));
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

            [RefV,~] = UniformPoint(Problem.N,Problem.M);
            RefV = RefV./max(sqrt(sum(RefV.^2,2)),1e-12);

            group = [];
            values = [];
            feBeforeProbe = Problem.FE;
            allowance = floor(Problem.maxFE - Problem.FE - 4*batchSize);
            if useGroupSearch && size(ArchiveDec,1)>=2 && all(Problem.encoding==1) && ...
                    all(all(Initial.cons==0)) && isfinite(allowance)
                [group,values] = USM_GroupSearch(ArchiveDec,ArchiveObj,...
                    Problem.lower,Problem.upper,allowance,@observe);
            end
            Algorithm.GroupProbeFEs  = Problem.FE - feBeforeProbe;
            Algorithm.GroupTriggered = ~isempty(group) && numel(group) < Problem.D;
            Algorithm.GroupSize      = numel(group);

            wmax = 12;
            recentKeep = min(180, max(50, round(maxTrain * 0.70)));

            while Problem.FE < Problem.maxFE
                progress = Problem.FE/Problem.maxFE;
                nArch = size(ArchiveDec,1);
                if nArch > maxTrain
                    recStart = max(1, nArch - recentKeep + 1);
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

                % Fit surrogate: multi-kernel LOO ensemble or single Matern-5/2 Kriging.
                [~,~,Model] = USM_PredictEnsemble(fitX,fitY,zeros(0,Problem.D),ridge,useEnsemble,Population.objs);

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
                    if useEnsemble && useGuard
                        lambdaGuard = lambda0 + 0.25*progress;
                        GuardTilde = CombTilde + lambdaGuard*CombStd;
                        EvalObj = Model.ymin + Model.s.*expm1(min(max(GuardTilde,-0.5),20));
                    else
                        EvalObj = CombPred;
                    end
                    SurDec = innerSelectPareto(CombDec,EvalObj,Nsur);
                end

                directN = max([2*Problem.N,batchSize,round(candMult*batchSize)]);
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

                CandN = (CandidateDec - Model.xmin)./Model.xscale;
                ArchN = (ArchiveDec - Model.xmin)./Model.xscale;
                d2Min = min(max(sum(CandN.^2,2) + sum(ArchN.^2,2)' - 2*(CandN*ArchN'),0),[],2);
                keepCand = d2Min > 1e-18;
                if any(keepCand)
                    CandidateDec = CandidateDec(keepCand,:);
                end
                [~,uIdx] = unique(round(CandidateDec,10),'rows','stable');
                CandidateDec = CandidateDec(uIdx,:);

                [PredObj,PredTilde,StdTilde] = USM_PredictEnsemble(Model,CandidateDec);
                q = min([batchSize, Problem.maxFE - Problem.FE, size(CandidateDec,1)]);
                Selected = selectInfillCfg(CandidateDec,PredObj,PredTilde,StdTilde,...
                    ArchiveDec,Population.objs,RefV,Model,q,progress,...
                    useEnsemble && useInfillUnc, useLCB, kappa0, usePareto, getOpt(cfg,'freeze',false), getOpt(cfg,'center',false));

                observe(CandidateDec(Selected,:));
            end

            Algorithm.FullArchiveDec = ArchiveDec;
            Algorithm.FullArchiveObj = ArchiveObj;

            function F = observe(X)
                F = zeros(size(X,1),Problem.M);
                for first = 1:batchSize:size(X,1)
                    left = ceil(Problem.maxFE - Problem.FE);
                    last = min(size(X,1), first + min(batchSize,left) - 1);
                    if last < first, return; end
                    ids = first:last;
                    children = Problem.Evaluation(X(ids,:));
                    F(ids,:) = children.objs;
                    archiveRows = Problem.FE - numel(ids) + 1 : Problem.FE;
                    ArchiveDec(archiveRows,:) = children.decs;
                    ArchiveObj(archiveRows,:) = F(ids,:);
                    Population = USM_EnvironmentalSelection([Population,children],Problem.N);
                    Algorithm.NotTerminated(Population);
                end
            end
        end
    end
end

function val = getOpt(s, field, def)
    if isstruct(s) && isfield(s, field) && ~isempty(s.(field))
        val = s.(field);
    else
        val = def;
    end
end

function NextDec = innerSelectPareto(CombDec,EvalObj,Nsur)
    n = size(CombDec,1);
    if n <= Nsur, NextDec = CombDec; return; end
    [FrontNo,MaxFNo] = NDSort(EvalObj,Nsur);
    Next = FrontNo < MaxFNo;
    Last = find(FrontNo == MaxFNo);
    need = Nsur - sum(Next);
    if need > 0 && ~isempty(Last)
        CD = CrowdingDistance(EvalObj,FrontNo);
        [~,rank] = sort(CD(Last),'descend');
        Next(Last(rank(1:min(need,numel(Last))))) = true;
    end
    NextDec = CombDec(Next,:);
end

function Selected = selectInfillCfg(CandidateDec,PredObj,PredTilde,StdTilde,ArchiveDec,PopObj,RefV,Model,q,p,hasPoI,useLCB,kappa0,usePareto,freeze,center)
    n = size(CandidateDec,1);
    Selected = zeros(1,q);
    if n == 0 || q == 0, return; end

    fPopNo = NDSort(PopObj,1);
    PFreal = PopObj(fPopNo == 1,:);
    if size(PFreal,1) < 3, PFreal = PopObj; end
    zmin = min(PFreal,[],1);
    znad = max(PFreal,[],1);
    scale = max(znad - zmin, 1e-6);

    nRef = size(RefV,1);
    DecN = normLocal([ArchiveDec; CandidateDec]);
    nArch = size(ArchiveDec,1);
    CandidateDecN = DecN(nArch+1:end,:);

    Available = true(n,1);
    CoveredObj = PFreal;
    CoveredObjN = (CoveredObj - zmin)./scale;

    nicheCount = zeros(nRef,1);
    pfAssoc = assocRef(CoveredObjN, RefV);
    for k = 1:numel(pfAssoc)
        nicheCount(pfAssoc(k)) = nicheCount(pfAssoc(k)) + 1;
    end
    batchNiche = zeros(nRef,1);

    for i = 1:q
        if hasPoI && useLCB && q >= 2 && i == q
            PredN_all = (PredObj - zmin)./scale;
            dPlusPred = zeros(n,1);
            for t = 1:n
                dPlusPred(t) = min(sqrt(sum(max(PredN_all(t,:) - CoveredObjN,0).^2,2)));
            end
            iceGate = exp(-1.5*dPlusPred);
            kappaIce = kappa0*(1 - 0.45*p);
            SlotTilde = PredTilde - kappaIce*(StdTilde.*iceGate);
            EvalObj = Model.ymin + Model.s.*expm1(min(max(SlotTilde,-2),20));
            EvalObjN = (EvalObj - zmin)./scale;
        else
            if hasPoI, SlotTilde = PredTilde; end
            EvalObj = PredObj;
            EvalObjN = (EvalObj - zmin)./scale;
        end

        availIdx = find(Available);
        if isempty(availIdx)
            Available = true(n,1);
            if i > 1, Available(Selected(1:i-1)) = false; end
            availIdx = find(Available);
        end

        nCov = size(CoveredObj,1);
        CombObj = [CoveredObj; EvalObj(availIdx,:)];
        FrontNo = NDSort(CombObj,inf);
        candRank = FrontNo(nCov+1:end)';
        maxRank = max(candRank);
        if maxRank > 1
            rankScore = 1 - (candRank - 1)/(maxRank - 1);
        else
            rankScore = ones(numel(availIdx),1);
        end

        En = EvalObjN(availIdx,:);
        na = numel(availIdx);
        deltaPlus = zeros(na,1);
        domGain = zeros(na,1);
        dObj = zeros(na,1);
        for t = 1:na
            diff = En(t,:) - CoveredObjN;
            deltaPlus(t) = min(sqrt(sum(max(diff,0).^2,2)));
            domGain(t) = max(0, max(min(-diff,[],2)));
            dObj(t) = min(sqrt(sum(diff.^2,2)));
        end

        maxCoord = max(En,[],2);
        envDamp = ones(na,1);
        domMask = (candRank > 1);
        envDamp(domMask) = exp(-3.0*max(maxCoord(domMask) - 1.30, 0));
        dObjDamped = dObj.*envDamp;

        candAssoc = assocRef(En, RefV);
        nicheTotal = nicheCount(candAssoc) + 2*batchNiche(candAssoc);
        nicheBonus = 1./(1 + nicheTotal);

        convScore = scale01(-deltaPlus + 2.0*domGain);
        covScore  = scale01(0.65*scale01(dObjDamped) + 0.35*scale01(nicheBonus));
        if q == 1, sf = 0.5; else, sf = (i - 1)/(q - 1); end
        baseScore = 0.35*rankScore + (0.35 - 0.12*sf)*convScore + (0.30 + 0.12*sf)*covScore;

        if hasPoI
            CovTilde = log1p(max(CoveredObj - Model.ymin,0)./Model.s);
            PoI = zeros(na,1);
            invSqrt2 = 1/sqrt(2);
            for t = 1:na
                idxT = availIdx(t);
                muT = SlotTilde(idxT,:);
                if center
                    muT = PredTilde(idxT,:);
                end
                stdT = max(StdTilde(idxT,:),1e-6);
                zMat = (muT - CovTilde).*(invSqrt2./stdT);
                phiMat = 0.5*erfc(-zMat);
                domProb = prod(phiMat,2);
                PoI(t) = min(1 - domProb);
            end
            PoI = min(max(PoI,0),1);
            EEI = PoI.*(dObjDamped + 1.5*domGain + 0.15*nicheBonus);
            eeiScore = scale01(EEI);
            poiWeight = 0.15 + 0.25*sf;
            slotScore = (1 - poiWeight)*baseScore + poiWeight*(0.25*PoI + 0.75*eeiScore);
        else
            slotScore = baseScore;
        end
        slotScore(~isfinite(slotScore)) = -inf;

        [~,locBest] = max(slotScore);
        best = availIdx(locBest);
        Selected(i) = best;
        Available(best) = false;

        if ~freeze
            newObj = PredObj(best,:);
            newObjN = (newObj - zmin)./scale;
            CoveredObj = [CoveredObj; newObj]; %#ok<AGROW>
            CoveredObjN = [CoveredObjN; newObjN]; %#ok<AGROW>
            kBest = assocRef(newObjN, RefV);
            nicheCount(kBest) = nicheCount(kBest) + 1;
            batchNiche(kBest) = batchNiche(kBest) + 1;
        end

        if i < q
            dDec = sqrt(sum((CandidateDecN - CandidateDecN(best,:)).^2,2));
            radius = 0.01 + 0.03*sqrt(i/q);
            Available(dDec < radius) = false;
            Available(best) = false;
            if ~any(Available)
                Available = true(n,1);
                Available(Selected(1:i)) = false;
            end
        end
    end
end

function assoc = assocRef(ObjN,RefV)
    Pos = max(ObjN,0);
    norms = sqrt(sum(Pos.^2,2));
    Unit = Pos./max(norms,1e-12);
    [~,assoc] = max(Unit*RefV',[],2);
end

function Xn = normLocal(X)
    xmin = min(X,[],1);
    xmax = max(X,[],1);
    s = xmax - xmin;
    s(~isfinite(s) | s < 1e-12) = 1;
    Xn = (X - xmin)./s;
end

function Y = scale01(X)
    X = double(X(:));
    X(~isfinite(X)) = 0;
    xmin = min(X);
    xmax = max(X);
    if xmax - xmin < 1e-12
        Y = zeros(size(X));
    else
        Y = (X - xmin)/(xmax - xmin);
    end
end
