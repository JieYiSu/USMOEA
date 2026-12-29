function [Selected,Details] = USM_SelectInfill(CandidateDec,PredObj,Uncertainty,ArchiveDec,ArchiveObj,q,progress,useUncertainty,usePareto,adaptiveWeight,Extra)
%USM_SelectInfill Select a batch sequentially from surrogate predictions.
% Pareto ranking, objective coverage and niche occupancy guide selection.
% The optional escape score uses transformed means and dispersions.
% The scalarized ablation replaces front and niche scores with a quality
% score and decision-space diversity.
% SPDX-License-Identifier: Apache-2.0

    n = size(CandidateDec,1);
    q = min(max(0,round(q)),n);
    Selected = zeros(1,q);
    Details = struct();
    if n == 0 || q == 0
        return
    end
    if nargin < 11 || isempty(Extra)
        Extra = struct();
    end

    Uncertainty = Uncertainty(:);
    if numel(Uncertainty) ~= n
        error('USM:UncertaintySize','Uncertainty must have one value per candidate.');
    end

    p = min(max(progress,0),1);

    % Extract elite population and current real Pareto front (PF_real).
    if isfield(Extra,'PopObj') && ~isempty(Extra.PopObj)
        PopObj = double(Extra.PopObj);
    else
        fNo = NDSort(ArchiveObj,min(50,size(ArchiveObj,1)));
        PopObj = double(ArchiveObj(fNo == 1,:));
        if size(PopObj,1) < 3
            PopObj = double(ArchiveObj);
        end
    end

    fPopNo = NDSort(PopObj,1);
    PFreal = PopObj(fPopNo == 1,:);
    if size(PFreal,1) < 3
        PFreal = PopObj;
    end

    % Reference coordinate frame anchored on PF_real (immune to bad initial points).
    zmin = min(PFreal,[],1);
    znad = max(PFreal,[],1);
    scale = max(znad - zmin,1e-6);

    % Reference vectors for objective-space niche coverage (Pareto branch only).
    m = size(PredObj,2);
    if isfield(Extra,'RefV') && ~isempty(Extra.RefV) && size(Extra.RefV,2) == m
        RefV = Extra.RefV;
    else
        [RefV,~] = UniformPoint(max(size(PopObj,1),12),m);
        RefV = RefV./max(sqrt(sum(RefV.^2,2)),1e-12);
    end
    nRef = size(RefV,1);

    hasPoI = useUncertainty && isfield(Extra,'Model') && isfield(Extra,'PredTilde') && ...
        isfield(Extra,'StdTilde') && ~isempty(Extra.StdTilde);

    % Precompute normalized decision coordinates for duplicate prevention
    % and decision-space novelty (used by NoPareto).
    DecN = USM_NormalizeLocal([ArchiveDec;CandidateDec]);
    nArch = size(ArchiveDec,1);
    ArchiveDecN = DecN(1:nArch,:);
    CandidateDecN = DecN(nArch+1:end,:);
    D2Dec = USM_SquaredDistanceLocal(CandidateDecN,ArchiveDecN);
    DivDec = USM_Scale01(sqrt(max(min(D2Dec,[],2),0)));

    % Normalized uncertainty (used only in NoPareto branch with quality gate).
    if useUncertainty
        if hasPoI
            uncRaw = sqrt(mean(Extra.StdTilde.^2,2));
        else
            uncRaw = Uncertainty;
        end
        Unc01 = USM_Scale01(uncRaw);
    else
        Unc01 = zeros(n,1);
    end

    Available = true(n,1);

    if usePareto
        % Dynamic covered objective set (initialized with real Pareto front).
        CoveredObj = PFreal;
        CoveredObjN = (CoveredObj - zmin)./scale;

        % Initialize reference-vector niche counts from PF_real.
        nicheCount = zeros(nRef,1);
        pfAssoc = USM_AssociateRef(CoveredObjN,RefV);
        for k = 1:numel(pfAssoc)
            nicheCount(pfAssoc(k)) = nicheCount(pfAssoc(k)) + 1;
        end
        batchNiche = zeros(nRef,1);

        % Direct mean predictions (ensemble-weighted when useUncertainty is true).
        EvalObj = PredObj;
        EvalObjN = (EvalObj - zmin)./scale;

        for i = 1:q
            % Use the ensemble mean for slots 1..q-1; apply a gentle annealed
            % LCB shift only on the final slot of each batch when
            % uncertainty is enabled.
            if hasPoI && q >= 2 && i == q
                PredN_all = (PredObj - zmin)./scale;
                dPlusPred = zeros(n,1);
                for t = 1:n
                    dPlusPred(t) = min(sqrt(sum(max(PredN_all(t,:) - CoveredObjN,0).^2,2)));
                end
                iceGate = exp(-1.5*dPlusPred);
                kappaIce = 0.75*(1 - 0.45*p);
                SlotTilde = Extra.PredTilde - kappaIce*(Extra.StdTilde.*iceGate);
                EvalObj = Extra.Model.ymin + Extra.Model.s.*expm1(min(max(SlotTilde,-2),20));
                EvalObjN = (EvalObj - zmin)./scale;
            else
                if hasPoI
                    SlotTilde = Extra.PredTilde;
                end
                EvalObj = PredObj;
                EvalObjN = (EvalObj - zmin)./scale;
            end

            availIdx = find(Available);
            if isempty(availIdx)
                Available = true(n,1);
                if i > 1
                    Available(Selected(1:i-1)) = false;
                end
                availIdx = find(Available);
            end

            % Complete non-dominated sorting relative to CoveredObj.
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

            % Directed IGD+ distance, dominance push depth, and coverage distance.
            En = EvalObjN(availIdx,:);
            na = numel(availIdx);
            deltaPlus = zeros(na,1);
            domGain = zeros(na,1);
            dObj = zeros(na,1);
            for t = 1:na
                diff = En(t,:) - CoveredObjN;            % nCov x M
                deltaPlus(t) = min(sqrt(sum(max(diff,0).^2,2)));
                domGain(t) = max(0,max(min(-diff,[],2)));
                dObj(t) = min(sqrt(sum(diff.^2,2)));
            end

            % Envelope damping: prevent dominated far-out predictions from
            % getting fake coverage rewards, while NEVER penalizing truly
            % non-dominated candidates (which may discover disconnected PF
            % islands such as DTLZ7 Q2-Q4).
            maxCoord = max(En,[],2);
            envDamp = ones(na,1);
            domMask = (candRank > 1);
            envDamp(domMask) = exp(-3.0*max(maxCoord(domMask) - 1.30,0));
            dObjDamped = dObj.*envDamp;

            % Reference-vector niche sparsity bonus.
            candAssoc = USM_AssociateRef(En,RefV);
            nicheTotal = nicheCount(candAssoc) + 2*batchNiche(candAssoc);
            nicheBonus = 1./(1 + nicheTotal);

            convScore = USM_Scale01(-deltaPlus + 2.0*domGain);
            covScore = USM_Scale01(0.65*USM_Scale01(dObjDamped) + 0.35*USM_Scale01(nicheBonus));

            if q == 1
                sf = 0.5;
            else
                sf = (i - 1)/(q - 1);
            end
            baseScore = 0.35*rankScore + (0.35 - 0.12*sf)*convScore + (0.30 + 0.12*sf)*covScore;

            if hasPoI
                % Escape score against individual covered points. The last
                % slot may already use an optimistic shift in SlotTilde.
                CovTilde = log1p(max(CoveredObj - Extra.Model.ymin,0)./Extra.Model.s);
                PoI = zeros(na,1);
                invSqrt2 = 1/sqrt(2);
                for t = 1:na
                    idxT = availIdx(t);
                    muT = SlotTilde(idxT,:);
                    stdT = max(Extra.StdTilde(idxT,:),1e-6);
                    zMat = (muT - CovTilde).*(invSqrt2./stdT);
                    phiMat = 0.5*erfc(-zMat);
                    domProb = prod(phiMat,2);
                    PoI(t) = min(1 - domProb);
                end
                PoI = min(max(PoI,0),1);
                EEI = PoI.*(dObjDamped + 1.5*domGain + 0.15*nicheBonus);
                eeiScore = USM_Scale01(EEI);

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

            % Update dynamically covered front & niche counts using predicted mean.
            newObj = PredObj(best,:);
            newObjN = (newObj - zmin)./scale;
            CoveredObj = [CoveredObj; newObj]; %#ok<AGROW>
            CoveredObjN = [CoveredObjN; newObjN]; %#ok<AGROW>
            kBest = USM_AssociateRef(newObjN,RefV);
            nicheCount(kBest) = nicheCount(kBest) + 1;
            batchNiche(kBest) = batchNiche(kBest) + 1;

            % Mild decision-space duplicate guard.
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

            if nargout > 1 && i == 1
                Details.FirstSlotScore = slotScore;
                Details.Weights = [0.35,0.35 - 0.12*sf,0.30 + 0.12*sf];
            end
        end
    else
        % NoPareto branch: scalarized objective quality + decision-space diversity.
        % Strictly no NDSort, no reference vectors, no objective-space coverage,
        % and no multi-objective PoI-EEI.
        pMin = min(PopObj,[],1);
        pScale = max(max(PopObj,[],1) - pMin,1e-6);

        if adaptiveWeight
            alpha = 0.65 + 0.08*p;
            beta  = 0.17 - 0.05*p;
            gamma = 1 - alpha - beta;
        else
            alpha = 0.55;
            beta  = 0.25;
            gamma = 0.20;
        end
        if ~useUncertainty
            beta = 0;
            tot = alpha + gamma;
            alpha = alpha/tot;
            gamma = gamma/tot;
        end

        ObjN = min(max((PredObj - pMin)./pScale,0),1);
        QualityScore = USM_Scale01(prod(max(1 - ObjN,0),2));
        QualityGate = 0.20 + 0.80*QualityScore;
        UncGated = Unc01.*QualityGate;
        BaseScore = alpha*QualityScore + beta*UncGated + gamma*DivDec;

        for i = 1:q
            Score = BaseScore;
            Score(~Available) = -inf;
            Score(~isfinite(Score)) = -inf;
            [~,best] = max(Score);
            if ~isfinite(Score(best))
                remIdx = find(Available);
                best = remIdx(randi(numel(remIdx)));
            end
            Selected(i) = best;
            Available(best) = false;

            if i < q
                dDec = sqrt(sum((CandidateDecN - CandidateDecN(best,:)).^2,2));
                radius = 0.01 + 0.05*sqrt(i/q);
                Available(dDec < radius) = false;
                Available(best) = false;
                if ~any(Available)
                    Available = true(n,1);
                    Available(Selected(1:i)) = false;
                end
            end

            if nargout > 1 && i == 1
                Details.QualityScore = QualityScore;
                Details.DiversityScore = DivDec;
                Details.Weights = [alpha,beta,gamma];
                Details.Score = Score;
            end
        end
    end
end

function assoc = USM_AssociateRef(ObjN,RefV)
    % Associate each objective vector to its closest reference vector by cosine similarity.
    Pos = max(ObjN,0);
    norms = sqrt(sum(Pos.^2,2));
    Unit = Pos./max(norms,1e-12);
    sim = Unit*RefV';
    [~,assoc] = max(sim,[],2);
end

function Xn = USM_NormalizeLocal(X)
    xmin = min(X,[],1);
    xmax = max(X,[],1);
    s = xmax - xmin;
    s(~isfinite(s) | s < 1e-12) = 1;
    Xn = (X - xmin)./s;
end

function D2 = USM_SquaredDistanceLocal(A,B)
    D2 = sum(A.^2,2) + sum(B.^2,2)' - 2*(A*B');
    D2 = max(D2,0);
end

function Y = USM_Scale01(X)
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
