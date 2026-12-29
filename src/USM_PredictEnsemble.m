function [out1,out2,out3] = USM_PredictEnsemble(X,Y,XQuery,ridge,estimateUncertainty,EliteY)
%USM_PredictEnsemble Fit or query a leave-one-out weighted ensemble.
%   [F,U,model] = USM_PredictEnsemble(X,Y,Q,ridge,estimateUncertainty,EliteY)
%   [F,mu,sigma] = USM_PredictEnsemble(model,Q)
% F is in objective units. The second form returns the mean and dispersion
% on the transformed scale. A single Matérn 5/2 model is used when the
% flag is false. Otherwise the ensemble also fits a Matérn 3/2 kernel
% and, when numerically feasible, a cubic radial basis function model.
% SPDX-License-Identifier: Apache-2.0

    if isstruct(X)
        Model = X;
        XQuery = double(Y);
        [out1,out2,out3] = USM_EvalModel(Model,XQuery);
        return
    end

    X = double(X);
    Y = double(Y);
    XQuery = double(XQuery);
    if nargin < 4 || isempty(ridge)
        ridge = 1e-6;
    end
    if nargin < 5 || isempty(estimateUncertainty)
        estimateUncertainty = true;
    end
    if nargin < 6
        EliteY = [];
    end

    n = size(X,1);
    m = size(Y,2);
    if n == 0
        Model = struct('n',0,'m',m,'estimateUncertainty',false);
        out1 = zeros(size(XQuery,1),m);
        out2 = ones(size(XQuery,1),1);
        out3 = Model;
        return
    end

    % 1. Input normalization to [0, 1]^D.
    [Xn,xmin,xscale] = USM_Normalize(X);

    % 2. Robust elite-scale log transform (prevents DTLZ1/3 scale collapse).
    ymin = min(Y,[],1);
    ymax = max(Y,[],1);
    if ~isempty(EliteY)
        EliteRef = double(EliteY);
    else
        kElite = min(n,50);
        yrange = max(ymax - ymin,1e-12);
        objSum = sum((Y - ymin)./yrange,2);
        [~,ord] = sort(objSum,'ascend');
        EliteRef = Y(ord(1:kElite),:);
    end
    q90 = USM_Quantile90(EliteRef);
    sElite = q90 - ymin;
    s = max([sElite; 1e-3*(ymax - ymin); repmat(1e-6,1,m)],[],1);
    Ytilde = log1p(max(Y - ymin,0)./s);
    ytildeMax = max(Ytilde,[],1);

    % 3. Correlation-weighted feature scaling.
    d = size(Xn,2);
    if n >= 5 && d >= 1
        rMax = USM_MaxAbsCorr(Xn,Ytilde);
        rDen = max(rMax);
        if rDen > 1e-12
            w = 0.25 + 0.75*(rMax./rDen);
        else
            w = ones(1,d);
        end
        w = w./sqrt(mean(w.^2));
    else
        w = ones(1,d);
    end
    Xw = Xn.*w;

    % 4. Model 1 (global smooth kernel): Ordinary Kriging with Matérn 5/2.
    D2 = USM_SquaredDistance(Xw,Xw);
    R = sqrt(D2);
    if n > 1
        distVec = R(triu(true(n),1));
        distVec = distVec(isfinite(distVec) & distVec > 0);
    else
        distVec = [];
    end
    if isempty(distVec)
        ell1 = 0.5;
    else
        ell1 = median(distVec);
        if ~isfinite(ell1) || ell1 <= 1e-12
            ell1 = 0.5;
        end
    end
    t1 = sqrt(5)*R/ell1;
    K1 = (1 + t1 + (t1.^2)/3).*exp(-t1);
    K1 = 0.5*(K1 + K1');
    [L1,lambda1] = USM_SafeChol(K1,max(ridge,1e-8));
    onesN = ones(n,1);
    vOnes1 = L1\onesN;
    invK1Ones = L1'\vOnes1;
    denom1 = max(sum(invK1Ones),1e-12);
    beta1 = (invK1Ones'*Ytilde)/denom1;
    resid1 = Ytilde - beta1;
    Alpha1 = L1'\(L1\resid1);
    sigma2_1 = max(sum(resid1.*Alpha1,1)/max(n,1),1e-12);

    % 5. Model 2 (local sharp kernel) + closed-form LOO variance for ensemble weighting.
    hasUnc = logical(estimateUncertainty) && n >= 3;
    if hasUnc
        invL1 = L1\eye(n);
        diagInvK1 = max(sum(invL1.^2,1)',1e-12);
        eLOO1 = Alpha1./diagInvK1;
        medSq1 = median(eLOO1.^2,1);
        looVar1 = mean(min(eLOO1.^2,4*medSq1 + 1e-6),1);

        ell2 = max(0.55*ell1,1e-6);
        t2 = sqrt(3)*R/ell2;
        K2 = (1 + t2).*exp(-t2);
        K2 = 0.5*(K2 + K2');
        [L2,~] = USM_SafeChol(K2,max(lambda1,1e-6));
        vOnes2 = L2\onesN;
        invK2Ones = L2'\vOnes2;
        denom2 = max(sum(invK2Ones),1e-12);
        beta2 = (invK2Ones'*Ytilde)/denom2;
        resid2 = Ytilde - beta2;
        Alpha2 = L2'\(L2\resid2);
        sigma2_2 = max(sum(resid2.*Alpha2,1)/max(n,1),1e-12);

        invL2 = L2\eye(n);
        diagInvK2 = max(sum(invL2.^2,1)',1e-12);
        eLOO2 = Alpha2./diagInvK2;
        medSq2 = median(eLOO2.^2,1);
        looVar2 = mean(min(eLOO2.^2,4*medSq2 + 1e-6),1);

        % Model 3: Linear-Trend Cubic RBF with closed-form Rippa LOO variance.
        hasModel3 = false;
        C3 = [];
        B3 = [];
        looVar3 = [];
        if n >= d + 6
            Pmat = [ones(n,1), Xw];
            pDim = d + 1;
            Phi3 = R.^3;
            Phi3 = 0.5*(Phi3 + Phi3');
            regCandidates = [max(ridge,1e-6), 1e-4];
            for rcIdx = 1:numel(regCandidates)
                reg3 = regCandidates(rcIdx);
                A3 = [Phi3 + reg3*eye(n), Pmat; Pmat', -1e-8*eye(pDim)];
                rc = rcond(A3);
                if isfinite(rc) && rc >= 1e-12
                    Sol3 = A3\[Ytilde; zeros(pDim,m)];
                    Inv3 = A3\eye(n + pDim);
                    C3_try = Sol3(1:n,:);
                    B3_try = Sol3(n+1:end,:);
                    diagInv3 = diag(Inv3(1:n,1:n));
                    if all(isfinite(Sol3(:))) && all(isfinite(diagInv3)) && all(abs(diagInv3) >= 1e-12)
                        eLOO3 = C3_try./diagInv3;
                        medSq3 = median(eLOO3.^2,1);
                        looVar3_try = mean(min(eLOO3.^2,4*medSq3 + 1e-6),1);
                        if all(isfinite(looVar3_try))
                            C3 = C3_try;
                            B3 = B3_try;
                            looVar3 = looVar3_try;
                            hasModel3 = true;
                            break
                        end
                    end
                end
            end
        end
    else
        looVar1 = [];
        ell2 = [];
        L2 = [];
        vOnes2 = [];
        denom2 = [];
        beta2 = [];
        Alpha2 = [];
        sigma2_2 = [];
        looVar2 = [];
        hasModel3 = false;
        C3 = [];
        B3 = [];
        looVar3 = [];
    end

    Model = struct();
    Model.n = n;
    Model.m = m;
    Model.Xw = Xw;
    Model.xmin = xmin;
    Model.xscale = xscale;
    Model.w = w;
    Model.ymin = ymin;
    Model.ymax = ymax;
    Model.s = s;
    Model.ytildeMax = ytildeMax;
    Model.ell1 = ell1;
    Model.L1 = L1;
    Model.vOnes1 = vOnes1;
    Model.denom1 = denom1;
    Model.beta1 = beta1;
    Model.Alpha1 = Alpha1;
    Model.sigma2 = sigma2_1;
    Model.looVar1 = looVar1;
    Model.estimateUncertainty = hasUnc;
    Model.ell2 = ell2;
    Model.L2 = L2;
    Model.vOnes2 = vOnes2;
    Model.denom2 = denom2;
    Model.beta2 = beta2;
    Model.Alpha2 = Alpha2;
    Model.sigma2_2 = sigma2_2;
    Model.looVar2 = looVar2;
    Model.hasModel3 = hasModel3;
    Model.C3 = C3;
    Model.B3 = B3;
    Model.looVar3 = looVar3;

    [PredObj,~,StdTilde] = USM_EvalModel(Model,XQuery);
    if hasUnc && ~isempty(StdTilde)
        Uncertainty = sqrt(mean(StdTilde.^2,2));
        Uncertainty(~isfinite(Uncertainty)) = 1;
        umax = max(Uncertainty);
        if umax > 0
            Uncertainty = Uncertainty/umax;
        end
    else
        Uncertainty = zeros(size(XQuery,1),1);
    end

    out1 = PredObj;
    out2 = Uncertainty;
    out3 = Model;
end

function [PredObj,PredTilde,StdTilde] = USM_EvalModel(Model,XQuery)
    nq = size(XQuery,1);
    m = Model.m;
    if nq == 0 || Model.n == 0
        PredObj = zeros(nq,m);
        PredTilde = zeros(nq,m);
        StdTilde = zeros(nq,m);
        return
    end

    Xqn = (XQuery - Model.xmin)./Model.xscale;
    Xqw = Xqn.*Model.w;
    PredTilde = zeros(nq,m);
    StdTilde = zeros(nq,m);
    tMaxBound = max(Model.ytildeMax + 0.5,1.0);

    chunkSize = 512;
    for first = 1:chunkSize:nq
        last = min(nq,first+chunkSize-1);
        ids = first:last;
        Dq = sqrt(USM_SquaredDistance(Xqw(ids,:),Model.Xw));
        t1 = sqrt(5)*Dq/Model.ell1;
        Kq1 = (1 + t1 + (t1.^2)/3).*exp(-t1);
        mu1 = Model.beta1 + Kq1*Model.Alpha1;

        if Model.estimateUncertainty
            % Exact posterior variance of Model 1 (global Matérn 5/2).
            u1 = Model.L1\Kq1';
            c1 = 1 - (Model.vOnes1'*u1)';
            varRed1 = max(0,1 - sum(u1.^2,1)' + (c1.^2)/Model.denom1);
            var1 = varRed1*Model.sigma2;

            % Model 2 (local Matérn 3/2) mean & exact posterior variance.
            t2 = sqrt(3)*Dq/Model.ell2;
            Kq2 = (1 + t2).*exp(-t2);
            mu2 = Model.beta2 + Kq2*Model.Alpha2;
            u2 = Model.L2\Kq2';
            c2 = 1 - (Model.vOnes2'*u2)';
            varRed2 = max(0,1 - sum(u2.^2,1)' + (c2.^2)/Model.denom2);
            var2 = varRed2*Model.sigma2_2;

            % LOO-calibrated generalization variance for ensemble weights:
            % 1) Near data (varRed -> 0), whichever kernel has lower LOO error dominates.
            % 2) Far from data (varRed -> 1), local/cubic models smoothly yield weight
            %    back to the global Matérn 5/2 kernel.
            genVar1 = Model.looVar1.*(0.25 + 4.0*varRed1) + 1e-8;
            genVar2 = Model.looVar2.*(0.25 + 4.0*varRed2) + 1e-8;
            support2 = max(0,1 - varRed2).^2;
            prec1 = 1./genVar1;
            prec2 = support2./genVar2;
            calVar1 = max(var1,varRed1.*Model.looVar1);
            calVar2 = max(var2,varRed2.*Model.looVar2);

            if isfield(Model,'hasModel3') && Model.hasModel3
                mu3 = (Dq.^3)*Model.C3 + [ones(numel(ids),1), Xqw(ids,:)]*Model.B3;
                mu3 = min(max(mu3,-0.5),tMaxBound);
                support3 = max(0,1 - varRed1);
                genVar3 = Model.looVar3.*(0.25 + 6.0*varRed1) + 1e-8;
                prec3 = support3./genVar3;
                precSum = prec1 + prec2 + prec3;
                w1 = prec1./precSum;
                w2 = prec2./precSum;
                w3 = prec3./precSum;
                muEns = w1.*mu1 + w2.*mu2 + w3.*mu3;
                calVar3 = max(varRed1.*Model.looVar3,1e-10);
                totVar = w1.*(calVar1 + (mu1 - muEns).^2) + ...
                         w2.*(calVar2 + (mu2 - muEns).^2) + ...
                         w3.*(calVar3 + (mu3 - muEns).^2) + ...
                         0.15*varRed2.*((mu1 - mu2).^2);
            else
                w1 = prec1./(prec1 + prec2);
                w2 = 1 - w1;
                muEns = w1.*mu1 + w2.*mu2;
                totVar = w1.*(calVar1 + (mu1 - muEns).^2) + w2.*(calVar2 + (mu2 - muEns).^2) ...
                         + 0.15*varRed2.*((mu1 - mu2).^2);
            end
            PredTilde(ids,:) = min(max(muEns,-0.5),tMaxBound);
            StdTilde(ids,:) = sqrt(max(totVar,1e-12));
        else
            PredTilde(ids,:) = min(max(mu1,-0.5),tMaxBound);
        end
    end

    % Inverse log transform with mild lower/upper safeguards.
    PredObj = Model.ymin + Model.s.*expm1(min(max(PredTilde,-0.5),20));
    PredObj = min(max(PredObj,Model.ymin),max(Model.ymax,Model.ymin + 1e-6));

    bad = ~isfinite(PredObj);
    if any(bad(:))
        [ib,jb] = find(bad);
        for t = 1:length(ib)
            PredObj(ib(t),jb(t)) = Model.ymin(jb(t));
        end
    end
    StdTilde(~isfinite(StdTilde) | StdTilde < 0) = 0;
end

function [L,lambda] = USM_SafeChol(K,lambda0)
    n = size(K,1);
    I = eye(n);
    lambda = max(lambda0,1e-10);
    for attempt = 1:8
        [L,p] = chol(K + lambda*I,'lower');
        if p == 0
            return
        end
        lambda = lambda*10;
    end
    [V,D] = eig(K);
    d = max(diag(D),lambda);
    Kpd = V*diag(d)*V';
    Kpd = 0.5*(Kpd + Kpd');
    L = chol(Kpd + lambda*I,'lower');
end

function rMax = USM_MaxAbsCorr(X,Y)
    [n,d] = size(X);
    m = size(Y,2);
    Xc = X - mean(X,1);
    Yc = Y - mean(Y,1);
    xNorm = sqrt(sum(Xc.^2,1));
    yNorm = sqrt(sum(Yc.^2,1));
    rMax = zeros(1,d);
    if n < 2 || m == 0
        return
    end
    validX = xNorm > 1e-12;
    validY = yNorm > 1e-12;
    if ~any(validX) || ~any(validY)
        return
    end
    R = (Xc(:,validX)'*Yc(:,validY))./(xNorm(validX)'*yNorm(validY));
    R(~isfinite(R)) = 0;
    rMax(validX) = max(abs(R),[],2)';
    rMax = reshape(rMax,1,d);
end

function q = USM_Quantile90(Y)
    [n,m] = size(Y);
    q = zeros(1,m);
    if n == 0
        return
    end
    if n == 1
        q = Y(1,:);
        return
    end
    pos = 1 + 0.90*(n - 1);
    lo = floor(pos);
    hi = ceil(pos);
    frac = pos - lo;
    Ys = sort(Y,1,'ascend');
    q = (1 - frac)*Ys(lo,:) + frac*Ys(hi,:);
end

function [Xn,xmin,xscale] = USM_Normalize(X)
    xmin = min(X,[],1);
    xmax = max(X,[],1);
    xscale = xmax - xmin;
    xscale(~isfinite(xscale) | xscale < 1e-12) = 1;
    Xn = (X - xmin)./xscale;
end

function D2 = USM_SquaredDistance(A,B)
    D2 = sum(A.^2,2) + sum(B.^2,2)' - 2*(A*B');
    D2 = max(D2,0);
end
