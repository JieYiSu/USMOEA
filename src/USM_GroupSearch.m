function [group,values] = USM_GroupSearch(X,F,lower,upper,allowance,observe)
% Detect interchangeable variables with black-box probes, then test a shared
% value on a one-dimensional search line. All probes use the caller's
% budgeted real evaluation callback. No reference front or problem ID.
% SPDX-License-Identifier: Apache-2.0
    group = [];
    values = [];
    d = size(X,2);
    width = upper-lower;
    nGrid = 32;
    % Two profiles, two permutation checks and a grid including endpoints.
    baseCost = 2*(d+1) + 2 + nGrid + 2;
    if d < 2 || allowance < baseCost+7 || any(~isfinite(width) | width<=0)
        return
    end

    % At two independent backgrounds, perturb one normalized coordinate
    % at a time. Equal nonzero response vectors suggest exchangeability.
    profile = [];
    for trial = 1:2
        u = rand;
        v = mod(u + 0.2 + 0.6*rand,1);
        Z = u*ones(d+1,d);
        Z(1:d,:) = Z(1:d,:) + (v-u)*eye(d);
        Y = observe(lower + Z.*width);
        change = Y(1:d,:)-Y(end,:);
        profile = [profile,change./max(1,max(abs(Y),[],1))]; %#ok<AGROW>
    end
    active = max(abs(profile),[],2)>1e-9;
    match = false(d,d);
    for j = find(active)'
        match(:,j) = active & max(abs(profile-profile(j,:)),[],2)<1e-9;
    end
    [count,j] = max(sum(match,1));
    if count < 2
        return
    end
    G = find(match(:,j))';
    % Verify symmetry on two nonuniform archive designs before tying any
    % coordinates. A matching profile alone is insufficient.
    rows = randperm(size(X,1),2);
    swapped = X(rows,:);
    Z = (swapped(:,G)-lower(G))./width(G);
    swapped(:,G) = lower(G) + Z(:,[2:end,1]).*width(G);
    check = observe(swapped);
    if any(any(abs(check-F(rows,:))>1e-8*max(1,abs(F(rows,:)))))
        return
    end

    % Minimize a positive scalarization with fixed, observed objective ranges.
    % The anchor is a real design. Its ungrouped coordinates remain free
    % during subsequent evolutionary search.
    scale = max(max(F,[],1)-min(F,[],1),1e-12);
    [oldScore,anchor] = min(sum(F./scale,2));
    t = [0; ((0:nGrid-1)' + rand)/nGrid; 1];
    t = unique(t);
    loss = alongLine(t);
    [best,idx] = min(loss);
    bestT = t(idx);

    % Refine several distinct local minima instead of trusting a single
    % smooth global RBF fit across a potentially multimodal line.
    I = find(loss(2:end-1)<=loss(1:end-2) & loss(2:end-1)<loss(3:end))+1;
    usedCost = baseCost;
    if ~isempty(I)
        [~,order] = sort(loss(I));
        k = min([numel(I),12,floor((allowance-baseCost)/7)]);
        I = I(order(1:k));
        x = vertex(t(I-1),t(I),t(I+1),loss(I-1),loss(I),loss(I+1));
        y = alongLine(x);
        usedCost = usedCost + numel(x);
        [best,bestT] = retain(best,bestT,x,y);
        for h = [0.2,0.04]/nGrid
            a = max(0,x-h);
            b = min(1,x+h);
            side = alongLine([a;b]);
            usedCost = usedCost + 2*k;
            [best,bestT] = retain(best,bestT,[a;b],side);
            x = vertex(a,x,b,side(1:k),y,side(k+1:end));
            y = alongLine(x);
            usedCost = usedCost + k;
            [best,bestT] = retain(best,bestT,x,y);
        end
        % Extra fine parabolic refinement around the top-2 local minima
        % when budget permits (at most 6 extra real evaluations).
        kFine = min([2,numel(x),floor((allowance-usedCost)/3)]);
        if kFine >= 1
            [~,ord2] = sort(y);
            topIdx = ord2(1:kFine);
            xf = x(topIdx);
            yf = y(topIdx);
            hf = 0.008/nGrid;
            af = max(0,xf-hf);
            bf = min(1,xf+hf);
            sidef = alongLine([af;bf]);
            [best,bestT] = retain(best,bestT,[af;bf],sidef);
            xf = vertex(af,xf,bf,sidef(1:kFine),yf,sidef(kFine+1:end));
            yf = alongLine(xf);
            [best,bestT] = retain(best,bestT,xf,yf);
        end
    end
    if best < oldScore
        group = G;
        values = lower(G) + bestT*width(G);
    end

    function score = alongLine(tQuery)
        A = repmat(X(anchor,:),numel(tQuery),1);
        A(:,G) = lower(G)+tQuery(:).*width(G);
        score = sum(observe(A)./scale,2);
    end
end

function x = vertex(a,b,c,fa,fb,fc)
% Safeguarded quadratic interpolation on a possibly uneven triplet.
    dl = b-a;
    dr = c-b;
    left  = (fb-fa)./max(dl,eps);
    right = (fc-fb)./max(dr,eps);
    good = dl>eps & dr>eps & right>left;
    x = b;
    x(good) = b(good) - (dr(good).*left(good)+dl(good).*right(good)) ...
                      ./ (2*(right(good)-left(good)));
    x = max(a,min(c,x));
end

function [best,bestT] = retain(best,bestT,t,f)
    [value,i] = min(f);
    if value < best
        best = value;
        bestT = t(i);
    end
end
