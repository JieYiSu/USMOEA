classdef UnderwaterRobotPathPlanningConstrained < PROBLEM
% <2026> <multi> <real> <constrained> <expensive>
% Hard-constrained 3D AUV path-planning benchmark (synthetic engineering model).
% Enforces 3 explicit operational constraints (g_l(x) <= 0 feasible):
%   g1: continuous minimum obstacle surface clearance d_min >= 35 m (0.035)
%   g2: maximum interior waypoint turning angle theta_max <= 45 deg
%   g3: maximum dive/climb pitch angle |phi_max| <= 35 deg
% Objectives:
%   f1: travel length + current-induced propulsion energy
%   f2: obstacle proximity risk + turning smoothness (no artificial collision penalty)
% SPDX-License-Identifier: Apache-2.0

    properties(SetAccess = protected)
        Start
        Goal
        Obstacles
        SafeMargin
        MaxTurnRad
        MaxPitchRad
        CurrentAmplitude
        LateralAmplitude
        DepthAmplitude
        DepthRange
    end

    methods
        function Setting(obj)
            if isempty(obj.M), obj.M = 2; end
            if isempty(obj.D), obj.D = 20; end
            if mod(obj.D,2) ~= 0, obj.D = obj.D - 1; end
            obj.lower    = zeros(1,obj.D);
            obj.upper    = ones(1,obj.D);
            obj.encoding = ones(1,obj.D);

            obj.Start = [0,0,0.55];
            obj.Goal  = [1,1,0.45];
            obj.Obstacles = [0.30,0.38,0.55,0.13;
                             0.52,0.68,0.46,0.12;
                             0.73,0.35,0.64,0.10;
                             0.82,0.78,0.40,0.09];
            obj.SafeMargin       = 0.035;
            obj.MaxTurnRad       = 45*pi/180;
            obj.MaxPitchRad      = 35*pi/180;
            obj.CurrentAmplitude = 0.25;
            obj.LateralAmplitude = 0.32;
            obj.DepthAmplitude   = 0.20;
            obj.DepthRange       = [0.15,0.90];
        end

        function Population = Initialization(obj,N)
            if nargin < 2, N = obj.N; end
            % Mix smooth harmonic routes with random waypoint offsets.
            X = rand(N,obj.D);
            t = (1:obj.D/2)/(obj.D/2+1);
            nSmooth = ceil(0.8*N);
            for axisIndex = 1:2
                harmonics = (1:3)';
                offset = randn(nSmooth,3)*(sin(pi*harmonics*t)./harmonics.^2);
                offset = offset./max(max(abs(offset),[],2),eps);
                X(1:nSmooth,axisIndex:2:end) = 0.5 + 0.5*(0.3 + 0.7*rand(nSmooth,1)).*offset;
            end
            Population = obj.Evaluation(X);
        end

        function PopObj = CalObj(obj,PopDec)
            PopDec = obj.CalDec(PopDec);
            N = size(PopDec,1);
            PopObj = zeros(N,2);
            for i = 1:N
                Path = obj.DecodePath(PopDec(i,:));
                [f1,f2] = obj.EvaluateObj(Path);
                PopObj(i,:) = [f1,f2];
            end
        end

        function PopCon = CalCon(obj,PopDec)
            PopDec = obj.CalDec(PopDec);
            N = size(PopDec,1);
            PopCon = zeros(N,3);
            for i = 1:N
                Path = obj.DecodePath(PopDec(i,:));
                [dmin,~,~] = obj.Clearance(Path);
                [maxTurn,maxPitch] = obj.KinematicAngles(Path);
                g1 = (obj.SafeMargin - dmin) / obj.SafeMargin;     % <= 0 iff dmin >= 35 m
                g2 = (maxTurn - obj.MaxTurnRad) / obj.MaxTurnRad;  % <= 0 iff turn <= 45 deg
                g3 = (maxPitch - obj.MaxPitchRad) / obj.MaxPitchRad; % <= 0 iff |pitch| <= 35 deg
                PopCon(i,:) = [g1, g2, g3];
            end
        end

        function [gap,station,obstacle] = Clearance(obj,path)
            A = path(1:end-1,:);
            v = diff(path);
            L2 = sum(v.^2,2);
            lengths = sqrt(L2);
            gap = inf; station = 0; obstacle = 0;
            for j = 1:size(obj.Obstacles,1)
                w = obj.Obstacles(j,1:3) - A;
                u = min(1,max(0,sum(w.*v,2)./max(L2,realmin)));
                [g,i] = min(sqrt(sum((w-u.*v).^2,2)) - obj.Obstacles(j,4));
                if g < gap
                    gap = g;
                    station = sum(lengths(1:i-1)) + u(i)*lengths(i);
                    obstacle = j;
                end
            end
        end

        function [maxTurn,maxPitch] = KinematicAngles(~,path)
            Seg = diff(path,1,1);
            Lens = sqrt(sum(Seg.^2,2));
            Tang = Seg./repmat(max(Lens,1e-12),1,3);
            if size(Seg,1) > 1
                T1 = Tang(1:end-1,:);
                T2 = Tang(2:end,:);
                Cosine = sum(T1.*T2,2)./max(sqrt(sum(T1.^2,2).*sum(T2.^2,2)),1e-12);
                Angles = acos(min(max(Cosine,-1),1));
                maxTurn = max(Angles);
            else
                maxTurn = 0;
            end
            sinPitch = abs(Seg(:,3))./max(Lens,1e-12);
            maxPitch = max(asin(min(max(sinPitch,0),1)));
        end

        function Path = DecodePath(obj,Dec)
            K = obj.D/2;
            t = (1:K)/(K+1);
            x = obj.Start(1) + (obj.Goal(1) - obj.Start(1))*t;
            yBase = obj.Start(2) + (obj.Goal(2) - obj.Start(2))*t;
            zBase = obj.Start(3) + (obj.Goal(3) - obj.Start(3))*t;
            y = yBase + obj.LateralAmplitude*(2*Dec(1:2:end) - 1);
            z = zBase + obj.DepthAmplitude*(2*Dec(2:2:end) - 1);
            z = min(max(z,obj.DepthRange(1)),obj.DepthRange(2));
            Path = [obj.Start; [x(:),y(:),z(:)]; obj.Goal];
        end

        function R = GetOptimum(~,~)
            R = [];
        end

        function R = GetPF(~)
            R = [];
        end
    end

    methods(Access = private)
        function [f1,f2] = EvaluateObj(obj,Path)
            Segment = diff(Path,1,1);
            Lengths = sqrt(sum(Segment.^2,2));
            TotalLength = sum(Lengths);

            Tangent = Segment./repmat(max(Lengths,1e-12),1,3);
            Current = zeros(size(Tangent));
            Current(:,1) = obj.CurrentAmplitude*sin(2*pi*Path(1:end-1,3));
            Current(:,2) = obj.CurrentAmplitude*cos(2*pi*Path(1:end-1,2));
            Alignment = abs(sum(Tangent.*Current,2));
            Energy = sum(Lengths.*(1+Alignment));

            Samples = [];
            for s = 1:size(Path,1)-1
                tau = linspace(0,1,9)';
                Samples = [Samples; Path(s,:) + tau(2:end-1)*(Path(s+1,:) - Path(s,:))]; %#ok<AGROW>
            end
            Dist = inf(size(Samples,1),1);
            for j = 1:size(obj.Obstacles,1)
                O = obj.Obstacles(j,1:3);
                r = obj.Obstacles(j,4);
                Dist = min(Dist, sqrt(sum((Samples - repmat(O,size(Samples,1),1)).^2,2)) - r);
            end
            Risk = mean(exp(-max(Dist,0)/0.08));

            if size(Segment,1) > 1
                T1 = Tangent(1:end-1,:);
                T2 = Tangent(2:end,:);
                Cosine = sum(T1.*T2,2)./max(sqrt(sum(T1.^2,2).*sum(T2.^2,2)),1e-12);
                Angle = acos(min(max(Cosine,-1),1));
                Smoothness = mean((Angle/pi).^2);
            else
                Smoothness = 0;
            end

            f1 = min(max((TotalLength + 0.20*Energy)/1.80,0),5);
            f2 = min(max(0.55*Risk + 0.35*Smoothness,0),5);
        end
    end
end
