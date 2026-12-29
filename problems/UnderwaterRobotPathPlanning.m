classdef UnderwaterRobotPathPlanning < PROBLEM
% <2026> <multi> <real> <large/none> <constrained/none> <expensive> <multimodal/none> <sparse/none> <dynamic/none> <multitask/none> <bilevel/none> <robust/none>
%UnderwaterRobotPathPlanning
% Reproducible bi-objective underwater robot path-planning problem.
%
% Each pair of decision variables controls the lateral and depth offsets of
% an interior waypoint. The x coordinates are fixed between the start and
% goal positions so that the decision dimension can be set to 10, 20 or 30.
% Objective 1 measures route length and current-related energy. Objective 2
% measures obstacle risk and path smoothness.
%
% This class is a synthetic engineering test case. Replace Start, Goal,
% Obstacles and the current model with measured bathymetry and robot data
% before making a physical deployment claim.
% SPDX-License-Identifier: Apache-2.0

    properties(SetAccess = protected)
        Start
        Goal
        Obstacles
        SafeMargin
        CurrentAmplitude
        LateralAmplitude
        DepthAmplitude
        DepthRange
        EngineeringMode
    end

    methods
        function Setting(obj)
            % Only the dedicated engineering runner opts into hard safety
            % constraints and smooth initial route sampling.
            obj.EngineeringMode = obj.ParameterSet(false);
            if isempty(obj.M)
                obj.M = 2;
            end
            if isempty(obj.D)
                obj.D = 30;
            end
            if mod(obj.D,2) ~= 0
                obj.D = obj.D-1;
            end
            obj.lower   = zeros(1,obj.D);
            obj.upper   = ones(1,obj.D);
            obj.encoding = ones(1,obj.D);

            obj.Start = [0,0,0.55];
            obj.Goal  = [1,1,0.45];
            % x, y, z, radius. Coordinates are normalized environment units.
            obj.Obstacles = [0.30,0.38,0.55,0.13;
                             0.52,0.68,0.46,0.12;
                             0.73,0.35,0.64,0.10;
                             0.82,0.78,0.40,0.09];
            obj.SafeMargin       = 0.035;
            obj.CurrentAmplitude = 0.25;
            obj.LateralAmplitude = 0.32;
            obj.DepthAmplitude   = 0.20;
            obj.DepthRange       = [0.15,0.90];
        end

        function Population = Initialization(obj,N)
            if nargin<2, N = obj.N; end
            if ~obj.EngineeringMode
                Population = Initialization@PROBLEM(obj,N);
                return
            end
            % A mixture of unconstrained samples and low-frequency curves.
            % The latter start and finish with zero offsets.
            X = rand(N,obj.D);
            t = (1:obj.D/2)/(obj.D/2+1);
            nSmooth = ceil(0.8*N);
            for axisIndex = 1:2
                harmonics = (1:3)';
                offset = randn(nSmooth,3)*(sin(pi*harmonics*t)./harmonics.^2);
                offset = offset./max(max(abs(offset),[],2),eps);
                X(1:nSmooth,axisIndex:2:end) = 0.5+0.5*(0.3+0.7*rand(nSmooth,1)).*offset;
            end
            Population = obj.Evaluation(X);
        end

        function PopObj = CalObj(obj,PopDec)
            PopDec = obj.CalDec(PopDec);
            N = size(PopDec,1);

            PopObj = zeros(N,2);
            for i = 1 : N
                Path = obj.DecodePath(PopDec(i,:));
                [f1,f2] = obj.EvaluatePath(Path);
                PopObj(i,:) = [f1,f2];
            end
        end

        function PopCon = CalCon(obj,PopDec)
            PopCon = zeros(size(PopDec,1),1);
            if obj.EngineeringMode
                for i=1:size(PopDec,1)
                    PopCon(i) = obj.SafeMargin-obj.Clearance(obj.DecodePath(PopDec(i,:)));
                end
            end
        end

        function [gap,station,obstacle] = Clearance(obj,path)
            % Exact minimum surface distance over every closed line segment.
            A = path(1:end-1,:);
            v = diff(path);
            L2 = sum(v.^2,2);
            lengths = sqrt(L2);
            gap = inf;
            for j=1:size(obj.Obstacles,1)
                w = obj.Obstacles(j,1:3)-A;
                u = min(1,max(0,sum(w.*v,2)./max(L2,realmin)));
                [g,i] = min(sqrt(sum((w-u.*v).^2,2))-obj.Obstacles(j,4));
                if g < gap
                    gap = g;
                    station = sum(lengths(1:i-1))+u(i)*lengths(i);
                    obstacle = j;
                end
            end
        end

        function R = GetOptimum(obj,N)
            if obj.EngineeringMode
                R = [];   % No known engineering PF and no hidden evaluations.
                return
            end
            % Build a deterministic empirical reference set for PlatEMO's
            % HV and IGD+ metrics. It is not an analytical Pareto front.
            state = rng;
            rng(17,'twister');
            % Keep construction time manageable because PlatEMO calls
            % GetOptimum(10000) when each problem object is created.
            SampleN = min(max(1000,2*N),2000);
            X = rand(SampleN,obj.D);
            Obj = obj.CalObj(X);
            FrontNo = NDSort(Obj,1);
            R = Obj(FrontNo==1,:);
            if size(R,1) > N
                idx = round(linspace(1,size(R,1),N));
                R = R(idx,:);
            end
            if isempty(R)
                R = [1,1];
            end
            rng(state);
        end

        function R = GetPF(~)
            R = [];
        end

        function DrawDec(obj,Population)
            % Draw the best paths in a 3-D normalized environment.
            P = Population.best;
            if isempty(P)
                return;
            end
            hold on;
            for i = 1 : min(length(P),10)
                Path = obj.DecodePath(P(i).dec);
                plot3(Path(:,1),Path(:,2),Path(:,3),'LineWidth',1.2);
            end
            scatter3(obj.Start(1),obj.Start(2),obj.Start(3),60,'g','filled');
            scatter3(obj.Goal(1),obj.Goal(2),obj.Goal(3),60,'r','filled');
            for i = 1 : size(obj.Obstacles,1)
                [sx,sy,sz] = sphere(16);
                O = obj.Obstacles(i,:);
                surf(O(4)*sx+O(1),O(4)*sy+O(2),O(4)*sz+O(3), ...
                    'EdgeColor','none','FaceAlpha',0.22);
            end
            xlabel('x'); ylabel('y'); zlabel('depth');
            grid on; axis equal; view(3); hold off;
        end
    end

    methods
        function Path = DecodePath(obj,Dec)
            K = obj.D/2;
            t = (1:K)/(K+1);
            x = obj.Start(1)+(obj.Goal(1)-obj.Start(1))*t;
            yBase = obj.Start(2)+(obj.Goal(2)-obj.Start(2))*t;
            zBase = obj.Start(3)+(obj.Goal(3)-obj.Start(3))*t;
            y = yBase + obj.LateralAmplitude*(2*Dec(1:2:end)-1);
            z = zBase + obj.DepthAmplitude*(2*Dec(2:2:end)-1);
            z = min(max(z,obj.DepthRange(1)),obj.DepthRange(2));
            Path = [obj.Start;[x(:),y(:),z(:)];obj.Goal];
        end

    end

    methods(Access = private)
        function [f1,f2] = EvaluatePath(obj,Path)
            Segment = diff(Path,1,1);
            Lengths = sqrt(sum(Segment.^2,2));
            TotalLength = sum(Lengths);

            Tangent = Segment./repmat(max(Lengths,1e-12),1,3);
            Current = zeros(size(Tangent));
            Current(:,1) = obj.CurrentAmplitude*sin(2*pi*Path(1:end-1,3));
            Current(:,2) = obj.CurrentAmplitude*cos(2*pi*Path(1:end-1,2));
            Alignment = abs(sum(Tangent.*Current,2));
            Energy = sum(Lengths.*(1+Alignment));

            % Sample every segment for obstacle risk.
            Samples = [];
            for s = 1 : size(Path,1)-1
                tau = linspace(0,1,9)';
                Samples = [Samples;Path(s,:)+(tau(2:end-1))*(Path(s+1,:)-Path(s,:))]; %#ok<AGROW>
            end
            Dist = inf(size(Samples,1),1);
            for j = 1 : size(obj.Obstacles,1)
                O = obj.Obstacles(j,1:3);
                r = obj.Obstacles(j,4);
                Dist = min(Dist,sqrt(sum((Samples-repmat(O,size(Samples,1),1)).^2,2))-r);
            end
            Risk = mean(exp(-max(Dist,0)/0.08));
            Collision = sum(max(obj.SafeMargin-Dist,0).^2);

            if size(Segment,1) > 1
                T1 = Tangent(1:end-1,:);
                T2 = Tangent(2:end,:);
                Cosine = sum(T1.*T2,2)./max(sqrt(sum(T1.^2,2).*sum(T2.^2,2)),1e-12);
                Angle = acos(min(max(Cosine,-1),1));
                Smoothness = mean((Angle/pi).^2);
            else
                Smoothness = 0;
            end

            % The scales keep both objectives in a convenient numerical
            % range for surrogate fitting and PlatEMO metrics.
            f1 = min(max((TotalLength+0.20*Energy)/1.80,0),5);
            f2 = min(max(0.55*Risk+0.35*Smoothness+8*Collision,0),5);
        end
    end
end
