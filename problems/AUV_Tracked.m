classdef AUV_Tracked < UnderwaterRobotPathPlanning
% Subclass of UnderwaterRobotPathPlanning that records every exact
% evaluated decision/objective pair so ALL algorithms can be compared
% on the exact same full-archive evaluation protocol.
% SPDX-License-Identifier: Apache-2.0

    properties (SetAccess = public)
        LogDec = []
        LogObj = []
    end

    methods
        function Population = Evaluation(obj, varargin)
            Population = Evaluation@UnderwaterRobotPathPlanning(obj, varargin{:});
            if ~isempty(Population)
                obj.LogDec = [obj.LogDec; Population.decs];
                obj.LogObj = [obj.LogObj; Population.objs];
            end
        end
    end
end
