function setup_usmoea(platemoRoot)
%SETUP_USMOEA Make PlatEMO and this checkout available for this session.
%   setup_usmoea('/path/to/PlatEMO')  % directory containing platemo.m
% SPDX-License-Identifier: Apache-2.0
    if nargin == 0
        platemoRoot = fileparts(which('platemo'));
    end
    if isempty(platemoRoot) || ~isfile(fullfile(platemoRoot,'platemo.m'))
        error('USMOEA:PlatEMOPath','Pass the path to the directory containing platemo.m.');
    end
    root = fileparts(mfilename('fullpath'));
    addpath(genpath(platemoRoot));
    addpath(fullfile(root,'src'),fullfile(root,'problems'), ...
        fullfile(root,'examples'),fullfile(root,'tests'),'-begin');
    required = {'ALGORITHM','PROBLEM','UniformPoint','OperatorGA', ...
        'CrowdingDistance','NDSort','TournamentSelection'};
    for k = 1:numel(required)
        if isempty(which(required{k}))
            error('USMOEA:Dependency','Cannot locate %s in PlatEMO.',required{k});
        end
    end
    for folder = {'src','problems'}
        files = dir(fullfile(root,folder{1},'*.m'));
        for j = 1:numel(files)
            [~,name] = fileparts(files(j).name);
            if ~strcmpi(which(name),fullfile(files(j).folder,files(j).name))
                error('USMOEA:Shadowing','Another copy of %s is in use. Start MATLAB in the repository root.',name);
            end
        end
    end
end
