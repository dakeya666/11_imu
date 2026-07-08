%% export_dogmove_online.m  —  vxhx934tbn DogMoveData -> CSV + manifest.json
% MATLAB Online 用法:
%   1. 上传 DogMoveData.mat 到 /MATLAB Drive/DogMoveData.mat
%   2. 新建 Script，粘贴本文件全部内容，Run
%
% 你的数据结构 (已确认):
%   AccD: table, 62 rows (sessions)
%   AccD.sensorData{i}: table, columns ABack/ANeck/GBack/GNeck/Task/Behavior/PointEvent
%   ANeck, GNeck: [T x 3] numeric

rawPath = '/MATLAB Drive/DogMoveData.mat';
outDir  = '/MATLAB Drive';

if ~isfile(rawPath)
    error('请先将 DogMoveData.mat 上传到 /MATLAB Drive/');
end

fprintf('Loading...\n');
S = load(rawPath);
if isfield(S, 'DogMoveData')
    AccD = S.DogMoveData;
else
    fn = fieldnames(S);
    AccD = S.(fn{1});
end
clear S;

nRows = height(AccD);
fprintf('Sessions: %d\n', nRows);

manifest = struct('files', {{}}, 'dog_ids', [], 'sample_rate_hz', 100);
nExported = 0;

for i = 1:nRows
    sd = AccD.sensorData{i};
    if ~istable(sd)
        fprintf('Skip row %d: sensorData not table\n', i);
        continue;
    end

    acc = sd.ANeck;
    gyr = sd.GNeck;
    if isempty(acc) || isempty(gyr)
        fprintf('Skip row %d: missing ANeck/GNeck\n', i);
        continue;
    end

    n = size(acc, 1);
    beh = behavior_to_string(sd.Behavior, n);

    T = array2table([acc, gyr], ...
        'VariableNames', {'acc_x','acc_y','acc_z','gyr_x','gyr_y','gyr_z'});
    T.behavior = cellstr(beh);

    dogId   = AccD.DogID(i);
    testNum = AccD.TestNum(i);
    if iscell(dogId),   dogId   = dogId{1};   end
    if iscell(testNum), testNum = testNum{1}; end

    fname = sprintf('dog_%d_test_%d_neck.csv', dogId, testNum);
    writetable(T, fullfile(outDir, fname));

    manifest.files{end + 1} = fname; %#ok<SAGROW>
    manifest.dog_ids(end + 1) = double(dogId); %#ok<SAGROW>
    nExported = nExported + 1;

    fprintf('[%d/%d] %s  rows=%d\n', i, nRows, fname, n);
end

manifest.dog_ids = unique(manifest.dog_ids);
manifest.n_sessions = nExported;
manifest.n_dogs = numel(manifest.dog_ids);

fid = fopen(fullfile(outDir, 'manifest.json'), 'w');
fprintf(fid, '%s', jsonencode(manifest));
fclose(fid);

fprintf('\nDone: %d sessions, %d dogs\n', manifest.n_sessions, manifest.n_dogs);
if nExported == 0
    error('Export failed: 0 sessions written.');
end


%% -------- local functions (must be at end of file) --------

function beh = behavior_to_string(raw, n)
    beh = repmat("unknown", n, 1);

    if isempty(raw)
        return;
    end

    if iscategorical(raw)
        if size(raw, 2) == 1
            beh = string(raw);
        else
            beh = strings(n, 1);
            for r = 1:n
                row = string(raw(r, :));
                row = row(~ismissing(row) & row ~= "" & row ~= "<undefined>");
                if isempty(row)
                    beh(r) = "unknown";
                else
                    beh(r) = mode(row);
                end
            end
        end
    elseif iscell(raw)
        beh = strings(n, 1);
        for r = 1:min(n, size(raw, 1))
            if size(raw, 2) == 1
                beh(r) = string(raw{r, 1});
            else
                row = string(raw(r, :));
                row = row(row ~= "" & row ~= "undefined"];
                if isempty(row)
                    beh(r) = "unknown";
                else
                    [u, ~, ic] = unique(row);
                    cnt = accumarray(ic, 1);
                    [~, ix] = max(cnt);
                    beh(r) = u(ix);
                end
            end
        end
    elseif isstring(raw) || ischar(raw)
        beh = string(raw);
    end

    beh = lower(strtrim(beh));
    beh = replace(beh, "lying chest", "lying on chest");
    beh(ismissing(beh) | beh == "" | beh == "<undefined>") = "unknown";
end
