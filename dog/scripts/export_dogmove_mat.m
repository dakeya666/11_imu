% Export DogMoveData.mat to flat CSV + manifest for Python preprocess.
% Run from repo root in MATLAB:
%   run('dog/scripts/export_dogmove_mat.m')
%
% Reads raw MCOS table (not readable in scipy) and writes:
%   dog/data/vxhx934tbn/export/manifest.json
%   dog/data/vxhx934tbn/export/dog_{id}_test_{n}_neck.csv

scriptDir = fileparts(mfilename('fullpath'));
repoRoot = fileparts(fileparts(scriptDir));

rawCandidates = {
    fullfile(repoRoot, 'dog', 'data', 'DogMoveData', 'vxhx934tbn-1', 'DogMoveData.mat')
    fullfile(repoRoot, '..', '01_AnimalActivityRecognition', 'dog', 'data', ...
        'DogMoveData', 'vxhx934tbn-1', 'DogMoveData.mat')
};

rawPath = '';
for i = 1:numel(rawCandidates)
    if isfile(rawCandidates{i})
        rawPath = rawCandidates{i};
        break;
    end
end
if isempty(rawPath)
    error('DogMoveData.mat not found. Place under dog/data/DogMoveData/vxhx934tbn-1/');
end

S = load(rawPath);
if isfield(S, 'DogMoveData')
    AccD = S.DogMoveData;
elseif isfield(S, 'None')
    AccD = S.None;
else
    fn = fieldnames(S);
    AccD = S.(fn{1});
end

outDir = fullfile(repoRoot, 'dog', 'data', 'vxhx934tbn', 'export');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

manifest = struct('files', {{}}, 'dog_ids', [], 'sample_rate_hz', 100);
nExported = 0;

for iDog = 1:height(AccD)
    sd = AccD.sensorData{iDog};
    if ~isfield(sd, 'ANeck') || ~isfield(sd, 'GNeck')
        continue;
    end
    dogId = AccD.DogID(iDog);
    testNum = AccD.TestNum(iDog);
    acc = sd.ANeck;
    gyr = sd.GNeck;
    if size(acc, 2) ~= 3 || size(gyr, 2) ~= 3
        continue;
    end

    beh = sd.Behavior;
    if istable(beh)
        beh = table2cell(beh);
    end
    if iscell(beh) && size(beh, 2) > 1
        nRows = size(beh, 1);
        behStr = strings(nRows, 1);
        for r = 1:nRows
            row = beh(r, :);
            cats = string(row);
            cats = lower(strtrim(cats));
            [u, ~, ic] = unique(cats);
            cnt = accumarray(ic, 1);
            [~, ix] = max(cnt);
            behStr(r) = u(ix);
        end
    elseif iscategorical(beh)
        behStr = lower(string(beh));
    else
        behStr = lower(string(beh(:, 1)));
    end

    T = array2table([acc, gyr], ...
        'VariableNames', {'acc_x', 'acc_y', 'acc_z', 'gyr_x', 'gyr_y', 'gyr_z'});
    T.behavior = cellstr(behStr);
    fname = sprintf('dog_%d_test_%d_neck.csv', dogId, testNum);
    writetable(T, fullfile(outDir, fname));
    manifest.files{end + 1} = fname; %#ok<SAGROW>
    manifest.dog_ids(end + 1) = dogId; %#ok<SAGROW>
    nExported = nExported + 1;
end

manifest.dog_ids = unique(manifest.dog_ids);
manifest.n_sessions = nExported;
manifest.n_dogs = numel(manifest.dog_ids);

jsonPath = fullfile(outDir, 'manifest.json');
fid = fopen(jsonPath, 'w');
fprintf(fid, '%s', jsonencode(manifest));
fclose(fid);

fprintf('Exported %d sessions, %d dogs -> %s\n', nExported, manifest.n_dogs, outDir);
