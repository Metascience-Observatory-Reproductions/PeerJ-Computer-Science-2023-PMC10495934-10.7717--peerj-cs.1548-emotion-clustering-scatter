% Regenerate the 300 plotted points of Figure 2 of Rui, "A convolutional neural networks based approach
% for clustering of emotional elements in art design", PeerJ Computer Science 9:e1548 (2023),
% https://doi.org/10.7717/peerj-cs.1548, from MATLAB's default random stream.
% Runs in MATLAB and in GNU Octave.
%
% z = randn(3000, 1) after rng('default'); cluster k = 0..2 (points 100k+1..100k+100):
%   Feature1 = MU1(k) + sqrt(20) * z(2400 + 200k + j),  Feature2 = MU2(k) + sqrt(20) * z(2500 + 200k + j)
% (the draws are randn(100, 2) per cluster, read column by column; the first 2400 draws are not used).
% The plot coordinates printed in the PDF (5 significant digits) follow from the axis calibration in
% figure2_axes.csv.  Indices are 0-based in replay.py, 1-based here.
%
% MATLAB: rng('default'); randn is MATLAB's own.  Octave's randn is a different algorithm, so there
% the same Mersenne Twister state (mt19937_seed5489_state.txt: 624 words, then a position line) is
% loaded into zig_randn_from_state.m, which rebuilds MATLAB's ziggurat transform.

nz = 3000;
if exist('OCTAVE_VERSION', 'builtin')
  z = zig_randn_from_state(nz, 'mt19937_seed5489_state.txt');
else
  rng('default');
  z = randn(nz, 1);
end
printf('first draws: %.4f %.4f %.4f %.4f  (MATLAB: 0.5377 1.8339 -2.2588 0.8622)\n', z(1:4));

MU = [60 60; 60 80; 75 70];
SD = sqrt(20);

% axis calibration from the grid lines
fid = fopen('figure2_axes.csv'); fgetl(fid);
ax1 = []; ax2 = [];
while true
  ln = fgetl(fid);
  if ~ischar(ln), break; end
  c = strsplit(ln, ',');
  if strcmp(c{1}, 'Feature1'), ax1(end + 1, :) = [str2double(c{2}) str2double(c{3})]; end
  if strcmp(c{1}, 'Feature2'), ax2(end + 1, :) = [str2double(c{2}) str2double(c{3})]; end
end
fclose(fid);
sx = (ax1(end, 2) - ax1(1, 2)) / (ax1(end, 1) - ax1(1, 1));
sy = (ax2(end, 2) - ax2(1, 2)) / (ax2(end, 1) - ax2(1, 1));

fid = fopen('PMC10495934-figure2-scatter.csv'); fgetl(fid);
nok = 0; nall = 0; ok_k = zeros(3, 2);
for p = 1:300
  ln = fgetl(fid);
  c = strsplit(ln, ',');
  k = floor((p - 1) / 100); j = mod(p - 1, 100);
  f1 = MU(k + 1, 1) + SD * z(2400 + 200 * k + j + 1);
  f2 = MU(k + 1, 2) + SD * z(2500 + 200 * k + j + 1);
  g1 = ax1(1, 2) + (f1 - ax1(1, 1)) * sx;
  g2 = ax2(1, 2) + (f2 - ax2(1, 1)) * sy;
  o1 = str2double(sprintf('%.5g', g1)) == str2double(c{3});
  o2 = str2double(sprintf('%.5g', g2)) == str2double(c{4});
  ok_k(k + 1, 1) = ok_k(k + 1, 1) + o1; ok_k(k + 1, 2) = ok_k(k + 1, 2) + o2;
  nok = nok + o1 + o2; nall = nall + 2;
end
fclose(fid);
for k = 1:3
  printf('cluster %d: Feature1 %d of 100, Feature2 %d of 100\n', k, ok_k(k, 1), ok_k(k, 2));
end
printf('%d of %d coordinates reproduced exactly at their printed precision (5 significant digits)\n', nok, nall);
if nok ~= nall, error('some coordinates do not reproduce'); end
