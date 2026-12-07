function uav_isac_cr(useTruePU, snrIsEbN0, plExp)
% UAV_ISAC_CR  Dynamic subcarrier selection for UAV-based ISAC using cognitive radio.
%
%   uav_isac_cr()                      default run (detector output used for allocation, SNR = Es/N0)
%   uav_isac_cr(true)                  allocate using the ground-truth PU mask
%   uav_isac_cr(true, true)            ... and treat the SNR axis as Eb/N0
%   uav_isac_cr(false, false, 0.5)     custom path-loss exponent for the altitude sweep
%
% Pipeline: energy-detection sensing -> parameter extraction -> ISAC metric and
% Comm/Sensing/ISAC assignment -> QPSK/OFDM over Rician block fading with ZF ->
% Pd/Pfa curves. Needs base MATLAB only (no toolboxes). The ML layer is Python-only.
% Figures and results.txt are written to ../results/matlab.

if nargin < 1, useTruePU  = false; end
if nargin < 2, snrIsEbN0  = false; end
if nargin < 3, plExp      = 2.0;   end

% ----------------------------------------------------------------- config
N = 32; NSYM = 400; K0 = 2; NS = 64; MC = 2000; CAL = 50000;
PFA_T = 0.10; ALPHA = 0.6; EPS = 1e-6; SENSE_SNR = 10;
SNR_BER = 0:2:20; H_GRID = linspace(50, 200, 20);
BER_ALT_SNR = 10; H_REF = 100; H_PL_REF = 50; NFR = 20;
PU_TRUE = [2 3 4 7 12 14 19 20 21 22 23 24 31];   % Table III of the paper (1-indexed)
off = 10*log10(2) * snrIsEbN0;                    % Eb/N0 -> Es/N0 offset for QPSK

rng(42);
here = fileparts(mfilename('fullpath'));
outDir = fullfile(here, '..', 'results', 'matlab');
if ~exist(outDir, 'dir'), mkdir(outDir); end
fid = fopen(fullfile(outDir, 'results.txt'), 'w');
logf = @(varargin) (fprintf(varargin{:}) + fprintf(fid, varargin{:}));

% ----------------------------------------------------------------- 1. sensing
T0  = energyStat(CAL, NS, 0, false);
Ts  = sort(T0);
lam = Ts(ceil((1 - PFA_T) * CAL));                % 90th percentile of H0 energy

puMask = false(1, N); puMask(PU_TRUE) = true;
detected = false(1, N);
for n = 1:N
    detected(n) = energyStat(1, NS, SENSE_SNR, puMask(n)) > lam;
end
if useTruePU, occupied = puMask; else, occupied = detected; end
freeIdx = find(~occupied);
nFree = numel(freeIdx);

logf('Threshold lambda          : %.4f\n', lam);
logf('True PU / detected / free : %d / %d / %d  (missed: %s, false alarms: %s)\n', ...
    sum(puMask), sum(detected), nFree, mat2str(find(puMask & ~detected)), mat2str(find(~puMask & detected)));

% ----------------------------------------------------------------- 2-3. metrics + allocation
snrDb  = 20*rand(1, nFree);
energy = 0.1 + 0.9*rand(1, nFree);
interf = rand(1, nFree);
alt    = 50 + 100*rand(1, nFree);

sinr = 10.^(snrDb/10) ./ (1 + interf + EPS);
R = minmax(log2(1 + sinr));
Q = minmax(energy.^2 ./ alt);
M = ALPHA*R + (1 - ALPHA)*Q;

[~, order] = sort(M, 'descend');
k = floor(nFree/3);
labels = zeros(1, nFree);                          % 0 = Comm, 1 = Sensing, 2 = Joint
labels(order(1:k))       = 0;
labels(order(k+1:2*k))   = 1;
labels(order(2*k+1:end)) = 2;
names = {'Communication', 'Sensing', 'Joint ISAC'};
for c = 0:2
    sel = labels == c;
    logf('%-14s %d SC  %s  M in [%.2f, %.2f]\n', names{c+1}, sum(sel), ...
        mat2str(sort(freeIdx(sel))), min(M(sel)), max(M(sel)));
end

% ----------------------------------------------------------------- 4a. BER vs SNR (Rician + ZF)
Kref = K0 * (1 + H_REF/150);
berSnr = zeros(size(SNR_BER));
for i = 1:numel(SNR_BER)
    berSnr(i) = simBer(nFree, SNR_BER(i) + off, Kref, NSYM, NFR);
end
berTh = 0.5 * erfc(sqrt(10.^((SNR_BER + off)/10) / 2));   % QPSK AWGN, Eb/N0 = Es/N0 / 2
logf('BER @ 12 dB (K = %.2f)     : %.2e\n', Kref, berSnr(SNR_BER == 12));

% ----------------------------------------------------------------- 4b. BER vs altitude
berAlt = zeros(size(H_GRID));
for i = 1:numel(H_GRID)
    H = H_GRID(i);
    snrEff = BER_ALT_SNR - 10*plExp*log10(H/H_PL_REF);
    berAlt(i) = simBer(nFree, snrEff + off, K0*(1 + H/150), NSYM, NFR);
end
[minB, j] = min(berAlt);
logf('Altitude sweep (PL exp %.1f): min BER %.2e at %.1f m\n', plExp, minB, H_GRID(j));

% ----------------------------------------------------------------- 5. Pd / Pfa
snrPd = -10:0.5:20;
pd = zeros(size(snrPd)); pfa = pd;
for i = 1:numel(snrPd)
    pd(i)  = mean(energyStat(MC, NS, snrPd(i), true)  > lam);
    pfa(i) = mean(energyStat(MC, NS, snrPd(i), false) > lam);
end
i10 = find(snrPd == 10);
logf('Pd / Pfa @ 10 dB          : %.3f / %.3f   mean Pfa = %.4f\n', pd(i10), pfa(i10), mean(pfa));
a = find(pd >= 0.9, 1, 'first');
if ~isempty(a) && a > 1
    snr90 = snrPd(a-1) + (0.9 - pd(a-1)) / (pd(a) - pd(a-1)) * (snrPd(a) - snrPd(a-1));
    logf('SNR for Pd = 0.9          : %.2f dB\n', snr90);
end
fclose(fid);

% ----------------------------------------------------------------- figures
col = [0.17 0.63 0.17; 1.00 0.50 0.05; 0.12 0.47 0.71];

f = figure('Visible', 'off', 'Position', [100 100 900 220]); hold on;
for n = 1:N
    if occupied(n), c = [0.8 0.8 0.8];
    else, c = col(labels(freeIdx == n) + 1, :); end
    bar(n, 1, 'FaceColor', c);
end
xlabel('Subcarrier index'); set(gca, 'YTick', []); xlim([0.4 N + 0.6]);
title('Subcarrier allocation (gray = PU-occupied; green = Comm, orange = Sensing, blue = Joint ISAC)');
saveas(f, fullfile(outDir, 'fig2_allocation.png')); close(f);

f = figure('Visible', 'off'); hold on;
for i = 1:nFree
    bar(i, M(order(i)), 'FaceColor', col(labels(order(i)) + 1, :));
end
set(gca, 'XTick', 1:nFree, 'XTickLabel', arrayfun(@(x) sprintf('SC%d', x), freeIdx(order), 'UniformOutput', false), 'XTickLabelRotation', 90);
ylabel('ISAC metric M_n');
saveas(f, fullfile(outDir, 'fig3_isac_metric.png')); close(f);

f = figure('Visible', 'off');
semilogy(SNR_BER, max(berSnr, 1e-7), 'o-', SNR_BER, berTh, 's--'); grid on;
xlabel('SNR (dB)'); ylabel('BER'); legend('Sim. (Rician+ZF)', 'Theory (AWGN)');
saveas(f, fullfile(outDir, 'fig4_ber_vs_snr.png')); close(f);

f = figure('Visible', 'off');
plot(H_GRID, berAlt, 'o-'); hold on; xline(H_GRID(j), 'r--');
xlabel('UAV altitude (m)'); ylabel('BER'); grid on;
saveas(f, fullfile(outDir, 'fig5_ber_vs_altitude.png')); close(f);

f = figure('Visible', 'off');
plot(snrPd, pd, snrPd, pfa, snrPd, PFA_T*ones(size(snrPd)), ':'); grid on;
xlabel('SNR (dB)'); ylabel('Probability'); legend('Pd', 'Pfa', 'Target Pfa = 0.10');
saveas(f, fullfile(outDir, 'fig6_pd_pfa.png')); close(f);
fprintf('Outputs written to %s\n', outDir);
end

% ===================================================================== local functions
function T = energyStat(trials, ns, snrDb, signalPresent)
% Mean energy of ns complex samples per trial (unit-variance noise).
noise = (randn(trials, ns) + 1i*randn(trials, ns)) / sqrt(2);
if signalPresent
    sig = (randn(trials, ns) + 1i*randn(trials, ns)) / sqrt(2) * sqrt(10^(snrDb/10));
    x = sig + noise;
else
    x = noise;
end
T = mean(abs(x).^2, 2);
end

function y = minmax(x)
r = max(x) - min(x);
if r > 0, y = (x - min(x)) / r; else, y = zeros(size(x)); end
end

function ber = simBer(nSc, snrDb, K, nsym, nFrames)
% Gray-coded QPSK, Rician block fading (one gain per OFDM symbol), ZF equalisation. SNR = Es/N0.
n0 = 10^(-snrDb/10);
errs = 0; nbits = 0;
for f = 1:nFrames
    b0 = randi([0 1], nsym, nSc); b1 = randi([0 1], nsym, nSc);
    x = ((1 - 2*b0) + 1i*(1 - 2*b1)) / sqrt(2);
    h = sqrt(K/(K+1)) + sqrt(1/(2*(K+1))) * (randn(nsym, 1) + 1i*randn(nsym, 1));
    y = h .* x + sqrt(n0) * (randn(nsym, nSc) + 1i*randn(nsym, nSc)) / sqrt(2);
    xh = y ./ h;
    errs  = errs + sum(sum((real(xh) < 0) ~= (b0 == 1))) + sum(sum((imag(xh) < 0) ~= (b1 == 1)));
    nbits = nbits + 2*numel(b0);
end
ber = errs / nbits;
end
