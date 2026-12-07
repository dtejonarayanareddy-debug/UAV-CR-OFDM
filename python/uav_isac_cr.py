#!/usr/bin/env python3
"""
Dynamic Subcarrier Selection for UAV-Based ISAC Using Cognitive Radio
Python reimplementation of the simulation described in the paper.

Pipeline:
  1. Energy-detection spectrum sensing on N=32 OFDM subcarriers
  2. Parameter extraction (SNR, channel energy, interference, altitude) for free subcarriers
  3. Multi-objective ISAC metric  M = alpha*R + (1-alpha)*Q  and Comm/Sensing/ISAC assignment
  4. QPSK + OFDM over Rician block fading with Zero-Forcing equalisation (BER vs SNR, BER vs altitude)
  5. Pd / Pfa of the energy detector vs SNR
  6. Optional ML classification layer (RF, SVM, MLP, GB)

Run:  python uav_isac_cr.py            (all outputs go to ../results/python)
      python uav_isac_cr.py --no-ml    (skip the ML layer)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc

# --------------------------------------------------------------------------- config
CFG = dict(
    N=32,                 # OFDM subcarriers
    NSYM=400,             # OFDM symbols per evaluation
    K0=2.0,               # base Rician K-factor, K(H) = K0 * (1 + H/150)
    SNR_BER=np.arange(0, 21, 2),          # dB
    H_GRID=np.linspace(50, 200, 20),      # m
    NS=64,                # energy detector sensing window (samples)
    MC_TRIALS=2000,       # Monte Carlo trials per SNR for Pd/Pfa
    CAL_SAMPLES=50000,    # H0 calibration trials for the threshold
    PFA_TARGET=0.10,
    ALPHA=0.6,
    SEED=42,
    EPS=1e-6,
    SENSE_SNR_DB=10.0,    # PU signal SNR seen by the sensing stage
    BER_ALT_SNR_DB=10.0,  # SNR used for the altitude sweep
    H_REF=100.0,          # altitude used for the BER-vs-SNR curve (m)
    H_PL_REF=50.0,        # altitude at which path loss is 0 dB (m)
    PL_EXP=2.0,           # path-loss exponent for the altitude sweep (paper does not specify it)
    N_FRAMES=20,          # independent frames averaged per BER point
)

# Ground-truth primary-user occupancy used as the sensing scenario (Table III of the paper, 1-indexed)
PU_TRUE_1IDX = [2, 3, 4, 7, 12, 14, 19, 20, 21, 22, 23, 24, 31]


# --------------------------------------------------------------------------- helpers
def cn(rng, *shape):
    """Unit-variance circularly symmetric complex Gaussian."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def qpsk_mod(bits):
    """Gray-coded QPSK, bits shape (..., 2) -> unit-energy symbols."""
    return ((1 - 2 * bits[..., 0]) + 1j * (1 - 2 * bits[..., 1])) / np.sqrt(2)


def qpsk_demod(sym):
    return np.stack([(sym.real < 0).astype(int), (sym.imag < 0).astype(int)], axis=-1)


def rician_gain(K, size, rng):
    """h = sqrt(K/(K+1)) hLoS + sqrt(1/(2(K+1))) (hr + j hi), hLoS = 1."""
    return np.sqrt(K / (K + 1)) + np.sqrt(1.0 / (2 * (K + 1))) * (
        rng.standard_normal(size) + 1j * rng.standard_normal(size))


def k_factor(H, K0):
    return K0 * (1 + H / 150.0)


def minmax(x):
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else np.zeros_like(x)


# --------------------------------------------------------------------------- 1. spectrum sensing
def calibrate_threshold(rng, cfg):
    """90th percentile of the H0 energy distribution (Monte Carlo)."""
    x = cn(rng, cfg["CAL_SAMPLES"], cfg["NS"])
    T0 = np.mean(np.abs(x) ** 2, axis=1)
    return np.percentile(T0, 100 * (1 - cfg["PFA_TARGET"]))


def energy_stat(rng, snr_db, trials, ns, signal_present):
    noise = cn(rng, trials, ns)
    if signal_present:
        sig = cn(rng, trials, ns) * np.sqrt(10 ** (snr_db / 10))
        x = sig + noise
    else:
        x = noise
    return np.mean(np.abs(x) ** 2, axis=1)


def sense_subcarriers(rng, lam, pu_mask, cfg):
    """One sensing window of NS samples per subcarrier; returns boolean 'declared occupied'."""
    T = np.empty(cfg["N"])
    for n in range(cfg["N"]):
        T[n] = energy_stat(rng, cfg["SENSE_SNR_DB"], 1, cfg["NS"], bool(pu_mask[n]))[0]
    return T > lam


def pd_pfa_curve(rng, lam, snr_grid, cfg):
    pd, pfa = [], []
    for s in snr_grid:
        pd.append(np.mean(energy_stat(rng, s, cfg["MC_TRIALS"], cfg["NS"], True) > lam))
        pfa.append(np.mean(energy_stat(rng, s, cfg["MC_TRIALS"], cfg["NS"], False) > lam))
    return np.array(pd), np.array(pfa)


# --------------------------------------------------------------------------- 2-3. metrics and allocation
def extract_parameters(rng, n_free):
    snr_db = rng.uniform(0, 20, n_free)
    energy = rng.uniform(0.1, 1.0, n_free)
    interf = rng.uniform(0.0, 1.0, n_free)
    alt = rng.uniform(50, 150, n_free)
    return snr_db, energy, interf, alt


def isac_metrics(snr_db, energy, interf, alt, alpha, eps):
    sinr = 10 ** (snr_db / 10) / (1 + interf + eps)
    R = minmax(np.log2(1 + sinr))
    Q = minmax(energy ** 2 / alt)
    M = alpha * R + (1 - alpha) * Q
    return R, Q, M


def assign_functions(M):
    """Sort by descending M: top floor(n/3) -> Comm, next floor(n/3) -> Sensing, rest -> Joint ISAC.
    Returns labels: 0=Comm, 1=Sensing, 2=Joint."""
    n = len(M)
    k = n // 3
    order = np.argsort(-M)
    labels = np.empty(n, dtype=int)
    labels[order[:k]] = 0
    labels[order[k:2 * k]] = 1
    labels[order[2 * k:]] = 2
    return labels, order


# --------------------------------------------------------------------------- 4. OFDM link
def simulate_ber(rng, n_sc, snr_db, K, nsym, n_frames):
    """QPSK over Rician block fading (one gain per OFDM symbol), ZF equalisation. SNR = Es/N0."""
    n0 = 10 ** (-snr_db / 10)
    errs, nbits = 0, 0
    for _ in range(n_frames):
        bits = rng.integers(0, 2, size=(nsym, n_sc, 2))
        x = qpsk_mod(bits)
        h = rician_gain(K, (nsym, 1), rng)
        y = h * x + np.sqrt(n0) * cn(rng, nsym, n_sc)
        xhat = y / h
        errs += np.sum(qpsk_demod(xhat) != bits)
        nbits += bits.size
    return errs / nbits, errs, nbits


def ber_awgn_qpsk(snr_db):
    ebn0 = 10 ** (snr_db / 10) / 2  # Eb/N0 = Es/N0 / 2 for QPSK
    return 0.5 * erfc(np.sqrt(ebn0))


# --------------------------------------------------------------------------- 6. optional ML layer
def run_ml(rng, cfg, lam, n_frames=300):
    """Train classifiers on many simulated frames. NOTE: labels come from the rank of M within a frame
    and M is itself one of the 7 features, so high accuracy partly reflects label leakage."""
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    X, y = [], []
    n_free = cfg["N"] - len(PU_TRUE_1IDX)
    for _ in range(n_frames):
        s, e, i, h = extract_parameters(rng, n_free)
        R, Q, M = isac_metrics(s, e, i, h, cfg["ALPHA"], cfg["EPS"])
        lab, _ = assign_functions(M)
        X.append(np.column_stack([s, e, i, h, R, Q, M]))
        y.append(lab)
    X, y = np.vstack(X), np.concatenate(y)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=cfg["SEED"], stratify=y)
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=cfg["SEED"]),
        "SVM (RBF)": SVC(kernel="rbf"),
        "MLP": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=800, random_state=cfg["SEED"]),
        "Gradient Boosting": GradientBoostingClassifier(random_state=cfg["SEED"]),
    }
    out = {}
    for name, m in models.items():
        m.fit(Xtr_s, ytr)
        out[name] = float(accuracy_score(yte, m.predict(Xte_s)))
    return out, len(X)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ml", action="store_true", help="skip the ML classification layer")
    ap.add_argument("--use-true-pu", action="store_true",
                    help="allocate using the ground-truth PU mask instead of the detector output")
    ap.add_argument("--snr-ebn0", action="store_true",
                    help="interpret the SNR axis as Eb/N0 (adds 3 dB to Es/N0 for QPSK) instead of Es/N0")
    ap.add_argument("--pl-exp", type=float, default=CFG["PL_EXP"], help="path-loss exponent for altitude sweep")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "python"))
    args = ap.parse_args()
    cfg = dict(CFG)
    cfg["PL_EXP"] = args.pl_exp
    off = 10 * np.log10(2) if args.snr_ebn0 else 0.0   # Eb/N0 -> Es/N0 offset for QPSK
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(cfg["SEED"])
    log = {}

    # ---- 1. sensing
    lam = calibrate_threshold(rng, cfg)
    pu_mask = np.zeros(cfg["N"], dtype=bool)
    pu_mask[np.array(PU_TRUE_1IDX) - 1] = True
    detected = sense_subcarriers(rng, lam, pu_mask, cfg)
    occupied = pu_mask if args.use_true_pu else detected
    free_idx = np.where(~occupied)[0]
    n_free = len(free_idx)
    log["threshold_lambda"] = float(lam)
    log["true_PU_count"] = int(pu_mask.sum())
    log["detected_occupied_count"] = int(detected.sum())
    log["missed_PU"] = [int(i + 1) for i in np.where(pu_mask & ~detected)[0]]
    log["false_alarms"] = [int(i + 1) for i in np.where(~pu_mask & detected)[0]]
    log["occupied_used_for_allocation"] = int(occupied.sum())
    log["free_count"] = int(n_free)
    log["free_indices_1idx"] = [int(i + 1) for i in free_idx]

    # ---- 2-3. metrics and allocation
    s, e, i, h = extract_parameters(rng, n_free)
    R, Q, M = isac_metrics(s, e, i, h, cfg["ALPHA"], cfg["EPS"])
    labels, order = assign_functions(M)
    names = ["Communication", "Sensing", "Joint ISAC"]
    for k, nm in enumerate(names):
        log[nm + "_indices_1idx"] = sorted(int(free_idx[j] + 1) for j in np.where(labels == k)[0])
        log[nm + "_count"] = int(np.sum(labels == k))
        log[nm + "_M_range"] = [float(M[labels == k].min()), float(M[labels == k].max())]

    # ---- 4a. BER vs SNR
    K_ref = k_factor(cfg["H_REF"], cfg["K0"])
    ber_snr, tot_err, tot_bits = [], 0, 0
    for sdb in cfg["SNR_BER"]:
        b, er, nb = simulate_ber(rng, n_free, sdb + off, K_ref, cfg["NSYM"], cfg["N_FRAMES"])
        ber_snr.append(b)
    ber_snr = np.array(ber_snr)
    ber_th = ber_awgn_qpsk(cfg["SNR_BER"] + off)  # theory uses Es/N0 internally
    log["BER_vs_SNR"] = {int(a): float(b) for a, b in zip(cfg["SNR_BER"], ber_snr)}
    log["BER_at_12dB"] = float(ber_snr[list(cfg["SNR_BER"]).index(12)])
    log["BER_sweep_K_used"] = float(K_ref)
    log["SNR_axis_is_EbN0"] = bool(args.snr_ebn0)

    # ---- 4b. BER vs altitude (K grows with altitude, SNR falls with path loss)
    ber_alt = []
    for H in cfg["H_GRID"]:
        snr_eff = cfg["BER_ALT_SNR_DB"] - 10 * cfg["PL_EXP"] * np.log10(H / cfg["H_PL_REF"])
        b, _, _ = simulate_ber(rng, n_free, snr_eff + off, k_factor(H, cfg["K0"]), cfg["NSYM"], cfg["N_FRAMES"])
        ber_alt.append(b)
    ber_alt = np.array(ber_alt)
    j = int(np.argmin(ber_alt))
    log["altitude_sweep_path_loss_exponent"] = cfg["PL_EXP"]
    log["optimal_altitude_m"] = float(cfg["H_GRID"][j])
    log["min_BER_vs_altitude"] = float(ber_alt[j])

    # ---- 5. Pd / Pfa
    snr_pd = np.arange(-10, 20.5, 0.5)
    pd, pfa = pd_pfa_curve(rng, lam, snr_pd, cfg)
    log["Pd_Pfa_table"] = {int(sv): [float(pd[np.argmin(abs(snr_pd - sv))]), float(pfa[np.argmin(abs(snr_pd - sv))])]
                           for sv in [-10, -5, 0, 5, 10, 15, 20]}
    log["mean_Pfa"] = float(pfa.mean())
    above = np.where(pd >= 0.9)[0]
    if len(above):
        a = above[0]
        if a > 0:
            frac = (0.9 - pd[a - 1]) / (pd[a] - pd[a - 1])
            log["SNR_for_Pd_0.9_dB"] = float(snr_pd[a - 1] + frac * (snr_pd[a] - snr_pd[a - 1]))
        else:
            log["SNR_for_Pd_0.9_dB"] = float(snr_pd[0])

    # ---- 6. ML
    if not args.no_ml:
        acc, nsamp = run_ml(rng, cfg, lam)
        log["ML_accuracy"] = acc
        log["ML_samples"] = nsamp
        log["ML_note"] = "labels are rank-based on M and M is a feature -> accuracy is inflated by leakage"

    # ---------------------------------------------------------------- figures
    colors = ["tab:green", "tab:orange", "tab:blue"]
    # Fig 2: allocation
    fig, ax = plt.subplots(figsize=(10, 2.6))
    for n in range(cfg["N"]):
        if occupied[n]:
            ax.bar(n + 1, 1, color="lightgray", edgecolor="k")
        else:
            lab = labels[np.where(free_idx == n)[0][0]]
            ax.bar(n + 1, 1, color=colors[lab], edgecolor="k")
    ax.set_xlabel("Subcarrier index"); ax.set_yticks([]); ax.set_xlim(0.4, cfg["N"] + 0.6)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="lightgray", ec="k")] +
              [plt.Rectangle((0, 0), 1, 1, color=c, ec="k") for c in colors],
              labels=["PU-occupied"] + names, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.35), fontsize=8)
    ax.set_title("Subcarrier allocation", y=1.25, fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig2_allocation.png"), dpi=200); plt.close(fig)

    # Fig 3: metric ranking
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(range(n_free), M[order], color=[colors[labels[o]] for o in order], edgecolor="k")
    ax.set_xticks(range(n_free)); ax.set_xticklabels([f"SC{free_idx[o] + 1}" for o in order], rotation=90, fontsize=7)
    ax.set_ylabel("ISAC metric $M_n$")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, ec="k") for c in colors], labels=names, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig3_isac_metric.png"), dpi=200); plt.close(fig)

    # Fig 4: BER vs SNR
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.semilogy(cfg["SNR_BER"], np.maximum(ber_snr, 1e-7), "o-", label="Sim. (Rician+ZF)")
    ax.semilogy(cfg["SNR_BER"], ber_th, "s--", label="Theory (AWGN)")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("BER"); ax.grid(True, which="both", alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig4_ber_vs_snr.png"), dpi=200); plt.close(fig)

    # Fig 5: BER vs altitude
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(cfg["H_GRID"], ber_alt, "o-")
    ax.axvline(cfg["H_GRID"][j], color="r", ls="--", label=f"min at {cfg['H_GRID'][j]:.1f} m")
    ax.set_xlabel("UAV altitude (m)"); ax.set_ylabel("BER"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig5_ber_vs_altitude.png"), dpi=200); plt.close(fig)

    # Fig 6: Pd / Pfa
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(snr_pd, pd, label="Pd"); ax.plot(snr_pd, pfa, label="Pfa")
    ax.axhline(cfg["PFA_TARGET"], color="gray", ls=":", label="Target Pfa = 0.10")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Probability"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig6_pd_pfa.png"), dpi=200); plt.close(fig)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(log, f, indent=2)

    # ---------------------------------------------------------------- console summary
    print(f"Threshold lambda          : {lam:.4f}")
    print(f"True PU / detected / free : {log['true_PU_count']} / {log['detected_occupied_count']} / {n_free}"
          f"   (missed {log['missed_PU']}, false alarms {log['false_alarms']})")
    for nm in names:
        print(f"{nm:14s} {log[nm + '_count']} SC  {log[nm + '_indices_1idx']}  M in "
              f"[{log[nm + '_M_range'][0]:.2f}, {log[nm + '_M_range'][1]:.2f}]")
    print(f"BER @ 12 dB (K={K_ref:.2f})  : {log['BER_at_12dB']:.2e}")
    print(f"Altitude sweep (PL exp {cfg['PL_EXP']}): min BER {log['min_BER_vs_altitude']:.2e} at "
          f"{log['optimal_altitude_m']:.1f} m")
    print(f"Pd/Pfa @10 dB             : {log['Pd_Pfa_table'][10]}   mean Pfa = {log['mean_Pfa']:.4f}")
    print(f"SNR for Pd = 0.9          : {log.get('SNR_for_Pd_0.9_dB', float('nan')):.2f} dB")
    if "ML_accuracy" in log:
        print("ML accuracy               :", {k: round(v, 3) for k, v in log["ML_accuracy"].items()})
    print(f"Outputs written to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
