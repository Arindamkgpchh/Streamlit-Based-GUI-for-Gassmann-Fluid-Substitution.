# app.py
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="Gassmann Fluid Substitution — Paper-Exact")

# -----------------------------
# Helper: convert scalars or arrays to numpy arrays
# -----------------------------
def asarray(x):
    if np.isscalar(x):
        return np.array([x], dtype=float)
    return np.asarray(x, dtype=float)

# -----------------------------
# Exact brine (water) calculations from Batzle & Wang as used in the paper
# (table of coefficients and formulas in the appendix)
# Input: T (°C), P (MPa), S (weight fraction)
# Output: v_brine (m/s), rho_brine (g/cc), k_brine (GPa)
# -----------------------------
def brine_properties(T, P, S):
    # T, P, S may be arrays; operate elementwise
    T = asarray(T)
    P = asarray(P)
    S = asarray(S)

    # Table 2 coefficients (w_ij)
    w = np.zeros((6,5))  # use index 1..5 in MATLAB style
    # fill as in appendix (we place at [i,j] corresponding to MATLAB's w(i,j))
    w[1,1] = 1402.85;      w[1,3] = 3.437e-3
    w[2,1] = 4.871;        w[2,3] = 1.739e-4
    w[3,1] = -0.04783;     w[3,3] = -2.135e-6
    w[4,1] = 1.487e-4;     w[4,3] = -1.455e-8
    w[5,1] = -2.197e-7;    w[5,3] = 5.23e-11

    w[1,2] = 1.524;        w[1,4] = -1.197e-5
    w[2,2] = -0.0111;      w[2,4] = -1.628e-6
    w[3,2] = 2.747e-4;     w[3,4] = 1.237e-8
    w[4,2] = -6.503e-7;    w[4,4] = 1.327e-10
    w[5,2] = 7.987e-10;    w[5,4] = -4.614e-13

    # Compute v_water (m/s) via double sum over i=1..5 j=1..4 of w(i,j) * T^(i-1) * P^(j-1)
    # We'll compute for each element using broadcasting
    # build powers
    i_idx = np.arange(1,6)  # 1..5
    j_idx = np.arange(1,5)  # 1..4
    # precompute T^(i-1) and P^(j-1)
    Ti = np.vstack([T**(k) for k in range(0,5)])  # 5 x n
    Pj = np.vstack([P**(k) for k in range(0,4)])  # 4 x n
    # compute sum: for each sample, sum_{i=1..5,j=1..4} w[i,j]*T^{i-1}*P^{j-1}
    # build w submatrix 1..5,1..4
    w_sub = w[1:6,1:5]  # shape 5 x 4
    # compute per sample: (w_sub * (Ti[:,sample] outer Pj[:,sample])).sum()
    n = T.size
    sum_vals = np.zeros(n)
    for s in range(n):
        mat = np.outer(Ti[:,s], Pj[:,s])  # 5 x 4
        sum_vals[s] = np.sum(w_sub * mat)
    v_water = sum_vals  # m/s

    # other empirical v1 used in paper to compute brine v
    # v1 = 1170 - 9.6*T + 0.055*T^2 - 8.5e-5*T^3 + 2.6*P - 0.0029*T*P - 0.0476*P^2
    v1 = 1170.0 - 9.6*T + 0.055*(T**2) - 8.5e-5*(T**3) + 2.6*P - 0.0029*T*P - 0.0476*(P**2)

    # v_brine = v_water + S*v1 + S^1.5*(780 - 10*P + 0.16*P^2) - 1820*S^2
    v_brine = v_water + S * v1 + (S**1.5) * (780.0 - 10.0*P + 0.16*(P**2)) - 1820.0*(S**2)

    # density of water (rho_water) using equation in appendix
    # r1 = 489*P - 2*T*P + 0.016*T^2*P - 1.3e-5*T^3*P - 0.333*P^2 - 0.002*T*P^2
    r1 = 489.0*P - 2.0*T*P + 0.016*(T**2)*P - 1.3e-5*(T**3)*P - 0.333*(P**2) - 0.002*T*(P**2)
    rho_water = 1.0 + 1e-6 * (-80.0*T - 3.3*(T**2) + 0.00175*(T**3) + r1)

    # r2 used in rho_brine
    # r2 = 300*P - 2400*P*S + T*(80 + 3*T - 3300*S - 13*P + 47*P*S)
    r2 = 300.0*P - 2400.0*P*S + T*(80.0 + 3.0*T - 3300.0*S - 13.0*P + 47.0*P*S)
    rho_brine = rho_water + 0.668*S + 0.44*(S**2) + 1e-6 * S * r2  # gm/cc

    # k_brine (GPa) = rho_brine * v_brine^2 * 1e-6
    k_brine = rho_brine * (v_brine**2) * 1e-6

    # return arrays; if input was scalar return scalars
    if rho_brine.size == 1:
        return float(v_brine[0]), float(rho_brine[0]), float(k_brine[0])
    return v_brine, rho_brine, k_brine

# -----------------------------
# Exact oil properties (oil may contain dissolved gas per GOR)
# Implemented exactly from the MATLAB appendix in the paper
# Inputs: rho_o_ref (API -> paper's rho_o conversion done by caller), GOR (L/L), rho_g, T (°C), P (MPa)
# Outputs: rho_oil (g/cc), v_oil (m/s), k_oil (GPa)
# -----------------------------
def oil_properties(rho_o_ref_gcc, GOR, rho_g, T, P):
    # rho_o_ref_gcc is the reference oil density at 15.6°C and atm in g/cc (paper calls it rho_o variable after conversion)
    # In the MATLAB code the variable rho_o stores density in g/cc (converted from API earlier).
    # We'll follow paper's algebra exactly.
    T = asarray(T)
    P = asarray(P)
    # B0 = 0.972 + 0.00038*(2.495*GOR*sqrt(rho_g/rho_o) + T + 17.8)^1.175
    # In MATLAB they use rho_o in denominator inside sqrt; using caller rho_o_ref_gcc
    # careful: rho_o in their code is already converted from API using 141.5/(API+131.5)
    rho_o = asarray(rho_o_ref_gcc)
    # create arrays same shape
    if rho_o.size == 1 and T.size > 1:
        rho_o = np.full_like(T, rho_o.item())
    arg = 2.495 * GOR * np.sqrt(rho_g / rho_o) + T + 17.8
    B0 = 0.972 + 0.00038 * (arg ** 1.175)
    # rho_ps = rho_o / ((1 + 0.001*GOR) * B0)
    rho_ps = rho_o / ((1.0 + 0.001 * GOR) * B0)
    # rho_s = (rho_o + 0.0012*GOR*rho_g) / B0
    rho_s = (rho_o + 0.0012 * GOR * rho_g) / B0
    # r1 = rho_s + (0.00277*P - 1.71e-7*P^3)*(rho_s - 1.15)^2 + 3.49e-4 * P
    r1 = rho_s + (0.00277 * P - 1.71e-7 * (P**3)) * ((rho_s - 1.15)**2) + 3.49e-4 * P
    # rho_hyc (rho_hyc) = r1 / (0.972 + 3.81e-4*(T + 17.78)^1.175)
    denom = 0.972 + 3.81e-4 * ((T + 17.78) ** 1.175)
    rho_hyc = r1 / denom
    # v = 2096*sqrt(rho_ps/(2.6 - rho_ps)) - 3.7*T + 4.64*P + 0.0115*(sqrt(18.33/rho_ps - 16.97) - 1)*T*P
    v = 2096.0 * np.sqrt(rho_ps / (2.6 - rho_ps)) - 3.7 * T + 4.64 * P + 0.0115 * (np.sqrt(18.33 / rho_ps - 16.97) - 1.0) * T * P
    # k_hyc = rho_hyc * v^2 * 1e-6 (GPa)
    k_hyc = rho_hyc * (v**2) * 1e-6
    if rho_hyc.size == 1:
        return float(rho_hyc[0]), float(v[0]), float(k_hyc[0])
    return rho_hyc, v, k_hyc

# -----------------------------
# Exact gas properties from appendix (Batzle & Wang style)
# Inputs: rho_g (gas specific gravity), T (°C), P (MPa)
# Outputs: rho_gas (g/cc), k_gas (GPa)
# -----------------------------
def gas_properties(rho_g, T, P):
    # Follows MATLAB code in appendix
    T = asarray(T)
    P = asarray(P)
    R = 8.314
    Ta = T + 273.15
    Ppr = P / (4.892 - 0.4048 * rho_g)
    Tpr = Ta / (94.72 + 170.75 * rho_g)
    E1 = np.exp(- (Ppr ** 1.2) / Tpr * (0.45 + 8.0 * (0.56 - 1.0 / Tpr) ** 2))
    E = 0.109 * (3.85 - Tpr) ** 2 * E1
    Z1 = 0.03 + 0.00527 * (3.5 - Tpr) ** 3
    Z = Z1 * Ppr + 0.642 * Tpr - 0.007 * (Tpr ** 4) - 0.52 + E
    # rho_hyc = 28.8 * rho_g * P / (Z * R * Ta)
    rho_hyc = 28.8 * rho_g * P / (Z * R * Ta)  # g/cc
    # dz_dp = Z1 + 0.109*(3.85-Tpr)^2*E1*(-1.2*Ppr^0.2/Tpr*(0.45+8*(0.56-1/Tpr)^2))
    dz_dp = Z1 + 0.109 * (3.85 - Tpr) ** 2 * E1 * (
        -1.2 * (Ppr ** 0.2) / Tpr * (0.45 + 8.0 * (0.56 - 1.0 / Tpr) ** 2)
    )
    yo = 0.85 + 5.6 / (Ppr + 2.0) + 27.1 / (Ppr + 3.5) ** 2 - 8.7 * np.exp(-0.65 * (Ppr + 1.0))
    # k_hyc = P * yo / 1000 * 1.0 / (1 - Ppr/Z * dz_dp)  (GPa)  ; P in MPa, paper divides by 1000 somewhere to get GPa
    # In MATLAB they used k_hyc = P*yo/1000*1.0/(1-Ppr/Z*dz_dp)
    denom = (1.0 - (Ppr / Z) * dz_dp)
    # protect denom
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    k_hyc = (P * yo / 1000.0) * (1.0 / denom)
    if rho_hyc.size == 1:
        return float(rho_hyc[0]), float(k_hyc[0])
    return rho_hyc, k_hyc

# -----------------------------
# Full Gassmann pipeline ported exactly from the MATLAB appendix
# Inputs:
# - phi, vsh, vp (ft/s), vs (ft/s), rho (g/cc)
# - rho_o_api (°API), GOR (L/L), rho_g (gas gravity), T (°C), P (psi), S (ppm)
# - isw (initial Sw fraction), tsw (target Sw fraction), ifluid (1 oil, 2 gas), fluid (1 brine,2 oil,3 gas)
# Returns: vp_after (ft/s), vs_after (ft/s), rho_sat_after (g/cc)
# -----------------------------
def compute_gassmann_paper(
    phi, vsh, vp, vs, rho,
    rho_o_api, GOR, rho_g,
    T, P_psi, S_ppm, isw, tsw, ifluid, fluid
):
    # Convert to arrays
    phi = asarray(phi)
    vsh = asarray(vsh)
    vp = asarray(vp)
    vs = asarray(vs)
    rho = asarray(rho)

    # constants per paper
    k_clay = 20.9
    k_qtz = 36.6
    rho_clay = 2.58
    rho_qtz = 2.65
    div_mill = 1.0e-6
    fs2kms = 0.000305  # ft/s to km/s
    kms2fs = 3280.84   # km/s to ft/s

    # conversions
    v_clay = vsh * 0.70
    v_qtz = 1.0 - v_clay
    ish = 1.0 - isw
    tsh = 1.0 - tsw
    # convert oil gravity API to density in g/cc as per paper: rho_o = 141.5 / (API + 131.5)
    rho_o = 141.5 / (rho_o_api + 131.5)
    # pressure: psi -> MPa
    P = P_psi * 6.894757e-3
    # salinity: ppm -> weight fraction (paper uses div_mill)
    S = S_ppm * div_mill
    # velocities: ft/s -> km/s
    vp_kms = vp * fs2kms
    vs_kms = vs * fs2kms

    # Step 1: matrix (VRH)
    k_voigt = v_clay * k_clay + v_qtz * k_qtz
    k_reuss = 1.0 / (v_clay / k_clay + v_qtz / k_qtz)
    k_matrix = 0.5 * (k_voigt + k_reuss)
    rho_matrix = v_clay * rho_clay + v_qtz * rho_qtz

    # Step 2: brine properties using brine_properties (paper exact)
    v_brine_m_s, rho_brine, k_brine = brine_properties(T, P, S)

    # Step 3: initial hydrocarbon properties
    if ifluid == 1:  # Oil initial (oil may contain dissolved gas as formula does)
        rho_hyc_init, v_hyc_init, k_hyc_init = oil_properties(rho_o, GOR, rho_g, T, P)
    else:  # Gas initial
        rho_hyc_init, k_hyc_init = gas_properties(rho_g, T, P)
        # gas_properties returns rho, k; velocity not used directly for gas
        v_hyc_init = None

    # Step 4: initial fluid mix (Wood inverse average for bulk modulus, arithmetic avg density)
    # k_fl_init = 1.0 / (isw / k_brine + ish / k_hyc_init)
    # protect division by zero if any k_hyc_init == 0
    k_fl_init = 1.0 / np.where((isw / k_brine + ish / k_hyc_init) == 0,
                               1e-12,
                               (isw / k_brine + ish / k_hyc_init))
    rho_fl_init = isw * rho_brine + ish * rho_hyc_init

    # Step 5: in-situ moduli from logs (k_sat, mu)
    # in MATLAB they had an option to recompute rho from porosity; here assume provided rho is correct.
    k_sat = rho * (vp_kms ** 2 - (4.0 / 3.0) * vs_kms ** 2)
    mu = rho * (vs_kms ** 2)

    # Step 6: frame modulus via rearranged Gassmann (paper eq 36)
    # k1 = k_sat * (phi * k_matrix / k_fl_init + 1 - phi) - k_matrix
    # k2 = phi * k_matrix / k_fl_init + k_sat / k_matrix - 1 - phi
    k1 = k_sat * (phi * k_matrix / k_fl_init + 1.0 - phi) - k_matrix
    k2 = phi * k_matrix / k_fl_init + k_sat / k_matrix - 1.0 - phi
    # avoid div by zero
    k_frame = np.where(np.abs(k2) < 1e-12, np.nan, k1 / k2)

    # Step 7: desired hydrocarbon properties (depending on 'fluid' target)
    if fluid == 1:  # Brine target
        rho_hyc_tar = rho_brine
        k_hyc_tar = k_brine
    elif fluid == 2:  # Oil target
        rho_hyc_tar, v_tmp, k_hyc_tar = oil_properties(rho_o, GOR, rho_g, T, P)
    else:  # Gas target
        rho_hyc_tar, k_hyc_tar = gas_properties(rho_g, T, P)

    # Step 8: target fluid mix (Wood + arithmetic average)
    k_fl_tar = 1.0 / np.where((tsw / k_brine + tsh / k_hyc_tar) == 0,
                              1e-12,
                              (tsw / k_brine + tsh / k_hyc_tar))
    rho_fl_tar = tsw * rho_brine + tsh * rho_hyc_tar
    rho_sat_after = phi * rho_fl_tar + (1.0 - phi) * rho_matrix

    # Step 9: Gassmann to compute saturated bulk modulus after substitution
    # denom = phi / k_fl_tar + (1-phi) / k_matrix - k_frame / (k_matrix**2)
    denom = phi / k_fl_tar + (1.0 - phi) / k_matrix - k_frame / (k_matrix ** 2)
    # protect denom
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    k_sat_after = k_frame + ((1.0 - k_frame / k_matrix) ** 2) / denom

    # Step 10: velocities after substitution (convert km/s -> ft/s)
    vp_after = np.sqrt((k_sat_after + (4.0 / 3.0) * mu) / rho_sat_after) * kms2fs
    vs_after = np.sqrt(mu / rho_sat_after) * kms2fs

    # return scalars or arrays consistent with inputs
    if vp_after.size == 1:
        return float(vp_after[0]), float(vs_after[0]), float(rho_sat_after[0])
    return vp_after, vs_after, rho_sat_after

# -----------------------------
# Derived attributes (unchanged from your original)
# -----------------------------
def compute_derived(df, vp_col="vp", vs_col="vs", rho_col="rho", prefix=""):
    df = df.copy()
    df[prefix + "AI"] = df[rho_col] * df[vp_col]
    df[prefix + "VpVs"] = df[vp_col] / df[vs_col]
    r = df[prefix + "VpVs"]
    df[prefix + "Poisson"] = 0.5 * ((r ** 2 - 2) / (r ** 2 - 1))
    df[prefix + "Brittleness"] = (df[vp_col] - df[vs_col]) / (df[vp_col] + df[vs_col])
    return df

# -----------------------------
# Plots (same as your original)
# -----------------------------
def depth_logs(df, depth="depth"):
    fig, axes = plt.subplots(1, 3, figsize=(11, 8), sharey=True)
    axes[0].plot(df["vp"], df[depth], label="Vp before")
    axes[0].plot(df["vp_after"], df[depth], '--', label="Vp after")
    axes[0].set_xlabel("Vp (ft/s)"); axes[0].invert_yaxis(); axes[0].grid(True); axes[0].legend()

    axes[1].plot(df["vs"], df[depth], label="Vs before")
    axes[1].plot(df["vs_after"], df[depth], '--', label="Vs after")
    axes[1].set_xlabel("Vs (ft/s)"); axes[1].grid(True); axes[1].legend()

    axes[2].plot(df["rho"], df[depth], label="ρ before")
    axes[2].plot(df["rho_after"], df[depth], '--', label="ρ after")
    axes[2].set_xlabel("ρ (g/cc)"); axes[2].grid(True); axes[2].legend()

    fig.suptitle("Depth logs before/after")
    fig.tight_layout()
    return fig

def crossplot(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["rho"], y=df["vp"], mode="markers", name="Before",
        marker=dict(size=6, color=df["depth"], colorscale="Viridis", showscale=True)
    ))
    fig.add_trace(go.Scatter(
        x=df["rho_after"], y=df["vp_after"], mode="markers", name="After",
        marker=dict(symbol="diamond", size=6, color=df["depth"], colorscale="Plasma", showscale=False)
    ))
    fig.update_layout(xaxis_title="ρ (g/cc)", yaxis_title="Vp (ft/s)", title="Crossplot Vp–ρ")
    return fig

def crossplot_ai_velocity(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["vp"], y=df["AI"], mode="markers", name="Before",
        marker=dict(size=6, color=df["depth"], colorscale="Viridis", showscale=True),
        hovertemplate="Depth: %{marker.color}<br>Vp: %{x:.0f}<br>AI: %{y:.0f}<extra></extra>"
    ))
    fig.add_trace(go.Scatter(
        x=df["vp_after"], y=df["after_AI"], mode="markers", name="After",
        marker=dict(symbol="diamond", size=6, color=df["depth"], colorscale="Plasma", showscale=False),
        hovertemplate="Depth: %{marker.color}<br>Vp_after: %{x:.0f}<br>AI_after: %{y:.0f}<extra></extra>"
    ))
    fig.update_layout(xaxis_title="Vp (ft/s)", yaxis_title="AI (ρ·Vp)", title="Crossplot AI vs Vp")
    return fig


def crossplot_ai_vs_vs(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["vs"], y=df["AI"], mode="markers", name="Before",
        marker=dict(size=6, color=df["depth"], colorscale="Viridis", showscale=True),
        hovertemplate="Depth: %{marker.color}<br>Vs: %{x:.0f}<br>AI: %{y:.0f}<extra></extra>"
    ))
    fig.add_trace(go.Scatter(
        x=df["vs_after"], y=df["after_AI"], mode="markers", name="After",
        marker=dict(symbol="diamond", size=6, color=df["depth"], colorscale="Plasma", showscale=False),
        hovertemplate="Depth: %{marker.color}<br>Vs_after: %{x:.0f}<br>AI_after: %{y:.0f}<extra></extra>"
    ))
    fig.update_layout(xaxis_title="Vs (ft/s)", yaxis_title="AI (ρ·Vp)", title="Crossplot AI vs Vs")
    return fig


def crossplot_ai_vs_vpvs(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["VpVs"], y=df["AI"], mode="markers", name="Before",
        marker=dict(size=6, color=df["depth"], colorscale="Viridis", showscale=True),
        hovertemplate="Depth: %{marker.color}<br>Vp/Vs: %{x:.2f}<br>AI: %{y:.0f}<extra></extra>"
    ))
    fig.add_trace(go.Scatter(
        x=df["after_VpVs"], y=df["after_AI"], mode="markers", name="After",
        marker=dict(symbol="diamond", size=6, color=df["depth"], colorscale="Plasma", showscale=False),
        hovertemplate="Depth: %{marker.color}<br>Vp/Vs_after: %{x:.2f}<br>AI_after: %{y:.0f}<extra></extra>"
    ))
    fig.update_layout(xaxis_title="Vp/Vs", yaxis_title="AI (ρ·Vp)", title="Crossplot AI vs Vp/Vs")
    return fig


def difference_plot(df, depth="depth"):
    dVp = df["vp_after"] - df["vp"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    ax[0].plot(dVp, df[depth]); ax[0].invert_yaxis()
    ax[0].set_xlabel("ΔVp (ft/s)"); ax[0].set_ylabel("Depth")
    ax[1].hist(dVp, bins=30); ax[1].set_xlabel("ΔVp"); ax[1].set_title("Histogram")
    fig.suptitle("Differences (after–before)")
    return fig

# -----------------------------
# Streamlit App UI (inputs + CSV)
# -----------------------------
st.title("📚 Gassmann Fluid Substitution (Kumar 2006)")

# Sidebar single-point
st.sidebar.header("Single-point inputs (paper units)")
vp_sp = st.sidebar.number_input("Vp (ft/s)", 1000.0, 30000.0, 11000.0, step=100.0)
vs_sp = st.sidebar.number_input("Vs (ft/s)", 500.0, 20000.0, 6500.0, step=50.0)
rho_sp = st.sidebar.number_input("ρ (g/cc)", 1.0, 3.0, 2.2, step=0.01)
phi_sp = st.sidebar.slider("Porosity", 0.00, 0.50, 0.20, 0.01)
vsh_sp = st.sidebar.slider("Vsh", 0.0, 0.6, 0.20, 0.01)
rho_o_api = st.sidebar.number_input("Oil gravity (°API)", 0.1, 100.0, 42.0)
GOR = st.sidebar.number_input("GOR (L/L)", 0.0, 10000.0, 160.0)
rho_g = st.sidebar.number_input("Gas gravity (relative to air)", 0.01, 5.0, 0.9)
T = st.sidebar.number_input("Temperature (°C)", -10.0, 300.0, 150.0)
P_psi = st.sidebar.number_input("Pressure (psi)", 0.0, 20000.0, 3200.0)
S_ppm = st.sidebar.number_input("Salinity (ppm)", 0.0, 100000.0, 3800.0)
isw = st.sidebar.slider("Initial Sw", 0.0, 1.0, 0.40, 0.01)
tsw = st.sidebar.slider("Target Sw", 0.0, 1.0, 1.0, 0.01)
ifluid = st.sidebar.radio("Initial hydrocarbon", [1, 2], format_func=lambda x: "Oil" if x == 1 else "Gas")
fluid = st.sidebar.radio("Target fluid", [1, 2, 3], format_func=lambda x: ["Brine","Oil","Gas"][x-1])

if st.sidebar.button("Run single point (paper exact)"):
    # run using paper-exact function
    vp_a, vs_a, rho_a = compute_gassmann_paper(
        phi_sp, vsh_sp, vp_sp, vs_sp, rho_sp,
        rho_o_api, GOR, rho_g, T, P_psi, S_ppm, isw, tsw, ifluid, fluid
    )
    st.subheader("Single-point results (paper exact)")
    st.write(f"**Vp:** {vp_sp:.1f} → {vp_a:.1f} ft/s")
    st.write(f"**Vs:** {vs_sp:.1f} → {vs_a:.1f} ft/s")
    st.write(f"**ρ:** {rho_sp:.4f} → {rho_a:.4f} g/cc")

# CSV upload

# ==========================================================
# 📂 CSV Upload Section — paper-exact + recomputation button
# ==========================================================
st.sidebar.header("CSV input (must include: depth,vp,vs,rho,phi,vsh)")
uploaded = st.sidebar.file_uploader("Upload well log CSV", type=["csv"])
run_csv = st.sidebar.button("Run for uploaded data (update with new parameters)")

if uploaded and run_csv:
    df = pd.read_csv(uploaded)
    required = {"depth", "vp", "vs", "rho", "phi", "vsh"}
    if not required.issubset(df.columns):
        st.error(f"CSV missing required columns: {required}")
    else:
        vp_a, vs_a, rho_a = compute_gassmann_paper(
            df["phi"], df["vsh"], df["vp"], df["vs"], df["rho"],
            rho_o_api, GOR, rho_g, T, P_psi, S_ppm, isw, tsw, ifluid, fluid
        )
        df["vp_after"], df["vs_after"], df["rho_after"] = vp_a, vs_a, rho_a

        # Derived attributes
        df = compute_derived(df, "vp", "vs", "rho")
        df = compute_derived(df, "vp_after", "vs_after", "rho_after", prefix="after_")

        # Depth profiles
        st.subheader("Depth profiles")
        st.pyplot(depth_logs(df))

        # Crossplots
        st.subheader("Crossplot Vp vs ρ")
        st.plotly_chart(crossplot(df), use_container_width=True)

        st.subheader("Crossplot AI vs Vp")
        st.plotly_chart(crossplot_ai_velocity(df), use_container_width=True)

        st.subheader("Crossplot AI vs Vs")
        st.plotly_chart(crossplot_ai_vs_vs(df), use_container_width=True)

        st.subheader("Crossplot AI vs Vp/Vs")
        st.plotly_chart(crossplot_ai_vs_vpvs(df), use_container_width=True)

        # Differences
        st.subheader("Differences")
        st.pyplot(difference_plot(df))

        # Preview + download
        st.subheader("Preview of results")
        st.dataframe(df.head())

        csv_out = df.to_csv(index=False)
        st.download_button(
            "Download results CSV",
            csv_out,
            "gassmann_results_paper_exact.csv",
            "text/csv"
        )

