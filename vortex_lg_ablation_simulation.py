import numpy as np
import matplotlib

# Backend non interactif pour exécution serveur / CI
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.ndimage import zoom, gaussian_filter

# ============================================================
# 1) PARAMÈTRES GÉNÉRAUX
# ============================================================
EPS = 1e-15

# Surface à ablater
Lx_um = 600.0
Ly_um = 600.0

# ------------------------------------------------------------
# PROFIL LASER : LG vortex (p=0, l>=1)
# ------------------------------------------------------------
w0_um = 30.0
l = 2

beam_diameter_um = 2.0 * w0_um
w0_m = w0_um * 1e-6

# Rayon de pic du mode LG_{0,l}: r_peak = w0 * sqrt(l/2)
r_peak_um = w0_um * np.sqrt(max(l, 1) / 2.0)

# Anneau utile pour diagnostics thermiques
r_in_um = 0.70 * r_peak_um
r_out_um = 1.30 * r_peak_um
r_mean_um = 0.5 * (r_in_um + r_out_um)
r_in_m = r_in_um * 1e-6
r_out_m = r_out_um * 1e-6

# ------------------------------------------------------------
# SCAN
# ------------------------------------------------------------
S = 0.8
v_um_s = 64e6
f = 800e3

delta_t = 1.0 / f
Delta_x_um = v_um_s / f
dH_um = 80.0

N_pulses_user = 49
x0_um = 50.0
y0_um = 50.0

# ------------------------------------------------------------
# ABLATION
# ------------------------------------------------------------
F0 = 0.37
Fth_1 = 0.055
delta_1 = 18e-3
eta_res = 0.40

# ------------------------------------------------------------
# THERMIQUE
# ------------------------------------------------------------
rho = 7920.0
c = 520.0
kappa = 5e-6
T_offset = 250.0
T_th = 607.0

# ------------------------------------------------------------
# OPTIQUE / FRESNEL
# ------------------------------------------------------------
n_complex = 0.9 + 2.25j
pol_weight_s = 0.5
Nmax_incub = 15

# ============================================================
# 2) CONVERSIONS + ÉNERGIE
# ============================================================
F_m2 = F0 * 1e4  # J/cm² -> J/m²

r_test = np.linspace(0.0, 3.0 * w0_m, 500)
dr = r_test[1] - r_test[0]
P_test = ((r_test**2 / w0_m**2) ** l) * np.exp(-2.0 * r_test**2 / w0_m**2)

# Énergie normalisée par intégrale cylindrique
E_norm = 2.0 * np.pi * np.sum(P_test * r_test * dr)
E_p = F_m2 * E_norm
E_res = eta_res * E_p

# ============================================================
# 3) ZONE UTILE DE BALAYAGE
# ============================================================
x_min_scan = x0_um
x_max_scan = Lx_um - r_out_um
y_min_scan = y0_um
y_max_scan = Ly_um - r_out_um

n_impulses_per_line = int(np.floor((x_max_scan - x_min_scan) / max(Delta_x_um, EPS))) + 1
n_lines = int(np.floor((y_max_scan - y_min_scan) / max(dH_um, EPS))) + 1
N_pulses_max = max(0, n_impulses_per_line * n_lines)

if N_pulses_user > N_pulses_max:
    print(f"⚠️ N_pulses demandé = {N_pulses_user}, max possible = {N_pulses_max}.")
    N_pulses = N_pulses_max
else:
    N_pulses = N_pulses_user

t_max = N_pulses * delta_t
N_eff = beam_diameter_um / max(Delta_x_um, EPS)

# ============================================================
# 4) INCUBATION
# ============================================================
def clampN(N, Nmax=Nmax_incub):
    return np.minimum(N, Nmax)


def A_of_N(N_eff_):
    Nn = np.maximum(clampN(N_eff_), 1.0)
    return Fth_1 * (Nn ** (S - 1.0))


def B_of_N(N_eff_):
    Nn = np.maximum(clampN(N_eff_), 1.0)
    return delta_1 * (Nn ** (S - 1.0))


# ============================================================
# 5) ANGLE DE SURFACE + FRESNEL
# ============================================================
def incidence_theta_from_surface(Z_um, dx_um, dy_um):
    dZ_dy, dZ_dx = np.gradient(Z_um, dy_um, dx_um)
    slope = np.sqrt(dZ_dx**2 + dZ_dy**2)
    theta = np.arctan(slope)
    return np.clip(theta, 0.0, np.pi / 2.0)


def fresnel_R(theta, n_complex_, pol_weight_s=0.5):
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    root = np.sqrt(n_complex_**2 - sin_t**2)

    rs = (cos_t - root) / (cos_t + root + EPS)
    rp = (n_complex_**2 * cos_t - root) / (n_complex_**2 * cos_t + root + EPS)

    Rs = np.abs(rs) ** 2
    Rp = np.abs(rp) ** 2
    R = pol_weight_s * Rs + (1.0 - pol_weight_s) * Rp
    return np.clip(R.real, 0.0, 1.0)


# ============================================================
# 6) PROFIL VORTEX LG
# ============================================================
def P_static_LG(r_um, w0_um, l):
    """
    Profil spatial LG utilisé pour l'ablation:
    - normalisé à 1 au pic annulaire (et non pas somme=1 sur la grille).
    Cela évite de diluer la fluence locale quand la grille est grande.
    """
    r = np.maximum(r_um, EPS)
    base = ((r**2 / w0_um**2) ** l) * np.exp(-2.0 * r**2 / w0_um**2)

    r_peak = w0_um * np.sqrt(max(l, 1) / 2.0)
    base_peak = ((r_peak**2 / w0_um**2) ** l) * np.exp(-2.0 * r_peak**2 / w0_um**2)

    return base / max(base_peak, EPS)


def P_norm_thermal_LG(r_m, w0_m, l, teff_s):
    """
    Densité énergétique radiale normalisée (intégrale 2D = 1) pour LG_{0,l}.
    """
    teff_s = np.maximum(teff_s, EPS)
    w_eff = np.sqrt(w0_m**2 + 8.0 * kappa * teff_s)

    r = np.maximum(r_m, EPS)
    x = 2.0 * r**2 / np.maximum(w_eff**2, EPS)
    coeff = 2.0 / (np.pi * np.maximum(w_eff**2, EPS) * np.math.factorial(int(max(l, 0))))
    return coeff * (x**l) * np.exp(-x)


# ============================================================
# 7) GRILLE SPATIALE
# ============================================================
nx, ny = 500, 500
x_um = np.linspace(0.0, Lx_um, nx)
y_um = np.linspace(0.0, Ly_um, ny)
X_um, Y_um = np.meshgrid(x_um, y_um)

X_m = X_um * 1e-6
Y_m = Y_um * 1e-6

dx_um = x_um[1] - x_um[0]
dy_um = y_um[1] - y_um[0]
extent_grid = [x_um.min(), x_um.max(), y_um.min(), y_um.max()]

# ============================================================
# 8) IMPULSIONS + BALAYAGE SERPENTIN + ABLATION
# ============================================================
Z = np.zeros((ny, nx), dtype=float)
N = np.zeros((ny, nx), dtype=float)
impulse_positions = []
impulse_idx = 0

for j in range(n_lines):
    yj_um = y_min_scan + j * dH_um
    if yj_um > y_max_scan + EPS:
        break

    if j % 2 == 0:
        x_positions = [x_min_scan + i * Delta_x_um for i in range(n_impulses_per_line)]
    else:
        x_positions = [x_min_scan + i * Delta_x_um for i in reversed(range(n_impulses_per_line))]

    for xi_um in x_positions:
        if xi_um > x_max_scan + EPS:
            continue
        if impulse_idx >= N_pulses:
            break

        t_i = impulse_idx * delta_t
        impulse_positions.append((xi_um, yj_um, t_i))

        r_um = np.sqrt((X_um - xi_um) ** 2 + (Y_um - yj_um) ** 2)
        P = P_static_LG(r_um, w0_um, l)
        hit = (P > 1e-3).astype(float)

        theta_map = incidence_theta_from_surface(Z, dx_um, dy_um)
        Fs = F0 * np.cos(theta_map)
        Rmap = fresnel_R(theta_map, n_complex, pol_weight_s=pol_weight_s)

        Fn_local = Fs * (1.0 - Rmap) * P

        N_local = N + hit
        A_map = A_of_N(N_local)
        B_map = B_of_N(N_local)

        ratio = (2.0 * Fn_local) / np.maximum(A_map, EPS)
        bracket = np.log(np.maximum(ratio, EPS))

        dZ = B_map * bracket
        Z += np.where((bracket > 0.0) & (hit > 0.0), dZ, 0.0)

        N = N_local
        impulse_idx += 1

    if impulse_idx >= N_pulses:
        break

N_pulses = len(impulse_positions)
t_max = N_pulses * delta_t

print("Ablation OK.")
print("Profil utilisé = vortex LG")
print(f"Rayon intérieur = {r_in_um:.3f} µm")
print(f"Rayon extérieur = {r_out_um:.3f} µm")

# ============================================================
# 9) ANGLE MOYEN DE CONICITÉ
# ============================================================
theta_map_final = incidence_theta_from_surface(Z, dx_um, dy_um)
theta_deg_final = np.degrees(theta_map_final)
mask_ablation = Z > 0.0
angle_conicite_moyen = float(np.mean(theta_deg_final[mask_ablation])) if np.any(mask_ablation) else 0.0
print("Angle moyen de conicité (°) =", angle_conicite_moyen)

# ============================================================
# 10) VOLUME ABLATÉ
# ============================================================
cell_area_um2 = dx_um * dy_um
V_abl_um3 = float(np.sum(Z) * cell_area_um2)
V_abl_m3 = V_abl_um3 * 1e-18
V_abl_mm3 = V_abl_m3 * 1e9
print(f"V_abl = {V_abl_um3:.3f} µm³ = {V_abl_m3:.3e} m³ = {V_abl_mm3:.3e} mm³")

# ============================================================
# 11) RUGOSITÉ Sa 2D + Sa 1D
# ============================================================
Z_mean = np.mean(Z)
Sa2D_um = np.mean(np.abs(Z - Z_mean))

iy_mid = int(np.argmin(np.abs(y_um - (Ly_um / 2.0))))
Z1D_x = Z[iy_mid, :]
Sa1D_um = np.mean(np.abs(Z1D_x - np.mean(Z1D_x)))

print(f"Sa 2D = {Sa2D_um:.6f} µm | Sa 1D = {Sa1D_um:.6f} µm")

# ============================================================
# 12) PROFILS 1D
# ============================================================
plt.figure(figsize=(8, 3.8), dpi=140)
plt.plot(x_um, -Z1D_x, color="black", linewidth=2)
plt.xlabel("X (µm)")
plt.ylabel("Profondeur (µm)")
plt.title("Profil d'ablation 1D selon X")
plt.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig("profil_x_vortex_lg.png", dpi=300)
plt.close()

ix_mid = int(np.argmin(np.abs(x_um - (Lx_um / 2.0))))
Z1D_y = Z[:, ix_mid]

plt.figure(figsize=(8, 3.8), dpi=140)
plt.plot(y_um, -Z1D_y, color="black", linewidth=2)
plt.xlabel("Y (µm)")
plt.ylabel("Profondeur (µm)")
plt.title("Profil d'ablation 1D selon Y")
plt.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig("profil_y_vortex_lg.png", dpi=300)
plt.close()

# ============================================================
# 13) THERMIQUE
# ============================================================
pulse_times = np.array([ti for (_, _, ti) in impulse_positions], dtype=float)
pulse_xy_m = np.array([(xi * 1e-6, yj * 1e-6) for (xi, yj, _) in impulse_positions], dtype=float)

dz = 0.5e-6
t0 = (dz**2) / (4.0 * kappa)


def T_single_pulse_field(Xm, Ym, x0_m, y0_m, t):
    teff = np.maximum(t + t0, EPS)
    r = np.sqrt((Xm - x0_m) ** 2 + (Ym - y0_m) ** 2)
    Pn = P_norm_thermal_LG(r, w0_m, l, teff)
    pref = E_res / (rho * c)
    depth = 1.0 / np.sqrt(np.pi * kappa * teff)
    return pref * depth * Pn


def dT_pulse_r(r, t):
    teff = np.maximum(t + t0, EPS)
    Pn = P_norm_thermal_LG(r, w0_m, l, teff)
    pref = E_res / (rho * c)
    depth = 1.0 / np.sqrt(np.pi * kappa * teff)
    return pref * depth * Pn


# Courbe T au centre
n_time_samples = 400
times_center = np.linspace(0.0, t_max, n_time_samples)

t_eval = []
T_center_values = []

x_center_m = (Lx_um * 0.5) * 1e-6
y_center_m = (Ly_um * 0.5) * 1e-6

for t in times_center:
    tau = t - pulse_times
    mask = tau > 0.0

    if not np.any(mask):
        t_eval.append(t * 1e6)
        T_center_values.append(T_offset)
        continue

    tau_pos = tau[mask]
    xj = pulse_xy_m[mask, 0]
    yj = pulse_xy_m[mask, 1]

    r = np.sqrt((x_center_m - xj) ** 2 + (y_center_m - yj) ** 2)
    T_here = T_offset + np.sum(dT_pulse_r(r, tau_pos))

    t_eval.append(t * 1e6)
    T_center_values.append(T_here)

# Courbe T moyenne sur anneau
N_r = 8
N_theta = 36
r_samples_m = np.linspace(r_in_m, r_out_m, N_r)
thetas = np.linspace(0.0, 2.0 * np.pi, N_theta, endpoint=False)

t_eval_ring = []
T_ring_values = []

for t in times_center:
    tau = t - pulse_times
    mask = tau > 0.0

    if not np.any(mask):
        t_eval_ring.append(t * 1e6)
        T_ring_values.append(T_offset)
        continue

    tau_pos = tau[mask]
    xj = pulse_xy_m[mask, 0]
    yj = pulse_xy_m[mask, 1]

    T_samples = []
    for rr in r_samples_m:
        for th in thetas:
            xr = x_center_m + rr * np.cos(th)
            yr = y_center_m + rr * np.sin(th)
            r = np.sqrt((xr - xj) ** 2 + (yr - yj) ** 2)
            T_local = T_offset + np.sum(dT_pulse_r(r, tau_pos))
            T_samples.append(T_local)

    T_ring_values.append(float(np.mean(T_samples)))
    t_eval_ring.append(t * 1e6)

# Plots thermique
t_us_center = np.array(t_eval, dtype=float)
T_c = np.array(T_center_values, dtype=float)

fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
ax.plot(t_us_center, T_c, color="black", linewidth=2.0, label="T centre")
ax.axhline(T_th, color="red", linestyle="--", linewidth=1.4, label=f"Seuil {T_th:.0f}°C")
ax.set_xlabel("Temps (µs)")
ax.set_ylabel("Température (°C)")
ax.grid(True, alpha=0.25)
ax.legend()
fig.tight_layout()
fig.savefig("temperature_centre_surface_600x600_vortex_lg.png", dpi=300)
plt.close(fig)

t_us_ring = np.array(t_eval_ring, dtype=float)
T_r = np.array(T_ring_values, dtype=float)

fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
ax.plot(t_us_ring, T_r, color="black", linewidth=2.0, label=f"T anneau [{r_in_um:.0f}-{r_out_um:.0f}] µm")
ax.axhline(T_th, color="red", linestyle="--", linewidth=1.4, label=f"Seuil {T_th:.0f}°C")
ax.set_xlabel("Temps (µs)")
ax.set_ylabel("Température (°C)")
ax.grid(True, alpha=0.25)
ax.legend()
fig.tight_layout()
fig.savefig("temperature_anneau_surface_600x600_vortex_lg.png", dpi=300)
plt.close(fig)

# ============================================================
# 14) SNAPSHOT + ANIMATION
# ============================================================
def _compute_T_map_at_time(t_s):
    t_s = float(np.clip(t_s, 0.0, t_max))
    N_imp = int(np.searchsorted(pulse_times, t_s, side="right"))

    T_total = np.zeros_like(X_um, dtype=float)
    for idx in range(N_imp):
        xi_um, yj_um, t_i = impulse_positions[idx]
        dt = t_s - t_i
        if dt <= 0.0:
            continue
        T_total += T_single_pulse_field(X_m, Y_m, xi_um * 1e-6, yj_um * 1e-6, dt)

    T_total += T_offset
    return T_total, N_imp, t_s


def snapshot_time_us(t_us, cmap="jet"):
    t_s = float(t_us) * 1e-6
    T_map, N_imp, t_s = _compute_T_map_at_time(t_s)

    fig, ax = plt.subplots(figsize=(8.2, 7.2), dpi=150)
    im = ax.imshow(T_map, extent=extent_grid, origin="lower", cmap=cmap, interpolation="bilinear")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Température (°C)")
    ax.set_xlabel("X (µm)")
    ax.set_ylabel("Y (µm)")
    ax.set_title(f"Carte thermique à t={t_s*1e6:.3f} µs | impulsions={N_imp}")
    fig.tight_layout()
    fname = f"snapshot_T_surface600x600_t_{t_s*1e6:.3f}us_N{N_imp}.png"
    fig.savefig(fname, dpi=300)
    plt.close(fig)


def snapshot_pulse(k, frac_after=0.0, cmap="jet"):
    k = int(k)
    if k < 1 or k > len(impulse_positions):
        raise ValueError(f"k doit être entre 1 et {len(impulse_positions)}")

    t_i = impulse_positions[k - 1][2]
    t_s = t_i + float(frac_after) * delta_t
    T_map, _, t_s = _compute_T_map_at_time(t_s)

    fig, ax = plt.subplots(figsize=(8.2, 7.2), dpi=150)
    im = ax.imshow(T_map, extent=extent_grid, origin="lower", cmap=cmap, interpolation="bilinear")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Température (°C)")
    ax.set_xlabel("X (µm)")
    ax.set_ylabel("Y (µm)")
    ax.set_title(f"Carte thermique impulsion {k} | t={t_s*1e6:.3f} µs")
    fig.tight_layout()
    fname = f"snapshot_T_surface600x600_pulse_{k}_t_{t_s*1e6:.3f}us.png"
    fig.savefig(fname, dpi=300)
    plt.close(fig)


pulse_step_anim = max(1, len(impulse_positions) // 60)
anim_indices = list(range(0, len(impulse_positions), pulse_step_anim))
times_anim = np.array([impulse_positions[idx][2] for idx in anim_indices], dtype=float)

fig = plt.figure(figsize=(8, 8), dpi=140)
ax = fig.add_subplot(111)
T0_map = np.full_like(X_um, T_offset, dtype=float)
im = ax.imshow(T0_map, extent=extent_grid, origin="lower", cmap="jet", interpolation="bilinear")
fig.colorbar(im, ax=ax, label="Température (°C)")
ax.set_xlabel("X (µm)")
ax.set_ylabel("Y (µm)")


def update(frame):
    t = times_anim[frame]
    T_total, N_imp, _ = _compute_T_map_at_time(t)
    im.set_array(T_total)
    ax.set_title(f"t={t*1e6:.3f} µs | impulsions={N_imp}")
    return [im]


ani = FuncAnimation(fig, update, frames=len(times_anim), interval=80, blit=False)
ani.save("animation_thermique_surface_600x600_vortex_lg.gif", writer="pillow", fps=10)
plt.close(fig)

# ============================================================
# 15) CARTES FINALES
# ============================================================
plt.figure(figsize=(8, 6), dpi=160)
plt.imshow(-Z, extent=extent_grid, origin="lower", cmap="viridis", interpolation="bilinear")
plt.colorbar(label="Profondeur (µm)")
plt.xlabel("X (µm)")
plt.ylabel("Y (µm)")
plt.title("Carte finale d'ablation")
plt.tight_layout()
plt.savefig("ablation_2d_vortex_lg.png", dpi=300)
plt.close()

Z_display = gaussian_filter(Z, sigma=1.0)
zoom_factor = 2
x_fine = np.linspace(x_um.min(), x_um.max(), len(x_um) * zoom_factor)
y_fine = np.linspace(y_um.min(), y_um.max(), len(y_um) * zoom_factor)
X_fine, Y_fine = np.meshgrid(x_fine, y_fine)
Z_fine = zoom(Z_display, zoom_factor, order=3)

fig = plt.figure(figsize=(11, 8), dpi=200)
ax3d = fig.add_subplot(111, projection="3d")
surf = ax3d.plot_surface(
    X_fine,
    Y_fine,
    -Z_fine,
    cmap="viridis",
    edgecolor="none",
    linewidth=0,
    antialiased=True,
    rcount=250,
    ccount=250,
    shade=True,
)
ax3d.set_xlabel("X (µm)")
ax3d.set_ylabel("Y (µm)")
ax3d.set_zlabel("Profondeur (µm)")
ax3d.set_title("Surface 3D de l'ablation (vortex LG)")
ax3d.view_init(elev=28, azim=-60)

try:
    ax3d.set_box_aspect((1, 1, 0.35))
except Exception:
    pass

cbar = fig.colorbar(surf, ax=ax3d, shrink=0.65, aspect=18, pad=0.08)
cbar.set_label("Profondeur (µm)")
plt.tight_layout()
plt.savefig("ablation_3d_vortex_lg.png", dpi=300)
plt.close(fig)

# ============================================================
# 16) EXEMPLES DE SNAPSHOTS
# ============================================================
if len(impulse_positions) > 0:
    snapshot_time_us((t_max * 1e6) * 0.50)
    snapshot_pulse(1, frac_after=1.0)
    snapshot_pulse(len(impulse_positions), frac_after=1.0)

print("Simulation terminée. Fichiers image générés.")
