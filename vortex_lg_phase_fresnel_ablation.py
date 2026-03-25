import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ============================================================
# LG vortex + Fresnel (version épurée)
# SORTIES: uniquement carte 3D thermique + animation 3D thermique
# ============================================================

EPS = 1e-15

# -------------------------
# Paramètres optiques
# -------------------------
lambda0 = 1030e-9
k0 = 2.0 * np.pi / lambda0
w0_um = 30.0
w0_m = w0_um * 1e-6
l = 2
z_prop = 80e-6

# -------------------------
# Grille surface
# -------------------------
Lx_um = 600.0
Ly_um = 600.0
nx, ny = 320, 320
x_um = np.linspace(0.0, Lx_um, nx)
y_um = np.linspace(0.0, Ly_um, ny)
X_um, Y_um = np.meshgrid(x_um, y_um)
X_m, Y_m = X_um * 1e-6, Y_um * 1e-6

cell_area_m2 = (x_um[1] - x_um[0]) * 1e-6 * (y_um[1] - y_um[0]) * 1e-6

# -------------------------
# Matériau / thermique
# -------------------------
rho = 7920.0
c = 520.0
kappa = 5e-6
T_offset = 250.0
eta_res = 0.40
R0 = 0.35

# -------------------------
# Pulse / scan
# -------------------------
F0 = 0.37  # J/cm² (fluence de pic annulaire)
f_rep = 800e3
delta_t = 1.0 / f_rep
v_um_s = 64e6
Delta_x_um = v_um_s / f_rep
dH_um = 80.0
N_pulses_user = 49
x0_um, y0_um = 50.0, 50.0


def lg_complex_field_p0l(Xm, Ym, w0, l_charge):
    r = np.sqrt(Xm**2 + Ym**2)
    phi = np.arctan2(Ym, Xm)
    amp = ((np.sqrt(2.0) * r / max(w0, EPS)) ** abs(l_charge)) * np.exp(-(r**2) / max(w0**2, EPS))
    return amp * np.exp(1j * l_charge * phi)


def fresnel_propagate_fft(E0, dx, dy, wavelength, z):
    ny_, nx_ = E0.shape
    fx = np.fft.fftfreq(nx_, d=dx)
    fy = np.fft.fftfreq(ny_, d=dy)
    FX, FY = np.meshgrid(fx, fy)
    H = np.exp(1j * k0 * z) * np.exp(-1j * np.pi * wavelength * z * (FX**2 + FY**2))
    return np.fft.ifft2(np.fft.fft2(E0) * H)


def shift_no_wrap(arr, sy, sx):
    out = np.zeros_like(arr)
    ny_, nx_ = arr.shape
    src_y0, src_y1 = max(0, -sy), min(ny_, ny_ - sy)
    src_x0, src_x1 = max(0, -sx), min(nx_, nx_ - sx)
    dst_y0, dst_y1 = max(0, sy), min(ny_, ny_ + sy)
    dst_x0, dst_x1 = max(0, sx), min(nx_, nx_ + sx)
    if (src_y1 > src_y0) and (src_x1 > src_x0):
        out[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
    return out


def _fft_convolve2d_same(a, b):
    ay, ax = a.shape
    by, bx = b.shape
    fy, fx = ay + by - 1, ax + bx - 1
    fa = np.fft.rfft2(a, s=(fy, fx))
    fb = np.fft.rfft2(b, s=(fy, fx))
    full = np.fft.irfft2(fa * fb, s=(fy, fx))
    y0, x0 = (by - 1) // 2, (bx - 1) // 2
    return full[y0:y0 + ay, x0:x0 + ax]


def thermal_contrib_from_pattern(E_surf_j_m2, teff_s):
    t_eff = max(float(teff_s), EPS)
    pref = 1.0 / (rho * c * (4.0 * np.pi * kappa * t_eff) ** 1.5)
    Xc = X_m - X_m.mean()
    Yc = Y_m - Y_m.mean()
    kernel = np.exp(-(Xc**2 + Yc**2) / (4.0 * kappa * t_eff))
    return pref * _fft_convolve2d_same(E_surf_j_m2, kernel) * cell_area_m2


# 1) Champ LG propagé
xc_um, yc_um = 0.5 * Lx_um, 0.5 * Ly_um
E0 = lg_complex_field_p0l((X_um - xc_um) * 1e-6, (Y_um - yc_um) * 1e-6, w0_m, l)
Ez = fresnel_propagate_fft(E0, (x_um[1] - x_um[0]) * 1e-6, (y_um[1] - y_um[0]) * 1e-6, lambda0, z_prop)
I_prop = np.abs(Ez) ** 2

# Profil énergétique normalisé (intégrale surfacique = 1)
shape_2d = I_prop / max(np.sum(I_prop) * cell_area_m2, EPS)
F0_m2 = F0 * 1e4
E_abs_pulse = (F0_m2 / max(np.max(shape_2d), EPS)) * (1.0 - R0) * eta_res

# 2) Positions d'impulsions
r_peak_um = w0_um * np.sqrt(max(l, 1) / 2.0)
r_out_um = 1.3 * r_peak_um
x_min_scan, x_max_scan = x0_um, Lx_um - r_out_um
y_min_scan, y_max_scan = y0_um, Ly_um - r_out_um

n_impulses_per_line = int(np.floor((x_max_scan - x_min_scan) / max(Delta_x_um, EPS))) + 1
n_lines = int(np.floor((y_max_scan - y_min_scan) / max(dH_um, EPS))) + 1
N_pulses = min(N_pulses_user, max(0, n_impulses_per_line * n_lines))

ix_center = int(np.argmin(np.abs(x_um - xc_um)))
iy_center = int(np.argmin(np.abs(y_um - yc_um)))

impulse_positions = []
idx = 0
for j in range(n_lines):
    yj = y_min_scan + j * dH_um
    if j % 2 == 0:
        xs = [x_min_scan + i * Delta_x_um for i in range(n_impulses_per_line)]
    else:
        xs = [x_min_scan + i * Delta_x_um for i in reversed(range(n_impulses_per_line))]

    for xi in xs:
        if xi > x_max_scan + EPS:
            continue
        if idx >= N_pulses:
            break
        impulse_positions.append((xi, yj, idx * delta_t))
        idx += 1
    if idx >= N_pulses:
        break


# 3) Température 2D à un instant t
# Eq.3 + superposition Eq.6

def compute_T_map_at_time(t_s):
    Tm = np.zeros_like(X_m, dtype=float)
    for (xi_um, yj_um, ti) in impulse_positions:
        tau = t_s - ti
        if tau <= 0:
            continue
        ix = int(np.argmin(np.abs(x_um - xi_um)))
        iy = int(np.argmin(np.abs(y_um - yj_um)))
        sx, sy = ix - ix_center, iy - iy_center
        shape_shift = shift_no_wrap(shape_2d, sy, sx)
        E_surf = E_abs_pulse * shape_shift
        Tm += thermal_contrib_from_pattern(E_surf, tau)
    return T_offset + Tm


# 4) Sortie 1: carte 3D thermique finale
if len(impulse_positions) == 0:
    t_final = 0.0
else:
    t_final = impulse_positions[-1][2] + delta_t

T_final = compute_T_map_at_time(t_final)

step3d = 3
XT = X_um[::step3d, ::step3d]
YT = Y_um[::step3d, ::step3d]
TT = T_final[::step3d, ::step3d]

fig = plt.figure(figsize=(10, 7), dpi=180)
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(XT, YT, TT, cmap="hot", edgecolor="none", linewidth=0, antialiased=True)
ax.set_xlabel("X (µm)")
ax.set_ylabel("Y (µm)")
ax.set_zlabel("Température (°C)")
ax.set_title(f"Carte thermique 3D à t={t_final*1e6:.2f} µs")
ax.view_init(elev=28, azim=-62)
fig.colorbar(surf, ax=ax, shrink=0.7, pad=0.1, label="Température (°C)")
plt.tight_layout()
plt.savefig("phase_fresnel_thermal_map_3d.png", dpi=300)
plt.close(fig)

# 5) Sortie 2: animation 3D thermique
if len(impulse_positions) > 0:
    frame_count = min(70, len(impulse_positions))
    frame_ids = np.linspace(0, len(impulse_positions) - 1, frame_count, dtype=int)
    times_anim = np.array([impulse_positions[k][2] + 0.8 * delta_t for k in frame_ids])

    fig_anim = plt.figure(figsize=(10, 7), dpi=150)
    ax_anim = fig_anim.add_subplot(111, projection="3d")
    T0 = compute_T_map_at_time(times_anim[0])[::step3d, ::step3d]
    surf_anim = [ax_anim.plot_surface(XT, YT, T0, cmap="hot", edgecolor="none", linewidth=0, antialiased=True)]
    ax_anim.set_xlabel("X (µm)")
    ax_anim.set_ylabel("Y (µm)")
    ax_anim.set_zlabel("Température (°C)")
    ax_anim.view_init(elev=28, azim=-62)

    zmin = T_offset
    zmax = max(T_offset + 5.0, float(np.max(T_final)))
    ax_anim.set_zlim(zmin, zmax)

    def update(i):
        t = times_anim[i]
        Tt = compute_T_map_at_time(t)[::step3d, ::step3d]
        surf_anim[0].remove()
        surf_anim[0] = ax_anim.plot_surface(XT, YT, Tt, cmap="hot", edgecolor="none", linewidth=0, antialiased=True)
        ax_anim.set_title(f"Animation thermique 3D | t={t*1e6:.2f} µs")
        return [surf_anim[0]]

    ani = FuncAnimation(fig_anim, update, frames=len(times_anim), interval=110, blit=False)
    ani.save("phase_fresnel_thermal_animation_3d.gif", writer="pillow", fps=9)
    plt.close(fig_anim)

print("Fichiers générés: phase_fresnel_thermal_map_3d.png, phase_fresnel_thermal_animation_3d.gif")
