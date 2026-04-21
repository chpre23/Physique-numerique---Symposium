import numpy as np
import matplotlib.pyplot as plt

from state import IRHO, IVX, IVY, IVZ, IP, IBX, IBY, IBZ
from diagnostics import (
    velocity_magnitude,
    magnetic_field_magnitude,
    current_magnitude,
    divergence_B,
)

from matplotlib.collections import LineCollection ###new
from mpl_toolkits.mplot3d.art3d import Line3DCollection ###new

# ============================================================
# Outils internes
# ============================================================

def find_nearest_index(array, value):
    """
    Retourne l'indice de la valeur la plus proche de 'value' dans 'array'.
    """
    return int(np.argmin(np.abs(array - value)))


def ensure_directory(path):
    """
    Crée le dossier s'il n'existe pas.
    """
    import os
    os.makedirs(path, exist_ok=True)


def _finalize_figure(fig, show=True, save_path=None, dpi=150):
    """
    Affiche et/ou sauvegarde une figure.
    """
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


# ============================================================
# 1) HISTORIQUES TEMPORELS
# ============================================================

def plot_history_bounds(history, show=True, save_path=None):
    """
    Trace l'évolution temporelle des bornes de rho et p.
    """
    t = history["time"]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, history["rho_min"], label="rho min")
    ax.plot(t, history["rho_max"], label="rho max")
    ax.plot(t, history["p_min"], label="p min")
    ax.plot(t, history["p_max"], label="p max")

    ax.set_xlabel("t")
    ax.set_ylabel("valeur")
    ax.set_title("Évolution des bornes de rho et p")
    ax.grid(True, alpha=0.3)
    ax.legend()

    _finalize_figure(fig, show=show, save_path=save_path)


def plot_history_dt_and_error(history, show=True, save_path=None):
    """
    Trace dt et l'erreur adaptative.
    """
    t = history["time"]
    dt = history["dt"]
    err = history["error"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(t, dt)
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("dt")
    axes[0].set_title("Pas de temps adaptatif")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, err)
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("erreur")
    axes[1].set_title("Erreur estimée")
    axes[1].grid(True, alpha=0.3)

    _finalize_figure(fig, show=show, save_path=save_path)


def plot_history_conservation(history, show=True, save_path=None):
    """
    Trace la masse totale et l'énergie totale.
    """
    t = history["time"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(t, history["mass_total"])
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("masse totale")
    axes[0].set_title("Évolution de la masse totale")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, history["energy_total"])
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("énergie totale")
    axes[1].set_title("Évolution de l'énergie totale")
    axes[1].grid(True, alpha=0.3)

    _finalize_figure(fig, show=show, save_path=save_path)


def plot_history_divergence(history, show=True, save_path=None):
    """
    Trace les diagnostics de divergence du champ magnétique.
    """
    t = history["time"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(t, history["divB_max_abs"])
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("max |divB|")
    axes[0].set_title("Évolution de max |divB|")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, history["divB_mean_abs"])
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("mean |divB|")
    axes[1].set_title("Évolution de mean |divB|")
    axes[1].grid(True, alpha=0.3)

    _finalize_figure(fig, show=show, save_path=save_path)


# ============================================================
# 2) COUPES 2D
# ============================================================

def plot_midplane_fields(grid, W, show=True, save_path=None):
    """
    Trace dans le plan z ~ 0 :
    rho, p, Bz, |v|, |B|.
    """
    k = find_nearest_index(grid.z, 0.0)

    X2 = grid.X[:, :, k]
    Y2 = grid.Y[:, :, k]

    rho = W[:, :, k, IRHO]
    p = W[:, :, k, IP]
    bz = W[:, :, k, IBZ]

    vmag = velocity_magnitude(W)[:, :, k]
    bmag = magnetic_field_magnitude(W)[:, :, k]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()

    fields = [
        (rho, r"$\rho$"),
        (p, r"$p$"),
        (bz, r"$B_z$"),
        (vmag, r"$|\mathbf{v}|$"),
        (bmag, r"$|\mathbf{B}|$"),
    ]

    for i, (field, title) in enumerate(fields):
        im = axes[i].pcolormesh(X2, Y2, field, shading="auto")
        axes[i].set_title(f"{title} à z ≈ 0")
        axes[i].set_xlabel("x")
        axes[i].set_ylabel("y")
        fig.colorbar(im, ax=axes[i])

    axes[5].axis("off")

    _finalize_figure(fig, show=show, save_path=save_path)


def plot_midplane_diagnostics(grid, W, show=True, save_path=None):
    """
    Trace dans le plan z ~ 0 :
    Jz, |J|, divB.
    """
    k = find_nearest_index(grid.z, 0.0)

    X2 = grid.X[:, :, k]
    Y2 = grid.Y[:, :, k]

    jmag = current_magnitude(W, grid)[:, :, k]
    divb = divergence_B(W, grid)[:, :, k]

    # Recalcule J complet pour avoir Jz
    from diagnostics import current_density
    Jx, Jy, Jz = current_density(W, grid)
    jz = Jz[:, :, k]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    im0 = axes[0].pcolormesh(X2, Y2, jz, shading="auto")
    axes[0].set_title(r"$J_z$ à z ≈ 0")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].pcolormesh(X2, Y2, jmag, shading="auto")
    axes[1].set_title(r"$|\mathbf{J}|$ à z ≈ 0")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    fig.colorbar(im1, ax=axes[1])

    im2 = axes[2].pcolormesh(X2, Y2, divb, shading="auto")
    axes[2].set_title(r"$\nabla\cdot\mathbf{B}$ à z ≈ 0")
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("y")
    fig.colorbar(im2, ax=axes[2])

    _finalize_figure(fig, show=show, save_path=save_path)


# ============================================================
# 3) PROFILS 1D
# ============================================================

def plot_centerline_profiles(grid, W, show=True, save_path=None):
    """
    Profils selon x sur la ligne y=0, z=0.
    """
    j = find_nearest_index(grid.y, 0.0)
    k = find_nearest_index(grid.z, 0.0)

    x = grid.x

    rho = W[:, j, k, IRHO]
    p = W[:, j, k, IP]
    bz = W[:, j, k, IBZ]

    vmag = velocity_magnitude(W)[:, j, k]
    bmag = magnetic_field_magnitude(W)[:, j, k]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()

    profiles = [
        (rho, r"$\rho(x,0,0)$"),
        (p, r"$p(x,0,0)$"),
        (bz, r"$B_z(x,0,0)$"),
        (vmag, r"$|\mathbf{v}|(x,0,0)$"),
        (bmag, r"$|\mathbf{B}|(x,0,0)$"),
    ]

    for i, (field, title) in enumerate(profiles):
        axes[i].plot(x, field)
        axes[i].set_title(title)
        axes[i].set_xlabel("x")
        axes[i].grid(True, alpha=0.3)

    axes[5].axis("off")

    _finalize_figure(fig, show=show, save_path=save_path)


def plot_radial_profile_midplane(grid, W, nbins=100, show=True, save_path=None):
    """
    Profil radial moyenné dans le plan z ~ 0.
    """
    k = find_nearest_index(grid.z, 0.0)

    R = grid.R[:, :, k].ravel()
    rho = W[:, :, k, IRHO].ravel()
    p = W[:, :, k, IP].ravel()
    bz = W[:, :, k, IBZ].ravel()

    r_min = np.min(R)
    r_max = np.max(R)

    bins = np.linspace(r_min, r_max, nbins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])

    rho_mean = np.zeros(nbins)
    p_mean = np.zeros(nbins)
    bz_mean = np.zeros(nbins)

    for i in range(nbins):
        mask = (R >= bins[i]) & (R < bins[i + 1])
        if np.any(mask):
            rho_mean[i] = np.mean(rho[mask])
            p_mean[i] = np.mean(p[mask])
            bz_mean[i] = np.mean(bz[mask])
        else:
            rho_mean[i] = np.nan
            p_mean[i] = np.nan
            bz_mean[i] = np.nan

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(centers, rho_mean)
    axes[0].set_title("Profil radial moyen de rho")
    axes[0].set_xlabel("r")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(centers, p_mean)
    axes[1].set_title("Profil radial moyen de p")
    axes[1].set_xlabel("r")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(centers, bz_mean)
    axes[2].set_title("Profil radial moyen de Bz")
    axes[2].set_xlabel("r")
    axes[2].grid(True, alpha=0.3)

    _finalize_figure(fig, show=show, save_path=save_path)


# ============================================================
# 4) VISUALISATION 3D SIMPLE
# ============================================================

def plot_3d_scatter_field(grid, field, stride=4, title="Champ 3D", show=True, save_path=None):
    """
    Scatter 3D simple d'un champ scalaire.
    Attention : à utiliser avec un stride assez grand.
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    X = grid.X[::stride, ::stride, ::stride].ravel()
    Y = grid.Y[::stride, ::stride, ::stride].ravel()
    Z = grid.Z[::stride, ::stride, ::stride].ravel()
    F = field[::stride, ::stride, ::stride].ravel()

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(X, Y, Z, c=F, s=8)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    fig.colorbar(sc, ax=ax, shrink=0.7)

    _finalize_figure(fig, show=show, save_path=save_path)
    
# ============================================================
# 4b) LIGNES DE CHAMP 3D ###new
# ============================================================

def _point_inside_grid(x, y, z, grid, margin=0.0):
    """
    Vérifie si un point est dans le domaine de la grille.
    """
    return (
        (grid.x_min + margin) <= x <= (grid.x_max - margin)
        and (grid.y_min + margin) <= y <= (grid.y_max - margin)
        and (grid.z_min + margin) <= z <= (grid.z_max - margin)
    )


def _trilinear_interpolate_scalar(F, x, y, z, grid):
    """
    Interpolation trilineaire d'un champ scalaire F(i,j,k)
    défini aux centres de cellule.
    """
    # Coordonnées flottantes dans l'indexation de la grille
    fx = (x - grid.x[0]) / grid.dx
    fy = (y - grid.y[0]) / grid.dy
    fz = (z - grid.z[0]) / grid.dz

    i0 = int(np.floor(fx))
    j0 = int(np.floor(fy))
    k0 = int(np.floor(fz))

    # On a besoin du cube [i0,i0+1] x [j0,j0+1] x [k0,k0+1]
    if i0 < 0 or i0 >= grid.nx - 1:
        return None
    if j0 < 0 or j0 >= grid.ny - 1:
        return None
    if k0 < 0 or k0 >= grid.nz - 1:
        return None

    tx = fx - i0
    ty = fy - j0
    tz = fz - k0

    c000 = F[i0    , j0    , k0    ]
    c100 = F[i0 + 1, j0    , k0    ]
    c010 = F[i0    , j0 + 1, k0    ]
    c110 = F[i0 + 1, j0 + 1, k0    ]
    c001 = F[i0    , j0    , k0 + 1]
    c101 = F[i0 + 1, j0    , k0 + 1]
    c011 = F[i0    , j0 + 1, k0 + 1]
    c111 = F[i0 + 1, j0 + 1, k0 + 1]

    c00 = (1 - tx) * c000 + tx * c100
    c10 = (1 - tx) * c010 + tx * c110
    c01 = (1 - tx) * c001 + tx * c101
    c11 = (1 - tx) * c011 + tx * c111

    c0 = (1 - ty) * c00 + ty * c10
    c1 = (1 - ty) * c01 + ty * c11

    c = (1 - tz) * c0 + tz * c1
    return c


def _interpolate_B_and_norm(W, x, y, z, grid):
    """
    Interpole (Bx, By, Bz) et |B| au point (x,y,z).
    Retourne None si le point est hors domaine.
    """
    bx_grid = W[..., IBX]
    by_grid = W[..., IBY]
    bz_grid = W[..., IBZ]

    bx = _trilinear_interpolate_scalar(bx_grid, x, y, z, grid)
    by = _trilinear_interpolate_scalar(by_grid, x, y, z, grid)
    bz = _trilinear_interpolate_scalar(bz_grid, x, y, z, grid)

    if bx is None or by is None or bz is None:
        return None

    bmag = np.sqrt(bx**2 + by**2 + bz**2)
    return bx, by, bz, bmag


def _rk2_fieldline_step(W, xyz, ds, grid, direction=+1, b_floor=1.0e-12):
    """
    Un pas RK2 le long de la direction locale du champ magnétique.
    On suit la direction unitaire de B, pas B lui-même, pour
    contrôler la longueur de pas géométrique.
    """
    x, y, z = xyz

    out = _interpolate_B_and_norm(W, x, y, z, grid)
    if out is None:
        return None

    bx1, by1, bz1, b1 = out
    if b1 < b_floor:
        return None

    ux1 = direction * bx1 / b1
    uy1 = direction * by1 / b1
    uz1 = direction * bz1 / b1

    xm = x + 0.5 * ds * ux1
    ym = y + 0.5 * ds * uy1
    zm = z + 0.5 * ds * uz1

    out_mid = _interpolate_B_and_norm(W, xm, ym, zm, grid)
    if out_mid is None:
        return None

    bx2, by2, bz2, b2 = out_mid
    if b2 < b_floor:
        return None

    ux2 = direction * bx2 / b2
    uy2 = direction * by2 / b2
    uz2 = direction * bz2 / b2

    xn = x + ds * ux2
    yn = y + ds * uy2
    zn = z + ds * uz2

    if not _point_inside_grid(xn, yn, zn, grid, margin=0.5 * min(grid.dx, grid.dy, grid.dz)):
        return None

    return np.array([xn, yn, zn], dtype=float)


def _trace_one_fieldline(
    W,
    grid,
    seed,
    ds=None,
    max_steps=4000,
    b_floor=1.0e-12,
):
    """
    Trace une ligne de champ complète à partir d'un point de départ :
    intégration vers +B et vers -B, puis concaténation.
    """
    if ds is None:
        ds = 0.35 * min(grid.dx, grid.dy, grid.dz)

    seed = np.asarray(seed, dtype=float)

    # Branche "avant"
    forward = [seed.copy()]
    p = seed.copy()
    for _ in range(max_steps):
        pn = _rk2_fieldline_step(W, p, ds, grid, direction=+1, b_floor=b_floor)
        if pn is None:
            break
        forward.append(pn)
        p = pn

    # Branche "arrière"
    backward = []
    p = seed.copy()
    for _ in range(max_steps):
        pn = _rk2_fieldline_step(W, p, ds, grid, direction=-1, b_floor=b_floor)
        if pn is None:
            break
        backward.append(pn)
        p = pn

    if len(forward) + len(backward) < 3:
        return None

    pts = np.vstack(backward[::-1] + forward)
    return pts


def _sample_bmag_along_line(W, grid, pts):
    """
    Échantillonne |B| le long d'une polyligne.
    """
    vals = np.empty(len(pts), dtype=float)
    for i, (x, y, z) in enumerate(pts):
        out = _interpolate_B_and_norm(W, x, y, z, grid)
        if out is None:
            vals[i] = np.nan
        else:
            vals[i] = out[3]
    return vals


def _make_circular_seeds(
    z0,
    r_min=0.08,
    r_max=0.95,
    n_rings=6,
    n_per_ring=14,
):
    """
    Génère des points de départ sur un disque transversal.
    """
    seeds = []

    radii = np.linspace(r_min, r_max, n_rings)
    for ir, r in enumerate(radii):
        ntheta = max(6, int(n_per_ring * (0.6 + r / max(r_max, 1e-12))))
        phase = 0.5 * np.pi * (ir % 2) / max(ntheta, 1)
        thetas = np.linspace(0.0, 2.0 * np.pi, ntheta, endpoint=False) + phase
        for th in thetas:
            x = r * np.cos(th)
            y = r * np.sin(th)
            seeds.append([x, y, z0])

    # un point central aussi
    seeds.append([0.0, 0.0, z0])

    return np.asarray(seeds, dtype=float)


def _add_endcap_disk(ax, z, radius=1.05, color="black", alpha=0.98, n=120):
    """
    Ajoute un disque noir aux extrémités de la colonne.
    """
    rr = np.linspace(0.0, radius, 40)
    tt = np.linspace(0.0, 2.0 * np.pi, n)
    RR, TT = np.meshgrid(rr, tt, indexing="ij")

    X = RR * np.cos(TT)
    Y = RR * np.sin(TT)
    Z = z * np.ones_like(X)

    ax.plot_surface(X, Y, Z, color=color, linewidth=0, antialiased=False, alpha=alpha, shade=True)


def plot_3d_magnetic_field_lines(
    grid,
    W,
    show=True,
    save_path=None,
    seed_z=None,
    seed_radius=0.75,
    n_rings=6,
    n_per_ring=14,
    ds=None,
    max_steps=4000,
    linewidth=1.2,
    alpha=0.75,
    cmap="coolwarm",
    draw_endcaps=True,
    view_elev=12,
    view_azim=35,
    dpi=180,
):
    """
    Trace des lignes de champ 3D dans la colonne de plasma.

    Le rendu vise une figure de type "colonne verticale".
    Les lignes sont colorées par |B|.
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    if seed_z is None:
        # très légèrement au-dessus du bord inférieur pour éviter
        # les effets de bord d'interpolation
        seed_z = grid.z_min + 2.0 * grid.dz

    seeds = _make_circular_seeds(
        z0=seed_z,
        r_min=0.08,
        r_max=seed_radius,
        n_rings=n_rings,
        n_per_ring=n_per_ring,
    )

    # Filtrage des points de départ qui sont réellement dans le domaine
    valid_seeds = []
    for s in seeds:
        if _point_inside_grid(s[0], s[1], s[2], grid):
            valid_seeds.append(s)
    valid_seeds = np.asarray(valid_seeds, dtype=float)

    lines = []
    bvals_all = []

    for seed in valid_seeds:
        pts = _trace_one_fieldline(
            W=W,
            grid=grid,
            seed=seed,
            ds=ds,
            max_steps=max_steps,
        )
        if pts is None or len(pts) < 2:
            continue

        bvals = _sample_bmag_along_line(W, grid, pts)

        # enlève les NaN éventuels
        mask = np.isfinite(bvals)
        pts = pts[mask]
        bvals = bvals[mask]

        if len(pts) < 2:
            continue

        lines.append(pts)
        bvals_all.append(bvals)

    if len(lines) == 0:
        raise RuntimeError("Aucune ligne de champ valide n'a pu être tracée.")

    all_vals = np.concatenate(bvals_all)
    vmin = float(np.nanmin(all_vals))
    vmax = float(np.nanmax(all_vals))

    fig = plt.figure(figsize=(9, 12))
    ax = fig.add_subplot(111, projection="3d")

    # Traçage des lignes avec coloration segment par segment
    for pts, bvals in zip(lines, bvals_all):
        segments = np.stack([pts[:-1], pts[1:]], axis=1)
        cvals = 0.5 * (bvals[:-1] + bvals[1:])

        lc = Line3DCollection(
            segments,
            cmap=cmap,
            linewidth=linewidth,
            alpha=alpha,
        )
        lc.set_array(cvals)
        lc.set_clim(vmin, vmax)
        ax.add_collection3d(lc)

    # Disques noirs aux extrémités
    if draw_endcaps:
        _add_endcap_disk(ax, grid.z_min, radius=1.05)
        _add_endcap_disk(ax, grid.z_max, radius=1.05)

    # Réglages d'axes
    ax.set_xlim(grid.x_min, grid.x_max)
    ax.set_ylim(grid.y_min, grid.y_max)
    ax.set_zlim(grid.z_min, grid.z_max)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Lignes de champ magnétique 3D")

    # Aspect ratio pour une vraie colonne verticale
    try:
        ax.set_box_aspect((
            grid.x_max - grid.x_min,
            grid.y_max - grid.y_min,
            grid.z_max - grid.z_min,
        ))
    except Exception:
        pass

    ax.view_init(elev=view_elev, azim=view_azim)
    ax.grid(True, alpha=0.25)

    # Barre de couleur
    sm = plt.cm.ScalarMappable(cmap=cmap)
    sm.set_clim(vmin, vmax)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.72, pad=0.04)
    cbar.set_label(r"Magnitude $\mathbf{B}$")

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


# ============================================================
# 5) LOTS DE FIGURES
# ============================================================

def save_standard_figures(grid, W, history, output_dir):
    """
    Génère et sauvegarde un ensemble standard de figures.
    """
    ensure_directory(output_dir)

    plot_history_bounds(
        history,
        show=False,
        save_path=f"{output_dir}/history_bounds.png"
    )
    plot_history_dt_and_error(
        history,
        show=False,
        save_path=f"{output_dir}/history_dt_error.png"
    )
    plot_history_conservation(
        history,
        show=False,
        save_path=f"{output_dir}/history_conservation.png"
    )
    plot_history_divergence(
        history,
        show=False,
        save_path=f"{output_dir}/history_divergence.png"
    )
    plot_midplane_fields(
        grid,
        W,
        show=False,
        save_path=f"{output_dir}/midplane_fields.png"
    )
    plot_midplane_diagnostics(
        grid,
        W,
        show=False,
        save_path=f"{output_dir}/midplane_diagnostics.png"
    )
    plot_centerline_profiles(
        grid,
        W,
        show=False,
        save_path=f"{output_dir}/centerline_profiles.png"
    )
    plot_radial_profile_midplane(
        grid,
        W,
        show=False,
        save_path=f"{output_dir}/radial_profiles.png"
    )
    plot_3d_magnetic_field_lines(
    grid,
    W,
    show=False,
    save_path=f"{output_dir}/magnetic_field_lines_3d.png",
    )