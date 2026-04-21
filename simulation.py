import numpy as np

from config import SimulationConfig
from grid import Grid3D
from initial_conditions import initialize_primitive_state
from state import (
    primitive_to_conservative,
    conservative_to_primitive,
)
from timestep import compute_timestep_from_conservative
#from integrators import adaptive_rk4_step
from integrators import euler_step, rk4_step, adaptive_rk4_step ##new
from diagnostics import conservative_summary
from divergence_cleaning import clean_magnetic_field_conservative


class SimulationResult:
    """
    Contient les résultats d'une simulation.
    """

    def __init__(self, grid, U_final, W_final, history, t_final, n_steps):
        self.grid = grid
        self.U_final = U_final
        self.W_final = W_final
        self.history = history
        self.t_final = t_final
        self.n_steps = n_steps


class MHDSimulation:
    """
    Classe principale pour piloter une simulation MHD.
    """

    def __init__(self, cfg: SimulationConfig):
        self.cfg = cfg

        self.grid = Grid3D(
            nx=cfg.grid.nx,
            ny=cfg.grid.ny,
            nz=cfg.grid.nz,
            x_min=cfg.grid.x_min,
            x_max=cfg.grid.x_max,
            y_min=cfg.grid.y_min,
            y_max=cfg.grid.y_max,
            z_min=cfg.grid.z_min,
            z_max=cfg.grid.z_max,
        )

    def initialize_state(self):
        """
        Construit l'état initial primitif et conservatif.
        """
        W0 = initialize_primitive_state(
            self.grid,
            lam=self.cfg.physics.lam,
            rho0=self.cfg.physics.rho0,
            p0=self.cfg.physics.p0,
            perturbation_amplitude=self.cfg.physics.perturbation_amplitude,
        )

        U0 = primitive_to_conservative(
            W0,
            gamma=self.cfg.physics.gamma,
        )

        return W0, U0

    def compute_initial_timestep(self, U):
        """
        Calcule un pas de temps initial basé sur le CFL.
        """
        dt = compute_timestep_from_conservative(
            U,
            self.grid,
            gamma=self.cfg.physics.gamma,
            cfl=self.cfg.time.cfl,
            dt_min=self.cfg.time.dt_min,
            dt_max=self.cfg.time.dt_max,
        )
        return dt

    def create_history(self):
        """
        Crée la structure de stockage des diagnostics temporels.
        """
        return {
            "time": [],
            "dt": [],
            "error": [],
            "rho_min": [],
            "rho_max": [],
            "p_min": [],
            "p_max": [],
            "v_max": [],
            "B_max": [],
            "divB_max_abs": [],
            "divB_mean_abs": [],
            "J_max": [],
            "mass_total": [],
            "energy_total": [],
        }

    def append_history(self, history, t, dt, err, summary):
        """
        Ajoute une entrée dans l'historique.
        """
        history["time"].append(t)
        history["dt"].append(dt)
        history["error"].append(err)

        history["rho_min"].append(summary["rho_min"])
        history["rho_max"].append(summary["rho_max"])
        history["p_min"].append(summary["p_min"])
        history["p_max"].append(summary["p_max"])
        history["v_max"].append(summary["v_max"])
        history["B_max"].append(summary["B_max"])
        history["divB_max_abs"].append(summary["divB_max_abs"])
        history["divB_mean_abs"].append(summary["divB_mean_abs"])
        history["J_max"].append(summary["J_max"])
        history["mass_total"].append(summary["mass_total"])
        history["energy_total"].append(summary["energy_total"])

    def print_step(self, step, t, dt, err, summary):
        """
        Affichage console d'un état intermédiaire.
        """
        print(
            f"step={step:6d}  "
            f"t={t:.6f}  "
            f"dt={dt:.3e}  "
            f"err={err:.3e}  "
            f"rho[min,max]=({summary['rho_min']:.6f},{summary['rho_max']:.6f})  "
            f"p[min,max]=({summary['p_min']:.6f},{summary['p_max']:.6f})  "
            f"divBmax={summary['divB_max_abs']:.3e}"
        )

    def run(self):
        """
        Lance la simulation complète.
    
        Méthodes disponibles :
            - "euler"         : Euler explicite à pas fixe
            - "rk4"           : RK4 classique à pas fixe
            - "rk4_adaptive"  : RK4 adaptatif par step-doubling
        """
        W, U = self.initialize_state()
    
        # Pas CFL initial (informatif / utile pour debug)
        dt_initial = self.compute_initial_timestep(U)
    
        t = 0.0
        step = 0
        max_steps = self.cfg.time.max_steps
        method = self.cfg.time.integrator
    
        history = self.create_history()
    
        # Diagnostic initial
        summary0 = conservative_summary(
            U,
            W,
            self.grid,
            gamma=self.cfg.physics.gamma,
        )
        self.append_history(history, t, dt_initial, 0.0, summary0)
    
        if self.cfg.output.print_every >= 0:
            self.print_step(step, t, dt_initial, 0.0, summary0)
    
        # Pour l'adaptatif, on part du CFL initial
        dt = dt_initial
    
        while t < self.cfg.time.t_final and step < max_steps:
    
            if method == "rk4_adaptive":
                if t + dt > self.cfg.time.t_final:
                    dt = self.cfg.time.t_final - t
    
                accepted, U_new, dt_new, err = adaptive_rk4_step(
                    U,
                    dt,
                    self.grid,
                    gamma=self.cfg.physics.gamma,
                    eta=self.cfg.physics.eta,
                    atol=self.cfg.rk.atol,
                    rtol=self.cfg.rk.rtol,
                    safety=self.cfg.rk.safety,
                    min_factor=self.cfg.rk.min_factor,
                    max_factor=self.cfg.rk.max_factor,
                    dt_min=self.cfg.time.dt_min,
                    dt_max=self.cfg.time.dt_max,
                    require_physical=True,
                )
    
                if not accepted:
                    dt = dt_new
                    if dt <= self.cfg.time.dt_min:
                        print("Arrêt : dt a atteint dt_min après rejet.")
                        break
                    continue
    
                U = U_new
                dt_used = dt
                err_used = err
                dt = dt_new
    
            elif method == "rk4":
                dt_used = self.cfg.time.dt_fixed
                if t + dt_used > self.cfg.time.t_final:
                    dt_used = self.cfg.time.t_final - t
    
                U = rk4_step(
                    U,
                    dt_used,
                    self.grid,
                    gamma=self.cfg.physics.gamma,
                    eta=self.cfg.physics.eta,
                )
                err_used = 0.0
    
            elif method == "euler":
                dt_used = self.cfg.time.dt_fixed
                if t + dt_used > self.cfg.time.t_final:
                    dt_used = self.cfg.time.t_final - t
    
                U = euler_step(
                    U,
                    dt_used,
                    self.grid,
                    gamma=self.cfg.physics.gamma,
                    eta=self.cfg.physics.eta,
                )
                err_used = 0.0
    
            else:
                raise ValueError(
                    f"Intégrateur inconnu : {method}. "
                    "Choisir parmi 'euler', 'rk4', 'rk4_adaptive'."
                )
    
            U, W, phi = clean_magnetic_field_conservative(
                U,
                self.grid,
                gamma=self.cfg.physics.gamma,
            )
    
            t += dt_used
            step += 1
    
            summary = conservative_summary(
                U,
                W,
                self.grid,
                gamma=self.cfg.physics.gamma,
            )
    
            self.append_history(history, t, dt_used, err_used, summary)
    
            if (
                self.cfg.output.print_every > 0
                and (step % self.cfg.output.print_every == 0)
            ):
                self.print_step(step, t, dt_used, err_used, summary)
    
            if not summary["is_physical"] or not summary["U_is_physical"]:
                print(f"Arrêt : état non physique détecté à t={t:.6f}, step={step}.")
                break
    
            if summary["has_nan"] or summary["U_has_nan"]:
                print(f"Arrêt : NaN détecté à t={t:.6f}, step={step}.")
                break
    
        W_final = conservative_to_primitive(U, gamma=self.cfg.physics.gamma)
    
        return SimulationResult(
            grid=self.grid,
            U_final=U,
            W_final=W_final,
            history=history,
            t_final=t,
            n_steps=step,
        )
        

        # while t < self.cfg.time.t_final and step < max_steps:
        #     if t + dt > self.cfg.time.t_final:
        #         dt = self.cfg.time.t_final - t

        #     accepted, U_new, dt_new, err = adaptive_rk4_step(
        #         U,
        #         dt,
        #         self.grid,
        #         gamma=self.cfg.physics.gamma,
        #         eta=self.cfg.physics.eta,
        #         atol=self.cfg.rk.atol,
        #         rtol=self.cfg.rk.rtol,
        #         safety=self.cfg.rk.safety,
        #         min_factor=self.cfg.rk.min_factor,
        #         max_factor=self.cfg.rk.max_factor,
        #         dt_min=self.cfg.time.dt_min,
        #         dt_max=self.cfg.time.dt_max,
        #         require_physical=True,
        #     )

        #     # pas rejeté
        #     if not accepted:
        #         dt = dt_new
        #         if dt <= self.cfg.time.dt_min:
        #             print("Arrêt : dt a atteint dt_min après rejet.")
        #             break
        #         continue

        #     # pas accepté
        #     U = U_new

        #     U, W, phi = clean_magnetic_field_conservative(
        #         U,
        #         self.grid,
        #         gamma=self.cfg.physics.gamma,
        #     )

        #     t += dt
        #     step += 1
        #     dt = dt_new

        #     summary = conservative_summary(
        #         U,
        #         W,
        #         self.grid,
        #         gamma=self.cfg.physics.gamma,
        #     )
        #     self.append_history(history, t, dt, err, summary)

        #     if (
        #         self.cfg.output.print_every > 0
        #         and (step % self.cfg.output.print_every == 0)
        #     ):
        #         self.print_step(step, t, dt, err, summary)

        #     # arrêt de sécurité si l'état devient non physique
        #     if not summary["is_physical"] or not summary["U_is_physical"]:
        #         print("Arrêt : état non physique détecté.")
        #         break

        #     if summary["has_nan"] or summary["U_has_nan"]:
        #         print("Arrêt : NaN détecté.")
        #         break

        # W_final = conservative_to_primitive(U, gamma=self.cfg.physics.gamma)

        # return SimulationResult(
        #     grid=self.grid,
        #     U_final=U,
        #     W_final=W_final,
        #     history=history,
        #     t_final=t,
        #     n_steps=step,
        # )