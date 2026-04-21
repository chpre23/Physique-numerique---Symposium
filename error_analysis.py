# -*- coding: utf-8 -*-
"""
Created on Sat Apr 18 15:20:30 2026

@author: Chris
"""
from dataclasses import replace
import time
import numpy as np
from tqdm import tqdm

from simulation import MHDSimulation


def relative_rms_error(U_test, U_ref):
    """
    Erreur relative RMS entre deux états finaux.

    Formule :
        err = sqrt(mean((U_test - U_ref)^2)) / sqrt(mean(U_ref^2))

    On ajoute un petit epsilon au dénominateur pour éviter
    une division par zéro.
    """
    num = np.sqrt(np.mean((U_test - U_ref) ** 2))
    den = np.sqrt(np.mean(U_ref ** 2)) + 1.0e-14
    return float(num / den)


def run_with_cfg(cfg):
    """
    Lance une simulation complète avec la configuration cfg.
    """
    sim = MHDSimulation(cfg)
    return sim.run()


def make_cfg_for_method(base_cfg, method, dt_fixed_factor=1.0, rk_tol_factor=1.0):
    """
    Crée une nouvelle config adaptée à la méthode choisie.
    Compatible avec des dataclasses frozen=True.

    Paramètres
    ----------
    base_cfg : SimulationConfig
        Configuration de base.
    method : str
        "euler", "rk4" ou "rk4_adaptive"
    dt_fixed_factor : float
        Facteur multiplicatif appliqué à dt_fixed pour les méthodes
        à pas fixe.
    rk_tol_factor : float
        Facteur multiplicatif appliqué à atol et rtol pour la méthode
        adaptative.
    """
    new_time = replace(
        base_cfg.time,
        integrator=method,
        dt_fixed=base_cfg.time.dt_fixed * dt_fixed_factor,
    )

    new_rk = replace(
        base_cfg.rk,
        atol=base_cfg.rk.atol * rk_tol_factor,
        rtol=base_cfg.rk.rtol * rk_tol_factor,
    )

    # On coupe les prints internes pendant l'analyse d'erreur,
    # pour garder un affichage propre.
    new_output = replace(
        base_cfg.output,
        print_every=-1,
    )

    new_cfg = replace(
        base_cfg,
        time=new_time,
        rk=new_rk,
        output=new_output,
    )

    return new_cfg


def estimate_global_error_for_method(base_cfg, method):
    """
    Estime l'erreur globale finale d'une méthode donnée
    par comparaison avec un run de référence plus précis.

    Pour les méthodes à pas fixe :
        - run test : dt_fixed
        - run ref  : dt_fixed / 2

    Pour RK4 adaptatif :
        - run test : tolérances de base
        - run ref  : tolérances plus strictes
    """
    if method in ("euler", "rk4"):
        cfg_test = make_cfg_for_method(
            base_cfg,
            method,
            dt_fixed_factor=1.0,
            rk_tol_factor=1.0,
        )
        cfg_ref = make_cfg_for_method(
            base_cfg,
            method,
            dt_fixed_factor=0.5,
            rk_tol_factor=1.0,
        )

        dt_used = cfg_test.time.dt_fixed

    elif method == "rk4_adaptive":
        cfg_test = make_cfg_for_method(
            base_cfg,
            method,
            dt_fixed_factor=1.0,
            rk_tol_factor=1.0,
        )
        cfg_ref = make_cfg_for_method(
            base_cfg,
            method,
            dt_fixed_factor=1.0,
            rk_tol_factor=0.01,
        )

        dt_used = "adaptatif"

    else:
        raise ValueError(f"Méthode inconnue : {method}")

    result_test = run_with_cfg(cfg_test)
    result_ref = run_with_cfg(cfg_ref)

    err_rel_rms = relative_rms_error(
        result_test.U_final,
        result_ref.U_final,
    )

    metrics = {
        "method": method,
        "dt_used": dt_used,
        "error_relative_rms": err_rel_rms,
        "n_steps_test": int(result_test.n_steps),
        "n_steps_ref": int(result_ref.n_steps),
    }

    return metrics


def estimate_global_errors_all_methods(base_cfg):
    """
    Estime l'erreur globale pour les 3 méthodes
    et affiche le tableau seulement à la fin.

    Une barre de progression globale est affichée pendant le calcul.
    Le temps affiché correspond uniquement au run test de chaque méthode.
    """
    methods = ["euler", "rk4", "rk4_adaptive"]
    results = []

    total_runs = len(methods) * 2

    with tqdm(total=total_runs, desc="Analyse d'erreur", unit="run") as pbar:
        for method in methods:
            if method in ("euler", "rk4"):
                cfg_test = make_cfg_for_method(
                    base_cfg,
                    method,
                    dt_fixed_factor=1.0,
                    rk_tol_factor=1.0,
                )

                t0 = time.perf_counter()
                result_test = run_with_cfg(cfg_test)
                test_time = time.perf_counter() - t0
                pbar.update(1)

                cfg_ref = make_cfg_for_method(
                    base_cfg,
                    method,
                    dt_fixed_factor=0.5,
                    rk_tol_factor=1.0,
                )

                result_ref = run_with_cfg(cfg_ref)
                pbar.update(1)

                dt_used = cfg_test.time.dt_fixed

            elif method == "rk4_adaptive":
                cfg_test = make_cfg_for_method(
                    base_cfg,
                    method,
                    dt_fixed_factor=1.0,
                    rk_tol_factor=1.0,
                )

                t0 = time.perf_counter()
                result_test = run_with_cfg(cfg_test)
                test_time = time.perf_counter() - t0
                pbar.update(1)

                cfg_ref = make_cfg_for_method(
                    base_cfg,
                    method,
                    dt_fixed_factor=1.0,
                    rk_tol_factor=0.01,
                )

                result_ref = run_with_cfg(cfg_ref)
                pbar.update(1)

                dt_used = "adaptatif"

            else:
                raise ValueError(f"Méthode inconnue : {method}")

            err_rel_rms = relative_rms_error(
                result_test.U_final,
                result_ref.U_final,
            )

            metrics = {
                "method": method,
                "dt_used": dt_used,
                "error_relative_rms": err_rel_rms,
                "n_steps_test": int(result_test.n_steps),
                "n_steps_ref": int(result_ref.n_steps),
                "cpu_time_s": test_time,
            }

            results.append(metrics)

    print("\n===== ESTIMATION DES ERREURS GLOBALES =====")
    print(
        f"{'Méthode':<15} {'Pas utilisé':<15} "
        f"{'Erreur globale (RMS)':<18} {'N pas test':<12} {'N pas ref':<12} "
        f"{'Temps calcul (s)':<16}"
    )
    print("-" * 95)

    for metrics in results:
        dt_str = (
            f"{metrics['dt_used']:.6e}"
            if isinstance(metrics["dt_used"], float)
            else str(metrics["dt_used"])
        )

        print(
            f"{metrics['method']:<15} "
            f"{dt_str:<15} "
            f"{metrics['error_relative_rms']:<18.6e} "
            f"{metrics['n_steps_test']:<12d} "
            f"{metrics['n_steps_ref']:<12d} "
            f"{metrics['cpu_time_s']:<16.6f}"
        )

    return results