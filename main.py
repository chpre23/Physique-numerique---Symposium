from config import SimulationConfig
from simulation import MHDSimulation
from output import make_run_directory, save_run_result
from visualization import plot_midplane_fields, save_standard_figures

from config import SimulationConfig
from error_analysis import estimate_global_errors_all_methods
import os


def main():
    # ========================================================
    # 1) Configuration
    # ========================================================
    cfg = SimulationConfig()

    save_outputs = True
    save_figures = True
    run_name = "lam1p01"

    # ========================================================
    # 2) Préparer la simulation et l'état initial
    # ========================================================
    sim = MHDSimulation(cfg)
    W0, U0 = sim.initialize_state()

    # ========================================================
    # 3) Créer le dossier de sortie
    # ========================================================
    run_dir = None
    figures_dir = None

    if save_outputs:
        run_dir = make_run_directory(base_dir="outputs", run_name=run_name)
        figures_dir = os.path.join(run_dir, "figures")

    # ========================================================
    # 4) Sauvegarder la figure de l'état initial
    # ========================================================
    if save_figures and figures_dir is not None:
        plot_midplane_fields(
            sim.grid,
            W0,
            show=False,
            save_path=os.path.join(figures_dir, "midplane_fields_initial.png"),
        )

        print("\nFigure initiale enregistrée dans :")
        print(os.path.join(figures_dir, "midplane_fields_initial.png"))

    # ========================================================
    # 5) Lancer la simulation
    # ========================================================
    print("====================================================")
    print("Lancement de la simulation MHD")
    print("====================================================")

    result = sim.run()

    print("\n====================================================")
    print("Simulation terminée")
    print("====================================================")
    print(f"Temps final atteint : {result.t_final:.6f}")
    print(f"Nombre de pas      : {result.n_steps}")

    # ========================================================
    # 6) Sauvegarder les résultats du run
    # ========================================================
    if save_outputs:
        paths = save_run_result(result, cfg, run_dir)

        print("\nRésultats sauvegardés dans :")
        print(run_dir)

        print("\nFichiers enregistrés :")
        for key, value in paths.items():
            print(f"  {key:12s} -> {value}")

    # ========================================================
    # 7) Sauvegarder les figures de l'état final + historiques
    # ========================================================
    if save_figures and figures_dir is not None:
        save_standard_figures(
            result.grid,
            result.W_final,
            result.history,
            output_dir=figures_dir,
        )

        # Renommer la coupe du plan médian final
        src = os.path.join(figures_dir, "midplane_fields.png")
        dst = os.path.join(figures_dir, "midplane_fields_final.png")

        if os.path.exists(src):
            if os.path.exists(dst):
                os.remove(dst)
            os.rename(src, dst)

        print("\nFigures enregistrées dans :")
        print(figures_dir)
    
    # #========================================================
    # #8) Estime l'erreur numérique de chaque méthode (optionnel)
    # #========================================================        
    # results = estimate_global_errors_all_methods(cfg)

    # print("\nRésultats bruts :")
    # for r in results:
    #     print(r)


if __name__ == "__main__":
    main()