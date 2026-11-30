"""Run a Safe Active Learning (SAL) campaign on the simulated rectification model."""

from sal import SAL

T_BOUNDS = (300.0, 600.0)  # temperature, degC
G_BOUNDS = (0.0, 1000.0)   # H2 concentration, ppm

SEED_TS = [310.0, 315.0, 330.0, 340.0]
SEED_GS = [100.0, 200.0, 50.0, 0.0]


if __name__ == "__main__":
    sal = SAL(log_folder="sal_logs_simulation")

    train_X, train_Y, gp = sal.run_sal(
        train_X=None,
        train_Y=None,
        T_bounds=T_BOUNDS,
        G_bounds=G_BOUNDS,
        seed_Ts=SEED_TS,
        seed_Gs=SEED_GS,
        use_log_lcb=True,
        safety_threshold=10.0,
        beta=3.5,
        iterations=100,
        iterations_2=100,
        t_horizon=20.0,
        t_step=1.0,
        T_step=5,
        G_step=50,
        enable_tr=True,
        initial_tr_dT=25.0,
        initial_tr_dG=100.0,
        tr_warmup_iters=3,
        tr_dT=50.0,
        tr_dG=200.0,
        tau_final=1.0,
        tau_half_life=3.8,
        sal_models_folder="sal_models_simulation",
        sal_surfaces_folder="sal_surfaces_simulation",
    )

    print("\n=== Simulation Complete ===")
    print(f"Total samples collected (seeds + active learning): {len(train_X)}")
    print("Final Training X:")
    print(train_X)
    print("Final Training Y (rectification R):")
    print(train_Y)
