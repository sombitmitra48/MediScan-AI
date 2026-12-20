"""Log the hyperparameter sweep results (sweep_results_nvo.csv from the Colab sweep notebook) to the local MLflow store.
Usage:  python log_sweep_to_mlflow.py --csv artifacts/sweep_results_nvo.csv"""
import argparse, pandas as pd, mlflow
ap = argparse.ArgumentParser(); ap.add_argument("--csv", default="artifacts/sweep_results_nvo.csv"); ap.add_argument("--store", default="sqlite:///mlflow.db"); a = ap.parse_args()
R = pd.read_csv(a.csv); mlflow.set_tracking_uri(a.store); mlflow.set_experiment("MediScan-Hyperparameter-Sweep")
for _, r in R.iterrows():
    with mlflow.start_run(run_name=r["name"]):
        mlflow.set_tags({"model": "efficientnet_b0", "selection_metric": "validation ROC-AUC (test set not used)", "note": "shortened protocol: 2 head + up to 4 fine-tune epochs"})
        mlflow.log_params({k: r[k] for k in ("lr", "dropout", "bs", "aug", "seed")})
        mlflow.log_metrics({"best_val_auc": float(r["best_val_auc"]), "val_acc_at_best": float(r["val_acc_at_best"]), "val_loss_at_best": float(r["val_loss_at_best"]),
                            "epochs_run": float(r["epochs_run"]), "minutes": float(r["minutes"])})
print("Logged", len(R), "runs. View: python -m mlflow ui --backend-store-uri", a.store)
