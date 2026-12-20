"""Log the recorded MediScan training runs to a local MLflow store (no retraining).

Usage:   python log_to_mlflow.py --artifacts artifacts [--with-weights]
View:    mlflow ui --backend-store-uri sqlite:///mlflow.db     (then open http://localhost:5000)

Everything logged comes from files produced by the training notebook (history CSVs, test_metrics_nvo.json,
model_comparison_nvo.csv, plots). Hyperparameters are the settings used in MediScan_v2_Normal_vs_Opacity.ipynb.
"""
import argparse, glob, json, os
import pandas as pd
import mlflow

ap = argparse.ArgumentParser()
ap.add_argument("--artifacts", default="artifacts"); ap.add_argument("--store", default="sqlite:///mlflow.db")
ap.add_argument("--with-weights", action="store_true", help="also upload the .pt checkpoints (about 110 MB)")
a = ap.parse_args(); ART = a.artifacts
P = lambda n: os.path.join(ART, n)

metrics = json.load(open(P("test_metrics_nvo.json")))
cmp_ = pd.read_csv(P("model_comparison_nvo.csv"), index_col=0)
WEIGHTS = {"resnet50": "IMAGENET1K_V2", "efficientnet_b0": "IMAGENET1K_V1"}
STAGE2 = {"resnet50": "layer4", "efficientnet_b0": "features.6-8"}

mlflow.set_tracking_uri(a.store)
mlflow.set_experiment("MediScan-Normal-vs-LungOpacity")
common_tags = {"dataset": "RSNA Pneumonia Detection Challenge Stage 2", "task": metrics["task"],
               "status": "research prototype, not clinically validated"}

def log_files(names):
    for n in names:
        if os.path.exists(P(n)): mlflow.log_artifact(P(n))

for k in ("resnet50", "efficientnet_b0"):
    hp = P(f"{k}_nvo_history.csv")
    if not os.path.exists(hp): print("skip (no history):", k); continue
    H = pd.read_csv(hp); lrs = H.groupby("stage", sort=False).lr.first().to_dict(); best = H.loc[H.val_auc.idxmax()]
    with mlflow.start_run(run_name=f"{k}_nvo"):
        mlflow.set_tags({**common_tags, "model": k, "role": "training run"})
        mlflow.log_params({"architecture": k, "pretrained_weights": WEIGHTS[k], "image_size": metrics["size"], "batch_size": 32,
                           "optimizer": "Adam", "lr_stage1_head": f"{list(lrs.values())[0]:g}", "lr_stage2_finetune": f"{list(lrs.values())[-1]:g}",
                           "stage2_unfrozen": STAGE2[k], "dropout": 0.3, "label_smoothing": 0.05, "class_weighted_ce": True,
                           "scheduler": "ReduceLROnPlateau(mode=max on val AUC, factor=0.5, patience=1)", "early_stopping_patience": 3,
                           "augmentation": "rot±7, translate≤5%, scale .95-1.05, brightness/contrast ±10%, no flip", "mixed_precision": True,
                           "seed": metrics["seed"], "epochs_run": len(H), "n_train": metrics["n"]["train"], "n_val": metrics["n"]["val"], "n_test": metrics["n"]["test"]})
        for i, r in H.iterrows():
            mlflow.log_metrics({c: float(r[c]) for c in ("train_loss", "train_acc", "val_loss", "val_acc", "val_auc", "lr", "sec")}, step=int(i) + 1)
        mlflow.log_metrics({"best_val_auc": float(best.val_auc), "val_acc_at_best": float(best.val_acc), "val_loss_at_best": float(best.val_loss),
                            "train_seconds": float(metrics["training"][k]["train_seconds"])})
        if k in cmp_.index:
            for m_ in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc"): mlflow.log_metric(f"test_{m_}", float(cmp_.loc[k, m_]))
            mlflow.log_metric("test_threshold", float(cmp_.loc[k, "threshold"]))
        if k in metrics.get("latency_ms_mean_median", {}):
            mlflow.log_metrics({"latency_ms_mean_t4": metrics["latency_ms_mean_median"][k][0], "latency_ms_median_t4": metrics["latency_ms_mean_median"][k][1]})
        log_files([f"{k}_nvo_history.csv", "curves_nvo.png"])
        if a.with_weights and os.path.exists(P(f"{k}_nvo_best.pt")): mlflow.log_artifact(P(f"{k}_nvo_best.pt"))
        print("logged", k)

with mlflow.start_run(run_name="ensemble_nvo_final"):
    t = metrics["test"]
    mlflow.set_tags({**common_tags, "model": "ensemble", "role": "final model (selected on validation AUC)"})
    mlflow.log_params({"members": "resnet50 + efficientnet_b0 (mean of probabilities)", "decision_threshold": round(metrics["threshold"], 4),
                       "threshold_rule": "maximise balanced accuracy on validation", "selected_by": "validation ROC-AUC", "image_size": metrics["size"], "seed": metrics["seed"]})
    mlflow.log_metrics({f"test_{m_}": float(t[m_]) for m_ in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc")})
    mlflow.log_metrics({f"test_{m_}": float(t[m_]) for m_ in ("tn", "fp", "fn", "tp")})
    mlflow.log_metrics({f"val_auc_{k}": float(v) for k, v in metrics["val_auc"].items()})
    mlflow.log_metric("notnormal_flagged_as_opacity", float(metrics["notnormal_flagged_as_opacity"]))
    log_files(["test_metrics_nvo.json", "model_comparison_nvo.csv", "confusion_matrix_nvo.png", "roc_nvo.png", "comparison_nvo.png", "gradcam_grid_nvo.png", "requirements_versions.txt"])
    for f in sorted(glob.glob(P("gradcam/*.png"))): mlflow.log_artifact(f, "gradcam")
    print("logged ensemble")
print("Done. View with:  mlflow ui --backend-store-uri", a.store)
