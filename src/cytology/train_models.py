"""Slide-grouped training and evaluation for cytology classification.

Description:
    Splits cells by source slide (StratifiedGroupKFold) to prevent data leakage,
    selects the top 22 features via mutual information, benchmarks four
    classifiers, and calibrates binary screening thresholds using Youden's J.

Inputs:
    - results/cytology/cytology_features.csv

Outputs:
    - models/cytology_classifier.joblib
    - results/cytology/cytology_feature_selection.csv
    - results/cytology/cytology_model_comparison.csv
    - results/cytology/cytology_confusion_matrix.png
    - results/cytology/cytology_roc_pr_youden.png

Usage:
    python src/cytology/train_models.py
"""

from functools import partial
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    classification_report,
    confusion_matrix,
)

ROOT_DIR = Path(__file__).resolve().parents[2]


def load_features_with_groups(
    csv_path: Path,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, LabelEncoder]:
    if not csv_path.exists():
        raise FileNotFoundError(f"No existe {csv_path}. Corre primero features.py.")

    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c not in ("image_id", "class")]

    X = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    le = LabelEncoder()
    y = le.fit_transform(df["class"])

    # Agrupamos por imagen completa original (ej. '001_01' -> '001') para evitar fuga
    parent_img = df["image_id"].astype(str).str.split("_").str[0]
    groups = (df["class"].astype(str) + "_" + parent_img).values

    return X, y, groups, le


def build_candidate_models(k_features: int = 22, random_state: int = 42) -> dict[str, Pipeline]:
    mi_func = partial(mutual_info_classif, random_state=random_state)
    svm_base = SVC(C=3.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=random_state)

    return {
        "SVM (RBF)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("selector", SelectKBest(score_func=mi_func, k=k_features)),
            ("clf", CalibratedClassifierCV(svm_base, cv=3)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("selector", SelectKBest(score_func=mi_func, k=k_features)),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                min_samples_split=4,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=1,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("selector", SelectKBest(score_func=mi_func, k=k_features)),
            ("clf", GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.08,
                max_depth=4,
                random_state=random_state,
            )),
        ]),
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("selector", SelectKBest(score_func=mi_func, k=k_features)),
            ("clf", LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            )),
        ]),
    }


def compute_mutual_info_ranking(
    X_train: pd.DataFrame, y_train: np.ndarray, k_selected: int = 22, random_state: int = 42
) -> pd.DataFrame:
    X_imp = SimpleImputer(strategy="median").fit_transform(X_train)
    mi_scores = mutual_info_classif(X_imp, y_train, random_state=random_state)

    mi_df = (
        pd.DataFrame({
            "feature": X_train.columns,
            "mutual_information": np.round(mi_scores, 4),
        })
        .sort_values("mutual_information", ascending=False)
        .reset_index(drop=True)
    )
    mi_df["selected_top_k"] = mi_df.index < k_selected
    return mi_df


def plot_multiclass_summary(
    cm: np.ndarray,
    class_names: list[str],
    mi_df: pd.DataFrame,
    best_model_name: str,
    out_path: Path,
) -> None:
    short_names = [c.replace("Superficial-Intermediate", "Sup-Interm") for c in class_names]
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, (ax_cm, ax_mi) = plt.subplots(1, 2, figsize=(14, 5.6))

    im = ax_cm.imshow(cm_norm, interpolation="nearest", cmap="YlGn", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    ax_cm.set(
        xticks=np.arange(len(short_names)),
        yticks=np.arange(len(short_names)),
        xticklabels=short_names,
        yticklabels=short_names,
        ylabel="Clase Real (SIPaKMeD)",
        xlabel="Clase Predicha",
        title=f"Matriz de Confusión ({best_model_name})",
    )
    plt.setp(ax_cm.get_xticklabels(), rotation=25, ha="right")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax_cm.text(
                j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)",
                ha="center", va="center", color=color, fontsize=8.5
            )

    top_mi = mi_df.head(15).iloc[::-1]
    ax_mi.barh(top_mi["feature"], top_mi["mutual_information"], color="#2E8B57", alpha=0.88)
    ax_mi.set_xlabel("Información Mutua (nats)")
    ax_mi.set_title("Top 15 Descriptores por Información Mutua")
    ax_mi.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def evaluate_binary_youden_curves(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: list[str],
    out_path: Path,
    k_features: int = 22,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    # Binario: Normal/Benigno (0) vs Atipia/Lesión: Koilocytotic y Dyskeratotic (1)
    abnormal_classes = {"Koilocytotic", "Dyskeratotic"}
    abnormal_idx = {i for i, name in enumerate(class_names) if name in abnormal_classes}

    y_train_bin = np.array([1 if y in abnormal_idx else 0 for y in y_train])
    y_test_bin = np.array([1 if y in abnormal_idx else 0 for y in y_test])

    all_models = build_candidate_models(k_features=k_features, random_state=random_state)
    binary_models = {
        "SVM (RBF)": all_models["SVM (RBF)"],
        "Random Forest": all_models["Random Forest"],
    }

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13.5, 5.5))
    colors = {"SVM (RBF)": "#1B7837", "Random Forest": "#D95F02"}
    summary_metrics: dict[str, dict[str, float]] = {}

    for name, pipe in binary_models.items():
        pipe.fit(X_train, y_train_bin)
        y_scores = pipe.predict_proba(X_test)[:, 1]

        fpr, tpr, thresholds = roc_curve(y_test_bin, y_scores)
        roc_auc = roc_auc_score(y_test_bin, y_scores)

        # Índice de Youden: J = Sensibilidad + Especificidad - 1
        youden_j = tpr - fpr
        best_idx = int(np.argmax(youden_j))

        opt_thresh = float(thresholds[best_idx])
        opt_sens = float(tpr[best_idx])
        opt_spec = float(1.0 - fpr[best_idx])
        opt_j = float(youden_j[best_idx])

        precision, recall, _ = precision_recall_curve(y_test_bin, y_scores)
        avg_prec = average_precision_score(y_test_bin, y_scores)

        summary_metrics[name] = {
            "binary_roc_auc": round(float(roc_auc), 4),
            "binary_pr_auc": round(float(avg_prec), 4),
            "youden_index_J": round(opt_j, 4),
            "optimal_threshold": round(opt_thresh, 4),
            "sensitivity_at_youden": round(opt_sens, 4),
            "specificity_at_youden": round(opt_spec, 4),
        }

        ax_roc.plot(
            fpr, tpr, color=colors[name], lw=2.2,
            label=f"{name} (AUC={roc_auc:.3f}, J={opt_j:.3f})"
        )
        ax_roc.scatter(
            fpr[best_idx], tpr[best_idx], color=colors[name], s=70, zorder=5,
            edgecolors="black",
            label=f"  Umbral {name}: {opt_thresh:.2f} (Sens {opt_sens*100:.1f}%, Esp {opt_spec*100:.1f}%)"
        )

        ax_pr.plot(
            recall, precision, color=colors[name], lw=2.2,
            label=f"{name} (AP={avg_prec:.3f})"
        )

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Azar (AUC=0.500)")
    ax_roc.set_xlabel("Tasa de Falsos Positivos (1 - Especificidad)")
    ax_roc.set_ylabel("Sensibilidad")
    ax_roc.set_title("Curva ROC y Umbral de Youden (Normal vs. Anormal)")
    ax_roc.legend(loc="lower right", fontsize=8.5)
    ax_roc.grid(True, linestyle="--", alpha=0.35)

    baseline_pos = float(y_test_bin.mean())
    ax_pr.axhline(baseline_pos, color="#B2182B", linestyle="--", lw=1, label=f"Base ({baseline_pos:.2f})")
    ax_pr.set_xlabel("Sensibilidad (Recall)")
    ax_pr.set_ylabel("Precisión")
    ax_pr.set_title("Curva Precision-Recall (Detección de Atipia)")
    ax_pr.legend(loc="lower left", fontsize=9)
    ax_pr.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    return summary_metrics


def train_and_evaluate(
    features_csv: Path, results_dir: Path, models_dir: Path, k_features: int = 22
) -> pd.DataFrame:
    X, y, groups, le = load_features_with_groups(features_csv)
    class_names = list(le.classes_)

    # Split 80/20 agrupado por imagen completa original
    outer_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(outer_sgkf.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]

    print(
        f"Partición agrupada: {len(X_train)} células ({len(np.unique(groups_train))} imágenes) train | "
        f"{len(X_test)} células ({len(np.unique(groups[test_idx]))} imágenes) test"
    )

    mi_df = compute_mutual_info_ranking(X_train, y_train, k_selected=k_features, random_state=42)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    mi_df.to_csv(results_dir / "cytology_feature_selection.csv", index=False)

    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    models = build_candidate_models(k_features=k_features, random_state=42)

    comparison_rows = []
    best_model_name = ""
    best_f1 = -1.0
    best_pipeline = None
    best_preds = None

    for name, pipe in models.items():
        print(f"Evaluando {name}...")
        cv_f1 = cross_val_score(
            pipe, X_train, y_train, groups=groups_train, cv=inner_cv, scoring="f1_macro", n_jobs=1
        )
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        roc_auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")

        comparison_rows.append({
            "model": name,
            "selected_features": k_features,
            "grouped_cv_f1_mean": round(float(cv_f1.mean()), 4),
            "grouped_cv_f1_std": round(float(cv_f1.std()), 4),
            "test_accuracy": round(float(acc), 4),
            "test_f1_macro": round(float(f1_macro), 4),
            "test_roc_auc_ovr": round(float(roc_auc), 4),
        })

        if f1_macro > best_f1:
            best_f1 = f1_macro
            best_model_name = name
            best_pipeline = pipe
            best_preds = y_pred

    comp_df = pd.DataFrame(comparison_rows).sort_values("test_f1_macro", ascending=False)
    comp_df.to_csv(results_dir / "cytology_model_comparison.csv", index=False)

    cm = confusion_matrix(y_test, best_preds)
    plot_multiclass_summary(
        cm=cm,
        class_names=class_names,
        mi_df=mi_df,
        best_model_name=best_model_name,
        out_path=results_dir / "cytology_confusion_matrix.png",
    )

    binary_summary = evaluate_binary_youden_curves(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        class_names=class_names,
        out_path=results_dir / "cytology_roc_pr_youden.png",
        k_features=k_features,
        random_state=42,
    )

    selected_names = mi_df.loc[mi_df["selected_top_k"], "feature"].tolist()
    artifact = {
        "model_name": best_model_name,
        "pipeline": best_pipeline,
        "label_encoder": le,
        "feature_names": list(X.columns),
        "selected_features": selected_names,
        "class_names": class_names,
        "binary_youden_metrics": binary_summary,
    }
    joblib.dump(artifact, models_dir / "cytology_classifier.joblib")

    print("\n--- Comparativa Multiclase (Partición Agrupada - Top 22 MI) ---")
    print(comp_df.to_string(index=False))
    print(f"\nMejor modelo: {best_model_name} (F1-Macro = {best_f1:.4f})")
    print("\nReporte por clase:")
    print(classification_report(y_test, best_preds, target_names=class_names, digits=3))

    print("--- Evaluación Binaria (Normal vs. Anormal) y Umbral de Youden ---")
    print(pd.DataFrame(binary_summary).T.to_string())

    return comp_df


if __name__ == "__main__":
    csv_file = ROOT_DIR / "results" / "cytology" / "cytology_features.csv"
    out_results = ROOT_DIR / "results" / "cytology"
    out_models = ROOT_DIR / "models"

    train_and_evaluate(csv_file, out_results, out_models, k_features=22)