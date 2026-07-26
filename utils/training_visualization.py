# model_name, fold, epoch, train_loss, train_accuracy, valid_loss, valid_accuracy
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

def get_plots_dir(cfg):
    experiment_dir = Path(cfg.paths.trained_models) / cfg.general.experiment_name
    plots_dir = experiment_dir / cfg.paths.plots_dir
    plots_dir.mkdir(parents=True, exist_ok=True)

    return plots_dir

def save_training_history(training_history_df, cfg):
    if training_history_df.empty:
        return None
    
    plots_dir = get_plots_dir(cfg)

    history_path = plots_dir / "training_history.csv"
    training_history_df.to_csv(history_path, index=False)
    
    return history_path

def plot_training_metric(training_history_df, cfg, metric_name):
    plots_dir = get_plots_dir(cfg)

    train_column = f"train_{metric_name}"
    valid_column = f"valid_{metric_name}"

    if train_column not in training_history_df.columns:
        return None
    
    sns.set_theme(style=cfg.visualization.style)

    model_name = training_history_df["model_name"].iloc[0]

    plt.figure(figsize=(10, 6))
    
    if cfg.visualization.training_curves.plot_train:
        for fold, fold_history in training_history_df.groupby("fold"):
            plt.plot(
                fold_history["epoch"],
                fold_history[train_column],
                marker="o",
                linestyle="-",
                label=f"fold {fold} train",
            )
        
            if (
                cfg.visualization.training_curves.plot_valid
                and valid_column in fold_history.columns
            ):
                valid_history = fold_history.dropna(subset=[valid_column])

                if not valid_history.empty:
                    plt.plot(
                        valid_history["epoch"],
                        valid_history[valid_column],
                        marker="s",
                        linestyle="--",
                        label=f"fold {fold} valid",
                    )
        
    plt.title(f"{model_name}: {metric_name} by epoch")
    plt.xlabel("Epoch")
    plt.ylabel(metric_name)
    plt.legend()
    plt.tight_layout()

    plot_path = plots_dir / f"{model_name}_{metric_name}_curves.png"
    plt.savefig(plot_path, dpi=cfg.visualization.figure_dpi)

    if cfg.visualization.show_plots:
        plt.show()

    plt.close()

    return plot_path

def plot_training_curves(training_history_df, cfg):
    if training_history_df.empty:
        return []

    if not cfg.visualization.save_training_curves:
        return []
    
    saved_paths = []

    for metric_name in cfg.visualization.training_curves.metrics:
        plot_path = plot_training_metric(
            training_history_df=training_history_df,
            cfg=cfg,
            metric_name=metric_name,
        )

        if plot_path is not None:
            saved_paths.append(plot_path)
    
    return saved_paths

def plot_full_train_curves(full_train_history_df, cfg):
    if full_train_history_df is None or full_train_history_df.empty:
        return []

    plots_dir = get_plots_dir(cfg)
    sns.set_theme(style=cfg.visualization.style)

    saved_paths = []
    model_name = full_train_history_df["model_name"].iloc[0]

    for metric_name in ["loss", "accuracy"]:
        column = f"train_{metric_name}"

        plt.figure(figsize=(10, 6))
        plt.plot(
            full_train_history_df["epoch"],
            full_train_history_df[column],
            marker="o",
            linestyle="-",
            label=f"full_train_{metric_name}",
            )

        plt.title(f"{model_name}: full train {metric_name}")
        plt.xlabel("Epoch")
        plt.ylabel(metric_name)
        plt.legend()
        plt.tight_layout()

        plot_path = plots_dir / f"{model_name}_full_train_{metric_name}_curve.png"
        plt.savefig(plot_path, dpi=cfg.visualization.figure_dpi)

        if cfg.visualization.show_plots:
            plt.show()

        plt.close()
        saved_paths.append(plot_path)

    return saved_paths


def plot_fold_scores(results_df, cfg):
    if results_df.empty:
        return None

    if not cfg.visualization.save_fold_scores:
        return None
    
    plots_dir = get_plots_dir(cfg)

    sns.set_theme(style=cfg.visualization.style)

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=results_df,
        x="fold",
        y="score",
        hue="model_name",
    )

    plt.title("Validation score by fold")
    plt.xlabel("Fold")
    plt.ylabel("Score")
    plt.tight_layout()

    plot_path = plots_dir / "fold_scores.png"
    plt.savefig(plot_path, dpi=cfg.visualization.figure_dpi)

    if cfg.visualization.show_plots:
        plt.show()
    
    plt.close()

    return plot_path

def plot_summary_with_std(summary, cfg):
    if summary.empty:
        return None

    if not cfg.visualization.save_summary_bar:
        return None
    
    plots_dir = get_plots_dir(cfg)
    summary_df = summary.reset_index()

    plt.figure(figsize=(10, 6))

    plt.bar(
        summary_df["model_name"],
        summary_df["mean"],
        yerr=summary_df["std"],
        capsize=6,
    )

    plt.title("Mean validation score with std")
    plt.xlabel("Model")
    plt.ylabel("Mean score")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    plot_path = plots_dir / "summary_mean_std.png"
    plt.savefig(plot_path, dpi=cfg.visualization.figure_dpi)

    if cfg.visualization.show_plots:
        plt.show()

    plt.close()

    return plot_path

def create_training_visualizations(
    results_df,
    summary,
    training_history_df,
    cfg,
    full_train_history_df=None
    ):
    if not cfg.visualization.enabled:
        return {}
    
    saved_paths = {}

    history_path = save_training_history(
        training_history_df=training_history_df,
        cfg=cfg,
    )

    if history_path is not None:
        saved_paths["training_history"] = history_path

    curve_paths = plot_training_curves(
        training_history_df=training_history_df,
        cfg=cfg,
    )

    saved_paths["training_curves"] = curve_paths

    fold_scores_path = plot_fold_scores(
        results_df=results_df,
        cfg=cfg,
    )
    
    if fold_scores_path is not None:
        saved_paths["fold_scores"] = fold_scores_path
    
    summary_path = plot_summary_with_std(
        summary=summary,
        cfg=cfg,
    )

    if summary_path is not None:
        saved_paths["summary_bar"] = summary_path

    full_train_curve_paths = plot_full_train_curves(
        full_train_history_df=full_train_history_df,
        cfg=cfg,
    )

    saved_paths[f"full_train_curves"] = full_train_curve_paths

    return saved_paths


    



