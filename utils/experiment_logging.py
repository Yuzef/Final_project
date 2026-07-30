from omegaconf import OmegaConf
import pandas as pd
from pathlib import Path



def save_experiment_logs(
    results_df,
    summary,
    artifact_paths,
    best_model_info,
    model_structures,
    cfg,
):
    """
    Сохраняет config, fold-метрики, summary, пути к artifacts
    и информацию о лучшей модели эксперимента.
    """
    if not cfg.logging.enabled:
        return None
    
    experiment_dir = (
        Path(cfg.paths.trained_models)
        / cfg.general.experiment_name
    )
    experiment_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = {}

    if cfg.logging.save_config:
        saved_config_path = experiment_dir / "config.yaml"
        OmegaConf.save(config=cfg, f=saved_config_path)
        saved_paths["config"] = saved_config_path
    
    if cfg.logging.save_fold_results:
        fold_results_path = experiment_dir / "fold_results.csv"
        results_df.to_csv(fold_results_path, index=False)
        saved_paths["fold_result_path"] = fold_results_path

    if cfg.logging.save_summary:
        summary_path = experiment_dir / "summary.csv"
        # groupby("model_name") делает model_name индексом,
        # поэтому возвращаем его в обычную колонку перед сохранением.
        summary.reset_index().to_csv(summary_path, index=False)
        saved_paths["summary"] = summary_path
    
    if cfg.logging.save_artifact_paths:
        artifact_rows = [
            {
                "model_name": model_name,
                "artifact_path": str(artifact_path),
            }
            for model_name, artifact_path in artifact_paths.items()
        ]

        artifact_paths_df = pd.DataFrame(artifact_rows)

        artifact_paths_file = experiment_dir / "artifacts.csv"
        artifact_paths_df.to_csv(artifact_paths_file, index=False)
        saved_paths["artifact_paths"] = artifact_paths_file
    
    if cfg.logging.save_best_model:
        best_model_path = experiment_dir / "best_model.csv"

        best_model_df = pd.DataFrame([{
            "model_name": best_model_info["model_name"],
            "mean_score": best_model_info["mean_score"],
            "std_score": best_model_info["std_score"],
            "best_artifact_path": str(best_model_info["best_artifact_path"]),
            "full_train_epochs": best_model_info.get("full_train_epochs"),
        }])

        best_model_df.to_csv(best_model_path, index=False)
        saved_paths["best_model"] = best_model_path
    
    if cfg.logging.save_readable_report:
        report_path = save_readable_report(
            results_df=results_df,
            summary=summary,
            best_model_info=best_model_info,
            model_structures=model_structures,
            experiment_dir=experiment_dir,
        )

        saved_paths["readable_report"] = report_path

    return saved_paths

def save_readable_report(
    results_df,
    summary,
    best_model_info,
    model_structures,
    experiment_dir,
):
    """
    Сохраняет человекочитаемый отчёт по результатам эксперимента.
    """
    report_path = experiment_dir / "experiment_report.txt"

    lines = []

    for model_name, model_results in results_df.groupby("model_name"):
        lines.append(f"{model_name}:")

        if model_name == best_model_info["model_name"]:
            lines.append("BEST MODEL")

        model_type = model_results["model_type"].iloc[0]
        params = model_results["params"].iloc[0]

        lines.append(f"model_type: {model_type}")
        lines.append(f"params: {params}")
        if (
            model_type == "pytorch"
            and best_model_info.get("full_train_epochs") is not None
        ):
            lines.append(
                f"full_train_epochs: "
                f"{best_model_info['full_train_epochs']}"
            )
        
        model_structure = model_structures.get(model_name)

        if model_structure is not None:
            lines.append("network_structure:")
            lines.extend(model_structure.splitlines())
            lines.append("")

        for row in model_results.sort_values("fold").itertuples(index=False):
            lines.append(
                f"fold {row.fold + 1}: {row.metric} = {row.score:.6f}"
            )
        
        summary_row = summary.loc[model_name]

        lines.append(f"mean: {summary_row['mean']:.6f}")
        lines.append(f"std: {summary_row['std']:.6f}")
        lines.append("-------------------")
        lines.append("")
    
    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return report_path

def append_execution_time_to_report(cfg, execution_time_seconds):
    """
    Добавляет полное время выполнения программы
    в человекочитаемый отчёт эксперимента.
    """
    if not cfg.logging.enabled:
        return None
    
    if not cfg.logging.save_readable_report:
        return None

    experiment_dir = (
        Path(cfg.paths.trained_models)
        / cfg.general.experiment_name
    )

    report_path = experiment_dir / "experiment_report.txt"

    if not report_path.exists():
        raise FileNotFoundError(
            f"Experiment report was not found: {report_path}"
        )
    # divmod сразу возвращает целое и остаток:
    # divmod(a, b) -> (a // b, a % b) 
    total_minutes, seconds = divmod(execution_time_seconds, 60)
    hours, minutes = divmod(int(total_minutes), 60)

    formatted_time = (
        # 0-недостающие позиции заполняются нулями;
        # 2-минимум два символа;
        # d-целое число;
        # f—число с плавающей точкой;
        # .3—три цифры после точки.
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds:06.3f}"
    )
    # formatted_time = "01:02:07.416"

    with report_path.open(
        mode="a",
        encoding="utf-8",
    ) as report_file:
        report_file.write(
            f"\nExecution time:\n"
            f"formatted: {formatted_time}\n"
            f"total_seconds: {execution_time_seconds:.3f}\n"
        )
        
    return report_path










