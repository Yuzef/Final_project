import argparse
import pandas as pd

from utils.config_loading import load_config
from configs.config import config
from utils.modeling import run_modeling
from utils.train_validation_splitting import iter_preprocessed_folds
from utils.inference import create_submission_from_artifact
from utils.training_visualization import create_training_visualizations

from time import perf_counter
from utils.experiment_logging import(
    save_experiment_logs,
    append_execution_time_to_report,
)

# CLI-запуск с передачей пути к config.yaml ,
# если хотим перезапустить какой-то эксперимент.
# python main.py --config path/to/config.yaml

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    return parser.parse_args()

def main():
    execution_started_at = perf_counter()

    args = parse_args()
    cfg = load_config(args.config)

    train_df = pd.read_csv(cfg.paths.train_csv)

    (
        results_df,
        summary,
        artifact_paths,
        best_model_info,
        training_history_df,
        full_train_history_df,
        model_structures,
    ) = run_modeling(
        df=train_df,
        cfg=cfg,
        folds_iterator=iter_preprocessed_folds,
    )


    print("\nFold results:")
    print(results_df)

    print("\nSummary")
    print(summary)

    print("\nSaved artifacts:")
    for model_name, artifact_path in artifact_paths.items():
        print(f"Model name: {model_name}, Path: {artifact_path}")

    saved_log_paths = save_experiment_logs(
        results_df=results_df,
        summary=summary,
        artifact_paths=artifact_paths,
        best_model_info=best_model_info,
        model_structures=model_structures,
        cfg=cfg,
    )

    visualization_paths = create_training_visualizations(
        results_df=results_df,
        summary=summary,
        training_history_df=training_history_df,
        cfg=cfg,
        full_train_history_df=full_train_history_df,
    )

    print("\nSaved visualizations:")
    for name, path in visualization_paths.items():
        print(f"{name}: {path}")

    if cfg.inference.enabled:
        test_df = pd.read_csv(cfg.paths.test_csv)

        submission, submission_path = create_submission_from_artifact(
            test_df=test_df,
            cfg=cfg,
       )

        print("\nSubmission saved:")
        print(submission_path)
        print(submission.head())

    execution_time_seconds = perf_counter() - execution_started_at
    report_path = append_execution_time_to_report(
        cfg=cfg,
        execution_time_seconds=execution_time_seconds,
    )
    print(
        f"\nTotal execution time: "
        f"{execution_time_seconds:.3f} seconds"
    )

    if report_path is not None:
        print(f"Execution time added to: {report_path}")    


if __name__ == "__main__":
    main()










