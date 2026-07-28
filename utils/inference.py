from pathlib import Path

import joblib
import torch
import pandas as pd

from utils.preprocessing import preprocess
from utils.pytorch_training import predict_pytorch_model
from utils.pytorch_models import TitanicMLPNet

def create_submission_from_artifact(test_df, cfg):
    """
    Загружает сохранённый _BEST artifact модели автоматически
    или указанный в config вручную и создаёт submission-файл.
    """
    if cfg.inference.use_best_model:
        artifact_files = list(
            (
                Path(cfg.paths.trained_models)
                / cfg.general.experiment_name
            ).glob("*_BEST.joblib")
        )

        if len(artifact_files) != 1:
            raise ValueError(
                f"Expected exactly one BEST artifact, found {len(artifact_files)}"
            )

        artifact_path = artifact_files[0]
    else:    
        artifact_path = (
            Path(cfg.paths.trained_models)
            / cfg.general.experiment_name
            / f"{cfg.inference.model_name}.joblib"
        )

    artifact = joblib.load(artifact_path)

    preprocessing_state = artifact["preprocessing_state"]
    model_name = artifact["model_name"]

    X_test = preprocess(test_df, cfg, preprocessing_state)

    # Разделение на ветки PyTorch и sklearn (разные ф-ции для predictions).
    if artifact["model_type"] == "pytorch":
        # inference использует тот же scaler, который был обучен на full train.
        scaler = artifact.get("scaler")
        if scaler is not None:
            X_test = scaler.transform(X_test)

        checkpoint = torch.load(
            artifact["checkpoint_path"],
            map_location="cpu",
        )

        model = TitanicMLPNet(
            input_dim=checkpoint["input_dim"],
            hidden_dim=checkpoint["model_params"]["hidden_dim"],
            output_dim=checkpoint["output_dim"],
            activation_name=checkpoint["model_params"]["activation"],
            dropout=checkpoint["model_params"].get("dropout", 0.0),
        )

        model.load_state_dict(checkpoint["model_state_dict"])

        predictions = predict_pytorch_model(
            model=model,
            X=X_test,
            dl_cfg=cfg.dl,
        )
    else:
        model = artifact["model"]
        predictions = model.predict(X_test)  

    submission = pd.DataFrame({
        cfg.inference.id_column: test_df[cfg.inference.id_column],
        cfg.inference.prediction_column: predictions.astype(int)
    })

    experiment_dir = (
        Path(cfg.paths.trained_models)
        / cfg.general.experiment_name
    )

    submission_dir = experiment_dir / cfg.inference.submission_dir
    submission_dir.mkdir(parents=True, exist_ok=True)

    submission_path = submission_dir / f"{model_name}_submission.csv"

    submission.to_csv(submission_path, index=False)

    return submission, submission_path





