from pathlib import Path
from platform import architecture

import joblib
import torch
import pandas as pd

from utils.preprocessing import preprocess
from utils.pytorch_training import predict_pytorch_model
from utils.pytorch_models import TitanicMLPNet, TitanicEmbeddingMLPNet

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
        checkpoint = torch.load(
            artifact["checkpoint_path"],
            map_location="cpu",
        )

        feature_metadata = checkpoint.get(
            "feature_metadata", artifact.get("feature_metadata")
        )

        model = TitanicMLPNet(
            input_dim=checkpoint["input_dim"],
            hidden_dim=checkpoint["model_params"]["hidden_dim"],
            output_dim=checkpoint["output_dim"],
            activation_name=checkpoint["model_params"]["activation"],
            dropout=checkpoint["model_params"].get("dropout", 0.0),
        )

        # Поддержка старых обычных MLP-артефактов,
        # в которых feature_metadata ещё не сохранялась.
        if feature_metadata is None:
            feature_metadata = {
                "numerical_columns": list(X_test.columns),
                "categorical_columns": [],
                "categorical_cardinalities": {},
            }
        
        numerical_columns = list(
            feature_metadata["numerical_columns"]
        )
        categorical_columns = list(
            feature_metadata["categorical_columns"]
        )
        categorical_cardinalities = dict(
            feature_metadata["categorical_cardinalities"]
        )

        # Scaler обучался только на numerical_columns.
        # Категориальные индексы масштабировать нельзя.
        scaler = artifact.get("scaler")

        if scaler is not None:
            X_test = X_test.copy()

            X_test[numerical_columns] = scaler.transform(
                X_test[numerical_columns]
            )
        
        architecture = checkpoint.get("architecture", "mlp")

        model_params = checkpoint["model_params"]

        if architecture == "mlp":
            model = TitanicMLPNet(
                input_dim=checkpoint["input_dim"],
                hidden_dim=model_params["hidden_dim"],
                output_dim=checkpoint["output_dim"],
                activation_name=model_params["activation"],
                dropout=model_params.get("dropout", 0.0),
            )
        
        elif architecture == "embedding_mlp":
            model = TitanicEmbeddingMLPNet(
                numerical_dim=checkpoint["input_dim"],
                categorical_columns=categorical_columns,
                categorical_cardinalities=(categorical_cardinalities),
                embedding_dims=dict(model_params["embedding_dims"]),
                hidden_dim=model_params["hidden_dim"],
                output_dim=checkpoint["output_dim"],
                activation_name=model_params["activation"],
                dropout=model_params.get("dropout", 0.0),
            )
        
        else:
            raise ValueError(
                "Unknown PyTorch architecture "
                f"in checkpoint: {architecture}"
            )

        model.load_state_dict(checkpoint["model_state_dict"])

        predictions = predict_pytorch_model(
            model=model,
            X=X_test,
            dl_cfg=cfg.dl,
            feature_metadata=feature_metadata
        )

    # ветка для sklearn.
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





