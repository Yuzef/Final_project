import pandas as pd

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (
    RandomForestClassifier, VotingClassifier, StackingClassifier
    )

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pathlib import Path
import joblib
import torch

from utils.preprocessing import fit_preprocessing, preprocess
from utils.ensembles import ProbabilityAveragingClassifier
from utils.pytorch_training import train_pytorch_model

import shutil

def get_enabled_models(cfg):
    """
    Возвращает только те модели из config, у которых enabled=True.
    """

    return [
        model_cfg
        for model_cfg in cfg.modeling.models
        if model_cfg.enabled
    ]

def build_model(model_cfg, cfg, apply_scaling=True):
    """
    Создаёт sklearn-модель по настройкам из config.
    apply_scaling=True Масштабирование вып-ся один раз до ансамбля.
    """
    if model_cfg.type == "logistic_regression":
        params = dict(model_cfg.params)
        params["random_state"] = cfg.general.seed

        model = LogisticRegression(**params)
    
    elif model_cfg.type == "knn":
        params = dict(model_cfg.params)

        model = KNeighborsClassifier(**params)
    
    elif model_cfg.type == "random_forest":
        params = dict(model_cfg.params)
        params["random_state"] = cfg.general.seed
        # "Если не указан уже n_jobs, то возьми из cfg.modeling.n_jobs."
        # Есть возможность поставить какой-то другой n_jobs для конкретной модели. 
        params.setdefault("n_jobs", cfg.modeling.n_jobs)

        model = RandomForestClassifier(**params)

    elif model_cfg.type == "catboost":
        params = dict(model_cfg.params)
        params["random_seed"] = cfg.general.seed
        params.setdefault("thread_count", cfg.modeling.n_jobs)
        # Чтобы CatBoost не печатал длинный лог обучения.
        params.setdefault("verbose", False)
        # Чтобы CatBoost не создавал лишние служебные файлы.
        params.setdefault("allow_writing_files", False)

        model = CatBoostClassifier(**params)
    
    elif model_cfg.type == "lightgbm":
        params = dict(model_cfg.params)

        params["random_state"] = cfg.general.seed
        params.setdefault("n_jobs", cfg.modeling.n_jobs)
        # Убирает лишний лог LightGBM.
        params.setdefault("verbosity", -1)

        model = LGBMClassifier(**params)

    elif model_cfg.type == "xgboost":
        params = dict(model_cfg.params)

        params["random_state"] = cfg.general.seed
        params.setdefault("n_jobs", cfg.modeling.n_jobs)
        params.setdefault("objective", "binary:logistic")
        params.setdefault("eval_metric", "logloss")
        params.setdefault("verbosity", 0)

        model = XGBClassifier(**params)
    
    elif model_cfg.type == "ridge_classifier":
        params = dict(model_cfg.params)
        params["random_state"] = cfg.general.seed

        model = RidgeClassifier(**params)

    elif model_cfg.type == "stacking_classifier":
        member_names = list(model_cfg.params.members)

        models_by_name = {
            candidate_cfg.name: candidate_cfg
            for candidate_cfg in cfg.modeling.models
        }

        unknown_members = [
            member_name
            for member_name in member_names
            if member_name not in models_by_name
        ]

        if unknown_members:
            raise ValueError(
                f"Unknown stacking members: {unknown_members}"
            )

        if len(member_names) != len(set(member_names)):
            raise ValueError(
                "Stacking members must have unique names."
            )
        
        estimators = []

        for member_name in member_names:
            member_cfg = models_by_name[member_name]
            if member_cfg.type == "pytorch":
                raise ValueError(
                "StackingClassifier supports only "
                "sklearn-compatible estimators."
                )
        
            member_model = build_model(
                model_cfg=member_cfg,
                cfg=cfg,
                apply_scaling=False
            )

            estimators.append(
                (member_name, member_model)
            )
    
        final_estimator_cfg = model_cfg.params.final_estimator

        final_estimator = build_model(
            model_cfg=final_estimator_cfg,
            cfg=cfg,
            apply_scaling=False
        )

        model = StackingClassifier(
            estimators=estimators,
            final_estimator=final_estimator,
            cv=model_cfg.params.cv,
            stack_method=model_cfg.params.stack_method,
            passthrough=model_cfg.params.passthrough
        )

    elif model_cfg.type == "voting_classifier":
        params = dict(model_cfg.params)

        member_names = list(params["members"])

        models_by_name = {
            candidate_cfg.name: candidate_cfg
            for candidate_cfg in cfg.modeling.models
        }

        unknown_members = [
            member_name
            for member_name in member_names
            if member_name not in models_by_name
        ]

        if unknown_members:
            raise ValueError(f"Unknown voting members: {unknown_members}")
        
        if len(member_names) != len(set(member_names)):
            raise ValueError(
                "Voting members must have unique names."
            )
        
        estimators = []

        for member_name in member_names:
            member_cfg = models_by_name[member_name]

            if member_cfg.type == "pytorch":
                raise ValueError(
                    "VotingClassifier supports only "
                    "sklearn-compatible estimators. "
                    f"Member '{member_name}' has type 'pytorch'."
                )
            
            member_model = build_model(
                model_cfg=member_cfg,
                cfg=cfg,
                apply_scaling=False
            )

            estimators.append(
                (member_name, member_model)
            )

        model = VotingClassifier(
            estimators=estimators,
            voting=model_cfg.params.voting,
            weights=params.get("weights", None),
        )
    
    elif model_cfg.type == "probability_average":
        member_names = list(model_cfg.params.members)
        
        models_by_name = {
            candidate_cfg.name: candidate_cfg
            for candidate_cfg in cfg.modeling.models
        }

        unknown_members = [
            member_name
            for member_name in member_names
            if member_name not in models_by_name
        ]

        if unknown_members:
            raise ValueError(
                "Unknown ensemble members: "
                f"{unknown_members}"
            )
        
        estimators = []

        for member_name in member_names:
            member_cfg = models_by_name[member_name]

            member_model = build_model(
                model_cfg=member_cfg,
                cfg=cfg,
                apply_scaling=False
            )

            estimators.append(
                (member_name, member_model)
            )
        
        weights = model_cfg.params.get("weights", None)

        model = ProbabilityAveragingClassifier(
            estimators=estimators,
            weights=weights
        )

    else:
        raise ValueError(f"Unknown model type: {model_cfg.type}")
    
    # Для KNN особенно важно!
    if apply_scaling and cfg.modeling.scale_features:
            model = Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    ("model", model),
                ]
            )

    return model

def evaluate_model(model, X_valid, y_valid, cfg):
    """
    Считает метрики на validation-части fold'а.
    """
    metric_name = cfg.metric.name

    if metric_name == "accuracy":
        predictions = model.predict(X_valid)
        # accuracy_score - уже реализована в sklearn
        score = accuracy_score(y_valid, predictions)
    else:
        raise ValueError(f"Unknown metric: {metric_name}")
    
    return {
        "metric": metric_name,
        "score": score,
    }

def save_model_artifact(artifact, cfg, model_name):
    """
    Сохраняет artifact обученного эксперимента в .joblib файл.

    Artifact содержит всё, что нужно для последующего inference:
    обученную модель, preprocessing_state, параметры модели
    и служебную информацию об эксперименте.
    """

    output_dir = Path(
        Path(cfg.paths.trained_models)
        /cfg.general.experiment_name
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = output_dir / f"{model_name}.joblib"

    joblib.dump(artifact, artifact_path)

    return artifact_path

def prepare_pytorch_features(
    X_train,
    X_valid,
    preprocessing_state,
    scale_features,
):
    """
    Подготавливает признаки для обучения PyTorch-модели.

    Функция разделяет признаки на числовые и категориальные на основании
    сохранённого ``preprocessing_state``.

    При использовании one-hot encoding все итоговые признаки считаются
    числовыми. При использовании embeddings категориальные колонки
    сохраняются отдельно как индексы категорий и не масштабируются.

    Если ``scale_features=True``, ``StandardScaler`` обучается только
    на числовых колонках train-выборки. Для validation используется уже
    обученный на train scaler, что предотвращает утечку данных.

    Исходные DataFrame не изменяются: функция работает с их копиями.
    """
    encoding_type = preprocessing_state.get(
        "categorical_encoding_type"
    )

    if encoding_type == "embedding":
        categorical_columns = list(
            preprocessing_state["categorical_output_columns"]
            )
        categorical_cardinalities = dict(
            preprocessing_state["embedding_cardinalities"]
        )
    else:
        # После one-hot все итоговые признаки
        # являются обычными числовыми признаками.
        categorical_columns = []
        categorical_cardinalities = {}

    numerical_columns = [
        column
        for column in X_train.columns
        if column not in categorical_columns
    ]

    feature_metadata = {
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "categorical_cardinalities": categorical_cardinalities
    }

    X_train_prepared = X_train.copy()

    X_valid_prepared = (
        X_valid.copy()
        if X_valid is not None
        else None
    )

    scaler = None

    if scale_features and numerical_columns:
        scaler = StandardScaler()

        X_train_prepared[numerical_columns] = (
            scaler.fit_transform(X_train[numerical_columns])
        )

        if X_valid_prepared is not None:
            X_valid_prepared[numerical_columns] = (
                scaler.transform(X_valid[numerical_columns])
            )
    
    return (
        X_train_prepared,
        X_valid_prepared,
        scaler,
        feature_metadata,
    )


def save_pytorch_model_artifact(artifact, checkpoint, cfg, model_name):
    output_dir = (
        Path(cfg.paths.trained_models)
        / cfg.general.experiment_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / f"{model_name}.pt"
    torch.save(checkpoint, checkpoint_path)

    artifact = dict(artifact)
    artifact["checkpoint_path"] = str(checkpoint_path)

    artifact_path = output_dir / f"{model_name}.joblib"
    joblib.dump(artifact, artifact_path)

    return artifact_path

def select_full_train_epochs_from_cv(training_history_df, cfg):
    # Либо вернёт указанное в config значение, либо auto.
    full_train_epochs = cfg.dl.training.get("full_train_epochs", "auto")

    if full_train_epochs != "auto":
        return int(full_train_epochs)

    if training_history_df.empty:
        raise ValueError("Cannot select full_train_epochs='auto': training history is empty.")

    # Удаляем строки эпох, где validation не считалась.
    model_history = (
        training_history_df.dropna(subset=["valid_accuracy", "valid_loss"])
    )

    epoch_summary = (
        model_history
        .groupby("epoch")
        .agg(
            mean_valid_accuracy=("valid_accuracy", "mean"),
            mean_valid_loss=("valid_loss", "mean"),
        )
        .reset_index()
    )

    if epoch_summary.empty:
        raise ValueError(
            "Cannot select full_train_epochs='auto': no validation metrics were recorded. "
            "Check eval_every_n_epochs and num_epochs."
        )

    best_epoch_row = epoch_summary.sort_values(
        by=["mean_valid_accuracy", "mean_valid_loss"],
        ascending=[False, True],
    ).iloc[0]

    return int(best_epoch_row["epoch"])

def build_pytorch_results_at_epoch(
    training_history_df,
    model_cfg,
    cfg,
    selected_epoch,
):
    """
    После того как мы выбрали количество epoch,
    необходимо отразить какие метрики на этой эпохе.
    Эта ф-ция по номеру лучшей эпохи считает на ней метрики и передает их далее
    для отражения в report experiment.
    """
    selected_epoch_history = (
        training_history_df[
            training_history_df["epoch"] == selected_epoch
        ]
        .sort_values("fold")
    )

    if len(selected_epoch_history) != cfg.validation.n_splits:
        raise ValueError(
            f"Expected {cfg.validation.n_splits} folds at epoch {selected_epoch}, "
            f"found {len(selected_epoch_history)}."
        )


    results = []

    for row in selected_epoch_history.itertuples(index=False):
        results.append({
            "model_name": model_cfg.name,
            "model_type": model_cfg.type,
            "fold": row.fold,
            "params": dict(model_cfg.params),
            "metric": cfg.metric.name,
            "score": row.valid_accuracy,
            "selected_epoch": selected_epoch,
            "selected_valid_loss": row.valid_loss,
        })

    return results


def train_and_save_full_model(df, cfg, model_cfg, num_epochs=None):
    """
    Обучает выбранную модель на всём train.csv и сохраняет готовый artifact.

    Эта функция используется после cross-validation:
    fold'ы нужны для оценки качества, а здесь модель заново обучается на всех
    размеченных данных, чтобы сохранённый artifact можно было напрямую
    использовать для inference.
    """
    preprocessing_state = fit_preprocessing(df, cfg)

    X_train = preprocess(df, cfg, preprocessing_state)
    y_train = df[cfg.validation.target_column]

    # Для sklearn scaler будет None, 
    # потому что sklearn-scaling уже внутри Pipeline.
    scaler = None
    feature_metadata = None
    full_train_history = []
    model_structure = None

    if model_cfg.type == "pytorch":
        (
            X_train_for_model,
            _, # При full train validation нет.
            scaler,
            feature_metadata
        ) = prepare_pytorch_features(
            X_train=X_train,
            X_valid=None,
            preprocessing_state=preprocessing_state,
            scale_features=(cfg.modeling.scale_features)
        )

        model, history, training_info, checkpoint = train_pytorch_model(
            X_train=X_train_for_model,
            y_train=y_train,
            model_cfg=model_cfg,
            dl_cfg=cfg.dl,
            seed=cfg.general.seed,
            feature_metadata=feature_metadata,
            num_epochs=num_epochs,
        )

        model_structure = str(model)

        full_train_history = [
            {
                "model_name": model_cfg.name,
                "model_type": model_cfg.type,
                "stage": "full_train",
                **history_row,
            }
            for history_row in history
        ]
    else:
        model = build_model(model_cfg, cfg)

        if model_cfg.type == "catboost" and "cat_features" in cfg.preprocessing.features:
            model.fit(
                X_train,
                y_train,
                cat_features=list(cfg.preprocessing.features.cat_features),
            )
        else:    
            model.fit(X_train, y_train)

    artifact = {
        "model": model,
        "scaler": scaler,
        "preprocessing_state": preprocessing_state,
        "model_name": model_cfg.name,
        "model_type": model_cfg.type,
        "model_params": dict(model_cfg.params),
        "feature_columns": list(X_train.columns),
        "metric_name": cfg.metric.name,
        "seed": cfg.general.seed,
    }

    if model_cfg.type == "pytorch":
        # Модель будет сохраняться через torch.save
        # в .joblib только служебная информация. 
        artifact.pop("model")
        artifact["training_info"] = training_info
        artifact["feature_metadata"] = feature_metadata

        artifact_path = save_pytorch_model_artifact(
            artifact=artifact,
            checkpoint=checkpoint,
            cfg=cfg,
            model_name=model_cfg.name,
        )

        return artifact_path, full_train_history, model_structure
    
    # sklearn
    artifact_path = save_model_artifact(
        artifact = artifact,
        cfg = cfg,
        model_name = model_cfg.name,
    )

    return artifact_path, full_train_history, model_structure
    
def run_modeling(df, cfg, folds_iterator):
    """
    Запускает все enabled-модели на всех fold'ах.

    Важно:
    fold'ы создаются один раз, и внутри каждого fold'а прогоняются все модели.
    Так мы не пересчитываем preprocessing лишний раз для каждой модели.
    """
    results = []
    training_histories = []
    enabled_models = get_enabled_models(cfg)
    
    pytorch_models = [
        model_cfg
        for model_cfg in enabled_models
        if model_cfg.type == "pytorch"
    ]

    if len(pytorch_models) > 1:
        raise ValueError("Run only one PyTorch model per experiment.")
    
    pytorch_model_cfg = pytorch_models[0] if len(pytorch_models) == 1 else None

    for fold_data in folds_iterator(df, cfg):
        for model_cfg in enabled_models:
            
            # Архитектурно отделяем Pytorch от sklearn 
            # - не используем build_model, если модель типа PyTorch.
            if model_cfg.type == "pytorch":
                (
                    X_train_for_model,
                    X_valid_for_model,
                    _, # scaler отдельного фолда не интересен для запоминания
                       # потом уже инетерсен scaler всей модели
                       # из full train для воспроизводимости.
                    feature_metadata,
                ) = prepare_pytorch_features(
                    X_train=fold_data["X_train"],
                    X_valid=fold_data["X_valid"],
                    preprocessing_state=(
                        fold_data["preprocessing_state"]
                    ),
                    scale_features=(
                        cfg.modeling.scale_features
                    ),
                )

                model, history, best_training_info, _ = train_pytorch_model(
                    X_train=X_train_for_model,
                    y_train=fold_data["y_train"],
                    model_cfg=model_cfg,
                    dl_cfg=cfg.dl,
                    seed=cfg.general.seed,
                    feature_metadata=feature_metadata,
                    X_valid=X_valid_for_model,
                    y_valid=fold_data["y_valid"],
                )

                for history_row in history:
                    training_histories.append({
                        "model_name": model_cfg.name,
                        "model_type": model_cfg.type,
                        "fold": fold_data["fold"],
                        **history_row,
                    })

                continue
            
            # sklearn pipeline.
            model = build_model(model_cfg, cfg)

            if model_cfg.type == "catboost" and "cat_features" in cfg.preprocessing.features:
                model.fit(
                    fold_data["X_train"],
                    fold_data["y_train"],
                    cat_features=list(cfg.preprocessing.features.cat_features),
                )
            else:
                model.fit(
                    fold_data["X_train"],
                    fold_data["y_train"],
                )

            metrics = evaluate_model(
                model,
                fold_data["X_valid"],
                fold_data["y_valid"],
                cfg,
            )

            result = {
                "model_name": model_cfg.name,
                "model_type": model_cfg.type,
                "fold": fold_data["fold"],
                "params": dict(model_cfg.params),
                **metrics,
            }

            results.append(result)
    
    training_history_df = pd.DataFrame(training_histories)

    full_train_epochs = None

    if pytorch_model_cfg is not None:
        full_train_epochs = select_full_train_epochs_from_cv(
            training_history_df=training_history_df,
            cfg=cfg,
        )

        pytorch_results = build_pytorch_results_at_epoch(
            training_history_df=training_history_df,
            model_cfg=pytorch_model_cfg,
            cfg=cfg,
            selected_epoch = full_train_epochs,
        )

        results.extend(pytorch_results)

    results_df = pd.DataFrame(results)

    summary = (
        results_df
        # std - покажет разброс между folds.
        .groupby("model_name")["score"]
        .agg(["mean", "std"])
    )

    artifact_paths = {}
    full_train_histories = []
    model_structures = {}

    for model_cfg in enabled_models:
        (
            artifact_path,
            full_train_history,
            model_structure,
        ) = train_and_save_full_model(
            df=df,
            cfg=cfg,
            model_cfg=model_cfg,
            num_epochs=full_train_epochs,
        )
        artifact_paths[model_cfg.name] = artifact_path
        full_train_histories.extend(full_train_history)

        if model_structure is not None:
            model_structures[model_cfg.name] = model_structure
    
    best_model_info = select_best_model(summary)

    best_artifact_path = save_best_model_copy(
        artifact_paths=artifact_paths,
        best_model_info=best_model_info,
    )

    best_model_info["best_artifact_path"] = best_artifact_path
    best_model_info["full_train_epochs"] = full_train_epochs

    full_train_history_df = pd.DataFrame(full_train_histories)

    return (
        results_df,
        summary,
        artifact_paths,
        best_model_info,
        training_history_df,
        full_train_history_df,
        model_structures,
    )

def select_best_model(summary):
    """
    Выбирает лучшую модель по summary.

    Критерий:
    1. максимальный mean score;
    2. при равенстве mean — минимальный std.
    """
    sorted_summary = summary.sort_values(
        by=["mean", "std"],
        ascending=[False, True],
    )

    best_model_name = sorted_summary.index[0]
    best_row = sorted_summary.loc[best_model_name]

    return {
        "model_name": best_model_name,
        "mean_score":best_row["mean"],
        "std_score": best_row["std"],
    }

def save_best_model_copy(artifact_paths, best_model_info):
    """
    Создаёт копию лучшего artifact с суффиксом _BEST.

    Для sklearn-моделей достаточно скопировать .joblib.
    Для PyTorch artifact состоит из .joblib + .pt checkpoint,
    поэтому дополнительно копируем checkpoint и обновляем путь внутри joblib.
    """
    best_model_name = best_model_info["model_name"]
    source_path = artifact_paths[best_model_name]

    # Удаляем файлы сделанные при таком же эксперименте ранее.
    # Очищаем папку эксперимента при повторном запуске.
    experiment_dir = source_path.parent

    for old_best_path in experiment_dir.glob("*BEST.joblib"):
        old_best_path.unlink()

    for old_best_checkpoint_path in experiment_dir.glob("*_BEST.pt"):
        old_best_checkpoint_path.unlink() 

    # Метод with_name() заменяет только имя файла, оставляя папку.
    best_model_path = source_path.with_name(
        # stem — имя файла без расширения
        f"{source_path.stem}_BEST{source_path.suffix}"
    )

    shutil.copy2(source_path, best_model_path)

    artifact = joblib.load(best_model_path)

    if artifact.get("model_type") != "pytorch":
        return best_model_path
    
    source_checkpoint_path = Path(artifact["checkpoint_path"])
    # У нас одна модель pytorh, т.к. эксперимент один,
    # но, чтобы не ломать старую логику сдеалем её _BEST 
    best_checkpoint_path = source_checkpoint_path.with_name(
        f"{source_checkpoint_path.stem}_BEST{source_checkpoint_path.suffix}"
    )

    shutil.copy2(source_checkpoint_path, best_checkpoint_path)
    # Обновляем путь внутри artifact.
    artifact["checkpoint_path"] = str(best_checkpoint_path)
    # Меняем ссылку внутри .joblib
    joblib.dump(artifact, best_model_path)

    return best_model_path








