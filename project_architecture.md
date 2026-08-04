# Архитектура проекта Titanic Survival Prediction

Документ показывает путь данных от запуска `main.py` до сохранения метрик,
модели и Kaggle submission. Схемы соответствуют текущему коду проекта.

## 1. Общий pipeline

```mermaid
flowchart TD
    CLI["python main.py<br/>или python main.py --config config.yaml"]
    CFG["load_config()<br/>OmegaConf configuration"]
    TRAIN["data_raw/train.csv"]
    RUN["run_modeling()"]
    CV["Cross-validation<br/>метрики каждого fold"]
    SUMMARY["summary<br/>mean и std по моделям"]
    FULL["Обучение enabled-моделей<br/>на полном train"]
    ARTIFACTS["Сохранение model artifacts"]
    BEST["Выбор лучшей модели<br/>max mean, затем min std"]
    LOGS["CSV, config.yaml<br/>experiment_report.txt"]
    PLOTS["Графики CV<br/>и истории обучения"]
    INFERENCE{"inference.enabled?"}
    TEST["data_raw/test.csv"]
    PREDICT["Загрузка BEST artifact<br/>preprocess + predict"]
    SUBMISSION["submissions/<br/>Survived predictions"]

    CLI --> CFG
    CFG --> TRAIN
    TRAIN --> RUN
    RUN --> CV
    CV --> SUMMARY
    SUMMARY --> BEST
    RUN --> FULL
    FULL --> ARTIFACTS
    ARTIFACTS --> BEST
    RUN --> LOGS
    RUN --> PLOTS
    BEST --> INFERENCE
    INFERENCE -- Да --> TEST
    TEST --> PREDICT
    BEST --> PREDICT
    PREDICT --> SUBMISSION
    INFERENCE -- Нет --> END["Эксперимент завершён<br/>без submission"]
```

## 2. Управление через config

```mermaid
flowchart LR
    CONFIG["configs/config.py<br/>или сохранённый config.yaml"]

    CONFIG --> GENERAL["general<br/>experiment_name, seed, num_classes"]
    CONFIG --> PATHS["paths<br/>train, test, models, plots"]
    CONFIG --> VALIDATION["validation<br/>strategy, folds, target, family groups"]
    CONFIG --> PREPROCESSING["preprocessing<br/>imputation, feature engineering, encoding"]
    CONFIG --> MODELS["modeling.models<br/>type, enabled, hyperparameters"]
    CONFIG --> DL["dl<br/>epochs, device, optimizer,<br/>scheduler, loss, checkpoints"]
    CONFIG --> METRIC["metric<br/>accuracy"]
    CONFIG --> OUTPUTS["logging, visualization, inference"]

    MODELS --> CLASSIC["LogReg, KNN, Random Forest"]
    MODELS --> BOOSTING["CatBoost, LightGBM, XGBoost"]
    MODELS --> ENSEMBLES["Averaging, Voting, Stacking"]
    MODELS --> PYTORCH["MLP, Embedding MLP"]
```

Модель участвует в эксперименте, только если у неё установлено
`modeling.models[].enabled=True`.

## 3. Cross-validation без утечки данных

```mermaid
flowchart TD
    RAW["Исходный train DataFrame"]
    TARGET["target: Survived"]
    STRATEGY{"validation.strategy"}
    SKF["StratifiedKFold"]
    FAMILY["create_family_groups()<br/>surname + family size<br/>solo passenger = unique group"]
    SGKF["StratifiedGroupKFold"]
    SPLITS["Список train/validation индексов"]

    RAW --> TARGET
    RAW --> STRATEGY
    TARGET --> STRATEGY
    STRATEGY -- stratified_kfold --> SKF
    STRATEGY -- stratified_group_kfold --> FAMILY
    FAMILY --> SGKF
    SKF --> SPLITS
    SGKF --> SPLITS

    subgraph FOLD["Для каждого fold"]
        TRAIN_RAW["train_raw"]
        VALID_RAW["valid_raw"]
        CHECK["Проверка отсутствия<br/>пересечения family groups"]
        FIT["fit_preprocessing(train_raw)"]
        STATE["preprocessing_state"]
        TRAIN_TRANSFORM["preprocess(train_raw, state)"]
        VALID_TRANSFORM["preprocess(valid_raw, state)"]
        MODEL["Обучение только на X_train, y_train"]
        SCORE["accuracy на X_valid, y_valid"]

        TRAIN_RAW --> CHECK
        VALID_RAW --> CHECK
        CHECK --> FIT
        FIT --> STATE
        TRAIN_RAW --> TRAIN_TRANSFORM
        VALID_RAW --> VALID_TRANSFORM
        STATE --> TRAIN_TRANSFORM
        STATE --> VALID_TRANSFORM
        TRAIN_TRANSFORM --> MODEL
        VALID_TRANSFORM --> SCORE
        MODEL --> SCORE
    end

    SPLITS --> TRAIN_RAW
    SPLITS --> VALID_RAW
```

Ключевой принцип: значения для заполнения пропусков, границы бинов и
категориальные encoder'ы обучаются только на `train_raw` текущего fold.

## 4. Preprocessing и категориальные признаки

```mermaid
flowchart TD
    INPUT["Raw DataFrame"]
    EMBARKED["Заполнение Embarked<br/>train mode"]
    TITLE["Извлечение Initial из Name<br/>редкие титулы -> Other"]
    AGE["Заполнение Age<br/>train mean по Initial"]
    AGE_BAND["Age_band<br/>equal-width или quantile bins"]
    FAMILY["Family_Size и Alone"]
    FARE["Заполнение Fare<br/>train median"]
    FARE_RANGE["Fare_Range<br/>train quantile bins"]
    ENCODING{"Режим категориальных признаков"}
    MAPPING["Явный mapping<br/>например Sex: male/female -> 0/1"]
    OHE["OneHotEncoder<br/>unknown -> нулевой OHE-вектор"]
    ORDINAL["OrdinalEncoder<br/>unknown -> index 0<br/>known -> 1..N"]
    NATIVE["Native categories<br/>для CatBoost cat_features"]
    CARD["Сохранение cardinalities<br/>для nn.Embedding"]
    SELECT["Выбор features.use_columns<br/>+ encoded columns"]
    OUTPUT["Готовый X"]

    INPUT --> EMBARKED --> TITLE --> AGE --> AGE_BAND
    AGE_BAND --> FAMILY --> FARE --> FARE_RANGE --> ENCODING
    ENCODING --> MAPPING
    MAPPING --> OHE
    MAPPING --> ORDINAL
    ENCODING --> NATIVE
    ORDINAL --> CARD
    OHE --> SELECT
    CARD --> SELECT
    NATIVE --> SELECT
    SELECT --> OUTPUT
```

`preprocessing_state` хранит значения imputation, границы бинов, обученный
encoder, выходные колонки и cardinalities. Поэтому validation и test не
переобучают preprocessing.

## 5. Ветви обучения моделей

```mermaid
flowchart TD
    ENABLED["Enabled model config"]
    TYPE{"model_cfg.type"}

    SKBUILD["build_model()"]
    BASELINE["Logistic Regression<br/>KNN, Random Forest"]
    BOOST["CatBoost<br/>LightGBM, XGBoost"]
    ENSEMBLE["Probability averaging<br/>Voting, Stacking"]
    SCALE_SK{"scale_features?"}
    PIPELINE["sklearn Pipeline<br/>StandardScaler + model"]
    FIT_SK["model.fit()"]
    SCORE_SK["model.predict()<br/>accuracy_score()"]

    PREP_PT["prepare_pytorch_features()"]
    ENCODING_TYPE{"encoding type"}
    MLP["TitanicMLPNet<br/>числовой/OHE tensor"]
    EMBED["TitanicEmbeddingMLPNet<br/>числовой tensor + categorical tensor"]
    SCALE_PT["StandardScaler только<br/>для numerical columns"]
    TRAIN_PT["train_pytorch_model()<br/>DataLoader, loss, optimizer, scheduler"]
    CHECKPOINT["Best checkpoint<br/>по validation metric"]
    SCORE_PT["predict_pytorch_model()<br/>accuracy_score()"]

    ENABLED --> TYPE
    TYPE -- sklearn / boosting / ensemble --> SKBUILD
    SKBUILD --> BASELINE
    SKBUILD --> BOOST
    SKBUILD --> ENSEMBLE
    BASELINE --> SCALE_SK
    BOOST --> SCALE_SK
    ENSEMBLE --> SCALE_SK
    SCALE_SK -- Да --> PIPELINE --> FIT_SK
    SCALE_SK -- Нет --> FIT_SK
    FIT_SK --> SCORE_SK

    TYPE -- pytorch --> PREP_PT
    PREP_PT --> SCALE_PT
    SCALE_PT --> ENCODING_TYPE
    ENCODING_TYPE -- one_hot --> MLP
    ENCODING_TYPE -- embedding --> EMBED
    MLP --> TRAIN_PT
    EMBED --> TRAIN_PT
    TRAIN_PT --> CHECKPOINT --> SCORE_PT
```

Для PyTorch в одном эксперименте разрешена одна модель. Если
`full_train_epochs="auto"`, количество эпох полного обучения выбирается по
средней validation-метрике на CV.

## 6. Сохранение артефактов и inference

```mermaid
flowchart TD
    FULL["Модель обучена на полном train"]
    MODEL_TYPE{"model type"}

    SK_ART["joblib artifact<br/>model + preprocessing_state<br/>feature columns + metadata"]
    PT_META["joblib artifact<br/>preprocessing_state + scaler<br/>feature metadata + checkpoint path"]
    PT_CHECKPOINT[".pt checkpoint<br/>model/optimizer/scheduler states<br/>architecture + dimensions"]

    BEST["Копия лучшего artifact<br/>*_BEST.joblib<br/>и *_BEST.pt для PyTorch"]
    TEST["test.csv"]
    LOAD["create_submission_from_artifact()"]
    TRANSFORM["preprocess(test, saved state)"]
    INFERENCE_TYPE{"artifact model_type"}
    SK_PREDICT["artifact model.predict()"]
    PT_RESTORE["Восстановление MLP архитектуры<br/>загрузка state_dict<br/>применение saved scaler"]
    PT_PREDICT["predict_pytorch_model()"]
    CSV["PassengerId + Survived<br/>submission.csv"]

    FULL --> MODEL_TYPE
    MODEL_TYPE -- sklearn --> SK_ART
    MODEL_TYPE -- pytorch --> PT_META
    MODEL_TYPE -- pytorch --> PT_CHECKPOINT
    SK_ART --> BEST
    PT_META --> BEST
    PT_CHECKPOINT --> BEST

    BEST --> LOAD
    TEST --> LOAD
    LOAD --> TRANSFORM --> INFERENCE_TYPE
    INFERENCE_TYPE -- sklearn --> SK_PREDICT --> CSV
    INFERENCE_TYPE -- pytorch --> PT_RESTORE --> PT_PREDICT --> CSV
```

## 7. Ответственность модулей

```mermaid
flowchart LR
    MAIN["main.py<br/>оркестрация запуска"]
    CONFIG["configs/config.py<br/>настройки эксперимента"]
    LOAD["utils/config_loading.py<br/>загрузка Python/YAML config"]
    SPLIT["utils/train_validation_splitting.py<br/>CV splits и fold generator"]
    PREP["utils/preprocessing.py<br/>fit/transform preprocessing"]
    MODELING["utils/modeling.py<br/>CV, обучение, выбор и сохранение"]
    ENSEMBLES["utils/ensembles.py<br/>custom probability averaging"]
    PT_MODELS["utils/pytorch_models.py<br/>MLP architectures"]
    PT_TRAIN["utils/pytorch_training.py<br/>PyTorch train/evaluate/predict"]
    LOGGING["utils/experiment_logging.py<br/>CSV, YAML и report"]
    VIS["utils/training_visualization.py<br/>графики и training history"]
    INF["utils/inference.py<br/>artifact loading и submission"]

    MAIN --> LOAD
    CONFIG --> LOAD
    MAIN --> MODELING
    MAIN --> SPLIT
    SPLIT --> PREP
    MODELING --> PREP
    MODELING --> ENSEMBLES
    MODELING --> PT_TRAIN
    PT_TRAIN --> PT_MODELS
    MAIN --> LOGGING
    MAIN --> VIS
    MAIN --> INF
    INF --> PREP
    INF --> PT_TRAIN
    INF --> PT_MODELS
```

