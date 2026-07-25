1) EDA производился на основе ipynb https://www.kaggle.com/code/ash316/eda-to-prediction-dietanic
   (я не скачивал ноутбук, копировал вставлял поштучно, разбирал, что было непонятно,
   исправлял устаревший код).

Для установки необходимого окружения:
conda env create -f environment.yml
conda activate titanic_ml

Запуск:
python main.py

Если запускается эксперимент повторно, то надо зайти в папку с его именем
и удалить _BEST.joblib файл, иначе будет ошибка, так как ожидается,
что _BEST файл будет только один.

## Pipeline

Проект запускается из `main.py` и управляется через `configs/config.py`.

Основной процесс:

1. Загружается `train.csv`.
2. Данные разбиваются на validation folds.
3. Для каждого fold preprocessing обучается только на train-части и применяется к train/validation.
4. Все `enabled` модели из config обучаются и оцениваются на folds.
5. Для каждого эксперимента модель заново обучается на всём `train.csv` и сохраняется как `.joblib` artifact.
6. Лучшая модель выбирается по максимальному mean score и минимальному std.
7. Если `inference.enabled=True`, создаётся submission для `test.csv`.

Artifact модели содержит не только модель, но и `preprocessing_state`, поэтому inference не делает `fit`, а только применяет сохранённые правила обработки данных и вызывает `predict`.

Результаты эксперимента сохраняются в:
trained_models/{experiment_name}/

Внутри папки эксперимента:
*.joblib          # обученные модели
*_BEST.joblib     # копия лучшей модели
fold_results.csv  # score каждой модели на каждом fold
summary.csv       # mean/std по моделям
best_model.csv    # выбранная лучшая модель
config.yaml       # snapshot config
submissions/      # submission-файлы

Важные настройки:
general.experiment_name   # имя папки эксперимента
modeling.models[].enabled # какие модели запускать
metric.name               # метрика выбора модели
inference.enabled         # создавать ли submission
inference.use_best_model  # использовать ли *_BEST.joblib

Структура проекта:
Final_project_Titanic/
├── configs/                         — все настройки эксперимента.
│   └── config.py                    — главный config: paths, preprocessing, models, logging, inference.
│
├── utils/
│   ├── train_validation_splitting.py — функции разбиения данных на folds.
│   ├── preprocessing.py             — fit/transform preprocessing и feature engineering.
│   ├── modeling.py                  — обучение моделей, CV, выбор лучшей модели, сохранение artifacts.
│   ├── inference.py                 — загрузка сохранённой модели и создание submission.
│   └── experiment_logging.py        — сохранение логов эксперимента: config, metrics, summary, best model.
│
├── data_raw/                        — сырые данные.
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
│
├── trained_models/                  — результаты экспериментов.
│   └── {experiment_name}/
│       ├── *.joblib                 — обученные модели, готовые к inference.
│       ├── *_BEST.joblib            — копия лучшей модели эксперимента.
│       ├── fold_results.csv         — метрика каждой модели на каждом fold.
│       ├── summary.csv              — mean/std score по моделям.
│       ├── best_model.csv           — информация о лучшей модели.
│       ├── artifacts.csv            — пути к сохранённым model artifacts.
│       ├── config.yaml              — snapshot config для воспроизводимости.
│       └── submissions/             — submission-файлы для Kaggle.
│
├── main.py                          — точка входа, запускается одной кнопкой.
├── EDA.ipynb                        — exploratory data analysis.
├── environment.yml                  — файл окружения conda.
│                                      conda env create -f environment.yml
├── requirements.txt                 — список Python-пакетов для pip.
│                                      pip install -r requirements.txt
└── README.md



Архитектура:

configs/config.py
  ↓
main.py
  ↓
загрузка train.csv
  ↓
train_validation_splitting.py
  разбиение данных на folds
  ↓
preprocessing.py
  fit preprocessing только на train-части fold
  transform train/validation
  ↓
modeling.py
  обучение всех enabled моделей
  оценка на folds
  выбор лучшей модели по mean/std score
  обучение enabled моделей на всём train.csv
  сохранение .joblib artifacts
  ↓
experiment_logging.py
  сохранение config.yaml
  сохранение fold_results.csv
  сохранение summary.csv
  сохранение best_model.csv
  ↓
inference.py
  если inference.enabled=True:
    загрузка *_BEST.joblib или выбранной модели
    transform test.csv через сохранённый preprocessing_state
    predict
    сохранение submission в папку эксперимента


main.py
  ↓
run_modeling()
  ↓
если model_cfg.type == "pytorch_mlp":
    запускаем PyTorch pipeline
иначе:
    запускаем sklearn / boosting pipeline


Разделение pipelines:
utils/pytorch_models.py
  Только архитектуры нейросетей:
  - get_activation()
  - TitanicMLPNetwork

utils/pytorch_training.py
  Только PyTorch-обучение:
  - resolve_device()
  - build_pytorch_model()
  - train_pytorch_model()
  - predict_pytorch_model()
  - save_pytorch_artifact()

utils/modeling.py
  Общий управляющий код:
  - если sklearn-модель -> старый flow
  - если pytorch_mlp -> DL flow





```mermaid
flowchart TD
    A["main.py: main()"] --> B["load_config(args.config)"]
    B --> C["read train.csv -> train_df"]
    C --> D["run_modeling(df, cfg, iter_preprocessed_folds)"]

    D --> E["get_enabled_models(cfg)"]
    E --> F[["ЦИКЛ: for fold_data in folds_iterator(df, cfg)"]]

    F --> G["iter_preprocessed_folds()"]
    G --> H["make_validation_splits(df, cfg)"]
    H --> I["StratifiedGroupKFold / StratifiedKFold"]
    I --> J[["ЦИКЛ: каждый fold"]]

    J --> K["train_raw / valid_raw"]
    K --> L["fit_preprocessing(train_raw, cfg) -> preprocessing_state"]
    L --> M["preprocess(train_raw, cfg, state) -> X_train"]
    L --> N["preprocess(valid_raw, cfg, state) -> X_valid"]
    K --> O["y_train / y_valid"]
    M --> P["fold_data"]
    N --> P
    O --> P

    P --> Q[["ЦИКЛ: for model_cfg in enabled_models"]]

    Q --> R{"model_cfg.type == 'pytorch'?"}

    R -->|yes| S{"cfg.modeling.scale_features?"}
    S -->|yes| T["StandardScaler.fit_transform(X_train)<br/>StandardScaler.transform(X_valid)"]
    S -->|no| U["X_train_for_model = X_train<br/>X_valid_for_model = X_valid"]

    T --> V["train_pytorch_model(...)"]
    U --> V

    V --> W["model, history"]
    W --> X["history rows -> training_histories"]
    W --> Y["predict_pytorch_model(model, X_valid_for_model)"]
    Y --> Z["accuracy_score(y_valid, predictions)"]
    Z --> AA["append result to results"]

    R -->|no, sklearn| AB["build_model(model_cfg, cfg)"]
    AB --> AC["model.fit(X_train, y_train)"]
    AC --> AD["evaluate_model(model, X_valid, y_valid, cfg)"]
    AD --> AE["append result to results"]

    AA --> AF["После всех fold'ов"]
    AE --> AF

    AF --> AG["results_df = pd.DataFrame(results)"]
    AF --> AH["training_history_df = pd.DataFrame(training_histories)"]
    AG --> AI["summary = groupby(model_name).score.agg(mean, std)"]

    AI --> AJ[["ЦИКЛ: for model_cfg in enabled_models"]]
    AJ --> AK["train_and_save_full_model(df, cfg, model_cfg)"]
    AK --> AL["fit_preprocessing(full train)"]
    AL --> AM["preprocess(full train)"]
    AM --> AN{"model type?"}
    AN -->|pytorch| AO["train_pytorch_model(full X, full y)"]
    AN -->|sklearn| AP["build_model + fit"]
    AO --> AQ["artifact: model, scaler, preprocessing_state, params"]
    AP --> AQ
    AQ --> AR["save_model_artifact(...) -> .joblib"]

    AR --> AS["artifact_paths"]
    AI --> AT["select_best_model(summary)"]
    AS --> AU["save_best_model_copy(...) -> *_BEST.joblib"]

    AG --> AV["return results_df"]
    AI --> AW["return summary"]
    AS --> AX["return artifact_paths"]
    AU --> AY["return best_model_info"]
    AH --> AZ["return training_history_df"]

    AV --> BA["main.py"]
    AW --> BA
    AX --> BA
    AY --> BA
    AZ --> BA

    BA --> BB["save_experiment_logs(...)"]
    BA --> BC["create_training_visualizations(...)"]
    BC --> BD["save training_history.csv"]
    BC --> BE["plot loss/accuracy curves"]
    BC --> BF["plot fold scores"]
    BC --> BG["plot summary mean/std"]

    BA --> BH{"cfg.inference.enabled?"}
    BH -->|yes| BI["read test.csv"]
    BI --> BJ["create_submission_from_artifact(test_df, cfg)"]
    BJ --> BK["load *_BEST.joblib"]
    BK --> BL["preprocess(test_df, cfg, saved_state)"]
    BL --> BM{"artifact['model_type'] == 'pytorch'?"}
    BM -->|yes| BN["optional scaler.transform(X_test)"]
    BN --> BO["predict_pytorch_model(model, X_test)"]
    BM -->|no| BP["model.predict(X_test)"]
    BO --> BQ["submission DataFrame"]
    BP --> BQ
    BQ --> BR["save submission.csv"]
```
