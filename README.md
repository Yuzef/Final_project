# Titanic Survival Prediction

## Описание
Учебный ML-проект для предсказания выживания пассажиров «Титаника» в соревновании
Kaggle Titanic.

Целевая переменная — `Survived`:

- `0` — пассажир не выжил;
- `1` — пассажир выжил.

Основная метрика — `accuracy`.

Проект содержит полный воспроизводимый пайплайн: загрузку данных,
feature engineering, preprocessing без утечки данных, кросс-валидацию,
обучение классических ML- и DL-моделей,
выбор лучшей модели и создание submission-файла.

Для оценки моделей использовалась 5-fold `StratifiedGroupKFold`.
Пассажиры одной семьи помещались только в train или только в validation,
чтобы уменьшить риск утечки данных между родственниками.

## Результаты

Лучшая модель по результатам экспериментов — `RandomForestClassifier`
с mean CV accuracy `0.836094`, которая выделена желтым цветом внутри таблицы
результатов экспериментов.
К таблице результатов экспериментов прилагается доп. таблица "Аннотаций" с
выводами по экспериментам и размышлениями/изменениями гиперпараметров.

Текущая конфигурация `configs/config.py` запускает лучший эксперимент.

Полная история экспериментов, подбор гиперпараметров и аналитические
выводы представлены в obsidian table
[подробном отчёте](all_experiments_results.md)

## Установка зависимостей проекта:
  conda env create -f environment.yml
  или
  python -m pip install -r requirements.txt

## Запуск
Из корня проекта (в терминале):
python main.py

После запуска выполняются:
1. загрузка `train.csv`;
2. разделение данных на CV-folds;
3. обучение preprocessing только на train-части каждого fold;
4. обучение и оценка всех включённых моделей;
5. выбор лучшей модели;
6. повторное обучение моделей на полном train;
7. сохранение метрик и артефактов;
8. создание submission для `test.csv`.

Конфигурацию, соответствующую актуальному формату проекта, можно запустить
через команду:
python main.py --config path/to/config.yaml
> [!IMPORTANT]
> Сохранённые конфигурации ранних экспериментов являются историческими
> snapshot-файлами и не поддерживаются текущей версией пайплайна.
> Отдельные части preprocessing и modeling были изменены.
> Для воспроизведения старого эксперимента необходимо перенести его
> параметры в актуальный формат `configs/config.py`.

## Результаты запуска
Артефакты сохраняются в:
trained_models/{experiment_name}/

Содержимое папки эксперимента:
fold_results.csv       — метрика модели на каждом fold
summary.csv            — средняя метрика и стандартное отклонение
best_model.csv         — информация о лучшей модели
experiment_report.txt  — человекочитаемый отчёт
artifacts.csv          — пути к сохранённым моделям
config.yaml            — snapshot конфигурации
*.joblib               — обученные модели
*_BEST.joblib          — лучшая модель эксперимента
plots/                  — графики обучения и CV
submissions/            — submission-файлы для Kaggle

## Предобработка данных

Предобработка управляется через секцию `preprocessing` в `configs/config.py`.

Все параметры preprocessing вычисляются только на train-части каждого CV-fold и затем без повторного обучения применяются к validation. Это предотвращает утечку информации из validation в обучение.

### Обработка пропусков и feature engineering

В pipeline реализованы:

- заполнение пропусков `Embarked` наиболее частым значением, вычисленным на train;
- извлечение титула пассажира (`Mr`, `Mrs`, `Miss`, `Master`, `Other`) из `Name`;
- объединение редких титулов в категорию `Other`;
- заполнение пропусков `Age` средним возрастом пассажиров с соответствующим титулом;
- создание возрастных групп `Age_band`;
- поддержка equal-width и quantile binning для возраста;
- создание `Family_Size` как суммы `SibSp + Parch`;
- создание бинарного признака `Alone`;
- заполнение пропусков `Fare` медианой train-выборки;
- создание квартильных групп стоимости билета `Fare_Range`;
- удаление исходных признаков после feature engineering, если это включено в конфигурации;
- явный выбор итоговых признаков через `preprocessing.features.use_columns`.

Границы `Age_band` и `Fare_Range`, средние значения возраста и значения для заполнения пропусков сохраняются в `preprocessing_state`.

### Кодирование категориальных признаков

Pipeline поддерживает несколько способов обработки категориальных признаков.

#### Mapping

Для категорий с естественным бинарным представлением задано явное отображение:

```python
"mapping": {
    "enabled": True,
    "columns": {
        "Sex": {
            "male": 0,
            "female": 1,
        },
    },
}
```

Перед преобразованием pipeline проверяет, что в данных нет неизвестных значений, отсутствующих в mapping.

#### One-hot encoding

Для классических ML-моделей категориальные признаки можно преобразовать через `OneHotEncoder`.

```python
"use_embedding": False,
"use_one_hot_encoding": True,
```

Особенности реализации:

- encoder обучается только на train-части fold;
- для validation и test используется уже обученный encoder;
- неизвестные категории обрабатываются через `handle_unknown="ignore"`;
- параметр `drop_first` управляется через config;
- имена созданных колонок сохраняются в `preprocessing_state`.

#### Embeddings

Для PyTorch-моделей реализован отдельный режим обработки категориальных признаков через trainable embeddings:

```python
"use_embedding": True,
"use_one_hot_encoding": False,
```

Категориальные признаки преобразуются через `OrdinalEncoder`:

- известные категории получают индексы `1, 2, 3, ...`;
- индекс `0` зарезервирован для неизвестной категории;
- для каждого признака сохраняется количество возможных категорий;
- размеры embedding-векторов задаются в конфигурации модели.

Пример настройки:

```python
"categorical_encoding": {
    "enabled": True,
    "use_embedding": True,
    "use_one_hot_encoding": False,
    "columns": [
        "Embarked",
        "Initial",
    ],
}
```

```python
"params": {
    "architecture": "embedding_mlp",
    "hidden_dim": 16,
    "activation": "relu",
    "dropout": 0.0,
    "embedding_dims": {
        "Embarked": 2,
        "Initial": 3,
    },
}
```

Для каждого категориального признака создаётся отдельный слой `nn.Embedding`. Полученные embedding-векторы объединяются с числовыми признаками и передаются в MLP.

При этом:

- категориальные индексы не масштабируются;
- `StandardScaler` применяется только к числовым признакам;
- список категориальных признаков и их cardinalities сохраняется вместе с моделью;
- одинаковая схема кодирования применяется при CV, полном обучении и inference.

Одновременно можно включить только один основной способ кодирования:

```text
use_embedding=True, use_one_hot_encoding=False
```

или:

```text
use_embedding=False, use_one_hot_encoding=True
```

Некорректная конфигурация проверяется до начала обучения.

#### Native categorical features

Для CatBoost также исследовался режим без one-hot encoding, в котором категориальные признаки передаются модели напрямую через `cat_features`.

Это позволяет CatBoost использовать собственный алгоритм обработки категориальных данных.

### Сохранение preprocessing

После обучения вместе с моделью сохраняются:

- параметры заполнения пропусков;
- средние значения возраста по титулам;
- границы возрастных и ценовых интервалов;
- обученный categorical encoder;
- названия созданных признаков;
- cardinalities категориальных признаков для embeddings;
- информация о числовых и категориальных колонках;
- обученный `StandardScaler`, если он используется.

Благодаря этому inference на `test.csv` не переобучает preprocessing, а применяет состояние, полученное на train.

## Структура проекта

Final_project_Titanic/
├── configs/
│   └── config.py
├── data_raw/
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
├── utils/
│   ├── config_loading.py
│   ├── preprocessing.py
│   ├── train_validation_splitting.py
│   ├── modeling.py
│   ├── inference.py
│   ├── ensembles.py
│   ├── pytorch_models.py
│   ├── pytorch_training.py
│   ├── experiment_logging.py
│   └── training_visualization.py
├── trained_models/
├── EDA.ipynb
├── all_experiments_results.md
├── project_architecture.md
├── main.py
├── requirements.txt
├── environment.yml
└── README.md

## EDA

Разведочный анализ находится в `EDA.ipynb`.

Ноутбук содержит:
- исследование пропусков;
- анализ выживаемости по полу, классу и возрасту;
- анализ `Embarked`, `Fare`, `SibSp` и `Parch`;
- исследование семейных признаков;
- визуализации распределений;
- корреляционный анализ;
- выводы, использованные при feature engineering.

EDA основан на Kaggle-ноутбуке:
[EDA To Prediction (DieTanic)](https://www.kaggle.com/code/ash316/eda-to-prediction-dietanic).
Код адаптирован под актуальные версии библиотек и дополнен
собственными пояснениями.

## Воспроизводимость

Для воспроизводимости используются:
- фиксированный random seed;
- зафиксированные версии зависимостей;
- сохранение конфигурации каждого эксперимента;
- обучение preprocessing отдельно внутри каждого CV-fold;
- сохранение preprocessing вместе с моделью;
- сохранение fold-метрик и итогового отчёта.

## Архитектура

Подробные Mermaid-схемы (сгенерировал с помощью CODEX) общего pipeline, cross-validation, preprocessing,
ветвей обучения и inference находятся в
[отдельном документе](project_architecture.md).