from os import name
import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted


class ProbabiliteAveragingClassifier(
    # Обозначает класс как классификатор и добавляет
    # некоторые стандартные возможности классификаторов Scikit-learn.
    ClassifierMixin,
    # Делает класс совместимым со стандартным интерфейсом Scikit-learn.
    BaseEstimator,
    # Наследование от стандартных компонентов sklearn сделано для того,
    # чтобы класс можно было использовать примерно как обычную модель sklearn.
):
    """
    Ансамбль, усредняющий predict_proba базовых моделей.

    estimators:
        список пар моделей, участвующих в ансамбле:
        [
            ("model_name", model),
            ...
        ]

    weights:
        None — обычное среднее;
        список чисел — взвешенное среднее по моделям ансамбля.
    """
    def __init__(self, estimators, weights=None):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X, y):
        """
        Метод обучает все базовые модели.
        """

        if not self.estimators:
            raise ValueError(
                "ProbabilityAveragingClassifier requires "
                "at least one estimator."
            )

        estimator_names = [
            name
            for name, _ in self.estimators
        ]

        if len(estimator_names) != len(set(estimator_names)):
            raise ValueError(f"Estimator names must be unique.")
        # Создание списка для ОБУЧЕННЫХ копий моделей.
        # (_ говорит о том, что появлось в рез-те обучения).
        self.estimators_ = []

        for name, estimator in self.estimators:
            if not hasattr(estimator, "predict_proba"):
                raise TypeError(
                    f"Estimator {name} does not support predict_proba."
                )
            
            # clone создаёт новую необученную копию модели для ансамбля.
            fitted_estimator = clone(estimator)
            fitted_estimator.fit(X, y)

            self.estimators_.append(
                (name, fitted_estimator)
            )

        # Сразу переделываем в словарь, чтобы удобно было обращаться.
        self.named_estimators_ = dict(self.estimators_)

        # первая пара → модель из этой пары → классы модели → np.array([0, 1])
        self.classes_ = np.assaray(
            self.estimators_[0][1].classes_
        )

        # Все модели должны возвращать классы
        # в одинаковом порядке.
        for name, estimator in self.estimators_[1:]:
            if not np.array_equal(
                self.classes_,
                estimator.classes_
            ):
                raise ValueError(
                    f"Estimator {name} has a different "
                    "class order."
                )
        
        self.weights_ = self._validate_weight()

        # Стандарт sklearn, чтобы можно было допустим создать
        # и сразу же обучить модель.
        return self
    
    def _validate_weights(self):
        # Обычное среднее.
        if self.weights is None:
            return None
        
        # Преобразование весов в NumPy-массив
        weights = np.asarray(
            self.weights,
            dtype=float
        )

        if weights.ndim != 1:
            raise ValueError(
                "Weights must be a one-dimensional list."
            )
        
        if len(weights) != len(self.estimators):
            raise ValueError(
                "Number of weights must match "
                "number of estimators."
            )

        if not np.all(np.isfinite(weights)):
            raise ValueError(
                "All weights must be finite."
            )

        if np.any(weights < 0):
            raise ValueError(
                "Weights cannot be negative."
            )
        
        if weights.sum() == 0:
            raise ValueError(
                "At least one weight must be positive."
            )
        
        return weights
    
    def predict_proba(self, X):
        """
        Возвращает итоговые усреднённые вероятности.
        """
        # Появился ли аттрибут "estimators_" после fit() 
        check_is_fitted(self, "estimators_")

        all_probabilities = np.stack(
            [
                estimator.predict_proba(X)
                for _, estimator in self.estimators_
            ],
            # После np.stack(..., axis=0) массивы складываются друг над другом.
            # (количество моделей, количество объектов, количество классов)
            axis=0
        )

        return np.average(
            all_probabilities,
            axis=0,
            weights=self.weights_
        )

    def predict(self, X):
        """
        Превращает вероятности в конкретные классы.
        """
        mean_probabilities = self.predict_proba(X)

        # Вернёт индексы столбцов с наибольшей вероятностью.
        # Классы уже могут быть равны чему угодно
        # - например, не [0, 1], а ["died", "survived"].
        class_indices = np.argmax(
            mean_probabilities,
             # Искать max отдельно для каждого объекта (по столбцам).
            axis=1,
        )

        # Определяем классы по полученным индексам.
        return self.classes_[class_indices]