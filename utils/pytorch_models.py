import torch
from torch import embedding_renorm_, nn

def get_activation(name):
    if name == "relu":
        return nn.ReLU()

    if name == "tanh":
        return nn.Tanh()

    if name == "sigmoid":
        return nn.Sigmoid()

    else:
        raise ValueError(f"Unknown activation: {name}.")

def dropout_check(dropout):
    if not 0.0 <= dropout < 1.0:
        raise ValueError(
            f"dropout must be in the range [0.0, 1.0), got {dropout}."
        )

class TitanicMLPNet(nn.Module):
    def __init__(
        self,

        input_dim,

        hidden_dim,
        output_dim,
        activation_name,
        dropout=0.0,
    ):
        super().__init__()

        dropout_check(dropout)

        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            # nn.BatchNorm1d(hidden_dim),
            get_activation(activation_name),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, output_dim),
        )
    

    def forward(self, numerical_features, categorical_features=None):
        return self.layers(numerical_features)

class TitanicEmbeddingMLPNet(nn.Module):
    def __init__(
        self,

        numerical_dim, # кол-во числовых признаков
        categorical_columns, # названия категориальных признаков,
                             # в том же порядке в каком они будут находиться в тензоре
        categorical_cardinalities, # Количество возможных индексов для каждого
                                   # категориального признака.
        embedding_dims, # Размер embedding-вектора для каждого признака.

        hidden_dim,
        output_dim,
        activation_name,
        dropout=0.0,
    ):
        super().__init__()

        dropout_check(dropout)

        self.categorical_columns = list(categorical_columns)

        # Omegaconf to dict
        categorical_cardinalities = dict(categorical_cardinalities)
        embedding_dims = dict(embedding_dims)
 
        missing_embedding_dims = [
            column
            for column in self.categorical_columns
            if column not in embedding_dims
        ]

        if missing_embedding_dims:
            raise ValueError(
                "Missing embedding dimensions for: "
                f"{missing_embedding_dims}"
            )
        
        missing_cardinalities = [
            column
            for column in self.categorical_columns
            if column not in categorical_cardinalities
        ]

        if missing_cardinalities:
            raise ValueError(
                "Missing cardinalities for: "
                f"{missing_cardinalities}"
            )
        
        # Создание embedding слоёв
        self.embeddings = nn.ModuleDict({
            # Для каждой категориальной колонки создаётся отдельный слой.
            column: nn.Embedding(
                num_embeddings=categorical_cardinalities[column],
                embedding_dim=embedding_dims[column],
                padding_idx=0,
            )
            for column in self.categorical_columns
        })

        total_embedding_dim = sum(
            embedding_dims[column]
            for column in self.categorical_columns
        )

        combined_dim = (numerical_dim + total_embedding_dim)

        self.layers = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            get_activation(activation_name),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        numerical_features,
        categorical_features,
    ):
        if categorical_features.dtype != torch.long:
            raise TypeError(
                "categorical_features must have "
                "dtype=torch.long."
            )

        if (
            categorical_features.shape[1]
            != len(self.categorical_columns)
        ):
            raise ValueError(
                "Unexpected number of categorical "
                "features."
            )
        
        embedded_features = [
            self.embeddings[column](
                # Берём все строки батча по конкретному столбцу
                categorical_features[:, column_index,]
            )
            for column_index, column in enumerate(self.categorical_columns)
        ]

        combined_features = torch.cat(
            [
                numerical_features,
                *embedded_features,
            ],
            dim=1,
        )

        return self.layers(
            combined_features
        )






