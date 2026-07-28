from torch import nn

def get_activation(name):
    if name == "relu":
        return nn.ReLU()

    if name == "tanh":
        return nn.Tanh()

    if name == "sigmoid":
        return nn.Sigmoid()

    else:
        raise ValueError(f"Unknown activation: {name}.")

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

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                f"dropout must be in the range [0.0, 1.0), got {dropout}."
            )

        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            # nn.BatchNorm1d(hidden_dim),
            get_activation(activation_name),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.layers(x)


