import torch.nn as nn

class MLP(nn.Module):
    def __init__(
      self, 
      input_dim,
      hidden_dims: list[int] | None = None,
      useBatchNorm1d: bool = False,
      dropout_rate = 0.2,
      activation_cls= nn.ReLU,
      BatchNorm1dBeforeActivation: bool = True
        ):
        super().__init__()
        if hidden_dims is None: hidden_dims = [128]
        layers = []
        in_features = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_features, h_dim))
            if useBatchNorm1d:
                if BatchNorm1dBeforeActivation:
                    layers.append(nn.BatchNorm1d(h_dim))
                    layers.append(activation_cls())
                else:
                    layers.append(activation_cls())
                    layers.append(nn.BatchNorm1d(h_dim))
            else:
                layers.append(activation_cls())
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            in_features = h_dim

        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
       return self.net(x)