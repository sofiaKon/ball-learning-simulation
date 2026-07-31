import torch
from torch import nn


class ImitationModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Linear(64, 2),
        )

    def forward(self, state):
        return self.network(state)


if __name__ == "__main__":
    model = ImitationModel()

    example_state = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, -2.0, 3.0]],
        dtype=torch.float32,
    )

    prediction = model(example_state)

    print(model)
    print("Input shape:", example_state.shape)
    print("Output shape:", prediction.shape)
    print("Predicted action:", prediction)
