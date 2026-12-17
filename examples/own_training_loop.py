import numpy as np
from torch.utils.data import DataLoader

from parano import OperatorDataset, ParaNO, ParaNOConfig, Recipe, evaluate, relative_l2


def split(name):
    arrays = np.load(f"{name}.npz")  # inputs (N, C_in, H, W) and targets (N, C_out, H, W)
    return OperatorDataset(arrays["inputs"], arrays["targets"])


train, test = split("train"), split("test")
model = ParaNO(ParaNOConfig(in_channels=train.inputs.shape[1], out_channels=train.targets.shape[1],
                            grid=train.inputs.shape[2:], width=64))
recipe = Recipe(epochs=500, batch_size=8)
loader = DataLoader(train, batch_size=recipe.batch_size, shuffle=True)
model.calibrate(next(iter(loader))[0])  # branch calibration on one batch, as fit does with Recipe.calibrate
optimizer, scheduler = recipe.optimizer(model.parameters(), steps_per_epoch=len(loader))
for epoch in range(recipe.epochs):
    for inputs, targets in loader:
        for model_inputs, step_targets in train.protocol.training_steps(inputs, targets):
            relative_l2(model(*model_inputs), step_targets).sum().backward()
            optimizer.step()
            optimizer.zero_grad()
        scheduler.step()  # OneCycle steps once per batch
print(evaluate(model, test))
