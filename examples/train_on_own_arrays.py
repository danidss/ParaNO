import numpy as np

from parano import Normalized, OperatorDataset, ParaNO, ParaNOConfig, Recipe, evaluate, fit, save


def split(name):
    arrays = np.load(f"{name}.npz")  # inputs (N, C_in, H, W) and targets (N, C_out, H, W)
    return OperatorDataset(arrays["inputs"], arrays["targets"])


train, valid, test = split("train"), split("valid"), split("test")
config = ParaNOConfig.for_budget(2_000_000, in_channels=train.inputs.shape[1], out_channels=train.targets.shape[1],
                                 grid=train.inputs.shape[2:])  # the widest model within 2M parameters
model = Normalized.from_training_data(ParaNO(config), train)  # trains in normalised units, scores in physical ones
record = fit(model, train, valid=valid, recipe=Recipe(epochs=500, batch_size=8))
print(f"epoch {record.kept_epochs['best_valid']} kept, test error {evaluate(model, test):.4e}")
save(model, "my-parano")  # config.json and model.safetensors; parano.load("my-parano") reads them back
