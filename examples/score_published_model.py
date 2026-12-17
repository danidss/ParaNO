import nl6
from parano import TrajectoryDataset, evaluate, from_pretrained

model = from_pretrained("nl6/sqg")  # Tab. 3's SQG model, seed 42, with its normalisers; device="cuda" for a GPU
test = nl6.load("sqg").arrays("test")  # downloads the test split alone: trajectories (200, 20, 1, 64, 64)
rollouts = TrajectoryDataset(test["trajectories"], input_steps=10, output_steps=10)
print(evaluate(model, rollouts))  # mean relative L2 error of the 10-frame autoregressive rollouts
