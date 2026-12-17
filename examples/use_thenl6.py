import nl6

bench = nl6.load("sqg")  # a split downloads when it is first read
print({name: tuple(array.shape) for name, array in bench.arrays("valid").items()})  # trajectories (200, 20, 1, 64, 64)
inputs, targets = bench.pairs("valid")  # 10 frames stacked as channels (200, 10, 64, 64); targets (200, 10, 1, 64, 64)
print(bench.indices("test")[:3])  # each sample's number in the recipe; the test split holds 1200-1399


def persistence(window):
    return window[:, -1:]  # predicts the last input frame again


print(bench.score(persistence))  # 10-frame autoregressive rollouts, mean relative L2 error
