import h5py

with h5py.File("rayleigh_benard/test.h5", "r") as file:
    windows = file["trajectories"][()]
inputs, targets = windows[:, :10], windows[:, 10:]
