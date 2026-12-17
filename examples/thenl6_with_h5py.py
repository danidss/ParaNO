import h5py

with h5py.File("sqg/test.h5", "r") as file:  # from the Hugging Face dataset danidss/TheNL6
    print(dict(file.attrs))  # format, task, split, seeds and the generator's parameters
    index = file["index"][()]  # each sample's number in the recipe
    trajectories = file["trajectories"][()]  # float32, (200, 20, 1, 64, 64)
inputs, targets = trajectories[:, :10], trajectories[:, 10:]
