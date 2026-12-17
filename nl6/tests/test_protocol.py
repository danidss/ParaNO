import pytest
import torch

import nl6
from nl6 import TASKS, pairs


def test_rollout_inputs_stack_frames_then_static_fields():
    task = TASKS["vaw"]
    frames = torch.arange(20.0).view(1, 20, 1, 1, 1).expand(2, 20, 2, 4, 4)
    static = torch.full((2, 2, 4, 4), -1.0)
    x, y = pairs(task, {"trajectories": frames, "static": static})
    assert x.shape == (2, task.in_channels, 4, 4) and y.shape == (2, 10, 2, 4, 4)
    torch.testing.assert_close(x[:, :20], frames[:, :10].flatten(1, 2))
    torch.testing.assert_close(x[:, 20:], static)
    torch.testing.assert_close(y, frames[:, 10:20])


def test_rollouts_feed_predictions_back_and_score_exact_dynamics_as_zero():
    task = TASKS["stf"]
    frames = (torch.arange(20.0) + 1).view(1, 20, 1, 1, 1).expand(3, 20, 2, 4, 4)
    data = {"trajectories": frames}

    def next_frame(x):
        return x[:, -2:] + 1

    assert nl6.score(next_frame, task, data, batch_size=2) == 0.0
    x, y = pairs(task, data)
    torch.testing.assert_close(nl6.rollout(next_frame, x, task), y)


def test_each_samples_error_is_its_float64_relative_l2_over_every_channel_point_and_frame():
    task, generator = TASKS["ks"], torch.Generator().manual_seed(0)
    data = {"trajectories": torch.randn(5, 20, 1, 4, 4, generator=generator)}

    def damped(x):
        return 0.9 * x[:, -1:]

    errors = nl6.relative_errors(damped, task, data, batch_size=2)
    x, y = pairs(task, data)
    predictions = nl6.rollout(damped, x, task).double()
    expected = [torch.linalg.vector_norm(predictions[i] - y[i].double()) / torch.linalg.vector_norm(y[i].double())
                for i in range(len(y))]
    assert errors.dtype == torch.float64
    torch.testing.assert_close(errors, torch.stack(expected), rtol=1e-12, atol=0)
    assert nl6.score(damped, task, data) == pytest.approx(float(torch.stack(expected).mean()), rel=1e-12)
