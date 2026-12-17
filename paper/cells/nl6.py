"""Tab. 3's cells, at Tab. A1's NL6 columns: width, paraproduct modes, batch size and peak learning rate were tuned
per PDE. The rollouts are trained in chunks of 16 windows, which bounds memory and changes nothing that is
computed. HYP computes the `packed` inverse FFT, the reading of the self-conjugate Fourier columns its published
weights were trained with."""

from parano import Recipe
from paper.cells.cell import Cell
from paper.normalization import Normalizers

CHANNELS = Normalizers(input="channel", output="channel")

CELLS = (
    Cell("nl6", "dno", width=84, mode_fraction=1.0,
         recipe=Recipe(batch_size=4, lr=9.7e-3, calibrate=True), normalizers=CHANNELS),
    Cell("nl6", "hyp", width=79, mode_fraction=0.875,
         recipe=Recipe(batch_size=2, lr=0.97e-3, calibrate=True), normalizers=CHANNELS, inverse_fft="packed"),
    Cell("nl6", "ks", width=86, mode_fraction=0.375,
         recipe=Recipe(batch_size=4, lr=3.4e-3, calibrate=True, rollout_chunk=16), normalizers=CHANNELS),
    Cell("nl6", "sqg", width=85, mode_fraction=0.625,
         recipe=Recipe(batch_size=2, lr=3.9e-3, calibrate=True, rollout_chunk=16), normalizers=CHANNELS),
    Cell("nl6", "stf", width=85, mode_fraction=0.75,
         recipe=Recipe(batch_size=4, lr=6.9e-3, calibrate=True, rollout_chunk=16), normalizers=CHANNELS),
    Cell("nl6", "vaw", width=86, mode_fraction=0.375,
         recipe=Recipe(batch_size=2, lr=8.8e-3, calibrate=True, rollout_chunk=16), normalizers=CHANNELS),
)
