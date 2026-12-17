"""Tab. 2's cells, at Tab. A1's columns for The Well: every setting Tab. A1 prints but the width is Navier-Stokes's,
untuned, as the paper states; unlike Navier-Stokes, inputs and outputs are normalised per channel. Rayleigh-Benard
sees its walls through grid coordinates, and shear flow, periodic on both axes, needs none. The rollouts are trained
in chunks of 16 windows, which bounds memory and changes nothing that is computed. Shear flow computes the `packed`
inverse FFT, the reading of the self-conjugate Fourier columns its published weights were trained with."""

from parano import Recipe
from paper.cells.cell import Cell
from paper.normalization import Normalizers

CHANNELS = Normalizers(input="channel", output="channel")
RECIPE = Recipe(batch_size=8, lr=2e-3, calibrate=True, rollout_chunk=16)

CELLS = (
    Cell("the_well", "rayleigh_benard", width=81, mode_fraction=1.0, recipe=RECIPE, normalizers=CHANNELS,
         grid_coordinates=True),
    Cell("the_well", "shear_flow", width=82, mode_fraction=1.0, recipe=RECIPE, normalizers=CHANNELS,
         inverse_fft="packed"),
)
