"""Tab. 1's cells, at Tab. A1's Geo-PDE columns. Navier-Stokes's rollout is trained in chunks of 16 windows, which
bounds memory and changes nothing that is computed."""

from parano import Recipe
from paper.cells.cell import Cell
from paper.normalization import Normalizers

CELLS = (
    Cell("geo_pde", "navier_stokes", width=83, mode_fraction=1.0,
         recipe=Recipe(batch_size=8, lr=2e-3, calibrate=True, rollout_chunk=16),
         normalizers=Normalizers(input=None, output=None)),
    Cell("geo_pde", "darcy", width=82, mode_fraction=1.0,
         recipe=Recipe(batch_size=8, lr=2e-3, calibrate=True),
         normalizers=Normalizers(input="field", output="channel"), grid_coordinates=True),
    Cell("geo_pde", "plasticity", width=80, mode_fraction=1.0,
         recipe=Recipe(batch_size=8, lr=2e-3, calibrate=False),
         normalizers=Normalizers(input="channel", output=None), grid_coordinates=True),
    Cell("geo_pde", "airfoil", width=74, mode_fraction=1.0,
         recipe=Recipe(batch_size=8, lr=2e-3, calibrate=True),
         normalizers=Normalizers(input="field", output="channel"), grid_coordinates=True),
    Cell("geo_pde", "pipe", width=77, mode_fraction=1.0,
         recipe=Recipe(batch_size=8, lr=2e-3, calibrate=True),
         normalizers=Normalizers(input="channel", output="channel"), grid_coordinates=True),
)
