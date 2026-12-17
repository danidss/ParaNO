---
license: other
pretty_name: Geo-PDE benchmarks
tags:
- neural-operators
- partial-differential-equations
---

# Geo-PDE benchmarks

The five benchmarks of Tab. 1 of *Paradifferential Neural Operators: Better Call Bony for Non-Linear PDEs*
([arXiv:2612.19029](https://arxiv.org/abs/2612.19029)): Navier–Stokes, Darcy, Plasticity, Airfoil and Pipe. Every
file is byte-identical to the one the paper's runs read, so its results can be checked against pinned bytes.

## Sources and licences

Navier–Stokes and Darcy were released with FNO (Li et al., 2021), and Plasticity, Airfoil and Pipe with Geo-FNO
(Li et al., 2023). Their authors released the data files without a stated licence. Their code repositories are
MIT-licensed: neuraloperator/neuraloperator since February 2023, and Geo-FNO's. The files are redistributed
unchanged, with credit to both papers:

- Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart and Anima
  Anandkumar. Fourier neural operator for parametric partial differential equations. ICLR, 2021.
- Zongyi Li, Daniel Zhengyu Huang, Burigede Liu and Anima Anandkumar. Fourier neural operator with learned
  deformations for PDEs on general geometries. Journal of Machine Learning Research, 24(388):1–26, 2023.

## Files

| File | SHA-256 |
|---|---|
| `navier_stokes/NavierStokes_V1e-5_N1200_T20.mat` | `b4995d0180ec15f06878e17527fd3e08a8f504bbc059ee025caffad11a9a82c0` |
| `darcy/piececonst_r421_N1024_smooth1.mat` | `c8b1fd73a8bae85aa48afeb1fabd01204a03debe8e208524b72f615e13d2f664` |
| `darcy/piececonst_r421_N1024_smooth2.mat` | `c6522cf6cb3a8c4818268b2b07464a85e55ecd7206a23b4b1ac435bfae2e3eb5` |
| `plasticity/plas_N987_T20.mat` | `b58681e7777531b34889da46b506d2f18845c5d7b194859394dfd958cf28178f` |
| `airfoil/NACA_Cylinder_X.npy` | `23902420694ba8552e427480aa6b26c08ea4e7e0b2454ee83cd9e1d29060f35f` |
| `airfoil/NACA_Cylinder_Y.npy` | `710c77e42c3fe49edcfc951b59693511e12f5491f9dcb77a506f395178481155` |
| `airfoil/NACA_Cylinder_Q.npy` | `f79dfdaa3be95a5183981531e59b5a372cf3dd69986109f45426b3eb5410c58c` |
| `pipe/Pipe_X.npy` | `2ef591a0e3d69a54705a89fc656042bfe2a36abd387de5f24afeebd747527b6b` |
| `pipe/Pipe_Y.npy` | `2d140fb1293bb9f87aaf41424ec857e0e89b7925efbf50382f825602473c3ccb` |
| `pipe/Pipe_Q.npy` | `d1ed4458cfb47e490b3b2487deceb36e516449eca2566d22ef6e8b31492ae223` |

## Use

In the ParaNO repository, `python -m paper data geo_pde` downloads every file at its pinned revision and checks its
SHA-256, and `paper.benchmarks.load("geo_pde", task, split)` reads one split as a parano dataset.

## Citation

```bibtex
@article{sanchez2026paradifferential,
  title={Paradifferential Neural Operators: Better Call Bony for Non-Linear PDEs},
  author={Sanchez, Daniel and Birdal, Tolga and Zafeiriou, Stefanos and Foti, Simone and Esposito, Massimiliano},
  journal={arXiv preprint arXiv:2612.19029},
  year={2026}
}
```
