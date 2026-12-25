# Nonlinear response of Schwarzschild black holes

Quadratic and cubic QNM couplings and gravitational-wave scattering amplitudes for Schwarzschild black holes. The repository includes the [QNM frequency table](numeric/qnm.json) and [precomputed IBP reductions](bank/).

## Quick start

Requires Python 3.11 or 3.12, a C++17 compiler with OpenMP, and the development libraries for FLINT 3.6.0, GMP, and MPFR.
For nonstandard installation prefixes, set `FLINT`, `GMP`, `MPFR`, and `LIBOMP` as needed.

```sh
python3 -m pip install "python-flint==0.9.0" "numpy==1.26.4" "Cython==3.1.3"
bash numeric/build.sh
python3 -m numeric all --threads 4
```

The [example](numeric/config.json) writes `output/oo2/responses.json`. The coupling coefficient is `strain_per_parent_strain` divided by $\prod_j \mu_j!$, where $\mu_j$ is the multiplicity of each distinct parent mode.

## Citation

If you use this code or the bank, please cite both papers.

```bibtex
@misc{Chen:2026wlo,
    author        = {Chen, Jiaqi and Xie, Yu-Cun},
    title         = {{Nonlinear Response of Schwarzschild Black Holes at Arbitrary Perturbative Order}},
    eprint        = {2610.27048},
    archivePrefix = {arXiv},
    primaryClass  = {gr-qc},
    year          = {2026}
}

@unpublished{ChenXie:Companion,
    author = {Chen, Jiaqi and Xie, Yu-Cun},
    title  = {{Recursive Integration-By-Parts Reduction and Differential Equations for Schwarzschild Perturbations at Arbitrary Order}},
    note   = {Companion manuscript},
    year   = {2026}
}
```
