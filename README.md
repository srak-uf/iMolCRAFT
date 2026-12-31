# About iMolCRAFT

**iMolCRAFT** (**I**onic **Mol**ecular **CR**ystal **A**utomatic **F**orcefield **T**ool) is a Python package for automated force field development and optimization, with a specialization in liquid electrolytes and molecular crystal electrolytes. It is designed to streamline the entire workflow from crystal structure analysis to force field parameterization and validation for molecular dynamics simulations.

iMolCRAFT leverages [DMFF](https://github.com/deepmodeling/DMFF) (Differentiable Molecular Force Field) as its computational backend, enabling automatic differentiation-based parameter optimization from highly accurate calculations and experimental data.

## Key Features

The package automates and accelerates the force field development process through:

- **Crystal structure analysis**: Extract molecular structures and information from crystal structures
- **Automated force field generation**: Assign force field parameters and calculate point charges
- **High-accuracy informed optimization**: Optimize parameters by combining high-accuracy calculations (QM, DFT, or other computational methods) with experimental data (density, RDF, thermodynamic properties, etc.)
- **Differentiable architecture**: Leverage JAX and automatic differentiation for efficient gradient-based optimization, enabling end-to-end parameter tuning
- **Diverse system support**: Specialized for electrolytic solutions and molecular crystal electrolytes, while supporting organic molecules, polymers, and other molecular systems
- **Multi-platform compatibility**: Seamlessly export to and validate with GROMACS and OpenMM (LAMMPS export is experimental and not considered stable; LAMMPS itself is not installed by `env.yml`)

## Specialization

iMolCRAFT is particularly optimized for **liquid electrolytes** and **molecular crystal electrolytes**, where accurate representation of electrostatic interactions and ion dynamics is critical. The framework enables researchers to systematically develop transferable force fields for these complex systems by bridging QM accuracy and classical MD efficiency.

# Installation
```
git clone https://github.com/srak-uf/iMolCRAFT.git
cd iMolCRAFT
conda env create -f env.yml # CPU, Linux and Mac; use env_cuda.yml for NVIDIA GPUs
conda activate imc_cpu       # or imc_cuda
pip install .

# make document (Optional)
pip install '.[docs]'
cd docs
make html

# test
pip install '.[test]'
pytest tests/test_io -m "not g16"
```
Force field parameters are optimized with a [modified fork of DMFF](https://github.com/srak-uf/DMFF), which `env.yml` installs.  
`python -m imolcraft.external` lists the external programs iMolCRAFT starts and where each was found.  
Sample notebooks are located in [the examples](https://github.com/srak-uf/iMolCRAFT/tree/main/examples) directory.
