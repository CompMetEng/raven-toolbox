"""Python port of the PolytopeSampler layer used by RAVEN's ``sampleCRHMC``.

The package follows the MATLAB code of PolytopeSampler (Chen et al. 2023, GPL-3.0) as vendored in RAVEN,
module by module; the sparse Cholesky kernel is the compiled solver library (:mod:`.solver`).
"""
