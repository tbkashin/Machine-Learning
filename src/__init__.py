"""Airfoil surrogate models: shared code for every notebook and script in this repository.

Modules
-------
config       constants, file paths, run modes ("quick" / "full")
data         loading the kanakaero CFD data, noise flag, geometry split
metrics      the scoring used for every model
classical    Ridge, random forest and gradient boosting surrogates
nn           the neural network and the physics-informed (PINN) loss, written in JAX
models       one registry that builds any of the six compared models by name
evaluation   multi-seed training loops, summary tables, paired tests, physics checks
experiments  physics ablation, drag-model comparison, data cleaning, XFOIL vs. CFD
xfoil        rebuilding airfoils from CST coefficients and running XFOIL
plotting     plot style and every report figure
"""
