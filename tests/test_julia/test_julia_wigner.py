from __future__ import print_function

import numpy as np

import cellconstructor as CC
import cellconstructor.Phonons

import sscha, sscha.Ensemble
import tdscha, tdscha.DynamicalLanczos as DL

import scipy, scipy.sparse

from tdscha.Parallel import pprint as print

import sys, os
import mpi4py

def test_lanczos(tmp_path):
    total_path = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(total_path, "data")


    T = 250
    NQIRR = 3

    dyn = CC.Phonons.Phonons(os.path.join(data_dir, "dyn_gen_pop1_"), NQIRR)
    ens = sscha.Ensemble.Ensemble(dyn, T)
    ens.load_bin(data_dir, 1)

    
    lanc = DL.Lanczos(ens)
    N_STEPS = 5
    lanc.ignore_harmonic = False
    lanc.ignore_v3 = False
    lanc.ignore_v4 = False
    lanc.use_wigner = True
    lanc.mode = DL.MODE_FAST_JULIA
    lanc.init(use_symmetries = True)
    lanc.prepare_mode(10)

    lanc.run_FT(2 * N_STEPS, save_dir = str(tmp_path), debug = False, run_simm = True, prefix = 'lanczos_wigner_julia')



if __name__ == "__main__":
    # Run with python-jl
    test_lanczos(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wigner_nowigner_julia"))
