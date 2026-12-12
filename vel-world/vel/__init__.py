import os as _os
# Evita la sovra-sottoscrizione dei thread BLAS con il canale di campo di velmind
# (richiesta del thread mente). Efficace se `vel` e' importato prima di numpy.
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_k, "1")
