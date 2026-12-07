"""iSTAR / StapleTIS analysis of infretis simulations.

Built on the MSM, path-length and memory functions of the sister package
tistools, adapted to infretis output (``infretis_data.txt`` +
``infretis.toml`` + ``load/<pnr>/order.txt``):

* :mod:`~inftools.istar.reading`      -- infretis data, path lengths, lm1 correction
* :mod:`~inftools.istar.weights`      -- weight / tau matrices, fast :class:`PathTable`
* :mod:`~inftools.istar.msm`          -- MSM, crossing probabilities, flux / MFPT / rate
* :mod:`~inftools.istar.running`      -- running estimates over growing path prefixes
* :mod:`~inftools.istar.block_errors` -- recursive block errors (numpy only)
* :mod:`~inftools.istar.memory`       -- memory analysis and plots via tistools
* :mod:`~inftools.istar.wham`         -- WHAM on weight matrices and q-probabilities
* :mod:`~inftools.istar.rpe`          -- reweighted path ensemble: hop weights, continuous
  P_cross, conditional free energy and committor (numpy only)
* :mod:`~inftools.istar.plots`        -- workflow figures
* :mod:`~inftools.istar.report`       -- JSON / text report

Submodules are imported explicitly (``from inftools.istar.msm import ...``):
this package deliberately imports nothing on its own, so the numpy-only
parts can be used without tistools installed.
"""
