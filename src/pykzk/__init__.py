"""pyKZK: nonlinear, axisymmetric ultrasound beams and tissue heating (the FDA HITU Simulator).

A Python implementation of version 2 of the FDA HITU Simulator (Soneson 2009; 2017). The
pressure is held as K harmonics on an axisymmetric (r, z) grid and marched from the source
plane along z by operator splitting of a wide-angle KZK equation:

* the quadratic nonlinearity, as the inviscid Burgers equation on one period of the waveform
  in the time domain (:mod:`pykzk.nonlinear`);
* power-law attenuation with its dispersion, exactly, per harmonic;
* diffraction, by a Pade approximant of the one-way wave equation (wide-angle parabolic
  method), with a perfectly matched layer (:mod:`pykzk.operators`).

The absorbed power then drives the Pennes bioheat equation, from which the thermal dose
follows (:mod:`pykzk.heat`).

Every public function and method is checked at run time with beartype, unless the
environment variable ``PYKZK_NO_BEARTYPE`` is set before the package is imported.
"""

import os

if not os.environ.get("PYKZK_NO_BEARTYPE"):
    from beartype import BeartypeConf
    from beartype.claw import beartype_this_package

    # is_pep484_tower: an int is accepted where a float is expected, and a float where a complex is
    beartype_this_package(conf=BeartypeConf(is_pep484_tower=True))

from pykzk.config import GridSettings, Layer, Simulation, Transducer
from pykzk.grid import Grid
from pykzk.heat import BioheatResult, bioheat
from pykzk.results import PlaneOutput, Result
from pykzk.solver import solve

__version__ = "2.0.0"

__all__ = [
    "BioheatResult",
    "Grid",
    "GridSettings",
    "Layer",
    "PlaneOutput",
    "Result",
    "Simulation",
    "Transducer",
    "__version__",
    "bioheat",
    "solve",
]
