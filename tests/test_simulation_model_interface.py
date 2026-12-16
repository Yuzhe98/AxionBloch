"""Checks for model-independent simulation dispatch."""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy import units as unit

from axionbloch.EarthBoundAxionHalo import EarthBoundAxionHalo
from axionbloch import SimuTools


def test_custom_model_receives_options_without_type_dispatch(monkeypatch):
    class Model:
        def setAxionFields(self, field, simulation, options, numFields, rand_seed, verbose=False):
            self.received = (field, simulation, options, numFields, rand_seed)

    class FakeSimulation:
        def __init__(self, **kwargs):
            self.excField = kwargs["excField"]
            self.magnet = SimpleNamespace(numPt=1)
            self.numSteps = 10

        def generateTrajectories(self, **kwargs):
            self.generated = True

        def keepMeanStd(self):
            pass

    monkeypatch.setattr(SimuTools, "Simulation", FakeSimulation)
    model = Model()
    field = object()
    params = {
        "axion": model, "sample": object(), "magnet": object(), "excField": field,
        "numFields": 2, "rand_seed": 3, "init_M": None, "init_M_theta": None,
        "init_M_phi": None, "rate": None, "duration": None,
        "setting": "legacy", "model_options": {"setting": "new"},
    }
    simulations = SimuTools.Simulations(all_params=[params])
    simulations.run()
    assert model.received[0] is field
    assert model.received[1] is simulations.pool[0].simu
    assert model.received[2]["setting"] == "new"
    assert model.received[3:] == (2, 3)
    assert simulations.pool[0].simu.generated


def test_earth_bound_population_validation_and_mass_conversion():
    halo = object.__new__(EarthBoundAxionHalo)
    field = SimpleNamespace()
    captured = {}
    field.setEarthBoundAxionFields = lambda **kwargs: captured.update(kwargs)
    simulation = SimpleNamespace(sample=object(), timeStep=1 * unit.s, timeLen=10,
                                 RCF_freq=1 * unit.Hz)
    options = {"station": object(), "start_time": object(), "total_mass": 2 * unit.kg,
               "state_populations": {"2p": 0.25, "3p": 0.75}}
    halo.setAxionFields(field, simulation, options, 1, 0)
    assert captured["state_masses"] == {"2p": 0.5 * unit.kg, "3p": 1.5 * unit.kg}
    options["state_populations"] = {"2p": np.nan}
    with pytest.raises(ValueError, match="state_populations"):
        halo.setAxionFields(field, simulation, options, 1, 0)
