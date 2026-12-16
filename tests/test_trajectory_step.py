"""run_trajectory() + CopasiTrajectoryStep: a full SBML trajectory via COPASI,
reusable as a function and as a composable process-bigraph Step."""
import math

import pytest

from viva_copasi import run_trajectory, CopasiTrajectoryStep

# Minimal SBML: S1 -> S2 with mass-action k1 (first-order decay of S1).
SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="m">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="S1" compartment="c" initialConcentration="10" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="S2" compartment="c" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters><parameter id="k1" value="0.3" constant="true"/></listOfParameters>
    <listOfReactions>
      <reaction id="J1" reversible="false">
        <listOfReactants><speciesReference species="S1" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts><speciesReference species="S2" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>k1</ci><ci>S1</ci></apply>
        </math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""


def test_run_trajectory_reports_concentrations_and_decay():
    results, wall = run_trajectory(SBML, duration=10.0, n_points=11, observables=["S1", "S2"])
    assert len(results["time"]) == 11 and results["time"][0] == 0.0
    assert abs(results["S1"][-1] - 10 * math.exp(-3)) < 0.05   # ~0.498
    assert wall >= 0.0


def test_run_trajectory_parameter_override():
    base, _ = run_trajectory(SBML, duration=10.0, n_points=11, observables=["S1"])
    faster, _ = run_trajectory(SBML, duration=10.0, n_points=11, observables=["S1"],
                               parameters={"k1": 0.6})
    assert faster["S1"][-1] < base["S1"][-1]


def test_run_trajectory_unknown_parameter_is_value_error():
    with pytest.raises(ValueError):
        run_trajectory(SBML, duration=10.0, n_points=11, observables=["S1"],
                       parameters={"bogus": 1.0})


def test_reuse_matches_fresh_import_across_a_parameter_sweep():
    """A same-model parameter sweep reuses one imported, already-frozen datamodel;
    each run must give bit-for-bit the same trajectory as a fresh import (#43)."""
    from viva_copasi.processes import clear_model_cache

    clear_model_cache()
    ks = [0.15, 0.45, 0.75]
    reused = [run_trajectory(SBML, duration=10.0, n_points=11, observables=["S1", "S2"],
                             parameters={"k1": k})[0] for k in ks]            # reuse=True (default)
    fresh = [run_trajectory(SBML, duration=10.0, n_points=11, observables=["S1", "S2"],
                            parameters={"k1": k}, reuse=False)[0] for k in ks]
    for r, f in zip(reused, fresh):
        assert r["S1"] == pytest.approx(f["S1"], abs=1e-9, rel=0)
        assert r["S2"] == pytest.approx(f["S2"], abs=1e-9, rel=0)
    assert reused[0]["S1"][-1] != reused[-1]["S1"][-1]   # the sweep genuinely depends on k1


def test_reuse_caches_one_model_per_sbml_and_param_keyset():
    from viva_copasi.processes import _MODEL_CACHE, clear_model_cache

    clear_model_cache()
    run_trajectory(SBML, duration=5.0, n_points=6, observables=["S1"], parameters={"k1": 0.2})
    run_trajectory(SBML, duration=5.0, n_points=6, observables=["S1"], parameters={"k1": 0.9})
    assert len(_MODEL_CACHE) == 1                         # same sbml + same param keys -> one import
    run_trajectory(SBML, duration=5.0, n_points=6, observables=["S1"])   # different key set
    assert len(_MODEL_CACHE) == 2


def test_reuse_false_bypasses_the_cache():
    from viva_copasi.processes import _MODEL_CACHE, clear_model_cache

    clear_model_cache()
    run_trajectory(SBML, duration=5.0, n_points=6, observables=["S1"],
                   parameters={"k1": 0.2}, reuse=False)
    assert len(_MODEL_CACHE) == 0


def test_step_runs_inside_a_composite_and_profiles():
    from process_bigraph import Composite
    from bigraph_schema import allocate_core

    core = allocate_core()
    core.register_link("CopasiTrajectoryStep", CopasiTrajectoryStep)
    doc = {
        "result": {},
        "engine": {
            "_type": "step", "address": "local:CopasiTrajectoryStep",
            "config": {"model_source": SBML, "duration": 10.0, "n_points": 11,
                       "observables": ["S1", "S2"], "parameters": {}},
            "outputs": {"result": ["result"]},
        },
    }
    comp = Composite({"state": doc}, core=core)
    comp._profile_per_process = True
    comp.run(10.0)
    rep = comp.state["result"]
    assert "results" in rep and abs(rep["results"]["S1"][-1] - 10 * math.exp(-3)) < 0.05
    ts = comp.timing_summary()
    assert ts.total > 0 and ts.per_process
