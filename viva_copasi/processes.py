import threading
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Any

import pandas as pd
from pandas import DataFrame
from process_bigraph import Process, Step
import COPASI
from basico import (
    load_model,
    load_model_from_string,
    get_species,
    get_reactions,
    run_time_course,
    run_time_course_with_output,
    run_steadystate,
    get_value,
    get_parameters,
    set_parameters,
    set_species,
)

from engine_core import UniformTimeCourseStep

from viva_copasi.parameter_estimation import (
    estimate,
    build_experiment_dataframe,
    resimulation_rmsd,
)


# Species-not-found is a warning, not an error: partial updates are legitimate
# (a config may name species absent from a given model). warnings.warn (rather
# than print) surfaces through a workbench worker's warning capture instead of
# vanishing to stdout.


def _model_path_resolution(model_source: str) -> str:
    """Resolve a model reference to a loadable path or URL.

    URLs pass through unchanged; relative paths resolve against Path.cwd().
    Raises FileNotFoundError (naming the resolved path and cwd) if a file path
    does not exist, rather than letting load_model silently return None.
    """
    if model_source.startswith(('http://', 'https://')):
        return model_source
    p = Path(model_source)
    cwd = Path.cwd()
    if not p.is_absolute():
        p = cwd / p
    if not p.exists():
        raise FileNotFoundError(
            f"COPASI/SBML model not found: model_source={model_source!r} "
            f"resolved to {str(p)!r} (cwd={str(cwd)!r}). "
            f"Pass an absolute path or a path relative to the current "
            f"working directory ({cwd})."
        )
    return str(p)


def _looks_like_model_content(model_source: str) -> bool:
    """True when ``model_source`` is raw model TEXT (SBML or COPASI XML) rather
    than a filesystem path or URL (#15).

    COPASI and SBML documents are XML, so their first non-whitespace character
    is always ``<`` (e.g. ``<?xml``, ``<sbml``, ``<COPASI``). No filesystem path
    or http(s) URL begins that way, so a leading ``<`` unambiguously marks model
    content — including multiline SBML passed via ``open(...).read()``.
    """
    return isinstance(model_source, str) and model_source.lstrip().startswith('<')


def _load_model_source(model_source: str):
    """Load a COPASI/SBML model from either raw model text or a path/URL (#15).

    Raw model content (detected by a leading ``<``) is loaded with basico's
    string loader ``load_model_from_string``; anything else is resolved as a
    path/URL via :func:`_model_path_resolution` (preserving the prior behavior,
    including the FileNotFoundError on a missing path) and loaded from disk/URL.
    Returns the loaded ``COPASI.CDataModel``; raises if loading yields None.
    """
    if _looks_like_model_content(model_source):
        dm = load_model_from_string(model_source)
        if dm is None:
            raise RuntimeError(
                "load_model_from_string(...) returned None; the provided "
                "model_source text is not a valid COPASI/SBML model."
            )
        return dm
    resolved = _model_path_resolution(model_source)
    dm = load_model(resolved)
    if dm is None:
        raise RuntimeError(
            f"load_model({model_source!r}) returned None (resolved path: "
            f"{resolved!r}). "
            "Check that the file exists and is a valid COPASI/SBML model."
        )
    return dm


def _set_initial_concentrations(changes, dm):
    """
    changes: iterable of (species_name, value) pairs
    dm: COPASI DataModel as returned by basico.load_model
    """
    model = dm.getModel()
    assert isinstance(model, COPASI.CModel)

    references = COPASI.ObjectStdVector()

    for name, value in changes:
        species = model.getMetabolite(name)
        if species is None:
            warnings.warn(f"Species {name} not found in model; skipping")
            continue
        assert isinstance(species, COPASI.CMetab)
        species.setInitialConcentration(float(value))
        references.append(species.getInitialConcentrationReference())

    if len(references) > 0:
        model.updateInitialValues(references)


def _get_transient_concentration(name, dm):
    """
    Return the *current* concentration (not initial) of a species.
    """
    model = dm.getModel()
    assert isinstance(model, COPASI.CModel)

    species = model.getMetabolite(name)
    if species is None:
        warnings.warn(f"Species {name} not found in model; returning None")
        return None
    assert isinstance(species, COPASI.CMetab)
    return float(species.getConcentration())


def _get_transient_amount(name, dm):
    """Return the *current* amount (particle number, in the model's quantity
    units) of a species. COPASI's particle number already folds in the
    compartment volume, so this is concentration * volume (times the quantity
    unit's Avogadro factor) — see issue #18."""
    model = dm.getModel()
    assert isinstance(model, COPASI.CModel)

    species = model.getMetabolite(name)
    if species is None:
        warnings.warn(f"Species {name} not found in model; returning None")
        return None
    assert isinstance(species, COPASI.CMetab)
    return float(species.getValue())


# Issue #18: COPASI reports a species' bare name ("S1") as particle count but
# "[S1]" as concentration, and which one its *default* output uses tracks the
# species' SBML hasOnlySubstanceUnits flag — so a model's default species output
# can silently mix concentrations and particle counts. The wrapper hides this:
# the `species_units` config key forces the default species output into one kind
# for every species. COPASI exposes both quantities directly (concentration vs
# particle-number reference), each already accounting for compartment volume, so
# the wrapper selects the reference explicitly rather than reading the per-species
# flag. Same key name / semantics as the viva-tellurium sibling (#14).
SPECIES_UNITS_CONCENTRATION = 'concentration'
SPECIES_UNITS_AMOUNT = 'amount'
_VALID_SPECIES_UNITS = (SPECIES_UNITS_CONCENTRATION, SPECIES_UNITS_AMOUNT)


class BaseCopasi:
    cmodel = None
    dm = None
    species_ids = None
    sbml_to_name = None

    def interpret_sbml(self):
        model_source = self.config['model_source']

        # ---- Load COPASI model ----
        # model_source may be a path/URL or raw SBML/COPASI model text (#15).
        self.dm = _load_model_source(model_source)
        self._build_model_maps()

    def load_model_from_text(self, sbml_text: str) -> None:
        """Load the model from raw SBML/COPASI TEXT arriving on the ``model_in``
        port, replacing whatever ``interpret_sbml`` loaded from ``model_source``.

        Routes through the same ``_load_model_source`` path #15 added for raw
        model content (leading ``<``), then rebuilds ``self.dm`` / ``self.cmodel``
        / the species maps and re-snapshots the initial state via
        :meth:`_build_model_maps`, so a subsequent reset reflects THIS model, not
        the config one. Mirrors the viva-tellurium sibling's model_in path."""
        self.dm = _load_model_source(sbml_text)
        self._build_model_maps()

    def _build_model_maps(self) -> None:
        """Post-load wiring shared by :meth:`interpret_sbml` (config
        ``model_source``) and :meth:`load_model_from_text` (the ``model_in``
        port), so both produce identical internal state.

        Captures the COPASI model handle, the SBML-id <-> COPASI-name species
        maps, and the initial-state snapshot."""
        self.cmodel = self.dm.getModel()

        # A valid ODE model may have NO species (only parameters + rate rules),
        # in which case basico's get_species returns None rather than an empty
        # frame (#27). Treat that as an empty species set and carry on instead
        # of indexing None (which raised TypeError: 'NoneType' is not
        # subscriptable).
        spec_df = get_species(model=self.dm)
        if spec_df is None:
            self.species_ids = []
            self.sbml_to_name = {}
        else:
            # External canonical IDs: SBML IDs
            self.species_ids = spec_df["sbml_id"].tolist()
            # Mapping: SBML ID -> COPASI display name (index)
            self.sbml_to_name = {
                spec_df.loc[name, "sbml_id"]: name
                for name in spec_df.index
            }

        # Reaction ids are NOT fetched here. basico.get_reactions ->
        # get_reaction_mapping (COPASI.CReactionInterface) segfaults when
        # libroadrunner (tellurium) was imported first in the same process:
        # the two packages each statically link their own libSBML build, and
        # on Linux's flat symbol namespace the second-loaded copy binds to the
        # first's incompatible symbols (#26). CopasiUTCStep never needs
        # reaction data, so calling get_reactions in the shared load path
        # crashed it for nothing. The flux-reporting variants fetch reactions
        # lazily inside update() instead (where they already re-call
        # get_reactions), so interpret_sbml stays on the crash-free path.

        # Snapshot the model's configured initial state so the zero-time Step
        # variants can reset to it before each firing (#28). Captured here, used
        # only by the Steps' reset — the stateful Process variant never resets.
        self._snapshot_initial_state()

    # -----------------------------------------------------------------
    # First-class model ports (model_in / model_out), SBML text.
    # Mirrors viva-tellurium #12: an SBML model is a first-class data object
    # wired between steps. The payload is SBML text; it round-trips model
    # structure + current values (and resets integrator internal state).
    # -----------------------------------------------------------------
    def get_sbml(self) -> str:
        """Serialize the current COPASI model to SBML text — the ``model_out``
        payload and the symmetric partner of the viva-tellurium ``get_sbml()``.

        COPASI exposes no ``get_sbml()`` of its own, so this wraps the
        ``CDataModel.exportSBMLToString()`` export. Because ``update()`` runs its
        time course / steady-state solve with ``update_model=True``, the model's
        initial state is the run's END state by the time this is called, so the
        exported SBML carries the end-state values — exactly what the ``model_in``
        port consumes to continue a run."""
        return self.dm.exportSBMLToString()

    def _maybe_load_model_in(self, inputs) -> None:
        """If ``inputs`` carries a non-empty ``model_in`` string, load the model
        from it (taking precedence over the config ``model_source``). Absent /
        None / empty -> no-op, so behavior is exactly as before the port existed.
        Call at the START of ``update()``, before any reset, so the reset and
        subsequent solve operate on the provided model."""
        model_in = (inputs or {}).get('model_in')
        if model_in:
            self.load_model_from_text(model_in)

    def _maybe_emit_model_out(self, update: Dict[str, Any]) -> Dict[str, Any]:
        """Add ``model_out`` (current SBML serialization) to an ``update`` return
        dict ONLY when ``emit_model_out`` is configured True — the "emitted only
        when the port is declared" rule, so default-off composites are unchanged.
        """
        if self.config.get('emit_model_out'):
            update['model_out'] = self.get_sbml()
        return update

    def get_concentrations_from_sbml(self) -> Dict[str, Any]:
        return {
            "species_concentrations": {
                sbml_id: _get_transient_concentration(
                    name=self.sbml_to_name[sbml_id],  # COPASI name
                    dm=self.dm
                )
                for sbml_id in self.species_ids
            }
        }

    def _snapshot_initial_state(self) -> None:
        """Record the model's configured initial values right after loading, so
        a zero-time Step can restore them before each firing (#28).

        Captures the initial concentration of every species and the initial
        value of every global quantity (covers rate-rule-driven parameters, like
        the no-species model in #27). Reaction/compartment edge cases are out of
        scope; these two cover the stateful quantities COPASI advances in a time
        course."""
        sp = get_species(model=self.dm)
        self._initial_species = (
            {}
            if sp is None
            else {
                name: float(sp.loc[name, "initial_concentration"])
                for name in sp.index
            }
        )
        gq = get_parameters(model=self.dm)
        self._initial_globals = (
            {}
            if gq is None
            else {
                name: float(gq.loc[name, "initial_value"])
                for name in gq.index
            }
        )

    def _reset_to_initial_state(self) -> None:
        """Restore the initial values snapshotted in :meth:`_snapshot_initial_state`.

        Makes a zero-time Step a pure function of its inputs: without this, a
        prior ``run_time_course(update_model=True)`` leaves the model's initial
        state at the previous end-state and the next firing continues from there
        (#28). Called at the start of each Step ``update()``; the time-coupled
        Process variant deliberately does not call it."""
        for name, value in getattr(self, "_initial_species", {}).items():
            set_species(name=name, exact=True, initial_concentration=value, model=self.dm)
        for name, value in getattr(self, "_initial_globals", {}).items():
            set_parameters(name=name, exact=True, initial_value=value, model=self.dm)

    def species_units(self) -> str:
        """The default-species-output unit policy (#18): 'concentration'
        (default) or 'amount'. Validated so a typo fails loudly rather than
        silently falling back."""
        units = self.config.get('species_units') or SPECIES_UNITS_CONCENTRATION
        if units not in _VALID_SPECIES_UNITS:
            raise ValueError(
                f"species_units={units!r} is invalid; expected one of "
                f"{_VALID_SPECIES_UNITS}."
            )
        return units

    def timecourse_option_kwargs(self) -> Dict[str, Any]:
        """Translate the simulation-option config keys into basico
        ``run_time_course`` kwargs.

        Keys left unset (None) are omitted so basico applies its own defaults,
        preserving the previous behavior when no options are supplied.

        Key vocabulary (shared with the tellurium wrapper where the concept
        exists):

        * ``method``             -> ``method``  (basico method name, e.g.
          ``deterministic``/``lsoda``, ``stochastic``, ``directMethod`` ...).
          Tellurium calls the analogous key ``integrator`` (``cvode``/
          ``gillespie``); COPASI's native term is ``method``, matching basico
          and the existing ``ParameterEstimationStep``.
        * ``relative_tolerance`` -> ``r_tol``   (matches tellurium's key name)
        * ``absolute_tolerance`` -> ``a_tol``   (matches tellurium's key name)
        * ``step_size``          -> ``stepsize`` (output step size)
        """
        kw: Dict[str, Any] = {}
        method = self.config.get('method')
        if method:
            kw['method'] = method
        r_tol = self.config.get('relative_tolerance')
        if r_tol is not None:
            kw['r_tol'] = float(r_tol)
        a_tol = self.config.get('absolute_tolerance')
        if a_tol is not None:
            kw['a_tol'] = float(a_tol)
        step_size = self.config.get('step_size')
        if step_size is not None:
            kw['stepsize'] = float(step_size)
        return kw


class CopasiUTCStep(Step, BaseCopasi):

    config_schema = {
        'model_source': 'string',
        'time': 'float',
        'n_points': 'integer',
        # Output start time; default 0.0 preserves prior behavior (#13).
        'start_time': {'_type': 'float', '_default': 0.0},
        # Explicit output time points (#16): when set, the time course reports
        # output at exactly these times (via basico's `values=` argument),
        # overriding the uniform start_time/time/n_points path. Absent (None)
        # keeps the current uniform behavior. Same key name and list shape as the
        # viva-tellurium sibling (#11).
        'output_times': 'maybe[list[float]]',
        # Simulation options; absent (None) -> basico defaults (#14).
        'method': 'maybe[string]',
        'relative_tolerance': 'maybe[float]',
        'absolute_tolerance': 'maybe[float]',
        'step_size': 'maybe[float]',
        # Output selection (#17): list of element identifiers to report, e.g.
        # ['Time', '[LacI protein]', '(reaction).Flux']. Absent/empty keeps the
        # current behavior (basico's default species+parameter output). Same key
        # name and list shape as the tellurium wrapper's `selections` (#13); the
        # identifier vocabulary is COPASI's (display names / CNs), analogous to
        # how `method` uses COPASI's vocabulary while the key name is shared.
        'selections': 'maybe[list[string]]',
        # Units for the default species output (#18): 'concentration' (default,
        # prior behavior) or 'amount' (particle number). Ignored when explicit
        # `selections` are given — those are reported verbatim. Same key name /
        # semantics as the viva-tellurium sibling (#14).
        'species_units': {'_type': 'string', '_default': SPECIES_UNITS_CONCENTRATION},
        # First-class model ports: when True, declare the model_out output port
        # and emit the post-update SBML serialization on it. Default False keeps
        # existing composites unchanged. Mirrors viva-tellurium #12.
        'emit_model_out': {'_type': 'boolean', '_default': False},
    }

    def initialize(self, config=None):
        self.interpret_sbml()

        # Simulation parameters
        self.interval = float(self.config.get('time', 1.0))
        self.n_points = int(self.config.get('n_points', 2))   # <-- NEW

        # Explicit output time points (#16). When given, they drive output and
        # the uniform n_points requirement does not apply.
        self.output_times = list(self.config.get('output_times') or [])

        if not self.output_times and self.n_points < 2:
            raise ValueError("n_points must be >= 2")

        self.intervals = self.n_points - 1   # COPASI requires this

        # Output start time (#13): honor config, default 0.0.
        self.start_time = float(self.config.get('start_time') or 0.0)

    def initial_state(self) -> Dict[str, Any]:
        return self.get_concentrations_from_sbml()

    def inputs(self):
        return {
            'species_concentrations': 'map[float]',
            'species_counts': 'map[float]',
            # First-class model port: a non-empty SBML string loads the model
            # from it (precedence over model_source). Absent -> unchanged.
            'model_in': 'maybe[string]',
        }

    def outputs(self):
        out = {
            'result': 'numeric_result',
        }
        # model_out is declared only when opted in, so default documents are
        # unaffected (outputs() reads self.config).
        if self.config.get('emit_model_out'):
            out['model_out'] = 'string'
        return out

    def update(self, inputs):
        # model_in port: a provided SBML string replaces the config model
        # BEFORE the reset/snapshot, so the snapshot reflects the provided model.
        self._maybe_load_model_in(inputs)

        # A zero-time Step is a pure function of its inputs: reset the model to
        # its configured initial state so each firing starts fresh, rather than
        # continuing from the previous run's end-state (#28).
        self._reset_to_initial_state()

        # Apply incoming concentrations
        spec_data = inputs.get('species_counts', {}) or {}
        # species_counts is keyed by SBML id; COPASI's setter takes the COPASI name (sbml_to_name). Passing the SBML id
        # silently skipped every species whose COPASI name differs (the repressilator's PX).
        changes = [
            (self.sbml_to_name[sbml_id], float(value))
            for sbml_id, value in spec_data.items()
            if sbml_id in self.species_ids
        ]

        if changes:
            _set_initial_concentrations(changes, self.dm)

        selections = self.config.get('selections') or None

        # Time-span kwargs (#16): explicit `output_times` collect output at
        # exactly those points via basico's `values=`, overriding the uniform
        # start_time/duration/intervals path. Absent -> the uniform path,
        # unchanged.
        if self.output_times:
            time_kwargs = {'values': [float(t) for t in self.output_times]}
        else:
            time_kwargs = {
                'start_time': self.start_time,
                'duration': self.config['time'],
                'intervals': self.intervals,
            }

        if selections:
            # Output selection (#17): report exactly the requested elements via
            # basico's output_selection path. The selection strings are COPASI
            # display names / CNs (e.g. 'Time', '[species]', '(reaction).Flux').
            # run_time_course_with_output returns 'Time' as a regular column
            # (not the index) and does not take use_sbml_id.
            tc: DataFrame = run_time_course_with_output(
                output_selection=list(selections),
                update_model=True,
                model=self.dm,
                **time_kwargs,
                **self.timecourse_option_kwargs(),
            )
            if 'Time' in tc.columns:
                time_list = tc['Time'].to_list()
                columns = [c for c in tc.columns if c != 'Time']
            else:
                time_list = tc.index.to_list()
                columns = [c for c in tc.columns]
            result = {
                "time": time_list,
                "columns": columns,
                "values": tc[columns].values.tolist(),
            }
            return self._maybe_emit_model_out({"result": result})

        # --- Run COPASI time course with intervals = n_points - 1 ---
        # species_units (#18): concentration (basico default) vs amount
        # (particle number). use_concentrations=False makes basico return the
        # particle-number data for species columns; global-quantity columns are
        # unaffected (their value is the same either way).
        tc: DataFrame = run_time_course(
            update_model=True,
            use_sbml_id=True,
            use_concentrations=(self.species_units() == SPECIES_UNITS_CONCENTRATION),
            model=self.dm,
            **time_kwargs,
            **self.timecourse_option_kwargs(),
        )

        # COPASI's time course reports only the species that change. Boundary and unchanging species are in the model but
        # absent from it; report them as constant columns, so every species of the model appears in the output.
        read = (
            _get_transient_concentration
            if self.species_units() == SPECIES_UNITS_CONCENTRATION
            else _get_transient_amount
        )
        for sbml_id in self.species_ids:
            if sbml_id not in tc.columns:
                tc[sbml_id] = read(name=self.sbml_to_name[sbml_id], dm=self.dm)

        # Time series
        time_list = tc.index.to_list()

        result = {
            "time": time_list,
            "columns": [c for c in tc.columns],
            "values": tc.values.tolist(),
            # "n_spacial_dimensions": tc.shape,
        }

        return self._maybe_emit_model_out({"result": result})


class CopasiSteadyStateStep(Step, BaseCopasi):

    config_schema = {
        'model_source': 'string',
        'time': 'float',  # kept for symmetry, not used
        # Steady-state options; absent (None) -> basico/COPASI defaults (#14).
        # relative_tolerance maps to the Enhanced Newton method's acceptance
        # 'Resolution'; criterion is the acceptance 'Target Criterion'
        # ('Distance and Rate' | 'Distance' | 'Rate'). The time-course-only
        # options (method name, absolute_tolerance, step_size) do not apply to
        # the steady-state task.
        'relative_tolerance': 'maybe[float]',
        'criterion': 'maybe[string]',
        # Remaining Steady-State task options (#19). Each maps to one setting of
        # the COPASI "Enhanced Newton" steady-state method (names as returned by
        # basico.get_task_settings(T.STEADY_STATE)['method']). Absent (None) ->
        # COPASI's default for that setting, so the default run is unchanged.
        # These names are engine-specific (Enhanced Newton); the tellurium
        # sibling (#15) exposes its own roadrunner steady-state options.
        'derivation_factor': 'maybe[float]',               # 'Derivation Factor'
        'iteration_limit': 'maybe[integer]',               # 'Iteration Limit'
        'use_newton': 'maybe[boolean]',                    # 'Use Newton'
        'use_integration': 'maybe[boolean]',               # 'Use Integration'
        'use_back_integration': 'maybe[boolean]',          # 'Use Back Integration'
        'accept_negative_concentrations': 'maybe[boolean]',  # 'Accept Negative Concentrations'
        'forward_integration_duration': 'maybe[float]',    # 'Maximum duration for forward integration'
        'backward_integration_duration': 'maybe[float]',   # 'Maximum duration for backward integration'
        # Output selection (#17): list of element identifiers whose steady-state
        # values to report, e.g. ['[LacI protein]', '(reaction).Flux']. Absent/
        # empty keeps the current behavior. Same key name and list shape as the
        # tellurium wrapper's `selections` (#13); the identifiers are COPASI
        # display names / CNs. basico has no steady-state output_selection, so
        # each element's steady-state value is read back via basico.get_value.
        'selections': 'maybe[list[string]]',
        # Units for the default species output (#18): 'concentration' (default,
        # prior behavior) or 'amount' (particle number). Applies to the
        # `species_concentrations` values; explicit `selections` are verbatim.
        'species_units': {'_type': 'string', '_default': SPECIES_UNITS_CONCENTRATION},
        # Reaction flux reporting (#26). Default True preserves prior behavior.
        # When False, the get_reactions() flux-assembly block is skipped entirely
        # and `fluxes` is emitted as {}. On Linux, basico.get_reactions segfaults
        # after a Tellurium/libroadrunner step shares the process (both statically
        # link their own libSBML), so a tellurium+COPASI co-sim sets this False to
        # avoid the crash path without any upstream change.
        'report_fluxes': {'_type': 'boolean', '_default': True},
        # First-class model ports: when True, declare the model_out output port
        # and emit the post-solve SBML serialization. Default False keeps
        # existing composites unchanged. Mirrors viva-tellurium #12.
        'emit_model_out': {'_type': 'boolean', '_default': False},
    }

    def initialize(self, config=None):
        self.interpret_sbml()

    # (config key, Enhanced-Newton method setting name, cast) for the
    # steady-state options exposed in #19. Resolution and Target Criterion are
    # the pre-existing relative_tolerance/criterion keys (#14) and handled below.
    _SS_METHOD_OPTIONS = (
        ('derivation_factor', 'Derivation Factor', float),
        ('iteration_limit', 'Iteration Limit', int),
        ('use_newton', 'Use Newton', bool),
        ('use_integration', 'Use Integration', bool),
        ('use_back_integration', 'Use Back Integration', bool),
        ('accept_negative_concentrations', 'Accept Negative Concentrations', bool),
        ('forward_integration_duration',
         'Maximum duration for forward integration', float),
        ('backward_integration_duration',
         'Maximum duration for backward integration', float),
    )

    def steadystate_option_kwargs(self) -> Dict[str, Any]:
        """Translate steady-state config keys into basico ``run_steadystate``
        kwargs. Unset (None) keys are omitted so COPASI's defaults apply."""
        kw: Dict[str, Any] = {}
        method: Dict[str, Any] = {}
        r_tol = self.config.get('relative_tolerance')
        if r_tol is not None:
            # Enhanced Newton acceptance resolution, in get_task_settings form.
            method['Resolution'] = float(r_tol)
        # Remaining Enhanced-Newton method options (#19).
        for cfg_key, setting_name, cast in self._SS_METHOD_OPTIONS:
            val = self.config.get(cfg_key)
            if val is not None:
                method[setting_name] = cast(val)
        if method:
            kw['settings'] = {'method': method}
        criterion = self.config.get('criterion')
        if criterion:
            kw['criterion'] = criterion
        return kw

    # ------------------------------------------------
    # initial state (SBML IDs externally)
    # ------------------------------------------------
    def initial_state(self) -> Dict[str, Any]:
        return self.get_concentrations_from_sbml()

    # ------------------------------------------------
    # ports
    # ------------------------------------------------
    def inputs(self):
        # Externally everything uses SBML IDs
        return {
            'species_concentrations': 'map[float]',  # SBML IDs
            'counts': 'map[float]',          # SBML IDs
            # First-class model port: a non-empty SBML string loads the model
            # from it (precedence over model_source). Absent -> unchanged.
            'model_in': 'maybe[string]',
        }

    def outputs(self):
        # Match TelluriumSteadyStateStep: nested results
        out = {
            'results': 'any',
        }
        # model_out declared only when opted in (outputs() reads self.config).
        if self.config.get('emit_model_out'):
            out['model_out'] = 'string'
        return out

    # ------------------------------------------------
    # steady-state update
    # ------------------------------------------------
    def update(self, inputs):
        # model_in port: a provided SBML string replaces the config model BEFORE
        # the reset/snapshot, so the snapshot reflects the provided model.
        self._maybe_load_model_in(inputs)

        # Zero-time Step: reset to the configured initial state so repeated
        # firings are a pure function of the inputs (#28). run_steadystate with
        # update_model=True otherwise leaves the model at the solved state, so a
        # prior solve could seed the next one.
        self._reset_to_initial_state()

        # 1) Prefer counts, otherwise concentrations (keys are SBML IDs).
        # The second key must match the declared input port (species_concentrations);
        # reading 'concentrations' silently dropped the wired concentration input.
        spec_data = (
            inputs.get('counts')
            or inputs.get('species_concentrations')
            or {}
        )

        # Convert SBML IDs -> COPASI names for internal set
        changes = []
        for sbml_id, value in spec_data.items():
            name = self.sbml_to_name.get(sbml_id)
            if name is not None:
                changes.append((name, float(value)))

        if changes:
            _set_initial_concentrations(changes, self.dm)

        # 2) Run COPASI steady-state task
        # (use_sbml_id affects task I/O naming, but we read from get_species anyway)
        run_steadystate(
            update_model=True,
            use_sbml_id=True,
            model=self.dm,
            **self.steadystate_option_kwargs(),
        )

        # 3) Read back steady-state species values (SBML IDs externally).
        # species_units (#18): 'concentration' -> the 'concentration' column;
        # 'amount' -> the 'particle_number' column (amount, volume-aware).
        spec_df = get_species(model=self.dm)
        # spec_df is indexed by COPASI name, with 'sbml_id', 'concentration'
        # and 'particle_number' columns.
        value_col = (
            "concentration"
            if self.species_units() == SPECIES_UNITS_CONCENTRATION
            else "particle_number"
        )
        species_conc_ss = {}
        for name in spec_df.index:
            sbml_id = spec_df.loc[name, "sbml_id"]
            if sbml_id in self.species_ids:
                species_conc_ss[sbml_id] = float(spec_df.loc[name, value_col])

        # 4) Steady-state reaction fluxes.
        # Reaction ids come straight from the frame we fetch here (a model may
        # legitimately have no reactions -> None, #27), not from a value cached
        # at load time (#26). Skipped entirely when report_fluxes is False, so a
        # Linux tellurium+COPASI co-sim never hits the get_reactions segfault
        # (#26); fluxes is then emitted as an empty map.
        if self.config.get("report_fluxes", True):
            rxn_df = get_reactions(model=self.dm)
            reaction_fluxes_ss = (
                {}
                if rxn_df is None
                else {rid: float(rxn_df.loc[rid, 'flux']) for rid in rxn_df.index}
            )
        else:
            reaction_fluxes_ss = {}

        # 5) Package as one-point "time series" (t = 0.0) to match Tellurium
        time_list = [0.0]

        species_json = {sid: [val] for sid, val in species_conc_ss.items()}
        flux_json = {rid: [val] for rid, val in reaction_fluxes_ss.items()}

        results = {
            "time": time_list,
            "species_concentrations": species_json,  # SBML IDs as keys
            "fluxes": flux_json,
        }

        # Output selection (#17): report the steady-state value of each
        # requested element. Keyed by the selection string, each value is a
        # one-element list to match the one-point "time series" convention used
        # by species_concentrations / fluxes above. Only added when requested,
        # so the default output is unchanged.
        selections = self.config.get('selections') or None
        if selections:
            selection_json = {}
            for sel in selections:
                v = get_value(sel, model=self.dm)
                selection_json[sel] = [float(v)] if v is not None else [None]
            results["selections"] = selection_json

        return self._maybe_emit_model_out({"results": results})


class CopasiUTCProcess(Process, BaseCopasi):
    """Incremental (uniform-time-course) COPASI simulation as a per-tick Process.

    Fast by default — do NOT wrap basico's high-level ``set_species`` /
    ``get_species`` around this. Each ``update()`` writes incoming species with
    the low-level COPASI API (``CMetab.setInitialConcentration`` + a single
    ``model.updateInitialValues(...)`` state-sync — see
    ``_set_initial_concentrations``) and reads them back with per-metabolite
    ``getConcentration()``. That path is ~500x faster than calling
    ``basico.set_species`` / ``get_species`` per name in a loop (which rebuilds a
    DataFrame through the global-model indirection every call), and is the
    reason the set/get marshalling is a minority (~1/4) of an ``update()`` — the
    COPASI solve dominates. There is no slower "default" mode to opt out of.
    """

    config_schema = {
        'model_source': 'string',
        'time': 'float',
        'intervals': 'integer',
        # Output start time; default 0.0 preserves prior behavior (#13).
        'start_time': {'_type': 'float', '_default': 0.0},
        # Simulation options; absent (None) -> basico defaults (#14).
        'method': 'maybe[string]',
        'relative_tolerance': 'maybe[float]',
        'absolute_tolerance': 'maybe[float]',
        'step_size': 'maybe[float]',
        # Units for the species_concentrations output (#18). Same key name as the
        # viva-tellurium sibling (#14), but only 'concentration' is accepted here:
        # 'amount' is refused in initialize() until the per-tick delta's units agree.
        'species_units': {'_type': 'string', '_default': SPECIES_UNITS_CONCENTRATION},
        # Reaction flux reporting (#26). Default True preserves prior behavior
        # (a get_reactions() call every tick). When False, that call is skipped
        # entirely and `fluxes` is emitted as {}. On Linux, basico.get_reactions
        # segfaults once a Tellurium/libroadrunner step shares the process (both
        # statically link their own libSBML), so a per-tick tellurium+COPASI
        # co-sim sets this False to avoid the crash path, with no upstream change.
        'report_fluxes': {'_type': 'boolean', '_default': True},
        # First-class model ports: when True, declare the model_out output port
        # and emit the post-interval SBML serialization. Default False keeps
        # existing composites unchanged. Mirrors viva-tellurium #12.
        'emit_model_out': {'_type': 'boolean', '_default': False},
    }

    def initialize(self, config=None):
        # Amount mode mixes units: the delta would subtract a concentration start from a particle-number end. Refused
        # at construction, so a misconfigured composite fails when it is built rather than on its first tick.
        if self.species_units() != SPECIES_UNITS_CONCENTRATION:
            raise ValueError(
                "CopasiUTCProcess supports species_units='concentration' only; amount mode mixes concentration starts "
                "with particle-number ends and is not yet supported"
            )
        self.interpret_sbml()

        # ---- Sim parameters ----
        self.time = float(self.config.get("time", 1.0))
        self.intervals = int(self.config.get("intervals", 10))

        # Output start time (#13): honor config, default 0.0.
        self.start_time = float(self.config.get('start_time') or 0.0)

    # -----------------------------------------------------------------
    # initial state
    # -----------------------------------------------------------------
    def initial_state(self) -> Dict[str, Any]:
        return self.get_concentrations_from_sbml()

    # -----------------------------------------------------------------
    # I/O schema
    # -----------------------------------------------------------------
    def inputs(self):
        return {
            "species_concentrations": "map[float]",  # SBML IDs
            "species_counts": "map[float]",          # SBML IDs
            # First-class model port: a non-empty SBML string loads the model
            # from it (precedence over model_source). Absent -> unchanged.
            "model_in": "maybe[string]",
        }

    def outputs(self):
        out = {
            "species_concentrations": "map[float]",  # SBML IDs
            "fluxes": "map[float]",
            "time": "list[float]",
        }
        # model_out declared only when opted in (outputs() reads self.config).
        if self.config.get('emit_model_out'):
            out["model_out"] = "string"
        return out

    # -----------------------------------------------------------------
    # update
    # -----------------------------------------------------------------
    def update(self, inputs, interval):
        # model_in port: a provided SBML string loads the model (precedence over
        # model_source) before this interval runs, rebuilding the species maps.
        # The per-tick Process never resets, so continuity comes from either the
        # accumulated store or a fresh model_in. Absent -> unchanged.
        self._maybe_load_model_in(inputs)

        # --- 1) Determine incoming species map (SBML IDs)
        incoming = (
            inputs.get("species_counts")
            or inputs.get("species_concentrations")
            or {}
        )

        # Convert SBML IDs -> COPASI names for internal setting
        changes = []
        for sbml_id, value in incoming.items():
            name = self.sbml_to_name.get(sbml_id)
            if name is not None:
                changes.append((name, float(value)))

        if changes:
            _set_initial_concentrations(changes, self.dm)

        # --- 2) Run time course with SBML-ID columns ----
        tc = run_time_course(
            start_time=self.start_time,
            duration=interval,
            intervals=self.intervals,
            update_model=True,
            use_sbml_id=True,   # <-- critical
            model=self.dm,
            **self.timecourse_option_kwargs(),
        )

        # Extract time points
        time = tc.index.tolist()

        # --- 3) Read back final state: export SBML IDs ----
        # species_units (#18): concentration (default) vs amount (particle no.).
        read = (
            _get_transient_concentration
            if self.species_units() == SPECIES_UNITS_CONCENTRATION
            else _get_transient_amount
        )
        final_concentrations = {
            sbml_id: read(
                name=self.sbml_to_name[sbml_id],
                dm=self.dm
            )
            for sbml_id in self.species_ids
        }

        # `species_concentrations` is a map[float] output, and process-bigraph
        # ADDS an update to the stored value. The store holds the concentrations
        # at the START of this interval (initial_state, then the accumulated
        # trajectory). Returning the absolute end-of-interval values therefore
        # reported a species as start+end and fed that wrong value back into
        # COPASI next tick — a non-zero initial doubled after step 1 (#31).
        # Return the CHANGE over the interval (final - start) so the store ends
        # at the correct absolute value, as TelluriumProcess does.
        start_conc = inputs.get("species_concentrations") or {}
        species_concentrations = {
            sbml_id: final_concentrations[sbml_id] - float(start_conc.get(sbml_id, 0.0))
            for sbml_id in self.species_ids
        }

        # --- 4) Reaction fluxes (COPASI reaction IDs already match SBML IDs) ----
        # Ids come from the frame fetched here, not a load-time cache (#26, #27).
        # Skipped entirely when report_fluxes is False, so a per-tick Linux
        # tellurium+COPASI co-sim never reaches the get_reactions segfault (#26);
        # fluxes is then emitted as an empty map.
        if self.config.get("report_fluxes", True):
            rxn_df = get_reactions(model=self.dm)
            reaction_fluxes = (
                {}
                if rxn_df is None
                else {
                    rxn_id: float(rxn_df.loc[rxn_id, "flux"])
                    for rxn_id in rxn_df.index
                }
            )
        else:
            reaction_fluxes = {}

        return self._maybe_emit_model_out({
            "species_concentrations": species_concentrations,
            "fluxes": reaction_fluxes,
            "time": time,
        })


class ParameterEstimationStep(Step, BaseCopasi):
    """One-shot parameter estimation via COPASI's Parameter Estimation task.

    Fits ``fit_params`` of ``model_source`` so a simulated time course matches a
    reference trace. The reference is supplied either inline (``experiment_data``)
    or generated by simulating ``reference_model_source`` (defaulting to
    ``model_source``). ``param_overrides`` optionally perturbs the fit model
    *after* the reference is generated (e.g. to break a known parameter for a
    recovery test). Wraps :func:`viva_copasi.parameter_estimation.estimate`.

    Being a fit (not a time-advancing process) it is modeled as a Step: it runs
    once and emits the fitted values plus fit statistics.
    """

    # Every config key is declared: the current bigraph-schema fill() strips
    # undeclared keys, so leaving the structured inputs out silently dropped
    # fit_params / reference_species / experiment_data / update_model. fit_params
    # is a list of {name, lower, upper, start} dicts and experiment_data may be a
    # DataFrame or inline dict, so both use loose passthrough types (fill keeps a
    # provided value and defaults to empty); initialize() validates the shape.
    config_schema = {
        'model_source': 'string',
        'reference_model_source': 'string',
        'reference_duration': 'float',
        'reference_intervals': 'integer',
        'param_overrides': 'map[float]',  # perturb fit model before fitting
        'method': 'string',
        'fit_params': 'list',             # [{name, lower, upper, start}, ...]
        'reference_species': 'list[string]',
        'experiment_data': 'tree',        # inline DataFrame or dict, else generated
        'update_model': {'_type': 'boolean', '_default': True},
    }

    def initialize(self, config=None):
        self.interpret_sbml()

        self.fit_params = list(self.config.get('fit_params') or [])
        if not self.fit_params:
            raise ValueError("ParameterEstimationStep requires non-empty 'fit_params'.")

        self.reference_model_source = self.config.get('reference_model_source') or None
        self.reference_species = self.config.get('reference_species') or None
        self.reference_duration = float(self.config.get('reference_duration', 100.0))
        self.reference_intervals = int(self.config.get('reference_intervals', 100))
        self.param_overrides = dict(self.config.get('param_overrides') or {})
        self.method = self.config.get('method') or None
        self.update_model = bool(self.config.get('update_model', True))

        # Keep the reference trace around for verify-by-resimulation.
        self._reference_df = None

    def _coerce_experiment(self, data) -> DataFrame:
        """Coerce inline experiment_data into a DataFrame with a Time column."""
        if isinstance(data, DataFrame):
            return data
        # list of record dicts, or dict of columns
        return pd.DataFrame(data)

    def _build_reference(self) -> DataFrame:
        """Return the reference trace, from inline data or by simulation."""
        inline = self.config.get('experiment_data')
        # Use inline data only when it actually carries rows. bigraph-schema's
        # fill() materializes an *absent* undeclared key as an empty {} (not
        # None), so `is not None` alone would wrongly take the inline branch with
        # no data and yield an empty reference ("Experiment has no dependent
        # data"). `len()` handles dict/list/DataFrame; truthiness of a DataFrame
        # is ambiguous, so don't test it directly.
        if inline is not None and len(inline) > 0:
            return self._coerce_experiment(inline)

        # Simulate the reference. Use a separately loaded model when a distinct
        # reference source is given, else simulate from the (as-yet-unperturbed)
        # fit model so its file/default parameters act as ground truth.
        if self.reference_model_source is not None:
            # Accepts a path/URL or raw model text, like model_source (#15).
            ref_dm = _load_model_source(self.reference_model_source)
        else:
            ref_dm = self.dm
        tc = run_time_course(
            duration=self.reference_duration,
            intervals=self.reference_intervals,
            update_model=False,
            model=ref_dm,
        )
        return build_experiment_dataframe(tc, species=self.reference_species)

    def inputs(self):
        # Self-contained fit; no upstream inputs required.
        return {}

    def outputs(self):
        # Overwrite-typed so this one-shot Step's results REPLACE the store on
        # each fire rather than accumulate: a bare `float`/`map[float]` output
        # port adds/appends under bigraph-schema's apply, which compose-api's
        # registry compliance check (the pbsim_common#21 overwrite rule) refuses
        # for a step. `solution` stays `any` (opaque COPASI solution record).
        return {
            'fitted': 'overwrite[map[float]]',
            'objective': 'overwrite[float]',
            'rms': 'overwrite[float]',
            'resim_rmsd': 'overwrite[float]',
            'solution': 'any',
        }

    def update(self, inputs):
        # 1) Obtain the reference trace (before perturbing the fit model).
        reference = self._build_reference()
        self._reference_df = reference

        # 2) Optionally perturb ("break") the fit model's parameters.
        for name, value in self.param_overrides.items():
            set_parameters(name=name, exact=True, initial_value=float(value), model=self.dm)

        # 3) Run parameter estimation against the fit model.
        result = estimate(
            self.dm,
            reference,
            self.fit_params,
            method=self.method,
            update_model=self.update_model,
        )

        # 4) Verify by re-simulation (get_parameters read-back is unreliable).
        species = self.reference_species or [
            c for c in reference.columns if c != "Time"
        ]
        resim = resimulation_rmsd(result["model"], reference, species=species)

        return {
            'fitted': result['fitted'],
            'objective': result['objective'],
            'rms': result['rms'],
            'resim_rmsd': resim,
            'solution': result['solution'],
        }


class CopasiFullReportUTCStep(UniformTimeCourseStep):
    """One-shot uniform time course via basico/COPASI, reporting the FULL variable set.

    Unlike :class:`CopasiUTCStep` (species-only, time-coupled), this one-shot Step
    drives basico directly and emits the SED-ML report's full set — floating-species
    **concentrations** AND reaction **fluxes**, each keyed by its SBML id — while
    conforming to the shared ``engine_core`` uniform-time-course contract
    (runtime ``model_source`` / ``time`` / ``n_points`` inputs → canonical
    ``{result: {time, columns, values}}``). This is the engine-specific capability a
    multi-simulator comparison harness needs (matching the BioSimulators COPASI
    reference, which reports fluxes too); it previously lived as an adapter inside
    viva-biomodels and now belongs with the COPASI wrapper so any consumer can reuse
    it. Constant parameters/compartments are completed by the consumer downstream.

    ``outputs()`` keeps the ``numeric_result`` type (a ``tree`` alias registered by
    this package's ``build_core``) that the base's ``tree`` would otherwise relax,
    so existing composite wiring is unchanged.
    """

    def outputs(self) -> Dict[str, str]:
        return {"result": "numeric_result"}

    def simulate(self, model_source, time, n_points):
        load_model(model_source)
        sp = get_species()
        rx = get_reactions()

        # (output_selection token, canonical sbml-id) pairs, kept aligned.
        # - get_species()/get_reactions() return None for a model with no species /
        #   no reactions (rule-only or reaction-less models) — guard against that.
        # - Select species by their COPASI display_name, not the index name: when
        #   two species share a display name across compartments COPASI
        #   disambiguates them ("H2O2{phagosome}"), so a bare "[H2O2]" selection
        #   resolves to nothing and the whole run is lost. display_name equals the
        #   plain name when unique, so single-compartment models are unaffected.
        pairs: list[tuple[str, str]] = [("Time", "time")]
        if sp is not None:
            sp_names = sp["display_name"] if "display_name" in sp.columns else sp.index
            for name, sid in zip(sp_names, sp["sbml_id"]):
                pairs.append((f"[{name}]", str(sid)))
        if rx is not None:
            for name, sid in zip(rx.index, rx["sbml_id"]):
                pairs.append((f"({name}).Flux", str(sid)))

        selection = [sel for sel, _ in pairs]
        df = run_time_course_with_output(
            output_selection=selection,
            duration=float(time),
            intervals=n_points - 1,
            use_initial_values=True,
        )
        # Keep only the columns COPASI actually produced, preserving the
        # selection↔sbml-id alignment; a token COPASI could not resolve is dropped
        # rather than raising a KeyError that discards the whole run.
        keep = [(sel, oid) for sel, oid in pairs if sel in df.columns]
        df = df[[sel for sel, _ in keep]]
        rows = df.values.tolist()
        time_list = [r[0] for r in rows]
        columns = [oid for _, oid in keep[1:]]  # drop the leading Time/time pair
        values = [r[1:] for r in rows]
        return time_list, columns, values


# ============================================================================
# Full-trajectory runner + composable Step
#
# A reusable "run an SBML model to a uniform time course" COPASI runner, and a
# process-bigraph Step wrapping it so an SBML engine run executes INSIDE a
# Composite (and the composite's timing profile sees it). Observables are looked
# up by SBML id first (a column title is the display name, which differs from the
# id in many BioModels); species return concentrations; fixed entities return a
# constant column; parameter overrides apply by SBML id.
# ============================================================================


def _traj_apply_parameters(model, parameters) -> dict:
    """Apply ``parameters`` by SBML id and return the model's entities by id. Initial
    assignments are evaluated then frozen, so an override changes only the entity it
    names: a species its initial concentration, a compartment/global its initial value.
    An unknown id, or one an assignment rule defines, is a ``ValueError``."""
    entities = {e.getSBMLId(): e for e in [*model.getCompartments(), *model.getModelValues(),
                                           *model.getMetabolites()]}
    if not parameters:
        return entities
    unknown = sorted(set(parameters) - set(entities))
    if unknown:
        raise ValueError(f"COPASI: the model has no species, compartment or parameter with id {unknown}")
    ruled = sorted(k for k in parameters
                   if entities[k].getStatus() == COPASI.CModelEntity.Status_ASSIGNMENT)
    if ruled:
        raise ValueError(f"COPASI: {ruled} is defined by an assignment rule, so it can't be set")
    frozen = [ent for ent in entities.values() if ent.getInitialExpression()]
    for ent in frozen:
        ent.setInitialExpression("")
    if frozen:
        model.setCompileFlag(True)
        model.compileIfNecessary()
    species = {k for k in parameters if isinstance(entities[k], COPASI.CMetab)}
    for keys, setter, ref in ((set(parameters) - species, "setInitialValue", "getInitialValueReference"),
                              (species, "setInitialConcentration", "getInitialConcentrationReference")):
        changed = COPASI.ObjectStdVector()
        for k in sorted(keys):
            getattr(entities[k], setter)(float(parameters[k]))
            changed.append(getattr(entities[k], ref)())
        if changed.size():
            model.updateInitialValues(changed)
    return entities


def _traj_constant(ent):
    """A fixed entity's value (COPASI leaves it out of the time series); None if it can change."""
    fixed = COPASI.CModelEntity.Status_FIXED
    if ent is None or ent.getStatus() != fixed:
        return None
    if isinstance(ent, COPASI.CMetab):
        return ent.getInitialConcentration() if ent.getCompartment().getStatus() == fixed else None
    return ent.getInitialValue()


def _copasi_import(sbml):
    """``addDatamodel`` + ``importSBMLFromString``; a datamodel with ``sbml`` loaded.
    An unimportable model is a ``ValueError`` and leaves no datamodel behind."""
    dm = COPASI.CRootContainer.addDatamodel()
    COPASI.CCopasiMessage.getAllMessageText()   # drop earlier messages
    try:
        imported = dm.importSBMLFromString(sbml)
    except COPASI.CCopasiException:
        imported = False
    if not imported:
        msg = COPASI.CCopasiMessage.getAllMessageText().strip()
        COPASI.CRootContainer.removeDatamodel(dm)
        raise ValueError("COPASI could not import the model: " + msg)
    return dm


# Cache of imported datamodels, keyed by (sbml, sorted parameter keys), so a
# same-model parameter sweep imports the model once and re-runs it: COPASI's
# importer dominates a short trajectory's wall time, and ``processRaw(True)`` resets
# the model to its initial values before each run, so re-running a cached model with
# new parameter values gives the same trajectory as a fresh import (#43). Keying by
# the parameter key set means two runs that override the same ids share a model
# (each overwrites those ids), while a different set of ids gets its own — no run
# can inherit an override a previous run left on an id it does not itself set.
# NOT thread-safe across the run itself: COPASI is not thread-safe, so this assumes
# one COPASI call at a time per process (the parallel ensemble path uses separate
# processes, each with its own cache).
_MODEL_CACHE: "OrderedDict[tuple, Any]" = OrderedDict()
_MODEL_CACHE_MAX = 16
_MODEL_CACHE_LOCK = threading.Lock()


def clear_model_cache():
    """Drop every cached datamodel (freeing COPASI's copy of each)."""
    with _MODEL_CACHE_LOCK:
        while _MODEL_CACHE:
            _, dm = _MODEL_CACHE.popitem()
            COPASI.CRootContainer.removeDatamodel(dm)


def _cached_import(sbml, parameters):
    """A datamodel with ``sbml`` loaded, imported once per (sbml, parameter-key-set)
    and reused on later calls. LRU-capped at ``_MODEL_CACHE_MAX`` imports."""
    key = (sbml, tuple(sorted(parameters)))
    with _MODEL_CACHE_LOCK:
        dm = _MODEL_CACHE.get(key)
        if dm is None:
            dm = _copasi_import(sbml)   # raises before caching anything on a bad model
            _MODEL_CACHE[key] = dm
            while len(_MODEL_CACHE) > _MODEL_CACHE_MAX:
                _, old = _MODEL_CACHE.popitem(last=False)
                COPASI.CRootContainer.removeDatamodel(old)
        _MODEL_CACHE.move_to_end(key)
        return dm


def _copasi_run(dm, duration, n_points, observables, parameters,
                rel_tol, abs_tol, max_steps):
    import time as _time
    entities = _traj_apply_parameters(dm.getModel(), parameters)
    task = dm.getTask("Time-Course")
    task.setMethodType(COPASI.CTaskEnum.Method_deterministic)
    prob = task.getProblem()
    n = max(2, int(n_points))
    prob.setDuration(float(duration)); prob.setStepNumber(n - 1)
    prob.setTimeSeriesRequested(True); prob.setOutputStartTime(0.0); prob.setAutomaticStepSize(False)
    task.setScheduled(True); m = task.getMethod()
    for pn, v in (("Relative Tolerance", rel_tol), ("Absolute Tolerance", abs_tol),
                  ("Max Internal Steps", max_steps)):
        p = m.getParameter(pn)
        p.setValue(float(v)) if p else None
    task.initializeRaw(COPASI.CCopasiTask.OUTPUT_UI)
    COPASI.CCopasiMessage.getAllMessageText()
    t0 = _time.perf_counter()
    ok = task.processRaw(True)
    wall = _time.perf_counter() - t0
    if not ok:
        raise RuntimeError("COPASI time course failed: "
                           + COPASI.CCopasiMessage.getAllMessageText().strip())
    ts = task.getTimeSeries()
    by_id = {ts.getSBMLId(i, dm): i for i in range(1, ts.getNumVariables())}
    col = {ts.getTitle(i): i for i in range(ts.getNumVariables())}
    steps = ts.getRecordedSteps()
    results = {"time": [ts.getData(s, col.get("Time", 0)) for s in range(steps)]}
    for k in observables:
        c = next((x for x in (by_id.get(k), col.get(k), col.get("Values[%s]" % k)) if x is not None), None)
        if c is not None:   # species -> concentration; any other entity -> its value
            results[k] = [ts.getConcentrationData(s, c) for s in range(steps)]
        else:               # fixed entity -> constant column; anything else (e.g. a flux) -> None
            v = _traj_constant(entities.get(k))
            results[k] = [v] * steps if v is not None else None
    return results, wall


def run_trajectory(sbml: str, *, duration: float, n_points: int,
                   observables=None, parameters=None,
                   rel_tol: float = 1e-6, abs_tol: float = 1e-10,
                   max_steps: int = 1000000, reuse: bool = True):
    """Run an SBML model to a uniform time course via COPASI.

    Returns ``(results, wall_s)`` where ``results`` is
    ``{"time": [...], <observable>: [...]}`` (species as concentrations; a fixed
    entity as a constant column; a non-recorded, non-fixed id as ``None``).
    ``duration`` is the end time, ``n_points`` the number of output points
    (>= 2, incl. t=0). An unimportable model, or an unknown / assignment-ruled
    parameter id, raises ``ValueError``.

    ``reuse`` (default on) caches the imported model and re-runs it on later calls
    with the same SBML and the same set of overridden parameter ids, skipping
    COPASI's import (which dominates a short run); the trajectory is identical to a
    fresh import because each run resets to initial values. Pass ``reuse=False`` to
    import a throwaway model for this call (``clear_model_cache()`` empties the
    cache).
    """
    observables, parameters = list(observables or []), dict(parameters or {})
    if reuse:
        dm = _cached_import(sbml, parameters)
        return _copasi_run(dm, duration, n_points, observables, parameters,
                           rel_tol, abs_tol, max_steps)
    dm = _copasi_import(sbml)
    try:
        return _copasi_run(dm, duration, n_points, observables, parameters,
                           rel_tol, abs_tol, max_steps)
    finally:
        COPASI.CRootContainer.removeDatamodel(dm)


class CopasiTrajectoryStep(Step):
    """Run a full SBML trajectory in ONE firing and emit it, so an engine run
    executes inside a process-bigraph Composite. Wraps :func:`run_trajectory`.

    Config: ``model_source`` (SBML), ``duration``, ``n_points``, ``observables``,
    ``parameters``. Output ``result`` =
    ``{"results": {"time": [...], <obs>: [...]}, "wall": <seconds>}``.
    """

    config_schema = {
        "model_source": "string",
        "duration": "float",
        "n_points": "integer",
        "observables": "list[string]",
        "parameters": "tree",
    }

    def inputs(self):
        return {}

    def outputs(self):
        return {"result": "tree"}

    def update(self, state):
        c = self.config
        results, wall = run_trajectory(
            c["model_source"], duration=float(c["duration"]),
            n_points=int(c["n_points"]),
            observables=list(c.get("observables") or []),
            parameters=dict(c.get("parameters") or {}),
        )
        return {"result": {"results": results, "wall": float(wall)}}
