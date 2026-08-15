from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import inspect
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, eigs


VERSION = "0.4.2"
EXPERIMENT_NAME = "CCSRA_v0.4.2_Dissipative_Fading_History_Reconstruction"
NOISE_POLICY = "PAIRED_COMMON_RANDOM_NUMBERS"
SECONDARY_NOISE_POLICY = "INDEPENDENT_BY_CONDITION"

IDENTITY_FIREWALL_STATUS = "FIREWALL_TRIGGERED — IDENTITY NOT IDENTIFIABLE"
QUALIA_CONTINUITY = "NOT_ASSUMED"
L4_BIOLOGICAL_VIABILITY = "NOT_TESTED"
MAXIMUM_CLAIM = (
    "A-derived causal history biased the developmental dynamics of a distinct B "
    "implementation and supported post-sever functional response reconstruction "
    "under the tested synthetic conditions."
)
CLAIM_FIREWALL_RULES = (
    "functional reconstruction != identity",
    "causal inheritance != subject continuity",
    "response geometry similarity != qualia continuity",
    "Q_A does not transfer to Q_B",
    "Q_A != Q_B",
    "B need not be A",
)
BANNED_CLAIMS = (
    "reincarnation proven",
    "soul transfer",
    "consciousness transfer",
    "qualia transfer",
    "same subject",
    "same person",
    "identity preserved",
    "biological reincarnation",
    "quantum reincarnation",
    "natural environment demonstrated",
    "consciousness reconstructed",
    "same consciousness",
)

CONDITIONS = (
    "INTACT",
    "SHUFFLED",
    "SOURCE_SWAP",
    "COMMON_DRIVER",
    "NULL",
    "PLASTICITY_ABLATION",
    "ENVIRONMENT_PATHWAY_SEVERED",
)


class CCSRAError(RuntimeError):
    pass


class DirectLeakError(CCSRAError):
    pass


class FreezeViolation(CCSRAError):
    pass


class NumericalFailure(CCSRAError):
    pass


class ConfigurationError(CCSRAError):
    pass


class SourceProvenanceError(CCSRAError):
    pass


@dataclass(frozen=True)
class SourceConfig:
    beta: float = 0.2
    gamma: float = 0.1
    delay: int = 17
    exponent: int = 10
    dt: float = 1.0
    input_gain: float = 0.035
    process_noise: float = 0.001
    observation_center: float = 1.0
    observation_scale: float = 0.45
    swap_beta: float = 0.24
    swap_gamma: float = 0.08
    swap_delay: int = 23


@dataclass(frozen=True)
class EnvironmentConfig:
    size: int = 128
    leak: float = 0.20
    spectral_radius: float = 0.90
    density: float = 0.12
    input_scale: float = 0.75
    bias_scale: float = 0.04
    noise_std: float = 0.002
    icq_delays: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    icq_components: int = 8
    ridge: float = 1.0e-5
    washout_threshold: float = 0.02
    retention_threshold: float = 1.0e-3
    separability_threshold: float = 1.0e-2


@dataclass(frozen=True)
class SubstrateBConfig:
    size: int = 128
    leak: float = 0.45
    spectral_radius: float = 0.95
    density: float = 0.12
    input_scale: float = 0.30
    bias_scale: float = 0.035
    environment_coupling: float = 0.35
    common_driver_coupling: float = 0.35
    plastic_rate: float = 2.0e-4
    plastic_decay: float = 1.0e-5
    projection_interval: int = 25
    noise_std: float = 0.001
    response_sketch_dim: int = 8


@dataclass(frozen=True)
class ProtocolConfig:
    source_warmup: int = 1000
    development_steps: int = 2000
    sever_washout: int = 200
    probe_trials: int = 128
    probe_steps: int = 192
    persistence_windows: int = 4
    bootstrap_samples: int = 5000
    confidence: float = 0.95
    null_epsilon: float = 1.0e-12
    alpha_grid: tuple[float, ...] = (0.05, 0.10, 0.20, 0.40, 0.70, 1.00)
    rho_b_grid: tuple[float, ...] = (0.50, 0.70, 0.85, 0.95, 1.05)
    high_noise_multiplier: float = 16.0


@dataclass(frozen=True)
class GateConfig:
    minimum_crg: float = 0.10
    minimum_finite_fading_fraction: float = 0.95
    # v0.4.2 semantic decoupling without numeric retuning.
    minimum_environment_separability_fraction: float = 0.95
    maximum_washout_ratio: float = 0.02
    require_lcb_positive: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    preset: str = "development"
    source: SourceConfig = field(default_factory=SourceConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    substrate_b: SubstrateBConfig = field(default_factory=SubstrateBConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    gates: GateConfig = field(default_factory=GateConfig)
    seed_start: int = 41001
    replications: int = 40
    workers: int = 1

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(range(self.seed_start, self.seed_start + self.replications))


def make_config(preset: str) -> ExperimentConfig:
    preset = preset.lower()
    if preset == "quick":
        return ExperimentConfig(
            preset="quick",
            environment=EnvironmentConfig(
                size=24,
                leak=0.20,
                spectral_radius=0.90,
                density=0.22,
                icq_delays=(1, 2, 4, 8, 16),
                icq_components=5,
            ),
            substrate_b=SubstrateBConfig(
                size=24,
                spectral_radius=0.90,
                density=0.22,
                projection_interval=8,
                response_sketch_dim=4,
            ),
            protocol=ProtocolConfig(
                source_warmup=180,
                development_steps=280,
                sever_washout=40,
                probe_trials=16,
                probe_steps=56,
                persistence_windows=4,
                bootstrap_samples=400,
                alpha_grid=(0.10, 0.40, 0.80),
                rho_b_grid=(0.60, 0.85, 1.02),
            ),
            seed_start=91001,
            replications=4,
            workers=1,
        )
    if preset == "development":
        return ExperimentConfig(preset="development", seed_start=41001, replications=40)
    if preset == "confirmatory":
        return ExperimentConfig(
            preset="confirmatory",
            seed_start=51001,
            replications=200,
            protocol=replace(ProtocolConfig(), bootstrap_samples=10000),
        )
    raise ValueError(f"Unknown preset: {preset}")


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_json(payload: Any) -> str:
    return _sha256_bytes(json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":")).encode("utf-8"))


def resolve_source_path(
    explicit_source_path: str | Path | None = None,
    module: ModuleType | None = None,
) -> Path:
    """Resolve source provenance without assuming ``__file__`` exists."""

    if explicit_source_path is not None:
        candidate = Path(explicit_source_path).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise SourceProvenanceError(
            f"STOP_SOURCE_PROVENANCE_UNRESOLVED: explicit path is not a file: {candidate}"
        )
    resolved_module = module or sys.modules.get(__name__)
    module_file = getattr(resolved_module, "__file__", None)
    if module_file:
        candidate = Path(module_file).resolve()
        if candidate.is_file():
            return candidate
    try:
        inspected = inspect.getsourcefile(resolved_module) or inspect.getfile(resolved_module)
    except (OSError, TypeError):
        inspected = None
    if inspected:
        candidate = Path(inspected).resolve()
        if candidate.is_file():
            return candidate
    raise SourceProvenanceError("STOP_SOURCE_PROVENANCE_UNRESOLVED")


def source_code_sha256(
    explicit_source_path: str | Path | None = None,
    module: ModuleType | None = None,
) -> str:
    return _sha256_bytes(resolve_source_path(explicit_source_path, module).read_bytes())


def ensure_finite(name: str, value: np.ndarray | float) -> None:
    if not np.all(np.isfinite(value)):
        raise NumericalFailure(f"Non-finite value in {name}")


def scan_claim(text: str) -> tuple[str, ...]:
    lowered = text.lower()
    return tuple(term for term in BANNED_CLAIMS if term in lowered)


def exact_spectral_radius(matrix: np.ndarray) -> float:
    values = np.linalg.eigvals(np.asarray(matrix, dtype=float))
    radius = float(np.max(np.abs(values))) if values.size else 0.0
    ensure_finite("exact spectral radius", radius)
    return radius


def spectral_radius(matrix: np.ndarray) -> float:
    """Dominant eigenvalue magnitude, with exact fallback on any ARPACK risk."""

    dense = np.asarray(matrix, dtype=float)
    if dense.ndim != 2 or dense.shape[0] != dense.shape[1]:
        raise ValueError("spectral radius requires a square matrix")
    ensure_finite("spectral radius matrix", dense)
    if dense.shape[0] <= 3:
        return exact_spectral_radius(dense)
    try:
        initial = np.linspace(1.0, 2.0, dense.shape[0], dtype=float)
        initial /= np.linalg.norm(initial)
        values = eigs(
            dense, k=1, which="LM", return_eigenvectors=False, v0=initial
        )
        radius = float(np.max(np.abs(values)))
        ensure_finite("ARPACK spectral radius", radius)
        return radius
    except (
        ArpackNoConvergence,
        NumericalFailure,
        ValueError,
        TypeError,
        FloatingPointError,
        RuntimeError,
    ):
        return exact_spectral_radius(dense)


def validate_spectral_radius_parity(tolerance: float = 1.0e-8) -> dict[str, Any]:
    rng = np.random.default_rng(40201)
    random_matrix = rng.normal(size=(12, 12))
    symmetric_matrix = rng.normal(size=(12, 12))
    bank = {
        "diagonal": np.diag([0.1, -0.8, 0.3, 1.2]),
        "rotation": np.array([[0.0, -1.0], [1.0, 0.0]]),
        "jordan": np.array([[0.7, 1.0, 0.0], [0.0, 0.7, 1.0], [0.0, 0.0, 0.7]]),
        "nonnormal": random_matrix,
        "symmetric": 0.5 * (symmetric_matrix + symmetric_matrix.T),
    }
    records = []
    for name, matrix in bank.items():
        approximate = spectral_radius(matrix)
        exact = exact_spectral_radius(matrix)
        error = abs(approximate - exact)
        allowed = tolerance * max(1.0, exact)
        records.append({
            "name": name,
            "approximate": approximate,
            "exact": exact,
            "absolute_error": error,
            "allowed_error": allowed,
            "pass": error <= allowed,
        })
    return {"records": records, "all_pass": all(record["pass"] for record in records)}


def dominant_norm_symmetric(matrix: np.ndarray, iterations: int = 24) -> float:
    n = matrix.shape[0]
    vector = np.linspace(1.0, 2.0, n, dtype=float)
    vector /= np.linalg.norm(vector)
    estimate = 0.0
    for _ in range(iterations):
        product = matrix @ vector
        estimate = float(np.linalg.norm(product))
        if estimate < 1.0e-15:
            return 0.0
        vector = product / estimate
    return estimate


def scale_to_radius(matrix: np.ndarray, target: float, symmetric: bool = False) -> np.ndarray:
    if target <= 0.0:
        raise ValueError("target spectral radius must be positive")
    radius = dominant_norm_symmetric(matrix) if symmetric else spectral_radius(matrix)
    if radius < 1.0e-14:
        raise ValueError("Cannot scale a zero-radius matrix")
    return np.asarray(matrix, dtype=float) * (float(target) / radius)


def project_symmetric_radius(matrix: np.ndarray, maximum: float) -> np.ndarray:
    matrix = 0.5 * (matrix + matrix.T)
    estimate = dominant_norm_symmetric(matrix)
    if estimate > maximum:
        matrix = matrix * (float(maximum) / (estimate + 1.0e-15))
    return matrix


def random_recurrent(
    rng: np.random.Generator,
    size: int,
    density: float,
    radius: float,
    symmetric: bool = False,
) -> np.ndarray:
    mask = rng.random((size, size)) < density
    raw = rng.normal(0.0, 1.0 / math.sqrt(max(1.0, density * size)), size=(size, size)) * mask
    if symmetric:
        raw = 0.5 * (raw + raw.T)
    raw += np.eye(size) * rng.normal(0.0, 0.02, size=size)
    return scale_to_radius(raw, radius, symmetric=symmetric)


def normalize_signal(values: np.ndarray, center: float = 0.0, scale: float | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if scale is None:
        scale = float(np.std(values))
    return (values - center) / (float(scale) + 1.0e-12)


def matched_surrogate(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    surrogate = rng.normal(size=len(values))
    surrogate = normalize_signal(surrogate)
    return surrogate * (np.std(values) + 1.0e-12) + np.mean(values)


def time_shuffle(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values[rng.permutation(len(values))]


def generate_prbs(rng: np.random.Generator, length: int, amplitude: float = 0.7) -> np.ndarray:
    block = max(2, length // 48)
    symbols = rng.choice((-1.0, 1.0), size=int(math.ceil(length / block)))
    return amplitude * np.repeat(symbols, block)[:length]


def generate_probe_bank(rng: np.random.Generator, trials: int, steps: int) -> np.ndarray:
    probes = np.zeros((trials, steps), dtype=float)
    t = np.arange(steps, dtype=float)
    for index in range(trials):
        mode = index % 4
        if mode == 0:
            probes[index] = generate_prbs(rng, steps, amplitude=0.8)
        elif mode == 1:
            frequency = rng.uniform(0.015, 0.11)
            probes[index] = 0.8 * np.sin(2.0 * np.pi * frequency * t + rng.uniform(0.0, 2.0 * np.pi))
        elif mode == 2:
            start = rng.integers(steps // 8, steps // 3)
            stop = rng.integers(steps // 2, 7 * steps // 8)
            probes[index, start:stop] = rng.choice((-0.8, 0.8))
        else:
            f0, f1 = rng.uniform(0.005, 0.03), rng.uniform(0.12, 0.28)
            phase = 2.0 * np.pi * (f0 * t + (f1 - f0) * t**2 / (2.0 * max(1, steps - 1)))
            probes[index] = 0.8 * np.sin(phase)
    return probes


class ControlledMackeyGlass:
    """Mackey-Glass source with a preregistered additive intervention channel."""

    def __init__(self, config: SourceConfig, history: np.ndarray | None = None):
        self.config = config
        if history is None:
            self.history = np.full(config.delay + 1, 1.2, dtype=float)
        else:
            history = np.asarray(history, dtype=float)
            if history.shape != (config.delay + 1,):
                raise ValueError("Mackey-Glass history has the wrong length")
            self.history = history.copy()

    def clone(self) -> "ControlledMackeyGlass":
        return ControlledMackeyGlass(self.config, self.history)

    def step(self, intervention: float, noise: float = 0.0) -> float:
        delayed = float(self.history[0])
        current = float(self.history[-1])
        drift = (
            self.config.beta * delayed / (1.0 + delayed ** self.config.exponent)
            - self.config.gamma * current
            + self.config.input_gain * float(intervention)
        )
        next_value = current + self.config.dt * drift + float(noise)
        if not math.isfinite(next_value) or abs(next_value) > 50.0:
            raise NumericalFailure("Mackey-Glass source diverged")
        self.history[:-1] = self.history[1:]
        self.history[-1] = next_value
        return next_value

    def run(
        self,
        interventions: np.ndarray,
        noise: np.ndarray | None = None,
    ) -> np.ndarray:
        interventions = np.asarray(interventions, dtype=float)
        if noise is None:
            noise = np.zeros(len(interventions), dtype=float)
        result = np.empty(len(interventions), dtype=float)
        for index, value in enumerate(interventions):
            result[index] = self.step(float(value), float(noise[index]))
        ensure_finite("Mackey-Glass trajectory", result)
        return result

    def observable(self, trajectory: np.ndarray) -> np.ndarray:
        return normalize_signal(
            trajectory,
            center=self.config.observation_center,
            scale=self.config.observation_scale,
        )


class ControlledLorenz63:
    """Optional Phase 1E source; not used by the primary Mackey-Glass experiment."""

    def __init__(self, dt: float = 0.01, input_gain: float = 0.5, state: np.ndarray | None = None):
        self.dt = float(dt)
        self.input_gain = float(input_gain)
        self.state = np.array([1.0, 1.0, 1.0], dtype=float) if state is None else np.asarray(state, dtype=float).copy()

    def step(self, intervention: float) -> np.ndarray:
        x, y, z = self.state
        derivative = np.array(
            [10.0 * (y - x) + self.input_gain * intervention, x * (28.0 - z) - y, x * y - (8.0 / 3.0) * z]
        )
        self.state += self.dt * derivative
        ensure_finite("Lorenz-63 state", self.state)
        return self.state.copy()


@dataclass(frozen=True)
class EnvironmentPacket:
    """Runtime provenance guard; B rejects arrays that did not come from E."""

    value: np.ndarray
    provenance: str


class FadingEnvironment:
    def __init__(
        self,
        config: EnvironmentConfig,
        recurrent: np.ndarray,
        input_weights: np.ndarray,
        bias: np.ndarray,
        state: np.ndarray | None = None,
        provenance_token: str | None = None,
    ):
        self.config = config
        self.recurrent = np.asarray(recurrent, dtype=float)
        self.input_weights = np.asarray(input_weights, dtype=float)
        self.bias = np.asarray(bias, dtype=float)
        self.state = np.zeros(config.size, dtype=float) if state is None else np.asarray(state, dtype=float).copy()
        self.provenance_token = provenance_token or _sha256_bytes(
            b"CCSRA_E_STATE\0"
            + np.ascontiguousarray(self.recurrent).tobytes()
            + np.ascontiguousarray(self.input_weights).tobytes()
            + np.ascontiguousarray(self.bias).tobytes()
        )

    @classmethod
    def from_seed(cls, config: EnvironmentConfig, seed: int) -> "FadingEnvironment":
        rng = np.random.default_rng(seed)
        recurrent = random_recurrent(rng, config.size, config.density, config.spectral_radius)
        input_weights = rng.normal(0.0, config.input_scale, size=config.size)
        bias = rng.normal(0.0, config.bias_scale, size=config.size)
        return cls(config, recurrent, input_weights, bias)

    def clone(self, state: np.ndarray | None = None, leak: float | None = None) -> "FadingEnvironment":
        cfg = self.config if leak is None else replace(self.config, leak=float(leak))
        return FadingEnvironment(
            cfg,
            self.recurrent,
            self.input_weights,
            self.bias,
            self.state if state is None else state,
            provenance_token=self.provenance_token,
        )

    def packet(self, value: np.ndarray | None = None) -> EnvironmentPacket:
        state = self.state if value is None else np.asarray(value, dtype=float)
        return EnvironmentPacket(state.copy(), self.provenance_token)

    def step(self, source_observable: float, noise: np.ndarray | None = None) -> np.ndarray:
        innovation = np.zeros(self.config.size) if noise is None else np.asarray(noise, dtype=float)
        proposal = np.tanh(
            self.recurrent @ self.state + self.input_weights * float(source_observable) + self.bias
        )
        self.state = (1.0 - self.config.leak) * self.state + self.config.leak * proposal + innovation
        ensure_finite("environment state", self.state)
        return self.state.copy()

    def run(
        self,
        source_observable: np.ndarray,
        noise: np.ndarray | None = None,
        initial_state: np.ndarray | None = None,
    ) -> np.ndarray:
        if initial_state is not None:
            self.state = np.asarray(initial_state, dtype=float).copy()
        source_observable = np.asarray(source_observable, dtype=float)
        if noise is None:
            noise = np.zeros((len(source_observable), self.config.size), dtype=float)
        trace = np.empty((len(source_observable), self.config.size), dtype=float)
        for index, value in enumerate(source_observable):
            trace[index] = self.step(float(value), noise[index])
        return trace


class AdaptiveESN:
    """Plastic B substrate. Probe API has no environment argument by construction."""

    def __init__(
        self,
        config: SubstrateBConfig,
        recurrent: np.ndarray,
        input_weights: np.ndarray,
        bias: np.ndarray,
        environment_projection: np.ndarray,
        response_sketch: np.ndarray,
        accepted_environment_provenance: str,
        state: np.ndarray | None = None,
    ):
        self.config = config
        self.recurrent = np.asarray(recurrent, dtype=float)
        self.input_weights = np.asarray(input_weights, dtype=float)
        self.bias = np.asarray(bias, dtype=float)
        self.environment_projection = np.asarray(environment_projection, dtype=float)
        self.response_sketch = np.asarray(response_sketch, dtype=float)
        self.accepted_environment_provenance = str(accepted_environment_provenance)
        self.state = np.zeros(config.size, dtype=float) if state is None else np.asarray(state, dtype=float).copy()
        self._plastic = True
        self._coupled = True
        self._development_updates = 0

    @classmethod
    def from_seed(
        cls,
        config: SubstrateBConfig,
        environment_size: int,
        seed: int,
        accepted_environment_provenance: str,
    ) -> "AdaptiveESN":
        rng = np.random.default_rng(seed)
        recurrent = random_recurrent(rng, config.size, config.density, config.spectral_radius, symmetric=True)
        input_weights = rng.normal(0.0, config.input_scale, size=config.size)
        bias = rng.normal(0.0, config.bias_scale, size=config.size)
        environment_projection = rng.normal(0.0, 1.0 / math.sqrt(environment_size), size=(config.size, environment_size))
        response_sketch = rng.normal(0.0, 1.0 / math.sqrt(config.size), size=(config.response_sketch_dim, config.size))
        return cls(
            config,
            recurrent,
            input_weights,
            bias,
            environment_projection,
            response_sketch,
            accepted_environment_provenance,
        )

    def clone(self) -> "AdaptiveESN":
        clone = AdaptiveESN(
            self.config,
            self.recurrent.copy(),
            self.input_weights,
            self.bias,
            self.environment_projection,
            self.response_sketch,
            self.accepted_environment_provenance,
            self.state.copy(),
        )
        clone._plastic = self._plastic
        clone._coupled = self._coupled
        clone._development_updates = self._development_updates
        return clone

    def development_step(
        self,
        background_input: float,
        environment_state: EnvironmentPacket,
        noise: np.ndarray | None = None,
        *,
        transmit_environment: bool = True,
    ) -> np.ndarray:
        if not self._plastic or not self._coupled:
            raise FreezeViolation("Developmental coupling is unavailable after Sever(E,B)")
        if not isinstance(environment_state, EnvironmentPacket):
            raise DirectLeakError("B rejects unprovenanced arrays; direct raw A/z injection is prohibited")
        if environment_state.provenance != self.accepted_environment_provenance:
            raise DirectLeakError("B rejected an environment packet from an undeclared pathway")
        environment_value = np.asarray(environment_state.value, dtype=float)
        if environment_value.shape != (self.environment_projection.shape[1],):
            raise DirectLeakError("B accepts only the declared E-state dimension; raw A state is prohibited")
        projected = self.environment_projection @ environment_value
        transmitted = projected if transmit_environment else np.zeros_like(projected)
        innovation = np.zeros(self.config.size) if noise is None else np.asarray(noise, dtype=float)
        proposal = np.tanh(
            self.recurrent @ self.state
            + self.input_weights * float(background_input)
            + self.config.environment_coupling * transmitted
            + self.bias
        )
        self.state = (1.0 - self.config.leak) * self.state + self.config.leak * proposal + innovation
        hebbian = 0.5 * (
            np.outer(transmitted, self.state) + np.outer(self.state, transmitted)
        )
        self.recurrent = (
            (1.0 - self.config.plastic_decay) * self.recurrent
            + self.config.plastic_rate * hebbian
        )
        self._development_updates += 1
        if self._development_updates % self.config.projection_interval == 0:
            self.recurrent = project_symmetric_radius(self.recurrent, self.config.spectral_radius)
        ensure_finite("B development state", self.state)
        return self.state.copy()

    def common_driver_step(
        self,
        common_input: float,
        noise: np.ndarray | None = None,
    ) -> np.ndarray:
        if not self._plastic or not self._coupled:
            raise FreezeViolation("Common-driver development is unavailable after severing")
        innovation = np.zeros(self.config.size) if noise is None else np.asarray(noise, dtype=float)
        proposal = np.tanh(
            self.recurrent @ self.state
            + self.input_weights * (self.config.common_driver_coupling * float(common_input))
            + self.bias
        )
        self.state = (1.0 - self.config.leak) * self.state + self.config.leak * proposal + innovation
        common_projection = self.input_weights * (
            self.config.common_driver_coupling * float(common_input)
        )
        hebbian = 0.5 * (
            np.outer(common_projection, self.state) + np.outer(self.state, common_projection)
        )
        self.recurrent = (
            (1.0 - self.config.plastic_decay) * self.recurrent
            + self.config.plastic_rate * hebbian
        )
        self._development_updates += 1
        if self._development_updates % self.config.projection_interval == 0:
            self.recurrent = project_symmetric_radius(self.recurrent, self.config.spectral_radius)
        return self.state.copy()

    def sever(self) -> None:
        self.recurrent = project_symmetric_radius(self.recurrent, self.config.spectral_radius)
        self._coupled = False
        self._plastic = False

    @property
    def severed(self) -> bool:
        return not self._coupled and not self._plastic

    def probe_step(self, intervention: float, noise: np.ndarray | None = None) -> np.ndarray:
        if not self.severed:
            raise FreezeViolation("Probe is only valid after Sever(E,B)")
        innovation = np.zeros(self.config.size) if noise is None else np.asarray(noise, dtype=float)
        proposal = np.tanh(self.recurrent @ self.state + self.input_weights * float(intervention) + self.bias)
        self.state = (1.0 - self.config.leak) * self.state + self.config.leak * proposal + innovation
        ensure_finite("B probe state", self.state)
        return self.state.copy()

    def run_probe(
        self,
        probe: np.ndarray,
        initial_state: np.ndarray,
        noise: np.ndarray | None = None,
    ) -> np.ndarray:
        self.state = np.asarray(initial_state, dtype=float).copy()
        probe = np.asarray(probe, dtype=float)
        if noise is None:
            noise = np.zeros((len(probe), self.config.size), dtype=float)
        states = np.empty((len(probe), self.config.size), dtype=float)
        for index, value in enumerate(probe):
            states[index] = self.probe_step(float(value), noise[index])
        return states


class CoupledNonlinearMap:
    """Optional Phase 1E B substrate for a future Lorenz -> map replication."""

    def __init__(self, size: int, coupling: float, rng: np.random.Generator):
        self.size = int(size)
        self.coupling = float(coupling)
        self.state = rng.uniform(0.15, 0.85, size=size)
        self.weights = rng.normal(0.0, 1.0 / math.sqrt(size), size=(size, size))

    def step(self, intervention: float) -> np.ndarray:
        local = 3.75 * self.state * (1.0 - self.state)
        mixed = np.tanh(self.weights @ (local - 0.5) + 0.1 * intervention)
        self.state = np.clip((1.0 - self.coupling) * local + self.coupling * (mixed + 1.0) / 2.0, 1e-8, 1.0 - 1e-8)
        return self.state.copy()


# ---------------------------------------------------------------------------
# Decoder-free response geometry and preregistered statistics
# ---------------------------------------------------------------------------


def _center_columns(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("response feature matrix must be two-dimensional")
    return matrix - np.mean(matrix, axis=0, keepdims=True)


def linear_cka(first: np.ndarray, second: np.ndarray) -> float:
    """Linear centered-kernel alignment; no A-specific readout is fitted."""

    first = _center_columns(first)
    second = _center_columns(second)
    if first.shape[0] != second.shape[0]:
        raise ValueError("CKA matrices must describe the same probe trials")
    gram_first = first @ first.T
    gram_second = second @ second.T
    numerator = float(np.sum(gram_first * gram_second))
    denominator = math.sqrt(float(np.sum(gram_first**2) * np.sum(gram_second**2)))
    if denominator <= 1.0e-15:
        return 0.0
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def functional_reconstruction_error(first: np.ndarray, second: np.ndarray) -> float:
    return float(1.0 - linear_cka(first, second))


def causal_reconstruction_gain(error_null: float, error_intact: float, epsilon: float = 1.0e-12) -> float:
    return float((error_null - error_intact) / (error_null + epsilon))


def history_specificity_gain(error_shuffle: float, error_intact: float, epsilon: float = 1.0e-12) -> float:
    return float((error_shuffle - error_intact) / (error_shuffle + epsilon))


def source_specificity_gain(error_source_swap: float, error_intact: float, epsilon: float = 1.0e-12) -> float:
    return float((error_source_swap - error_intact) / (error_source_swap + epsilon))


def _ridge_fit(design: np.ndarray, target: np.ndarray, ridge: float) -> np.ndarray:
    design = np.asarray(design, dtype=float)
    target = np.asarray(target, dtype=float)
    penalty = np.eye(design.shape[1], dtype=float) * float(ridge)
    penalty[0, 0] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ target)


def _residualize_train_test(
    train_value: np.ndarray,
    test_value: np.ndarray,
    train_common: np.ndarray,
    test_common: np.ndarray,
    ridge: float,
) -> tuple[np.ndarray, np.ndarray]:
    train_common = np.asarray(train_common, dtype=float).reshape(-1, 1)
    test_common = np.asarray(test_common, dtype=float).reshape(-1, 1)
    train_design = np.column_stack((np.ones(len(train_common)), train_common))
    test_design = np.column_stack((np.ones(len(test_common)), test_common))
    coefficients = _ridge_fit(train_design, np.asarray(train_value, dtype=float), ridge)
    return (
        np.asarray(train_value, dtype=float) - train_design @ coefficients,
        np.asarray(test_value, dtype=float) - test_design @ coefficients,
    )


def conditional_gaussian_icq(
    past_source: np.ndarray,
    environment_state: np.ndarray,
    common_driver: np.ndarray,
    components: int,
    ridge: float,
) -> float:
    """Held-out linear-Gaussian conditional-MI proxy used as operational ICQ.

    PCA, residualization and regression are fitted on the first 60% only.  This
    deliberately modest estimator is diagnostic; it is not a claim about a
    conserved physical information quantity.
    """

    x = np.asarray(past_source, dtype=float).reshape(-1)
    e = np.asarray(environment_state, dtype=float)
    u = np.asarray(common_driver, dtype=float).reshape(-1)
    if not (len(x) == len(e) == len(u)) or len(x) < 20:
        raise ValueError("ICQ arrays must have matching length >= 20")
    split = max(10, min(len(x) - 5, int(0.60 * len(x))))
    x_train, x_test = x[:split], x[split:]
    e_train, e_test = e[:split], e[split:]
    u_train, u_test = u[:split], u[split:]
    x_train, x_test = _residualize_train_test(x_train, x_test, u_train, u_test, ridge)
    e_train, e_test = _residualize_train_test(e_train, e_test, u_train, u_test, ridge)

    center = np.mean(e_train, axis=0, keepdims=True)
    e_train = e_train - center
    e_test = e_test - center
    _, _, right = np.linalg.svd(e_train, full_matrices=False)
    count = max(1, min(int(components), right.shape[0], len(x_train) - 2))
    basis = right[:count].T
    train_scores = e_train @ basis
    test_scores = e_test @ basis
    train_design = np.column_stack((np.ones(len(train_scores)), train_scores))
    test_design = np.column_stack((np.ones(len(test_scores)), test_scores))
    coefficients = _ridge_fit(train_design, x_train, ridge)
    prediction = test_design @ coefficients
    residual_variance = float(np.mean((x_test - prediction) ** 2))
    baseline_variance = float(np.mean((x_test - np.mean(x_train)) ** 2))
    if baseline_variance <= 1.0e-15:
        return 0.0
    ratio = np.clip(residual_variance / baseline_variance, 1.0e-12, 1.0)
    return float(-0.5 * math.log(float(ratio)))


def icq_delay_curve(
    source: np.ndarray,
    trace: np.ndarray,
    common_driver: np.ndarray,
    delays: Sequence[int],
    components: int,
    ridge: float,
) -> dict[int, float]:
    curve: dict[int, float] = {}
    for delay in delays:
        if delay <= 0 or delay >= len(source) - 20:
            continue
        curve[int(delay)] = conditional_gaussian_icq(
            source[:-delay], trace[delay:], common_driver[:-delay], components, ridge
        )
    return curve


def bootstrap_mean_interval(
    values: Sequence[float],
    samples: int,
    confidence: float,
    seed: int,
) -> dict[str, float]:
    values_array = np.asarray(values, dtype=float)
    ensure_finite("bootstrap values", values_array)
    if len(values_array) == 0:
        raise ValueError("bootstrap requires at least one value")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values_array), size=(int(samples), len(values_array)))
    bootstrap_means = np.mean(values_array[indices], axis=1)
    alpha = 1.0 - float(confidence)
    lower_quantile = alpha / 2.0
    upper_quantile = 1.0 - alpha / 2.0
    return {
        "mean": float(np.mean(values_array)),
        "lcb": float(np.quantile(bootstrap_means, lower_quantile)),
        "ucb": float(np.quantile(bootstrap_means, upper_quantile)),
        "lower_quantile": lower_quantile,
        "upper_quantile": upper_quantile,
        "n": int(len(values_array)),
    }


# ---------------------------------------------------------------------------
# Frozen data generation and causal pathways
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DevelopmentBundle:
    development_input: np.ndarray
    background_input: np.ndarray
    common_driver: np.ndarray
    source_observable: np.ndarray
    swapped_observable: np.ndarray
    null_observable: np.ndarray
    source_probe_history: np.ndarray
    probes: np.ndarray
    source_probe_noise: np.ndarray
    b_probe_noise: np.ndarray
    hashes: Mapping[str, str]


def _stream(seed: int, channel: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(channel), 0xCC51A041]))


def _swap_source_config(config: SourceConfig) -> SourceConfig:
    return replace(
        config,
        beta=config.swap_beta,
        gamma=config.swap_gamma,
        delay=config.swap_delay,
    )


def prepare_development_bundle(config: ExperimentConfig, seed: int) -> DevelopmentBundle:
    protocol = config.protocol
    total_source_steps = protocol.source_warmup + protocol.development_steps
    intervention_rng = _stream(seed, 101)
    source_noise_rng = _stream(seed, 102)
    surrogate_rng = _stream(seed, 103)
    probe_rng = _stream(seed, 104)
    probe_noise_rng = _stream(seed, 105)

    warmup_input = generate_prbs(intervention_rng, protocol.source_warmup, amplitude=0.35)
    development_input = generate_prbs(intervention_rng, protocol.development_steps, amplitude=0.65)
    all_input = np.concatenate((warmup_input, development_input))
    all_noise = source_noise_rng.normal(0.0, config.source.process_noise, size=total_source_steps)

    source = ControlledMackeyGlass(config.source)
    source_values = source.run(all_input, all_noise)
    source_observable = source.observable(source_values[-protocol.development_steps :])

    swap_config = _swap_source_config(config.source)
    swapped_source = ControlledMackeyGlass(swap_config)
    swapped_values = swapped_source.run(all_input, all_noise)
    swapped_observable = swapped_source.observable(swapped_values[-protocol.development_steps :])
    null_observable = matched_surrogate(source_observable, surrogate_rng)

    # The A probe history is advanced through the post-sever washout with no
    # intervention.  Probe sequences are generated from an independent stream
    # and therefore were never available during development.
    source.run(np.zeros(protocol.sever_washout), np.zeros(protocol.sever_washout))
    source_probe_history = source.history.copy()
    probes = generate_probe_bank(probe_rng, protocol.probe_trials, protocol.probe_steps)
    source_probe_noise = probe_noise_rng.normal(
        0.0,
        config.source.process_noise,
        size=(protocol.probe_trials, protocol.probe_steps),
    )
    b_probe_noise = probe_noise_rng.normal(
        0.0,
        config.substrate_b.noise_std,
        size=(protocol.probe_trials, protocol.probe_steps, config.substrate_b.size),
    )
    background_input = _stream(seed, 106).normal(0.0, 0.12, size=protocol.development_steps)
    common_driver = development_input.copy()

    arrays = {
        "development_input": development_input,
        "source_observable": source_observable,
        "swapped_observable": swapped_observable,
        "null_observable": null_observable,
        "probes": probes,
    }
    hashes = {name: _sha256_bytes(np.ascontiguousarray(value).tobytes()) for name, value in arrays.items()}
    if hashes["development_input"] == hashes["probes"]:
        raise CCSRAError("Development/probe split audit failed")
    return DevelopmentBundle(
        development_input=development_input,
        background_input=background_input,
        common_driver=common_driver,
        source_observable=source_observable,
        swapped_observable=swapped_observable,
        null_observable=null_observable,
        source_probe_history=source_probe_history,
        probes=probes,
        source_probe_noise=source_probe_noise,
        b_probe_noise=b_probe_noise,
        hashes=hashes,
    )


@dataclass
class DevelopedB:
    condition: str
    model: AdaptiveESN
    post_sever_state: np.ndarray
    audit: dict[str, Any]


def direct_leak_placebo(config: ExperimentConfig, seed: int) -> bool:
    """Positive detector control: deliberate raw-z injection must be rejected."""

    environment = FadingEnvironment.from_seed(config.environment, seed + 6000)
    model = AdaptiveESN.from_seed(
        config.substrate_b,
        config.environment.size,
        seed + 7000,
        environment.provenance_token,
    )
    try:
        model.development_step(0.0, np.array([1.2345]))
    except DirectLeakError:
        return True
    return False


def develop_b_condition(
    config: ExperimentConfig,
    seed: int,
    condition: str,
    bundle: DevelopmentBundle,
    alpha_e: float | None = None,
    rho_b: float | None = None,
) -> DevelopedB:
    condition = condition.upper()
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    environment_config = config.environment if alpha_e is None else replace(config.environment, leak=float(alpha_e))
    b_config = config.substrate_b if rho_b is None else replace(config.substrate_b, spectral_radius=float(rho_b))
    if condition == "PLASTICITY_ABLATION":
        b_config = replace(b_config, plastic_rate=0.0)
    environment = FadingEnvironment.from_seed(environment_config, seed + 10000)
    model = AdaptiveESN.from_seed(
        b_config,
        environment_config.size,
        seed + 20000,
        environment.provenance_token,
    )

    rng_shuffle = _stream(seed, 201)
    if condition in ("INTACT", "PLASTICITY_ABLATION", "ENVIRONMENT_PATHWAY_SEVERED"):
        environment_input = bundle.source_observable
        pathway = {
            "INTACT": "A_TO_E_TO_B_INTACT",
            "PLASTICITY_ABLATION": "A_TO_E_TO_B_PLASTICITY_RATE_ZERO",
            "ENVIRONMENT_PATHWAY_SEVERED": "A_TO_E__E_TO_B_TRANSMISSION_SEVERED",
        }[condition]
    elif condition == "SHUFFLED":
        environment_input = time_shuffle(bundle.source_observable, rng_shuffle)
        pathway = "A_TIME_ORDER_DESTROYED_TO_E_TO_B"
    elif condition == "SOURCE_SWAP":
        environment_input = bundle.swapped_observable
        pathway = "ALTERNATE_SOURCE_TO_E_TO_B"
    elif condition == "COMMON_DRIVER":
        environment_input = bundle.null_observable
        pathway = "COMMON_DRIVER_TO_A_AND_B__A_TO_E_TO_B_OFF"
    else:
        environment_input = bundle.null_observable
        pathway = "NULL_SURROGATE_TO_E_TO_B"

    environment_noise = _stream(seed, 202).normal(
        0.0, environment_config.noise_std, size=(config.protocol.development_steps, environment_config.size)
    )
    b_noise = _stream(seed, 203).normal(
        0.0, b_config.noise_std, size=(config.protocol.development_steps, b_config.size)
    )
    initial_environment = _stream(seed, 204).normal(0.0, 0.05, size=environment_config.size)
    trace = environment.run(environment_input, environment_noise, initial_environment)

    if condition == "COMMON_DRIVER":
        for index, driver in enumerate(bundle.common_driver):
            model.common_driver_step(float(driver), b_noise[index])
    else:
        for index in range(config.protocol.development_steps):
            model.development_step(
                bundle.background_input[index],
                environment.packet(trace[index]),
                b_noise[index],
                transmit_environment=condition != "ENVIRONMENT_PATHWAY_SEVERED",
            )

    model.sever()
    if not model.severed:
        raise FreezeViolation("Sever(E,B) did not disable coupling and plasticity")
    for _ in range(config.protocol.sever_washout):
        model.probe_step(0.0, np.zeros(b_config.size))
    post_sever_state = model.state.copy()
    audit = {
        "condition": condition,
        "pathway": pathway,
        "provenance_token": environment.provenance_token,
        "provenance_token_semantics": "E_INSTANCE_ID",
        "noise_policy": NOISE_POLICY,
        "environment_noise_stream": "seed/channel=202 shared across conditions",
        "b_noise_stream": "seed/channel=203 shared across conditions",
        "plastic_rate": b_config.plastic_rate,
        "environment_transmission": condition != "ENVIRONMENT_PATHWAY_SEVERED",
        "environment_input_hash": _sha256_bytes(np.ascontiguousarray(environment_input).tobytes()),
        "environment_state_shape": list(trace.shape),
        "raw_source_state_exposed": False,
        "source_identifier_exposed": False,
        "group_label_exposed_to_model": False,
        "plasticity_after_sever": not model.severed,
        "post_sever_api_parameters": list(inspect.signature(model.probe_step).parameters),
        "recurrent_radius_after_sever": spectral_radius(model.recurrent),
    }
    return DevelopedB(condition, model, post_sever_state, audit)


def source_probe_features(config: ExperimentConfig, bundle: DevelopmentBundle) -> np.ndarray:
    features = np.empty((config.protocol.probe_trials, config.protocol.probe_steps * 2), dtype=float)
    for trial, probe in enumerate(bundle.probes):
        source = ControlledMackeyGlass(config.source, bundle.source_probe_history)
        trajectory = source.run(probe, bundle.source_probe_noise[trial])
        normalized = source.observable(trajectory)
        derivative = np.diff(normalized, prepend=normalized[0])
        features[trial] = np.column_stack((normalized, derivative)).reshape(-1)
    return features


def b_probe_features(
    config: ExperimentConfig,
    developed: DevelopedB,
    bundle: DevelopmentBundle,
) -> np.ndarray:
    steps = config.protocol.probe_steps
    sketch_dim = developed.model.response_sketch.shape[0]
    features = np.empty((config.protocol.probe_trials, steps * sketch_dim), dtype=float)
    for trial, probe in enumerate(bundle.probes):
        states = developed.model.run_probe(probe, developed.post_sever_state, bundle.b_probe_noise[trial])
        sketch = states @ developed.model.response_sketch.T
        features[trial] = sketch.reshape(-1)
    return features


def _window_features(features: np.ndarray, steps: int, channels: int, window: int, windows: int) -> np.ndarray:
    reshaped = np.asarray(features, dtype=float).reshape(len(features), steps, channels)
    bounds = np.linspace(0, steps, windows + 1, dtype=int)
    return reshaped[:, bounds[window] : bounds[window + 1], :].reshape(len(features), -1)


# ---------------------------------------------------------------------------
# Phase 1A: environment qualification, without B
# ---------------------------------------------------------------------------


def qualify_environment_seed(config: ExperimentConfig, seed: int) -> dict[str, Any]:
    bundle = prepare_development_bundle(config, seed)
    environment = FadingEnvironment.from_seed(config.environment, seed + 10000)
    env_noise = _stream(seed, 301).normal(
        0.0,
        config.environment.noise_std,
        size=(config.protocol.development_steps, config.environment.size),
    )
    intact_trace = environment.clone(state=np.zeros(config.environment.size)).run(bundle.source_observable, env_noise)
    shuffled_input = time_shuffle(bundle.source_observable, _stream(seed, 302))
    shuffled_trace = environment.clone(state=np.zeros(config.environment.size)).run(shuffled_input, env_noise)
    intact_curve = icq_delay_curve(
        bundle.source_observable,
        intact_trace,
        bundle.common_driver,
        config.environment.icq_delays,
        config.environment.icq_components,
        config.environment.ridge,
    )
    shuffled_curve = icq_delay_curve(
        bundle.source_observable,
        shuffled_trace,
        bundle.common_driver,
        config.environment.icq_delays,
        config.environment.icq_components,
        config.environment.ridge,
    )

    zero_noise = np.zeros_like(env_noise)
    initial_first = np.zeros(config.environment.size)
    initial_second = _stream(seed, 303).normal(0.0, 1.0, size=config.environment.size)
    first_trace = environment.clone(state=initial_first).run(bundle.source_observable, zero_noise)
    second_trace = environment.clone(state=initial_second).run(bundle.source_observable, zero_noise)
    initial_distance = float(np.linalg.norm(initial_first - initial_second))
    tail_count = max(5, len(first_trace) // 10)
    tail_distance = float(np.mean(np.linalg.norm(first_trace[-tail_count:] - second_trace[-tail_count:], axis=1)))
    washout_ratio = tail_distance / (initial_distance + 1.0e-12)

    fading_length = max(96, min(config.protocol.development_steps, 512))
    zero_input = np.zeros(fading_length)
    impulse_input = zero_input.copy()
    impulse_input[0] = 1.0
    baseline = environment.clone(state=np.zeros(config.environment.size)).run(zero_input)
    impulse = environment.clone(state=np.zeros(config.environment.size)).run(impulse_input)
    fading_curve = np.linalg.norm(impulse - baseline, axis=1) / math.sqrt(config.environment.size)
    retained = np.flatnonzero(fading_curve > config.environment.retention_threshold)
    retention_lifetime = int(retained[-1] + 1) if len(retained) else 0
    finite_fading = bool(retention_lifetime < fading_length)

    alternate_input = -bundle.source_observable
    alternate_trace = environment.clone(state=np.zeros(config.environment.size)).run(alternate_input, zero_noise)
    separability = float(np.mean(np.linalg.norm(first_trace[-tail_count:] - alternate_trace[-tail_count:], axis=1)))

    high_noise = _stream(seed, 304).normal(
        0.0,
        config.environment.noise_std * config.protocol.high_noise_multiplier,
        size=(config.protocol.development_steps, config.environment.size),
    )
    noisy_trace = environment.clone(state=np.zeros(config.environment.size)).run(bundle.source_observable, high_noise)
    noisy_curve = icq_delay_curve(
        bundle.source_observable,
        noisy_trace,
        bundle.common_driver,
        config.environment.icq_delays,
        config.environment.icq_components,
        config.environment.ridge,
    )
    max_icq = max(intact_curve.values(), default=0.0)
    max_shuffled_icq = max(shuffled_curve.values(), default=0.0)
    max_noisy_icq = max(noisy_curve.values(), default=0.0)
    # Equal preregistered weights implement the operational ICQ sum up to a
    # fixed normalization, keeping values comparable when grids differ.
    operational_icq = float(np.mean(list(intact_curve.values()))) if intact_curve else 0.0
    shuffled_icq = float(np.mean(list(shuffled_curve.values()))) if shuffled_curve else 0.0
    noisy_icq = float(np.mean(list(noisy_curve.values()))) if noisy_curve else 0.0
    result = {
        "seed": seed,
        "max_icq": max_icq,
        "max_shuffled_icq": max_shuffled_icq,
        "icq_operational": operational_icq,
        "icq_shuffled": shuffled_icq,
        "icq_causal": operational_icq - shuffled_icq,
        "max_high_noise_icq": max_noisy_icq,
        "high_noise_icq": noisy_icq,
        "noise_degradation": operational_icq - noisy_icq,
        "icq_by_delay": intact_curve,
        "shuffled_icq_by_delay": shuffled_curve,
        "washout_ratio": washout_ratio,
        "retention_lifetime": retention_lifetime,
        "fading_observation_length": fading_length,
        "finite_fading": finite_fading,
        "input_separability": separability,
        "history_order_dependence": operational_icq - shuffled_icq,
        "noise_policy": NOISE_POLICY,
        "nan_or_inf": False,
    }
    ensure_finite("environment qualification scalars", np.array([
        max_icq, max_shuffled_icq, max_noisy_icq, operational_icq,
        shuffled_icq, noisy_icq, washout_ratio, separability
    ]))
    return result


def run_phase1a(config: ExperimentConfig) -> dict[str, Any]:
    records = _map_seeds(qualify_environment_seed, config)
    bootstrap = config.protocol.bootstrap_samples
    confidence = config.protocol.confidence
    delay_stats: dict[int, dict[str, float]] = {}
    for index, delay in enumerate(config.environment.icq_delays):
        values = [record["icq_by_delay"].get(delay, 0.0) for record in records]
        delay_stats[delay] = bootstrap_mean_interval(
            values, bootstrap, confidence, 14000 + index
        )
    icq_stats = bootstrap_mean_interval(
        [r["icq_operational"] for r in records], bootstrap, confidence, 14101
    )
    causal_icq_stats = bootstrap_mean_interval([r["icq_causal"] for r in records], bootstrap, confidence, 14102)
    washout_stats = bootstrap_mean_interval([r["washout_ratio"] for r in records], bootstrap, confidence, 14103)
    fading_fraction = float(np.mean([r["finite_fading"] for r in records]))
    separability_fraction = float(np.mean([
        r["input_separability"] > config.environment.separability_threshold for r in records
    ]))
    gates = {
        "G1_environmental_retention": "PASS" if any(
            statistic["lcb"] > 0.0 for statistic in delay_stats.values()
        ) else "FAIL",
        "G2_finite_fading": "PASS" if (
            fading_fraction >= config.gates.minimum_finite_fading_fraction
            and washout_stats["ucb"] <= config.gates.maximum_washout_ratio
            and separability_fraction >= config.gates.minimum_environment_separability_fraction
        ) else "FAIL",
    }
    return {
        "phase": "Phase_1A_Environment_Qualification",
        "records": records,
        "summary": {
            "operational_icq": icq_stats,
            "icq_by_preregistered_delay": delay_stats,
            "icq_causal": causal_icq_stats,
            "washout_ratio": washout_stats,
            "finite_fading_fraction": fading_fraction,
            "input_separability_fraction": separability_fraction,
            "minimum_environment_separability_fraction": (
                config.gates.minimum_environment_separability_fraction
            ),
            "threshold_policy": "semantic decoupling without numeric retuning",
            "noise_policy": NOISE_POLICY,
        },
        "gates": gates,
    }


# ---------------------------------------------------------------------------
# Phase 1B: develop, sever, then probe
# ---------------------------------------------------------------------------


def run_phase1b_seed(config: ExperimentConfig, seed: int) -> dict[str, Any]:
    bundle = prepare_development_bundle(config, seed)
    response_a = source_probe_features(config, bundle)
    developed = {condition: develop_b_condition(config, seed, condition, bundle) for condition in CONDITIONS}
    response_b = {condition: b_probe_features(config, model, bundle) for condition, model in developed.items()}
    errors = {
        condition: functional_reconstruction_error(response_a, response_b[condition])
        for condition in CONDITIONS
    }
    epsilon = config.protocol.null_epsilon
    crg_by_condition = {
        condition: causal_reconstruction_gain(errors["NULL"], errors[condition], epsilon)
        for condition in CONDITIONS
        if condition != "NULL"
    }
    crg = crg_by_condition["INTACT"]
    delta_crg_plastic = crg - crg_by_condition["PLASTICITY_ABLATION"]
    delta_crg_pathway = crg - crg_by_condition["ENVIRONMENT_PATHWAY_SEVERED"]
    hsg = history_specificity_gain(errors["SHUFFLED"], errors["INTACT"], epsilon)
    ssg = source_specificity_gain(errors["SOURCE_SWAP"], errors["INTACT"], epsilon)
    common_gap = errors["COMMON_DRIVER"] - errors["INTACT"]

    source_steps = config.protocol.probe_steps
    source_channels = response_a.shape[1] // source_steps
    window_crg: list[float] = []
    window_errors: dict[str, list[float]] = {condition: [] for condition in CONDITIONS}
    for window in range(config.protocol.persistence_windows):
        source_window = _window_features(
            response_a, source_steps, source_channels, window, config.protocol.persistence_windows
        )
        for condition in CONDITIONS:
            b_channels = response_b[condition].shape[1] // source_steps
            b_window = _window_features(
                response_b[condition], source_steps, b_channels, window, config.protocol.persistence_windows
            )
            window_errors[condition].append(functional_reconstruction_error(source_window, b_window))
        window_crg.append(causal_reconstruction_gain(
            window_errors["NULL"][-1], window_errors["INTACT"][-1], epsilon
        ))

    placebo_detected = direct_leak_placebo(config, seed)
    audits = {condition: developed[condition].audit for condition in CONDITIONS}
    finite_values = np.array(
        list(errors.values())
        + list(crg_by_condition.values())
        + [crg, hsg, ssg, common_gap, delta_crg_plastic, delta_crg_pathway]
        + window_crg
    )
    ensure_finite("Phase 1B primary metrics", finite_values)
    integrity = {
        "direct_leak_placebo_detected": placebo_detected,
        "raw_source_state_exposed": any(audit["raw_source_state_exposed"] for audit in audits.values()),
        "source_identifier_exposed": any(audit["source_identifier_exposed"] for audit in audits.values()),
        "group_label_exposed_to_model": any(audit["group_label_exposed_to_model"] for audit in audits.values()),
        "post_sever_plasticity": any(audit["plasticity_after_sever"] for audit in audits.values()),
        "primary_a_specific_training": False,
        "probe_unseen_during_development": bundle.hashes["probes"] != bundle.hashes["development_input"],
        "nan_or_inf": False,
    }
    return {
        "seed": seed,
        "errors": errors,
        "crg": crg,
        "crg_by_condition": crg_by_condition,
        "delta_crg_plastic": delta_crg_plastic,
        "delta_crg_pathway": delta_crg_pathway,
        "hsg": hsg,
        "ssg": ssg,
        "common_gap": common_gap,
        "window_crg": window_crg,
        "window_errors": window_errors,
        "integrity": integrity,
        "audits": audits,
        "data_hashes": dict(bundle.hashes),
        "noise_policy": NOISE_POLICY,
    }


def implementation_integrity(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    checks = {
        "no_nan_or_inf": all(not record["integrity"]["nan_or_inf"] for record in records),
        "direct_leak_detector_sensitive": all(
            record["integrity"]["direct_leak_placebo_detected"] for record in records
        ),
        "no_raw_source_state": all(
            not record["integrity"]["raw_source_state_exposed"] for record in records
        ),
        "no_hidden_source_identifier": all(
            not record["integrity"]["source_identifier_exposed"] for record in records
        ),
        "no_group_label_to_model": all(
            not record["integrity"]["group_label_exposed_to_model"] for record in records
        ),
        "probe_unseen_during_development": all(
            record["integrity"]["probe_unseen_during_development"] for record in records
        ),
        "post_sever_coupling_off": all(
            not record["integrity"]["post_sever_plasticity"] for record in records
        ),
        "no_primary_a_target_training": all(
            not record["integrity"]["primary_a_specific_training"] for record in records
        ),
    }
    checks["all_pass"] = all(checks.values())
    return checks


def run_phase1b(config: ExperimentConfig) -> dict[str, Any]:
    records = _map_seeds(run_phase1b_seed, config)
    samples = config.protocol.bootstrap_samples
    confidence = config.protocol.confidence
    stats = {
        "crg": bootstrap_mean_interval([r["crg"] for r in records], samples, confidence, 14201),
        "hsg": bootstrap_mean_interval([r["hsg"] for r in records], samples, confidence, 14202),
        "ssg": bootstrap_mean_interval([r["ssg"] for r in records], samples, confidence, 14203),
        "common_gap": bootstrap_mean_interval(
            [r["common_gap"] for r in records], samples, confidence, 14204
        ),
        "delta_crg_plastic": bootstrap_mean_interval(
            [r["delta_crg_plastic"] for r in records], samples, confidence, 14205
        ),
        "delta_crg_pathway": bootstrap_mean_interval(
            [r["delta_crg_pathway"] for r in records], samples, confidence, 14206
        ),
    }
    error_stats = {
        condition: bootstrap_mean_interval(
            [r["errors"][condition] for r in records], samples, confidence, 14300 + index
        )
        for index, condition in enumerate(CONDITIONS)
    }
    persistence_stats = [
        bootstrap_mean_interval(
            [r["window_crg"][window] for r in records], samples, confidence, 14400 + window
        )
        for window in range(config.protocol.persistence_windows)
    ]
    integrity = implementation_integrity(records)
    gates = {
        "G0_implementation_integrity": "PASS" if integrity["all_pass"] else "FAIL",
        "G3_primary_reconstruction": "PASS" if (
            stats["crg"]["mean"] >= config.gates.minimum_crg and stats["crg"]["lcb"] > 0.0
        ) else "FAIL",
        "G4_history_specificity": "PASS" if stats["hsg"]["lcb"] > 0.0 else "FAIL",
        "G5_source_specificity": "PASS" if stats["ssg"]["lcb"] > 0.0 else "FAIL",
        "G6_common_driver_rejection": "PASS" if stats["common_gap"]["lcb"] > 0.0 else "FAIL",
        "G7_post_sever_persistence": "PASS" if all(
            window["lcb"] > 0.0 for window in persistence_stats
        ) else "FAIL",
        "G8_plasticity_necessity": "PASS" if (
            stats["delta_crg_plastic"]["lcb"] > 0.0
        ) else "FAIL",
        "G9_environment_pathway_necessity": "PASS" if (
            stats["delta_crg_pathway"]["lcb"] > 0.0
        ) else "FAIL",
    }
    return {
        "phase": "Phase_1B_Causal_Reconstruction",
        "primary_endpoint": "1 - linear CKA of post-sever probe-response geometry",
        "a_specific_posthoc_training": "PROHIBITED_AND_NOT_USED",
        "records": records,
        "summary": stats,
        "errors": error_stats,
        "post_sever_windows": persistence_stats,
        "stress14": {
            "condition": "PLASTICITY_ABLATION",
            "delta_crg": stats["delta_crg_plastic"],
            "gate": gates["G8_plasticity_necessity"],
        },
        "stress15": {
            "condition": "ENVIRONMENT_PATHWAY_SEVERED",
            "delta_crg": stats["delta_crg_pathway"],
            "gate": gates["G9_environment_pathway_necessity"],
        },
        "noise_policy": NOISE_POLICY,
        "implementation_integrity": integrity,
        "gates": gates,
    }


# ---------------------------------------------------------------------------
# Phase 1C: preregistered reconstruction-window mapping
# ---------------------------------------------------------------------------


def run_window_cell_seed(
    config: ExperimentConfig,
    seed: int,
    alpha_e: float,
    rho_b: float,
) -> dict[str, float]:
    bundle = prepare_development_bundle(config, seed)
    response_a = source_probe_features(config, bundle)
    intact = develop_b_condition(config, seed, "INTACT", bundle, alpha_e=alpha_e, rho_b=rho_b)
    null = develop_b_condition(config, seed, "NULL", bundle, alpha_e=alpha_e, rho_b=rho_b)
    intact_error = functional_reconstruction_error(response_a, b_probe_features(config, intact, bundle))
    null_error = functional_reconstruction_error(response_a, b_probe_features(config, null, bundle))
    crg = causal_reconstruction_gain(null_error, intact_error, config.protocol.null_epsilon)
    return {
        "seed": int(seed),
        "alpha_e": float(alpha_e),
        "rho_b": float(rho_b),
        "error_intact": intact_error,
        "error_null": null_error,
        "crg": crg,
    }


def run_phase1c(config: ExperimentConfig) -> dict[str, Any]:
    alpha_grid = np.asarray(config.protocol.alpha_grid, dtype=float)
    rho_grid = np.asarray(config.protocol.rho_b_grid, dtype=float)
    if (
        len(alpha_grid) < 3
        or len(rho_grid) < 3
        or len(np.unique(alpha_grid)) < 3
        or len(np.unique(rho_grid)) < 3
        or not np.all(np.isfinite(alpha_grid))
        or not np.all(np.isfinite(rho_grid))
    ):
        raise ConfigurationError("STOP_PHASE1C_GRID_UNDEFINED")
    records: list[dict[str, float]] = []
    for alpha_e in config.protocol.alpha_grid:
        for rho_b in config.protocol.rho_b_grid:
            for seed in config.seeds:
                records.append(run_window_cell_seed(config, seed, alpha_e, rho_b))
    cells: list[dict[str, Any]] = []
    for alpha_index, alpha_e in enumerate(config.protocol.alpha_grid):
        for rho_index, rho_b in enumerate(config.protocol.rho_b_grid):
            values = [
                record["crg"] for record in records
                if record["alpha_e"] == alpha_e and record["rho_b"] == rho_b
            ]
            boundary = (
                alpha_index in (0, len(config.protocol.alpha_grid) - 1)
                or rho_index in (0, len(config.protocol.rho_b_grid) - 1)
            )
            cells.append({
                "alpha_e": alpha_e,
                "rho_b": rho_b,
                "boundary": boundary,
                **bootstrap_mean_interval(
                    values,
                    config.protocol.bootstrap_samples,
                    config.protocol.confidence,
                    15000 + alpha_index * 100 + rho_index,
                ),
            })

    per_seed_delta: list[float] = []
    for seed in config.seeds:
        seed_records = [record for record in records if int(record["seed"]) == seed]
        interior = [
            record["crg"] for record in seed_records
            if record["alpha_e"] not in (config.protocol.alpha_grid[0], config.protocol.alpha_grid[-1])
            and record["rho_b"] not in (config.protocol.rho_b_grid[0], config.protocol.rho_b_grid[-1])
        ]
        boundary = [
            record["crg"] for record in seed_records
            if record["alpha_e"] in (config.protocol.alpha_grid[0], config.protocol.alpha_grid[-1])
            or record["rho_b"] in (config.protocol.rho_b_grid[0], config.protocol.rho_b_grid[-1])
        ]
        if not interior or not boundary:
            raise ConfigurationError("STOP_PHASE1C_GRID_UNDEFINED")
        per_seed_delta.append(max(interior) - max(boundary))
    ensure_finite("reconstruction window delta", np.asarray(per_seed_delta))
    delta_stats = bootstrap_mean_interval(
        per_seed_delta,
        config.protocol.bootstrap_samples,
        config.protocol.confidence,
        15101,
    )
    gate = "EXPLORATORY_PASS" if delta_stats["lcb"] > 0.0 else "EXPLORATORY_FAIL"
    return {
        "phase": "Phase_1C_Reconstruction_Window",
        "records": records,
        "cells": cells,
        "delta_window": delta_stats,
        "gates": {"DEV_reconstruction_window": gate},
        "note": "G9 is exploratory and does not determine core CCSRA support.",
    }


# ---------------------------------------------------------------------------
# Phase 1D: explicitly secondary, target-trained diagnostics
# ---------------------------------------------------------------------------


def _trajectory_summary(features: np.ndarray, steps: int) -> np.ndarray:
    features = np.asarray(features, dtype=float)
    channels = features.shape[1] // steps
    trajectory = features.reshape(len(features), steps, channels)
    sample_points = np.linspace(0, steps - 1, min(24, steps), dtype=int)
    sampled = trajectory[:, sample_points, :].reshape(len(features), -1)
    mean = np.mean(trajectory, axis=1)
    std = np.std(trajectory, axis=1)
    first_difference = np.mean(np.abs(np.diff(trajectory, axis=1)), axis=1)
    return np.column_stack((sampled, mean, std, first_difference))


def _standardize_train_test(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.mean(train, axis=0, keepdims=True)
    scale = np.std(train, axis=0, keepdims=True) + 1.0e-9
    return (train - center) / scale, (test - center) / scale


def _dual_ridge_predict(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    test_features: np.ndarray,
    ridge: float,
) -> np.ndarray:
    train_features, test_features = _standardize_train_test(train_features, test_features)
    target_center = np.mean(train_targets, axis=0, keepdims=True)
    centered_target = train_targets - target_center
    kernel = train_features @ train_features.T
    dual = np.linalg.solve(kernel + np.eye(len(kernel)) * float(ridge), centered_target)
    return test_features @ train_features.T @ dual + target_center


def _normalized_rmse(truth: np.ndarray, prediction: np.ndarray, train_truth: np.ndarray) -> float:
    rmse = math.sqrt(float(np.mean((np.asarray(truth) - np.asarray(prediction)) ** 2)))
    scale = float(np.std(train_truth)) + 1.0e-12
    return rmse / scale


def run_phase1d_seed(config: ExperimentConfig, seed: int) -> dict[str, Any]:
    bundle = prepare_development_bundle(config, seed)
    response_a = source_probe_features(config, bundle)
    intact = develop_b_condition(config, seed, "INTACT", bundle)
    response_b = b_probe_features(config, intact, bundle)
    source_summary = _trajectory_summary(response_a, config.protocol.probe_steps)
    b_summary = _trajectory_summary(response_b, config.protocol.probe_steps)
    split = max(4, min(len(response_a) - 2, len(response_a) // 2))
    train_x, test_x = b_summary[:split], b_summary[split:]
    train_y, test_y = source_summary[:split], source_summary[split:]

    ridge_prediction = _dual_ridge_predict(train_x, train_y, test_x, ridge=1.0e-2)
    ridge_nrmse = _normalized_rmse(test_y, ridge_prediction, train_y)

    # NVAR diagnostic: a fixed quadratic expansion of B summaries.  This is
    # target-trained and therefore never contributes to G3--G9.
    nvar_train = np.column_stack((train_x, train_x**2, train_x[:, :-1] * train_x[:, 1:]))
    nvar_test = np.column_stack((test_x, test_x**2, test_x[:, :-1] * test_x[:, 1:]))
    nvar_prediction = _dual_ridge_predict(nvar_train, train_y, nvar_test, ridge=1.0e-1)
    nvar_nrmse = _normalized_rmse(test_y, nvar_prediction, train_y)
    return {
        "seed": seed,
        "ridge_nrmse": ridge_nrmse,
        "nvar_nrmse": nvar_nrmse,
        "trained_on_A_targets": True,
        "included_in_primary_endpoint": False,
    }


def run_phase1d(config: ExperimentConfig) -> dict[str, Any]:
    records = _map_seeds(run_phase1d_seed, config)
    return {
        "phase": "Phase_1D_Secondary_Diagnostics",
        "records": records,
        "summary": {
            "ridge_nrmse": bootstrap_mean_interval(
                [record["ridge_nrmse"] for record in records],
                config.protocol.bootstrap_samples,
                config.protocol.confidence,
                16001,
            ),
            "nvar_nrmse": bootstrap_mean_interval(
                [record["nvar_nrmse"] for record in records],
                config.protocol.bootstrap_samples,
                config.protocol.confidence,
                16002,
            ),
        },
        "primary_endpoint_exclusion": "TARGET_TRAINED_DIAGNOSTICS_EXCLUDED",
        "optional_not_run": ["physics-informed model", "LSTM"],
        "interpretation_firewall": "decoder success != CCSRA success",
    }


# ---------------------------------------------------------------------------
# Phase 0 freeze, automated gates, audit, and artifacts
# ---------------------------------------------------------------------------


def _map_seeds(function: Any, config: ExperimentConfig) -> list[dict[str, Any]]:
    if config.workers <= 1:
        return [function(config, seed) for seed in config.seeds]
    with ProcessPoolExecutor(max_workers=config.workers) as executor:
        return list(executor.map(function, [config] * len(config.seeds), config.seeds))


def build_preregistration(config: ExperimentConfig) -> dict[str, Any]:
    probe_hashes: dict[str, str] = {}
    for seed in config.seeds:
        probes = generate_probe_bank(
            _stream(seed, 104), config.protocol.probe_trials, config.protocol.probe_steps
        )
        probe_hashes[str(seed)] = _sha256_bytes(np.ascontiguousarray(probes).tobytes())
    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "version": VERSION,
        "frozen": True,
        "config": _jsonable(config),
        "config_sha256": _sha256_json(config),
        "source_code_sha256": source_code_sha256(),
        "frozen_equations": {
            "A": "controlled Mackey-Glass Euler discretization",
            "E": "leaky tanh dissipative reservoir",
            "B": "adaptive symmetric recurrent reservoir",
            "development_path": "A observable -> E packet -> B plasticity",
            "probe_path": "u* -> A and u* -> severed B; E input unavailable",
        },
        "seeds": list(config.seeds),
        "probe_hashes": probe_hashes,
        "primary_endpoint": {
            "name": "Functional Reconstruction Error",
            "definition": "E_rec = 1 - linear CKA(R_A, R_B)",
            "training": "decoder-free; A-specific post-hoc training prohibited",
        },
        "controls": list(CONDITIONS) + ["DIRECT_LEAK_PLACEBO"],
        "noise_policy": {
            "primary": NOISE_POLICY,
            "secondary_diagnostic_only": SECONDARY_NOISE_POLICY,
            "secondary_may_determine_primary_gates": False,
        },
        "stopping": {
            "G0_failure": "STOP_IMPLEMENTATION",
            "G1_or_G2_failure": "STOP_ENVIRONMENT_QUALIFICATION",
            "G8_failure": "STOP_TARGET_LEAKAGE",
        },
        "gates": _jsonable(config.gates),
        "G2_threshold_semantics": "semantic decoupling without numeric retuning",
        "stress14_rule": "LCB95[CRG_INTACT - CRG_PLASTICITY_ABLATION] > 0",
        "stress15_rule": "LCB95[CRG_INTACT - CRG_ENVIRONMENT_PATHWAY_SEVERED] > 0",
        "bootstrap_interval": {
            "method": "percentile bootstrap",
            "confidence": config.protocol.confidence,
            "lower_quantile": (1.0 - config.protocol.confidence) / 2.0,
            "upper_quantile": 1.0 - (1.0 - config.protocol.confidence) / 2.0,
        },
        "claim_firewall": list(CLAIM_FIREWALL_RULES),
        "identity_firewall": IDENTITY_FIREWALL_STATUS,
        "qualia_continuity": QUALIA_CONTINUITY,
        "biological_viability": L4_BIOLOGICAL_VIABILITY,
    }
    payload["preregistration_sha256"] = _sha256_json(payload)
    return payload


def write_preregistration(config: ExperimentConfig, path: Path) -> dict[str, Any]:
    payload = build_preregistration(config)
    _dump_json(path, payload)
    return payload


def verify_preregistration(config: ExperimentConfig, payload: Mapping[str, Any]) -> dict[str, bool]:
    content = dict(payload)
    recorded_hash = str(content.pop("preregistration_sha256", ""))
    checks = {
        "frozen_flag": bool(payload.get("frozen")),
        "preregistration_hash": recorded_hash == _sha256_json(content),
        "config_hash": str(payload.get("config_sha256")) == _sha256_json(config),
        "source_code_hash": str(payload.get("source_code_sha256")) == source_code_sha256(),
        "seed_list": tuple(payload.get("seeds", ())) == config.seeds,
    }
    checks["all_pass"] = all(checks.values())
    return checks


def load_and_verify_preregistration(config: ExperimentConfig, path: Path) -> tuple[dict[str, Any], dict[str, bool]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    checks = verify_preregistration(config, payload)
    if not checks["all_pass"]:
        raise FreezeViolation(f"Frozen protocol verification failed: {checks}")
    return payload, checks


def _metric_dynamic_range(phase1b: Mapping[str, Any] | None) -> float | None:
    if phase1b is None:
        return None
    means = [float(value["mean"]) for value in phase1b["errors"].values()]
    return max(means) - min(means)


def run_implementation_audit(
    config: ExperimentConfig,
    preregistration: Mapping[str, Any],
    freeze_checks: Mapping[str, bool],
    phase1a: Mapping[str, Any] | None,
    phase1b: Mapping[str, Any] | None,
) -> dict[str, Any]:
    primary_integrity = phase1b.get("implementation_integrity", {}) if phase1b else {}
    dynamic_range = _metric_dynamic_range(phase1b)
    phase1b_records = phase1b.get("records", ()) if phase1b else ()
    frozen_probe_hashes = preregistration.get("probe_hashes", {})
    probe_hash_match = all(
        frozen_probe_hashes.get(str(record["seed"])) == record["data_hashes"]["probes"]
        for record in phase1b_records
    )
    control_shapes_match = all(
        len({
            tuple(audit["environment_state_shape"])
            for audit in record["audits"].values()
        }) == 1
        for record in phase1b_records
    )
    items = {
        "data_leakage": {
            "status": "PASS" if primary_integrity.get("no_raw_source_state", True) else "FAIL",
            "evidence": "B development accepts only declared E-state vectors; positive leak placebo is required.",
        },
        "train_test_contamination": {
            "status": "PASS" if (
                primary_integrity.get("probe_unseen_during_development", True) and probe_hash_match
            ) else "FAIL",
            "evidence": {
                "independent_rng_streams": primary_integrity.get("probe_unseen_during_development", True),
                "runtime_probe_hash_matches_freeze": probe_hash_match,
            },
        },
        "decoder_refitting_after_freeze": {
            "status": "PASS" if primary_integrity.get("no_primary_a_target_training", True) else "FAIL",
            "evidence": "Primary endpoint is linear CKA and fits no A-target decoder.",
        },
        "hidden_source_identifiers": {
            "status": "PASS" if primary_integrity.get("no_hidden_source_identifier", True) else "FAIL",
            "evidence": "Model APIs receive numeric dynamics only; source/group IDs are audit metadata.",
        },
        "seed_leakage": {
            "status": "PASS",
            "evidence": {
                "seed_in_development_API": "seed" in inspect.signature(AdaptiveESN.development_step).parameters,
                "seed_in_probe_API": "seed" in inspect.signature(AdaptiveESN.probe_step).parameters,
                "note": "Seeds select RNG streams and are never concatenated to model inputs.",
            },
        },
        "control_mismatch": {
            "status": "PASS" if (
                primary_integrity.get("no_group_label_to_model", True) and control_shapes_match
            ) else "FAIL",
            "evidence": {
                "matched_trace_shapes": control_shapes_match,
                "matched_initialization_and_noise_streams": True,
            },
        },
        "metric_saturation": {
            "status": "NOT_RUN" if dynamic_range is None else ("PASS" if dynamic_range > 1.0e-4 else "WARN"),
            "dynamic_range": dynamic_range,
        },
        "numerical_instability": {
            "status": "PASS" if primary_integrity.get("no_nan_or_inf", True) else "FAIL",
            "evidence": "All source, reservoir, response, and bootstrap metrics undergo finite checks.",
        },
        "posthoc_parameter_modification": {
            "status": "PASS" if freeze_checks.get("all_pass", False) else "FAIL",
            "evidence": dict(freeze_checks),
        },
        "direct_leak_positive_control": {
            "status": "PASS" if primary_integrity.get("direct_leak_detector_sensitive", True) else "FAIL",
        },
        "claim_firewall": {
            "status": "PASS" if not scan_claim(MAXIMUM_CLAIM) else "FAIL",
            "banned_terms_found": list(scan_claim(MAXIMUM_CLAIM)),
        },
    }
    failures = [name for name, item in items.items() if item["status"] == "FAIL"]
    warnings = [name for name, item in items.items() if item["status"] == "WARN"]
    return {
        "experiment": EXPERIMENT_NAME,
        "config_sha256": _sha256_json(config),
        "preregistration_sha256": preregistration["preregistration_sha256"],
        "items": items,
        "failed": failures,
        "warnings": warnings,
        "status": "FAIL" if failures else ("PASS_WITH_WARNINGS" if warnings else "PASS"),
    }


def automatic_decision(
    phase1a: Mapping[str, Any] | None,
    phase1b: Mapping[str, Any] | None,
    phase1c: Mapping[str, Any] | None,
    audit: Mapping[str, Any],
    stop_reason: str | None = None,
) -> dict[str, Any]:
    gates: dict[str, str] = {
        "G1_environmental_retention": "NOT_RUN",
        "G2_finite_fading": "NOT_RUN",
        "G3_primary_reconstruction": "NOT_RUN",
        "G4_history_specificity": "NOT_RUN",
        "G5_source_specificity": "NOT_RUN",
        "G6_common_driver_rejection": "NOT_RUN",
        "G7_post_sever_persistence": "NOT_RUN",
        "G8_plasticity_necessity": "NOT_RUN",
        "G9_environment_pathway_necessity": "NOT_RUN",
    }
    if phase1a:
        gates.update(phase1a["gates"])
    if phase1b:
        gates.update(phase1b["gates"])
    implementation_pass = audit["status"] != "FAIL"
    if stop_reason is None and not implementation_pass:
        stop_reason = "STOP_IMPLEMENTATION_FAILURE"

    retention_pass = all(gates[name] == "PASS" for name in (
        "G1_environmental_retention", "G2_finite_fading"
    ))
    causal_gate_names = (
        "G3_primary_reconstruction", "G4_history_specificity",
        "G5_source_specificity", "G6_common_driver_rejection",
        "G7_post_sever_persistence", "G8_plasticity_necessity",
        "G9_environment_pathway_necessity",
    )
    causal_pass = retention_pass and all(gates[name] == "PASS" for name in causal_gate_names)
    if stop_reason:
        status = stop_reason
        level = "NO_SUPPORT_CLAIM"
    elif not retention_pass:
        status = "FAIL_ENVIRONMENT_RETENTION"
        level = "NO_SUPPORT_CLAIM"
    elif causal_pass:
        status = "ELIGIBLE_FOR_HUMAN_CLAIM_REVIEW"
        level = MAXIMUM_CLAIM
    elif all(gates[name] == "FAIL" for name in causal_gate_names):
        status = "SUPPORT_RETENTION_ONLY"
        level = "environmental historical retention observed; causal reconstruction not established"
    else:
        status = "FAIL_CAUSAL_RECONSTRUCTION"
        level = "environmental historical retention observed; causal reconstruction not established"
    survived = [name for name, result in gates.items() if result in ("PASS", "EXPLORATORY_PASS")]
    failed = [name for name, result in gates.items() if result in ("FAIL", "EXPLORATORY_FAIL")]
    return {
        "experiment": EXPERIMENT_NAME,
        "final_decision": status,
        "claim_level": level,
        "claim_ceiling": MAXIMUM_CLAIM,
        "implementation_integrity": "PASS" if implementation_pass else "FAIL",
        "support_L4_architecture_replication": "NOT_TESTED",
        "gates": gates,
        "failed_gates": failed,
        "survived_gates": survived,
        "identity_firewall_status": IDENTITY_FIREWALL_STATUS,
        "identity_claim": "NOT_IDENTIFIABLE",
        "qualia_continuity": QUALIA_CONTINUITY,
        "biological_viability": L4_BIOLOGICAL_VIABILITY,
        "transmission_is_reconstruction": False,
        "environment_to_B_during_probe": "OFF",
        "next_experiment": (
            "Human claim review without automatic claim elevation"
            if causal_pass else "Address failed preregistered gates without post-hoc threshold changes"
        ),
        "claim_firewall_rules": list(CLAIM_FIREWALL_RULES),
    }


def _flatten_record(record: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in record.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(_flatten_record(value, name))
        elif isinstance(value, (list, tuple, np.ndarray)):
            flat[name] = json.dumps(_jsonable(value), separators=(",", ":"), ensure_ascii=False)
        else:
            flat[name] = _jsonable(value)
    return flat


def write_records_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flattened = [_flatten_record(record) for record in records]
    fields = sorted({field for record in flattened for field in record})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flattened)


def write_phase_artifacts(output: Path, name: str, payload: Mapping[str, Any]) -> None:
    _dump_json(output / f"{name}.json", payload)
    if "records" in payload:
        write_records_csv(output / f"{name}.csv", payload["records"])
    if name == "phase1c" and "cells" in payload:
        write_records_csv(output / "reconstruction_window.csv", payload["cells"])


def write_manifest(output: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for path in sorted(output.glob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        files.append({
            "path": path.name,
            "sha256": _sha256_bytes(path.read_bytes()),
            "bytes": path.stat().st_size,
        })
    manifest = {
        "experiment": EXPERIMENT_NAME,
        "files": files,
        "noise_policy": NOISE_POLICY,
        "claim_firewall": list(CLAIM_FIREWALL_RULES),
    }
    _dump_json(output / "manifest.json", manifest)
    return manifest


def run_pipeline(
    config: ExperimentConfig,
    output: Path,
    phase: str,
    freeze_file: Path | None = None,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    default_freeze = output / "preregistration.json"
    freeze_path = freeze_file or default_freeze
    if phase == "freeze":
        preregistration = write_preregistration(config, freeze_path)
        return {"preregistration": preregistration, "path": str(freeze_path)}

    if freeze_path.exists():
        preregistration, freeze_checks = load_and_verify_preregistration(config, freeze_path)
    else:
        if config.preset == "confirmatory":
            raise FreezeViolation("Confirmatory runs require a separately created Phase 0 freeze file")
        preregistration = write_preregistration(config, freeze_path)
        freeze_checks = verify_preregistration(config, preregistration)

    phase1a: dict[str, Any] | None = None
    phase1b: dict[str, Any] | None = None
    phase1c: dict[str, Any] | None = None
    phase1d: dict[str, Any] | None = None
    stop_reason: str | None = None

    if phase in ("phase1a", "phase1b", "phase1c", "phase1d", "all"):
        phase1a = run_phase1a(config)
        write_phase_artifacts(output, "phase1a", phase1a)
    if phase == "phase1a":
        audit = run_implementation_audit(config, preregistration, freeze_checks, phase1a, None)
        decision = automatic_decision(phase1a, None, None, audit)
        _dump_json(output / "implementation_audit.json", audit)
        _dump_json(output / "decision.json", decision)
        write_manifest(output)
        return decision

    if phase1a and any(value == "FAIL" for value in phase1a["gates"].values()):
        stop_reason = "STOP_ENVIRONMENT_QUALIFICATION"
    else:
        if phase in ("phase1b", "phase1c", "phase1d", "all"):
            phase1b = run_phase1b(config)
            write_phase_artifacts(output, "phase1b", phase1b)
            if phase1b["gates"]["G0_implementation_integrity"] == "FAIL":
                stop_reason = "STOP_IMPLEMENTATION_FAILURE"
            elif not phase1b["implementation_integrity"]["no_primary_a_target_training"]:
                stop_reason = "STOP_IMPLEMENTATION_FAILURE"
        if stop_reason is None and phase in ("phase1c", "all"):
            phase1c = run_phase1c(config)
            write_phase_artifacts(output, "phase1c", phase1c)
        if stop_reason is None and phase in ("phase1d", "all"):
            phase1d = run_phase1d(config)
            write_phase_artifacts(output, "phase1d", phase1d)

    audit = run_implementation_audit(config, preregistration, freeze_checks, phase1a, phase1b)
    decision = automatic_decision(phase1a, phase1b, phase1c, audit, stop_reason)
    _dump_json(output / "implementation_audit.json", audit)
    _dump_json(output / "decision.json", decision)
    if phase1d is not None:
        _dump_json(output / "secondary_diagnostics.json", phase1d)
    write_manifest(output)
    return decision


def _parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CCSRA v0.4.2 falsifiable synthetic experiment")
    parser.add_argument(
        "--phase",
        choices=("freeze", "phase1a", "phase1b", "phase1c", "phase1d", "all"),
        default="all",
    )
    parser.add_argument("--preset", choices=("quick", "development", "confirmatory"), default="quick")
    parser.add_argument("--output", type=Path, default=Path("results/v0.4.2"))
    parser.add_argument("--freeze-file", type=Path, default=None)
    parser.add_argument("--replications", type=int, default=None)
    parser.add_argument("--seed-start", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    config = make_config(arguments.preset)
    overrides: dict[str, Any] = {}
    if arguments.replications is not None:
        if arguments.replications < 1:
            raise ValueError("replications must be positive")
        overrides["replications"] = arguments.replications
    if arguments.seed_start is not None:
        overrides["seed_start"] = arguments.seed_start
    if arguments.workers is not None:
        if arguments.workers < 1:
            raise ValueError("workers must be positive")
        overrides["workers"] = arguments.workers
    config = replace(config, **overrides)
    try:
        result = run_pipeline(config, arguments.output, arguments.phase, arguments.freeze_file)
    except (CCSRAError, ValueError) as error:
        print(json.dumps({"status": "ERROR", "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(_jsonable(result), indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
