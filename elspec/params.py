"""
Definitions of the parameters that can be set in the GUI. Global parameters
apply to every ion; per-ion parameters belong to each ion separately.
"""
from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class ParamSpec:
    name: str  # Attribute name (also the session file key)
    label: str  # GUI label
    default: float
    minimum: float
    maximum: float
    step: float
    decimals: int | None  # None for integer parameters
    tooltip: str

    @property
    def is_int(self):
        return self.decimals is None


GLOBAL_PARAMS = [
    ParamSpec("Teff", "Teff [K]", 10000.0, 1000.0, 200000.0, 500.0, 0,
              "Effective temperature"),
    ParamSpec("rv", "RV [km/s]", 0.0, -5000.0, 5000.0, 5.0, 1,
              "Radial velocity"),
    ParamSpec("res", "Resolution [Å]", 2.0, 0.01, 100.0, 0.5, 2,
              "Instrumental resolution (Gaussian FWHM) of the models"),
    ParamSpec("dx", "Grid step [km/s]", 5.0, 0.1, 100.0, 1.0, 1,
              "Maximum log-wavelength step of the model grid (reduced "
              "automatically if lines would be undersampled)"),
    ParamSpec("scale", "Scale", 1.0, 0.01, 100.0, 0.05, 2,
              "Rescale models by this factor"),
]

ION_PARAMS = [
    ParamSpec("wl", "Lorentz FWHM [Å]", 0.5, 0.01, 100.0, 0.1, 2,
              "Lorentzian FWHM at 5000 Å (scales with λ²)"),
    ParamSpec("N", "N lines", 500, 1, 100000, 100, None,
              "Number of strongest lines used"),
]

# log10 abundance (arbitrary units), set with the slider
LOGA = ParamSpec("logA", "log₁₀(A)", 0.0, -5.0, 10.0, 0.05, 2,
                 "log10 abundance (arbitrary units)")

ION_DEFAULTS = {spec.name: spec.default for spec in [LOGA] + ION_PARAMS}

# Wavelength conventions: (GUI label, value)
WAVE_OPTIONS = [("Air", "air"), ("Vacuum", "vac")]

_GLOBAL_DEFAULTS = {spec.name: spec.default for spec in GLOBAL_PARAMS}


@dataclass(frozen=True)
class GlobalParams:
    """
    Values of the global parameters (GLOBAL_PARAMS, plus the wavelength
    convention)
    """
    Teff: float = _GLOBAL_DEFAULTS["Teff"]
    rv: float = _GLOBAL_DEFAULTS["rv"]
    res: float = _GLOBAL_DEFAULTS["res"]
    dx: float = _GLOBAL_DEFAULTS["dx"]
    scale: float = _GLOBAL_DEFAULTS["scale"]  # Display only: not used by models
    wave: str = WAVE_OPTIONS[0][1]

    @classmethod
    def from_dict(cls, d):
        """
        From a dict (e.g. a session file), with defaults for anything missing
        """
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_dict(self):
        return asdict(self)


assert set(_GLOBAL_DEFAULTS) | {"wave"} == {f.name for f in fields(GlobalParams)}
