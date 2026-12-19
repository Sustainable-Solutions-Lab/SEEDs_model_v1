"""Annual carbon responses to dated land-transition cohorts (standard library only).

``carbon`` is a signed committed carbon change: positive releases carbon and
negative removes carbon. Its unit is chosen by the caller and is unchanged here.
Response curves describe the cumulative fraction realized after a transition;
they are never rescaled to the reporting endpoint. Each annual flux covers one
calendar year. ``start_of_year`` places that year's input at its beginning;
``uniform_within_year`` spreads that input uniformly over that year.

No historical pools, response parameters, land transitions, or future activity
paths are inferred. Events must fall within the explicit simulation period.
The caller remains responsible for scientific calibration and accounting scope.
"""

from bisect import bisect_right
from dataclasses import dataclass
import math
from typing import Iterable, Mapping


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, not bool")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _integer(value, name):
    number = _finite(value, name)
    if number != int(number):
        raise ValueError(f"{name} must be an integer")
    return int(number)


def _positive(value, name):
    number = _finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _exp_integral_from_zero(width, tau):
    """Integral of 1-exp(-age/tau), stable for a short interval."""
    z = width / tau
    if z < 1e-4:
        # z + expm1(-z) = z**2/2 - z**3/6 + ...
        term = z * z / 2
        total = term
        for n in range(3, 12):
            term *= -z / n
            total += term
        return tau * total
    return width + tau * math.expm1(-z)


def _adaptive_simpson(func, left, right, tolerance=1e-11, max_depth=24):
    """Bounded adaptive quadrature; failure to converge is explicit."""
    if left == right:
        return 0.0
    mid = (left + right) / 2
    fa, fm, fb = func(left), func(mid), func(right)
    whole = (right - left) * (fa + 4 * fm + fb) / 6

    def refine(a, b, f_a, f_m, f_b, estimate, tol, depth):
        m = (a + b) / 2
        lm, rm = (a + m) / 2, (m + b) / 2
        f_lm, f_rm = func(lm), func(rm)
        lower = (m - a) * (f_a + 4 * f_lm + f_m) / 6
        upper = (b - m) * (f_m + 4 * f_rm + f_b) / 6
        correction = lower + upper - estimate
        if abs(correction) <= 15 * tol:
            return lower + upper + correction / 15
        if depth == 0:
            raise ArithmeticError("Chapman-Richards quadrature did not converge")
        return refine(a, m, f_a, f_lm, f_m, lower, tol / 2, depth - 1) + refine(
            m, b, f_m, f_rm, f_b, upper, tol / 2, depth - 1
        )

    return refine(left, right, fa, fm, fb, whole, tolerance, max_depth)


@dataclass(frozen=True)
class ResponseSpec:
    """Immutable cumulative response specification; all ages are in years.

    Kinds: ``exponential`` requires tau; ``finite_linear`` requires duration;
    ``tabulated`` requires ages/fractions starting at (0, 0); and
    ``chapman_richards`` requires k, b and power. The latter normalizes the
    increment from its age-zero stock, with asymptotic fraction one. At b=0
    the normalized continuous limit is the exponential response with rate k.

    Tabulated curves are piecewise linear. Beyond their final age they raise
    an error unless terminal_fraction explicitly equals the final fraction;
    that option declares a constant plateau, possibly less than one. It does
    not invent an unobserved continuation toward full recovery.
    """

    kind: str
    tau: float | None = None
    duration: float | None = None
    ages: tuple = ()
    fractions: tuple = ()
    terminal_fraction: float | None = None
    k: float | None = None
    b: float | None = None
    power: float | None = None

    def __post_init__(self):
        kinds = {"exponential", "finite_linear", "tabulated", "chapman_richards"}
        if self.kind not in kinds:
            raise ValueError(f"Unknown response kind: {self.kind!r}")
        allowed = {
            "exponential": {"tau"},
            "finite_linear": {"duration"},
            "tabulated": {"ages", "fractions", "terminal_fraction"},
            "chapman_richards": {"k", "b", "power"},
        }[self.kind]
        for field in ("tau", "duration", "terminal_fraction", "k", "b", "power"):
            if field not in allowed and getattr(self, field) is not None:
                raise ValueError(f"{field} is not used by {self.kind}")
        if self.kind != "tabulated" and (self.ages or self.fractions):
            raise ValueError("ages/fractions are only valid for tabulated responses")
        if self.kind == "exponential":
            object.__setattr__(self, "tau", _positive(self.tau, "tau"))
        elif self.kind == "finite_linear":
            object.__setattr__(self, "duration", _positive(self.duration, "duration"))
        elif self.kind == "chapman_richards":
            object.__setattr__(self, "k", _positive(self.k, "k"))
            object.__setattr__(self, "power", _positive(self.power, "power"))
            b = _finite(self.b, "b")
            if not 0 <= b <= 1:
                raise ValueError("b must be between zero and one")
            object.__setattr__(self, "b", b)
        else:
            ages = tuple(_finite(x, "tabulated age") for x in self.ages)
            fractions = tuple(_finite(x, "tabulated fraction") for x in self.fractions)
            if len(ages) < 2 or len(ages) != len(fractions):
                raise ValueError("tabulated ages/fractions need equal length >= 2")
            if ages[0] != 0 or fractions[0] != 0:
                raise ValueError("tabulated response must start at age=0, fraction=0")
            if any(y <= x for x, y in zip(ages, ages[1:])):
                raise ValueError("tabulated ages must increase strictly")
            if any(not 0 <= x <= 1 for x in fractions):
                raise ValueError("tabulated fractions must lie in [0, 1]")
            if any(y < x for x, y in zip(fractions, fractions[1:])):
                raise ValueError("tabulated fractions must be nondecreasing")
            object.__setattr__(self, "ages", ages)
            object.__setattr__(self, "fractions", fractions)
            if self.terminal_fraction is not None:
                terminal = _finite(self.terminal_fraction, "terminal_fraction")
                if not 0 <= terminal <= 1 or terminal != fractions[-1]:
                    raise ValueError("terminal_fraction must equal the final tabulated fraction")
                object.__setattr__(self, "terminal_fraction", terminal)

    def response_fraction(self, age):
        """Cumulative realized fraction at age; nonpositive ages return zero."""
        age = _finite(age, "age")
        if age <= 0:
            return 0.0
        if self.kind == "exponential":
            return -math.expm1(-age / self.tau)
        if self.kind == "finite_linear":
            return min(age / self.duration, 1.0)
        if self.kind == "tabulated":
            if age > self.ages[-1]:
                if self.terminal_fraction is None:
                    raise ValueError(f"age {age} exceeds tabulated support {self.ages[-1]}")
                return self.terminal_fraction
            if age == self.ages[-1]:
                return self.fractions[-1]
            i = bisect_right(self.ages, age) - 1
            share = (age - self.ages[i]) / (self.ages[i + 1] - self.ages[i])
            return self.fractions[i] + share * (self.fractions[i + 1] - self.fractions[i])
        # Normalized Chapman-Richards increment, evaluated without subtracting
        # nearly equal powered stocks at young ages.
        growth = -math.expm1(-self.k * age)
        if self.b == 0:
            return growth
        if self.b == 1:
            return growth ** self.power
        log_initial = math.log1p(-self.b)
        log_increment = math.log1p(self.b * growth / (1 - self.b))
        log_current = math.log1p(-self.b * math.exp(-self.k * age))
        numerator = math.exp(self.power * log_current) * (-math.expm1(-self.power * log_increment))
        denominator = -math.expm1(self.power * log_initial)
        return min(1.0, max(0.0, numerator / denominator))

    def integrated_fraction(self, left, right):
        """Integral of the cumulative response; exact except Chapman-Richards."""
        left, right = _finite(left, "left age"), _finite(right, "right age")
        if right < left:
            raise ValueError("right age must be >= left age")
        left, right = max(0.0, left), max(0.0, right)
        width = right - left
        if width == 0:
            return 0.0
        if self.kind == "exponential":
            return width * self.response_fraction(left) + math.exp(-left / self.tau) * _exp_integral_from_zero(width, self.tau)
        if self.kind == "finite_linear":
            stop = min(right, self.duration)
            linear = (stop - left) * (stop + left) / (2 * self.duration) if left < stop else 0.0
            return linear + max(0.0, right - max(left, self.duration))
        if self.kind == "tabulated":
            self.response_fraction(right)  # Enforce support even for integration.
            knots = [left] + [a for a in self.ages if left < a < right] + [right]
            return math.fsum((b - a) * (self.response_fraction(a) + self.response_fraction(b)) / 2 for a, b in zip(knots, knots[1:]))
        if self.b == 1 and self.power < 1 and left == 0:
            # F(age) ~ age**power has an endpoint derivative singularity.
            # This variable change makes the transformed integrand ~ u**4.
            exponent = 5 / (self.power + 1)
            def transformed(u):
                if u == 0:
                    return 0.0
                return self.response_fraction(right * u ** exponent) * right * exponent * u ** (exponent - 1)
            return _adaptive_simpson(transformed, 0, 1)
        return _adaptive_simpson(self.response_fraction, left, right)

    def annual_weight(self, cohort_age, timing):
        """Fraction realized in year cohort_age (zero is the event's year)."""
        age = _integer(cohort_age, "cohort_age")
        if timing not in {"start_of_year", "uniform_within_year"}:
            raise ValueError(f"Unknown input timing: {timing!r}")
        if age < 0:
            return 0.0
        if self.kind == "exponential":
            a = -math.expm1(-1 / self.tau)
            if timing == "start_of_year":
                return math.exp(-age / self.tau) * a
            if age == 0:
                return _exp_integral_from_zero(1.0, self.tau)
            return self.tau * math.exp(-(age - 1) / self.tau) * a * a
        if timing == "start_of_year":
            weight = self.response_fraction(age + 1) - self.response_fraction(age)
        else:
            weight = self.integrated_fraction(age, age + 1) - self.integrated_fraction(age - 1, age)
        if weight < -1e-9 or weight > 1 + 1e-9:
            raise ArithmeticError(f"Invalid annual response weight: {weight}")
        return min(1.0, max(0.0, weight))


def simulate_cohorts(events: Iterable[Mapping], specs_by_channel: Mapping[str, ResponseSpec], *, start_year, end_year, timing):
    """Simulate annual signed fluxes and balances, with no endpoint rescaling.

    Each event has ``country``, ``channel``, integer ``year`` and finite
    ``carbon``. Every event year must fall within [start_year, end_year].
    Each channel must have an explicit ResponseSpec. Events sharing a country,
    channel and year are summed without advancing time twice. Annual records
    include every simulation year for every country/channel appearing in the
    events, including zero-input and zero-flux years.

    Returns {"annual": records, "balances": records}. Annual record fields are
    country, channel, year, flux, committed, cumulative, remaining. Committed
    is signed carbon introduced through that year; remaining = committed -
    cumulative. Final balances omit year/flux. No unit conversion is applied.
    """
    start_year, end_year = _integer(start_year, "start_year"), _integer(end_year, "end_year")
    if end_year < start_year:
        raise ValueError("end_year must be >= start_year")
    if timing not in {"start_of_year", "uniform_within_year"}:
        raise ValueError(f"Unknown input timing: {timing!r}")
    groups = {}
    for event in events:
        country, channel = event["country"], event["channel"]
        if not isinstance(country, str) or not country.strip() or not isinstance(channel, str) or not channel.strip():
            raise ValueError("country/channel must be nonempty strings")
        if channel not in specs_by_channel or not isinstance(specs_by_channel[channel], ResponseSpec):
            raise ValueError(f"Missing ResponseSpec for channel {channel!r}")
        year = _integer(event["year"], "event year")
        if not start_year <= year <= end_year:
            raise ValueError(f"event year {year} is outside simulation period")
        carbon = _finite(event["carbon"], "event carbon")
        groups.setdefault((country, channel, year), []).append(carbon)
    cohorts = {}
    for (country, channel, year), values in sorted(groups.items()):
        amount = math.fsum(sorted(values))
        if not math.isfinite(amount):
            raise ValueError("aggregated carbon must be finite")
        cohorts.setdefault((country, channel), []).append((year, amount))
    annual, balances = [], []
    weights = {}
    for (country, channel), country_cohorts in sorted(cohorts.items()):
        fluxes = []
        spec = specs_by_channel[channel]
        for year in range(start_year, end_year + 1):
            contributions = []
            committed_values = []
            for event_year, carbon in country_cohorts:
                if event_year > year:
                    continue
                age = year - event_year
                key = (channel, age)
                if key not in weights:
                    weights[key] = spec.annual_weight(age, timing)
                contributions.append(carbon * weights[key])
                committed_values.append(carbon)
            flux = math.fsum(contributions)
            fluxes.append(flux)
            committed = math.fsum(committed_values)
            cumulative = math.fsum(fluxes)
            remaining = committed - cumulative
            annual.append({"country": country, "channel": channel, "year": year,
                           "flux": flux, "committed": committed,
                           "cumulative": cumulative, "remaining": remaining})
        balances.append({"country": country, "channel": channel,
                         "committed": committed, "cumulative": cumulative,
                         "remaining": remaining})
    return {"annual": annual, "balances": balances}
