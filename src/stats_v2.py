"""Thực hiện kiểm định, ước lượng theo cụm và bootstrap cho các chỉ số sửa lỗi OCR."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

_CF_EPS = 1e-15
_CF_TINY = 1e-300
_CF_MAX_ITER = 10_000


# Phân phối


def normal_ppf(p: float) -> float:
    """Phân vị của phân phối chuẩn tắc, 0 < p < 1."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p phải nằm trong (0, 1), nhận {p}")
    return NormalDist().inv_cdf(p)


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    # Phân số liên tục của I_x(a, b), thuật toán Lentz cải tiến (Numerical Recipes, betacf).
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) >= _CF_TINY else _CF_TINY)
    h = d
    for m in range(1, _CF_MAX_ITER + 1):
        m2 = 2 * m
        for aa in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) >= _CF_TINY else _CF_TINY)
            c = 1.0 + aa / c
            c = c if abs(c) >= _CF_TINY else _CF_TINY
            step = d * c
            h *= step
        if abs(step - 1.0) < _CF_EPS:
            return h
    raise ArithmeticError(f"betainc không hội tụ với a={a}, b={b}, x={x}")


def betainc(a: float, b: float, x: float) -> float:
    """Hàm beta không đầy đủ chuẩn hoá I_x(a, b), tức CDF của Beta(a, b) tại x."""
    if a <= 0 or b <= 0:
        raise ValueError(f"a, b phải dương, nhận a={a}, b={b}")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    """Phân vị của Beta(a, b): x sao cho I_x(a, b) = q, tìm bằng chia đôi tới độ phân giải float."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q phải nằm trong [0, 1], nhận {q}")
    if a <= 0 or b <= 0:
        raise ValueError(f"a, b phải dương, nhận a={a}, b={b}")
    if q == 0.0:
        return 0.0
    if q == 1.0:
        return 1.0

    # Với q > 0.5 so sánh trên đuôi phải để không mất độ chính xác khi 1 − q rất nhỏ.
    if q <= 0.5:
        def below(x: float) -> bool:
            return betainc(a, b, x) < q
    else:
        def below(x: float) -> bool:
            return betainc(b, a, 1.0 - x) > 1.0 - q

    lo, hi = 0.0, 1.0
    for _ in range(1100):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if below(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def t_cdf(t: float, df: float) -> float:
    """CDF của phân phối Student t với df bậc tự do."""
    if df <= 0:
        raise ValueError(f"df phải dương, nhận {df}")
    if math.isinf(df):
        return NormalDist().cdf(t)
    tail = 0.5 * betainc(0.5 * df, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def t_ppf(q: float, df: float) -> float:
    """Phân vị của phân phối Student t, 0 < q < 1; df = inf cho phân vị chuẩn."""
    if not 0.0 < q < 1.0:
        raise ValueError(f"q phải nằm trong (0, 1), nhận {q}")
    if df <= 0:
        raise ValueError(f"df phải dương, nhận {df}")
    if math.isinf(df):
        return normal_ppf(q)
    if q == 0.5:
        return 0.0
    tail = min(q, 1.0 - q)
    x = beta_ppf(2.0 * tail, 0.5 * df, 0.5)
    value = math.sqrt(df * (1.0 - x) / x)
    return value if q > 0.5 else -value


# Gộp theo cụm


def _as_1d(name: str, values: ArrayLike) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} phải là mảng 1 chiều, nhận shape {array.shape}")
    return array


def _check_lengths(**arrays: np.ndarray | Sequence) -> int:
    sizes = {name: len(values) for name, values in arrays.items()}
    if len(set(sizes.values())) > 1:
        raise ValueError(f"Độ dài không khớp: {sizes}")
    n = next(iter(sizes.values()))
    if n == 0:
        raise ValueError("Cần ít nhất một phần tử")
    return n


def _cluster_index(clusters: Sequence) -> tuple[np.ndarray, int]:
    _, inverse = np.unique(np.asarray(clusters), return_inverse=True)
    inverse = inverse.reshape(-1)
    return inverse, int(inverse.max()) + 1


def cluster_totals(values: ArrayLike, clusters: Sequence) -> np.ndarray:
    """Tổng values theo từng cụm, xếp theo mã cụm tăng dần."""
    array = _as_1d("values", values)
    _check_lengths(values=array, clusters=clusters)
    index, n_clusters = _cluster_index(clusters)
    return np.bincount(index, weights=array, minlength=n_clusters)


def paired_cluster_totals(
    errors_a: ArrayLike, errors_b: ArrayLike, lengths: ArrayLike, clusters: Sequence
) -> tuple[np.ndarray, np.ndarray]:
    """(Δ_g, L_g) theo cụm từ lỗi từng dòng của A, B và độ dài target; đầu vào của các kiểm định."""
    a = _as_1d("errors_a", errors_a)
    b = _as_1d("errors_b", errors_b)
    length = _as_1d("lengths", lengths)
    _check_lengths(errors_a=a, errors_b=b, lengths=length, clusters=clusters)
    return cluster_totals(a - b, clusters), cluster_totals(length, clusters)


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ValueError(f"level phải nằm trong (0, 1), nhận {level}")


def _check_totals(delta: ArrayLike, lengths: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    d = _as_1d("delta", delta)
    length = _as_1d("lengths", lengths)
    _check_lengths(delta=d, lengths=length)
    # NaN làm mọi phép so sánh trong phân phối hoán vị sai, p rơi về 0 mà không báo lỗi.
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(length))):
        raise ValueError("delta và lengths phải hữu hạn")
    if np.any(length < 0):
        raise ValueError("lengths không được âm")
    if length.sum() <= 0:
        raise ValueError("Tổng độ dài phải dương")
    return d, length


# Kiểm định hoán vị dấu theo cụm


@dataclass(frozen=True)
class SignFlipResult:
    statistic: float
    p_two_sided: float
    p_less: float
    p_greater: float
    n_clusters: int
    min_p: float
    exact: bool
    n_draws: int


def _sign_flip_null(d: np.ndarray, exact: bool, draws: int, seed: int) -> np.ndarray:
    if exact:
        # Tổng của mọi 2^G vector dấu, dựng bằng cách nhân đôi: bộ nhớ O(2^G) thay vì O(G·2^G).
        sums = np.zeros(1)
        for value in d:
            sums = np.concatenate((sums + value, sums - value))
        return sums
    rng = np.random.default_rng(seed)
    null = np.empty(draws)
    chunk = 10_000
    for start in range(0, draws, chunk):
        size = min(chunk, draws - start)
        signs = rng.choice((-1.0, 1.0), size=(size, d.size))
        null[start : start + size] = signs @ d
    return null


def sign_flip_test(
    delta: ArrayLike,
    lengths: ArrayLike,
    *,
    max_exact_clusters: int = 20,
    draws: int = 100_000,
    seed: int = 0,
) -> SignFlipResult:
    """Kiểm định hoán vị dấu ghép cặp theo cụm, liệt kê đủ tổ hợp hoặc lấy mẫu khi vượt giới hạn."""
    d, length = _check_totals(delta, lengths)
    n_clusters = d.size
    exact = n_clusters <= max_exact_clusters
    if not exact and draws < 1:
        raise ValueError("draws phải >= 1")
    null = _sign_flip_null(d, exact, draws, seed)
    observed = float(d.sum())
    tol = 1e-10 * max(1.0, float(np.abs(d).sum()))
    # Liệt kê đủ đã chứa vector dấu quan sát; rút ngẫu nhiên thì cộng nó vào cả tử và mẫu.
    n_draws, offset = (null.size, 0) if exact else (draws, 1)
    min_p = 2.0 ** (1 - n_clusters) if exact else max(2.0 ** (1 - n_clusters), 1 / (draws + 1))

    def p_value(mask: np.ndarray) -> float:
        return (int(np.count_nonzero(mask)) + offset) / (n_draws + offset)

    return SignFlipResult(
        statistic=observed / float(length.sum()),
        p_two_sided=p_value(np.abs(null) >= abs(observed) - tol),
        p_less=p_value(null <= observed + tol),
        p_greater=p_value(null >= observed - tol),
        n_clusters=n_clusters,
        min_p=min_p,
        exact=exact,
        n_draws=n_draws,
    )


# SE cụm CR1 và khoảng tin cậy


@dataclass(frozen=True)
class ClusterInterval:
    estimate: float
    se: float
    low: float
    high: float
    df: int
    level: float


def cr1_ratio_se(delta: ArrayLike, lengths: ArrayLike) -> tuple[float, float]:
    """Ước lượng ΔCER và sai số chuẩn cụm CR1 của tỷ số."""
    d, length = _check_totals(delta, lengths)
    n_clusters = d.size
    if n_clusters < 2:
        raise ValueError("Cần ít nhất 2 cụm")
    total = float(length.sum())
    estimate = float(d.sum()) / total
    residuals = d - estimate * length
    se = math.sqrt(n_clusters / (n_clusters - 1) * float(residuals @ residuals)) / total
    return estimate, se


def cr1_interval(delta: ArrayLike, lengths: ArrayLike, *, level: float = 0.95) -> ClusterInterval:
    """Khoảng tin cậy hai phía ΔCER ± t_{(1+level)/2, G−1} · SE_CR1."""
    _check_level(level)
    d, length = _check_totals(delta, lengths)
    estimate, se = cr1_ratio_se(d, length)
    df = d.size - 1
    half = t_ppf(0.5 + level / 2, df) * se
    return ClusterInterval(estimate, se, estimate - half, estimate + half, df, level)


# Không kém hơn và vượt trội


@dataclass(frozen=True)
class MarginTest:
    estimate: float
    margin: float
    se: float
    bound: float
    p_value: float
    reject_cr1: bool
    reject_sign_flip: bool


def non_inferiority_test(
    delta: ArrayLike,
    lengths: ArrayLike,
    margin: float,
    *,
    alpha: float = 0.05,
    max_exact_clusters: int = 20,
    draws: int = 100_000,
    seed: int = 0,
) -> MarginTest:
    """Kiểm định không kém hơn bằng cận CR1 và hoán vị dấu một phía."""
    _check_level(1.0 - alpha)
    d, length = _check_totals(delta, lengths)
    estimate, se = cr1_ratio_se(d, length)
    bound = estimate + t_ppf(1.0 - alpha, d.size - 1) * se
    flip = sign_flip_test(
        d - margin * length,
        length,
        max_exact_clusters=max_exact_clusters,
        draws=draws,
        seed=seed,
    )
    return MarginTest(
        estimate=estimate,
        margin=margin,
        se=se,
        bound=bound,
        p_value=flip.p_less,
        reject_cr1=bound < margin,
        reject_sign_flip=flip.p_less <= alpha,
    )


def superiority_test(
    delta: ArrayLike,
    lengths: ArrayLike,
    *,
    alpha: float = 0.05,
    max_exact_clusters: int = 20,
    draws: int = 100_000,
    seed: int = 0,
) -> MarginTest:
    """Kiểm định vượt trội hai phía, chỉ bác bỏ theo hướng hệ thống A ít lỗi hơn B."""
    d, length = _check_totals(delta, lengths)
    interval = cr1_interval(d, length, level=1.0 - alpha)
    flip = sign_flip_test(
        d, length, max_exact_clusters=max_exact_clusters, draws=draws, seed=seed
    )
    return MarginTest(
        estimate=interval.estimate,
        margin=0.0,
        se=interval.se,
        bound=interval.high,
        p_value=flip.p_two_sided,
        reject_cr1=interval.high < 0.0,
        reject_sign_flip=flip.p_two_sided <= alpha and interval.estimate < 0.0,
    )


# Nhiều so sánh


def _check_p_values(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1:
        raise ValueError("p_values phải là dãy 1 chiều")
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError(f"p-value phải nằm trong [0, 1], nhận {p_values}")
    return p


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """p hiệu chỉnh Holm (1979) theo đúng thứ tự đầu vào; bác bỏ H_j khi p_adj_j ≤ alpha."""
    p = _check_p_values(p_values)
    m = p.size
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted.tolist()


def bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """p hiệu chỉnh Bonferroni min(1, m · p), chỉ để đối chiếu với Holm."""
    p = _check_p_values(p_values)
    return np.minimum(1.0, p.size * p).tolist()


# Tỷ lệ


def _check_count(successes: int, n: int) -> None:
    if n < 0 or not 0 <= successes <= n:
        raise ValueError(f"Cần 0 <= successes <= n, nhận successes={successes}, n={n}")


def wilson_interval(successes: int, n: int, *, level: float = 0.95) -> tuple[float, float]:
    """Khoảng Wilson hai phía (Brown, Cai & DasGupta 2001); (NaN, NaN) nếu n = 0."""
    _check_count(successes, n)
    _check_level(level)
    if n == 0:
        return math.nan, math.nan
    z = normal_ppf(0.5 + level / 2)
    z2 = z * z
    rate = successes / n
    denom = 1.0 + z2 / n
    center = (rate + z2 / (2 * n)) / denom
    half = z * math.sqrt(rate * (1.0 - rate) / n + z2 / (4 * n * n)) / denom
    low = 0.0 if successes == 0 else max(0.0, center - half)
    high = 1.0 if successes == n else min(1.0, center + half)
    return low, high


def clopper_pearson_interval(
    successes: int, n: int, *, level: float = 0.95
) -> tuple[float, float]:
    """Khoảng chính xác Clopper-Pearson hai phía qua phân vị beta; (NaN, NaN) nếu n = 0."""
    _check_count(successes, n)
    _check_level(level)
    if n == 0:
        return math.nan, math.nan
    alpha = 1.0 - level
    low = 0.0 if successes == 0 else beta_ppf(alpha / 2, successes, n - successes + 1)
    high = 1.0 if successes == n else beta_ppf(1 - alpha / 2, successes + 1, n - successes)
    return low, high


def clopper_pearson_upper(successes: int, n: int, *, level: float = 0.95) -> float:
    """Cận trên một phía Clopper-Pearson mức level; NaN nếu n = 0."""
    _check_count(successes, n)
    _check_level(level)
    if n == 0:
        return math.nan
    if successes == n:
        return 1.0
    return beta_ppf(level, successes + 1, n - successes)


def rule_of_three(n: int) -> float:
    """Cận trên xấp xỉ 95% một phía 3/n cho tỷ lệ khi quan sát 0 trên n."""
    if n <= 0:
        raise ValueError(f"n phải dương, nhận {n}")
    return 3.0 / n


def binomial_p_less(successes: int, n: int, p0: float) -> float:
    """Tính xác suất nhị thức chính xác một phía cho giả thuyết tỷ lệ nhỏ hơn p0."""
    _check_count(successes, n)
    if not 0.0 <= p0 <= 1.0:
        raise ValueError(f"p0 phải nằm trong [0, 1], nhận {p0}")
    if successes == n:
        return 1.0
    return betainc(n - successes, successes + 1, 1.0 - p0)


# Nhiều seed


@dataclass(frozen=True)
class SeedConsistency:
    per_seed: tuple[float, ...]
    mean: float
    sd: float
    consistent: bool


def _as_seed_matrix(name: str, values: ArrayLike) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} phải có shape (số seed, số dòng), nhận {array.shape}")
    return array


def seed_mean_errors(errors_by_seed: ArrayLike) -> np.ndarray:
    """Lỗi trung bình theo seed của từng dòng; errors_by_seed có shape (số seed, số dòng)."""
    return _as_seed_matrix("errors_by_seed", errors_by_seed).mean(axis=0)


def seed_consistency(
    errors_by_seed: ArrayLike, comparator: ArrayLike, lengths: ArrayLike
) -> SeedConsistency:
    """Tính ΔCER từng seed so với đối chứng và kiểm tra tính nhất quán dấu."""
    errors = _as_seed_matrix("errors_by_seed", errors_by_seed)
    other = _as_seed_matrix("comparator", comparator)
    length = _as_1d("lengths", lengths)
    if other.shape[0] not in (1, errors.shape[0]) or other.shape[1] != errors.shape[1]:
        raise ValueError(f"comparator shape {other.shape} không khớp {errors.shape}")
    _check_lengths(errors=errors[0], lengths=length)
    total = float(length.sum())
    if total <= 0:
        raise ValueError("Tổng độ dài phải dương")
    per_seed = (errors - other).sum(axis=1) / total
    mean = float(per_seed.mean())
    sd = float(per_seed.std(ddof=1)) if per_seed.size > 1 else math.nan
    consistent = mean != 0.0 and bool(np.all(np.sign(per_seed) == np.sign(mean)))
    return SeedConsistency(tuple(float(v) for v in per_seed), mean, sd, consistent)


# Bootstrap và hoán vị cho chỉ số không cộng được


@dataclass(frozen=True)
class BootstrapInterval:
    estimate: float
    low: float
    high: float
    draws: int
    level: float


def _percentile_interval(
    estimate: float, values: np.ndarray, level: float
) -> BootstrapInterval:
    low, high = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return BootstrapInterval(float(estimate), float(low), float(high), values.size, level)


def _cluster_groups(clusters: Sequence) -> list[np.ndarray]:
    index, n_clusters = _cluster_index(clusters)
    order = np.argsort(index, kind="stable")
    bounds = np.cumsum(np.bincount(index, minlength=n_clusters))[:-1]
    return np.split(order, bounds)


def _resample(rng: np.random.Generator, n: int, groups: list[np.ndarray] | None) -> np.ndarray:
    if groups is None:
        return rng.integers(0, n, size=n)
    chosen = rng.integers(0, len(groups), size=len(groups))
    return np.concatenate([groups[g] for g in chosen])


def paired_bootstrap(
    metric: Callable[[np.ndarray], float],
    n: int,
    *,
    draws: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> BootstrapInterval:
    """Bootstrap ghép cặp theo dòng để lấy khoảng phân vị của hiệu chỉ số."""
    if n < 1 or draws < 1:
        raise ValueError("n và draws phải >= 1")
    _check_level(level)
    rng = np.random.default_rng(seed)
    values = np.array([metric(_resample(rng, n, None)) for _ in range(draws)], dtype=float)
    return _percentile_interval(metric(np.arange(n)), values, level)


def cluster_bootstrap(
    metric: Callable[[np.ndarray], float],
    clusters: Sequence,
    *,
    draws: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> BootstrapInterval:
    """Như paired_bootstrap nhưng rút lại nguyên cụm (có lặp); chỉ mang tính mô tả khi G nhỏ."""
    if len(clusters) == 0 or draws < 1:
        raise ValueError("clusters không được rỗng và draws phải >= 1")
    _check_level(level)
    groups = _cluster_groups(clusters)
    rng = np.random.default_rng(seed)
    values = np.array(
        [metric(_resample(rng, len(clusters), groups)) for _ in range(draws)], dtype=float
    )
    return _percentile_interval(metric(np.arange(len(clusters))), values, level)


def two_level_bootstrap(
    errors_a: ArrayLike,
    errors_b: ArrayLike,
    lengths: ArrayLike,
    *,
    clusters: Sequence | None = None,
    paired_seeds: bool = True,
    draws: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> BootstrapInterval:
    """Bootstrap hai tầng theo seed và dòng cho hiệu CER của hai hệ thống."""
    a = _as_seed_matrix("errors_a", errors_a)
    b = _as_seed_matrix("errors_b", errors_b)
    length = _as_1d("lengths", lengths)
    n = _check_lengths(errors_a=a[0], errors_b=b[0], lengths=length)
    if length.sum() <= 0:
        raise ValueError("Tổng độ dài phải dương")
    pair =paired_seeds and a.shape[0] == b.shape[0]
    if paired_seeds and not pair and min(a.shape[0], b.shape[0]) > 1:
        raise ValueError("paired_seeds cần cùng số seed ở A và B")
    if clusters is not None:
        _check_lengths(lengths=length, clusters=clusters)
    if draws < 1:
        raise ValueError("draws phải >= 1")
    _check_level(level)
    groups = None if clusters is None else _cluster_groups(clusters)
    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    for k in range(draws):
        seeds_a = rng.integers(0, a.shape[0], size=a.shape[0])
        seeds_b = seeds_a if pair else rng.integers(0, b.shape[0], size=b.shape[0])
        diff = a[seeds_a].mean(axis=0) - b[seeds_b].mean(axis=0)
        idx = _resample(rng, n, groups)
        values[k] = diff[idx].sum() / length[idx].sum()
    estimate = float((a.mean(axis=0) - b.mean(axis=0)).sum() / length.sum())
    return _percentile_interval(estimate, values, level)


@dataclass(frozen=True)
class RandomizationResult:
    statistic: float
    p_value: float
    draws: int


def paired_randomization_test(
    stats_a: ArrayLike,
    stats_b: ArrayLike,
    metric: Callable[[np.ndarray], float],
    *,
    draws: int = 100_000,
    seed: int = 0,
    alternative: str = "greater",
) -> RandomizationResult:
    """Kiểm định ngẫu nhiên hóa ghép cặp bằng cách đổi chỗ thống kê của hai hệ thống."""
    if alternative not in ("greater", "less", "two-sided"):
        raise ValueError(f"alternative không hợp lệ: {alternative!r}")
    a = np.asarray(stats_a, dtype=float)
    b = np.asarray(stats_b, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] == 0:
        raise ValueError(f"stats_a {a.shape} và stats_b {b.shape} phải cùng shape (n, k)")
    if draws < 1:
        raise ValueError("draws phải >= 1")
    total_a, total_b = a.sum(axis=0), b.sum(axis=0)
    observed = float(metric(total_a) - metric(total_b))
    tol = 1e-12 * max(1.0, abs(observed))
    swap_gain = b - a
    rng = np.random.default_rng(seed)
    hits = 0
    chunk = 1000
    for start in range(0, draws, chunk):
        size = min(chunk, draws - start)
        shifts = rng.integers(0, 2, size=(size, a.shape[0])).astype(float) @ swap_gain
        for shift in shifts:
            value = metric(total_a + shift) - metric(total_b - shift)
            if alternative == "greater":
                hits += value >= observed - tol
            elif alternative == "less":
                hits += value <= observed + tol
            else:
                hits += abs(value) >= abs(observed) - tol
    return RandomizationResult(observed, (hits + 1) / (draws + 1), draws)


# Cỡ hiệu ứng tối thiểu và hệ số thiết kế


def minimum_detectable_effect(
    se: float, df: float | None = None, *, alpha: float = 0.05, power: float = 0.80
) -> float:
    """Tính cỡ hiệu ứng tối thiểu phát hiện được từ sai số chuẩn, mức alpha và lực kiểm định."""
    if not 0.0 < power < 1.0:
        raise ValueError(f"power phải nằm trong (0, 1), nhận {power}")
    if df is None:
        multiplier = normal_ppf(1.0 - alpha / 2) + normal_ppf(power)
    else:
        multiplier = t_ppf(1.0 - alpha / 2, df) + t_ppf(power, df)
    return multiplier * se


def design_effect(se_cluster: float, se_iid: float) -> float:
    """DEFF = (SE_cụm / SE_độc lập)²; NaN nếu SE_độc lập bằng 0."""
    if se_iid == 0:
        return math.nan
    return (se_cluster / se_iid) ** 2


# Quy ước của giao thức v2 (mục 7–10)

H_ALPHA = 0.04
H_FAMILY_SIZE = 9
G_ALPHA = 0.01
D_ALPHA = 0.05
CRITERIA_ALPHA = 0.05
# Họ H và C1 liệt kê đủ 2^G vector dấu; G lớn nhất là 23 doanh nghiệp (H8, H9).
EXACT_SIGN_FLIP_MAX_CLUSTERS = 24

# Mức tác động D1 có lực 80% lấy từ phân phối t không trung tâm, làm tròn theo giao thức.
D1_PAIR_COUNTS = (5, 6, 8)
D1_DEFAULT_PAIRS = 6
D1_MDE_SD = {5: 1.36, 6: 1.19, 8: 0.98}
D1_EXTRA_PAIRS_FRACTION = 0.10

G3_NULL_RATE = 0.15


# Ước lượng không trọng số theo cụm


@dataclass(frozen=True)
class ClusterDifferences:
    keys: tuple
    differences: np.ndarray
    denominators: np.ndarray


def cluster_rates(
    numerators: ArrayLike, denominators: ArrayLike, clusters: Sequence
) -> tuple[tuple, np.ndarray, np.ndarray]:
    """(mã cụm, tỷ lệ Σnum/Σden, Σden) theo cụm, xếp theo mã cụm; cụm có Σden = 0 cho NaN."""
    num = _as_1d("numerators", numerators)
    den = _as_1d("denominators", denominators)
    _check_lengths(numerators=num, denominators=den, clusters=clusters)
    keys = tuple(np.unique(np.asarray(clusters)).tolist())
    num_g, den_g = cluster_totals(num, clusters), cluster_totals(den, clusters)
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = np.where(den_g > 0, num_g / np.where(den_g > 0, den_g, 1.0), np.nan)
    return keys, rates, den_g


def cluster_rate_differences(
    values_a: ArrayLike, values_b: ArrayLike, denominators: ArrayLike, clusters: Sequence
) -> ClusterDifferences:
    """Tính hiệu tỷ lệ từng cụm với mẫu số chung, bỏ cụm có mẫu số bằng 0."""
    a = _as_1d("values_a", values_a)
    b = _as_1d("values_b", values_b)
    den = _as_1d("denominators", denominators)
    _check_lengths(values_a=a, values_b=b, denominators=den, clusters=clusters)
    if np.any(den < 0):
        raise ValueError("denominators không được âm")
    keys = np.unique(np.asarray(clusters))
    delta = cluster_totals(a - b, clusters)
    den_g = cluster_totals(den, clusters)
    keep = den_g > 0
    return ClusterDifferences(
        tuple(keys[keep].tolist()), delta[keep] / den_g[keep], den_g[keep]
    )


def pooled_cluster_rate_differences(
    parts: Sequence[tuple[ArrayLike, ArrayLike, ArrayLike, Sequence]],
) -> ClusterDifferences:
    """Nối nhiều phần dữ liệu trước khi tính hiệu tỷ lệ theo cụm chung."""
    if not parts:
        raise ValueError("Cần ít nhất một phần")
    a, b, den, clusters = [], [], [], []
    for values_a, values_b, denominators, labels in parts:
        a.append(_as_1d("values_a", values_a))
        b.append(_as_1d("values_b", values_b))
        den.append(_as_1d("denominators", denominators))
        clusters.extend(labels)
    return cluster_rate_differences(
        np.concatenate(a), np.concatenate(b), np.concatenate(den), clusters
    )


def unweighted_effect(differences: ArrayLike) -> float:
    """Ước lượng dùng cho mọi quy tắc quyết định: trung bình không trọng số của Δ_g."""
    d = _as_1d("differences", differences)
    _check_lengths(differences=d)
    return float(d.mean())


def unweighted_sign_flip_test(differences: ArrayLike, **kwargs: Any) -> SignFlipResult:
    """Kiểm định hoán vị dấu trên trung bình hiệu tỷ lệ với trọng số bằng nhau giữa các cụm."""
    d = _as_1d("differences", differences)
    kwargs.setdefault("max_exact_clusters", EXACT_SIGN_FLIP_MAX_CLUSTERS)
    return sign_flip_test(d, np.ones_like(d), **kwargs)


@dataclass(frozen=True)
class UnweightedMarginTest:
    estimate: float
    margin: float
    p_value: float
    reject: bool
    n_clusters: int


def unweighted_non_inferiority_test(
    differences: ArrayLike, margin: float, *, alpha: float = CRITERIA_ALPHA, **kwargs: Any
) -> UnweightedMarginTest:
    """C1: hoán vị dấu một phía trên Δ_g − δ, H0 trung bình Δ_g ≥ δ; bác bỏ khi p ≤ alpha."""
    _check_level(1.0 - alpha)
    d = _as_1d("differences", differences)
    flip = unweighted_sign_flip_test(d - margin, **kwargs)
    return UnweightedMarginTest(
        estimate=unweighted_effect(d),
        margin=margin,
        p_value=flip.p_less,
        reject=flip.p_less <= alpha,
        n_clusters=d.size,
    )


def non_inferiority_margin(source_cer_by_document: ArrayLike, fraction: float = 0.1) -> float:
    """δ của C1: fraction × trung bình không trọng số theo tài liệu của CER OCR trên ô light."""
    return fraction * unweighted_effect(source_cer_by_document)


def max_opposite_clusters(n_clusters: int, alpha: float, *, two_sided: bool = False) -> int:
    """Số cụm ngược chiều tối đa để kiểm định dấu (|Δ_g| bằng nhau) còn đạt alpha, −1 nếu không."""
    if n_clusters < 1:
        raise ValueError(f"n_clusters phải dương, nhận {n_clusters}")
    level = alpha / 2 if two_sided else alpha
    best = -1
    for k in range(n_clusters + 1):
        if binomial_p_less(k, n_clusters, 0.5) > level:
            break
        best = k
    return best


def syllable_condition_met(syl_er_by_seed: ArrayLike, syl_er_ocr: float) -> bool:
    """Điều kiện SylER của H7: SylER của từng seed, và do đó trung bình theo seed, không lớn hơn
    SylER của OCR trên cùng ô (mẫu số N cố định nên trung bình theo seed là SylER gộp)."""
    per_seed = _as_1d("syl_er_by_seed", syl_er_by_seed)
    _check_lengths(syl_er_by_seed=per_seed)
    if not (np.all(np.isfinite(per_seed)) and math.isfinite(syl_er_ocr)):
        raise ValueError("SylER phải hữu hạn")
    return bool(per_seed.mean() <= syl_er_ocr and np.all(per_seed <= syl_er_ocr))


def split_disagreement(estimate_v1: float, estimate_b: float) -> bool:
    """Quy tắc bất đồng: ước lượng của riêng test v1 và riêng test-B ngược dấu."""
    return estimate_v1 * estimate_b < 0


def cross_seed_differences(rates_a: ArrayLike, rates_b: ArrayLike) -> np.ndarray:
    """Ma trận Δ_g cho mọi cặp seed (i, j): hàng i · S_b + j là rates_a[i] − rates_b[j]."""
    a = _as_seed_matrix("rates_a", rates_a)
    b = _as_seed_matrix("rates_b", rates_b)
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Số cụm không khớp: {a.shape[1]} và {b.shape[1]}")
    return (a[:, None, :] - b[None, :, :]).reshape(-1, a.shape[1])


def unweighted_seed_consistency(
    differences_by_seed: ArrayLike, favourable: str | None = None
) -> SeedConsistency:
    """Kiểm tra mọi seed có cùng dấu với hướng có lợi hoặc với ước lượng gộp."""
    if favourable not in (None, "less", "greater"):
        raise ValueError(f"favourable phải là None, 'less' hoặc 'greater', nhận {favourable!r}")
    d = _as_seed_matrix("differences_by_seed", differences_by_seed)
    per_seed = d.mean(axis=1)
    mean = float(per_seed.mean())
    sd = float(per_seed.std(ddof=1)) if per_seed.size > 1 else math.nan
    if favourable is None:
        consistent = mean != 0.0 and bool(np.all(np.sign(per_seed) == np.sign(mean)))
    else:
        sign = -1.0 if favourable == "less" else 1.0
        consistent = bool(np.all(np.sign(per_seed) == sign))
    return SeedConsistency(tuple(float(v) for v in per_seed), mean, sd, consistent)


# Tỷ lệ với cỡ mẫu hiệu dụng n/DEFF


def proportion_design_effect(
    successes: ArrayLike, trials: ArrayLike, clusters: Sequence
) -> float:
    """Ước lượng DEFF của tỷ lệ theo cụm, chặn dưới ở 1 và trả NaN khi không ước lượng được."""
    k = _as_1d("successes", successes)
    n = _as_1d("trials", trials)
    _check_lengths(successes=k, trials=n, clusters=clusters)
    if np.any(n < 0) or np.any(k < 0) or np.any(k > n):
        raise ValueError("Cần 0 <= successes <= trials")
    total = float(n.sum())
    if total <= 0:
        raise ValueError("Tổng trials phải dương")
    k_g, n_g = cluster_totals(k, clusters), cluster_totals(n, clusters)
    rate = float(k_g.sum()) / total
    if k_g.size < 2 or rate in (0.0, 1.0):
        return 1.0
    _, se_cluster = cr1_ratio_se(k_g, n_g)
    se_iid = math.sqrt(rate * (1.0 - rate) / total)
    return max(1.0, design_effect(se_cluster, se_iid))


def effective_counts(successes: float, n: float, deff: float = 1.0) -> tuple[float, float]:
    """(successes/DEFF, n/DEFF): giữ nguyên tỷ lệ, thu nhỏ cỡ mẫu theo hệ số thiết kế."""
    _check_count(successes, n)
    if not deff >= 1.0:
        raise ValueError(f"deff phải >= 1, nhận {deff}")
    return successes / deff, n / deff


def wilson_upper(successes: float, n: float, *, deff: float = 1.0, level: float = 0.95) -> float:
    """Tính cận trên Wilson một phía với cỡ mẫu hiệu dụng n/DEFF; trả NaN nếu n bằng 0."""
    _check_level(level)
    k, m = effective_counts(successes, n, deff)
    if m == 0:
        return math.nan
    return wilson_interval(k, m, level=2.0 * level - 1.0)[1]


def clopper_pearson_lower(
    successes: float, n: float, *, deff: float = 1.0, level: float = 0.95
) -> float:
    """Cận dưới Clopper-Pearson một phía mức level với cỡ mẫu hiệu dụng n/DEFF (τ của RQ6)."""
    _check_level(level)
    k, m = effective_counts(successes, n, deff)
    if m == 0:
        return math.nan
    if k == 0:
        return 0.0
    return beta_ppf(1.0 - level, k, m - k + 1.0)




def binomial_rejection_count(n: int, p0: float, alpha: float) -> int:
    """Tìm số sự kiện lớn nhất vẫn đạt ngưỡng kiểm định nhị thức một phía."""
    if n < 0:
        raise ValueError(f"n phải >= 0, nhận {n}")
    best = -1
    for k in range(n + 1):
        if binomial_p_less(k, n, p0) > alpha:
            break
        best = k
    return best


def binomial_power(n: int, p0: float, p_true: float, alpha: float) -> float:
    """Lực của kiểm định nhị thức một phía H0 tỷ lệ ≥ p0 khi tỷ lệ thật là p_true."""
    k = binomial_rejection_count(n, p0, alpha)
    if k < 0:
        return 0.0
    return binomial_p_less(k, n, p_true)


# D1: seed là yếu tố ngẫu nhiên


@dataclass(frozen=True)
class PairedTTest:
    mean: float
    sd: float
    se: float
    t: float
    df: int
    p_value: float
    n_pairs: int


def document_rates_by_seed(
    errors_by_seed: ArrayLike, lengths: ArrayLike, clusters: Sequence
) -> tuple[tuple, np.ndarray]:
    """(mã tài liệu, CER theo seed × tài liệu) từ lỗi từng dòng có shape (số seed, số dòng)."""
    errors = _as_seed_matrix("errors_by_seed", errors_by_seed)
    length = _as_1d("lengths", lengths)
    _check_lengths(errors=errors[0], lengths=length, clusters=clusters)
    keys = tuple(np.unique(np.asarray(clusters)).tolist())
    den = cluster_totals(length, clusters)
    if np.any(den <= 0):
        raise ValueError("Mọi tài liệu phải có tổng độ dài target dương")
    rates = np.vstack([cluster_totals(row, clusters) / den for row in errors])
    return keys, rates


def seed_differences(rates_a: ArrayLike, rates_b: ArrayLike) -> np.ndarray:
    """d_s = trung bình không trọng số theo tài liệu của rates_a[s] − rates_b[s] (cặp seed s)."""
    a = _as_seed_matrix("rates_a", rates_a)
    b = _as_seed_matrix("rates_b", rates_b)
    if a.shape != b.shape:
        raise ValueError(f"rates_a {a.shape} và rates_b {b.shape} phải cùng shape")
    return (a - b).mean(axis=1)


def paired_t_test(differences: ArrayLike, *, alternative: str = "less") -> PairedTTest:
    """Kiểm định t ghép cặp trên các hiệu theo seed với đối thuyết được chọn."""
    if alternative not in ("less", "greater", "two-sided"):
        raise ValueError(f"alternative không hợp lệ: {alternative!r}")
    d = _as_1d("differences", differences)
    n = d.size
    if n < 2:
        raise ValueError("Cần ít nhất 2 cặp")
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    if se == 0:
        raise ValueError("Các hiệu bằng nhau, không tính được thống kê t")
    t = mean / se
    df = n - 1
    if alternative == "less":
        p = t_cdf(t, df)
    elif alternative == "greater":
        p = t_cdf(-t, df)
    else:
        p = min(1.0, 2.0 * t_cdf(-abs(t), df))
    return PairedTTest(mean, sd, se, t, df, p, n)


def seed_document_bootstrap(
    rates_a: ArrayLike,
    rates_b: ArrayLike,
    *,
    draws: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> BootstrapInterval:
    """Bootstrap ghép cặp theo seed và tài liệu cho trung bình hiệu và kiểm tra độ vững."""
    a = _as_seed_matrix("rates_a", rates_a)
    b = _as_seed_matrix("rates_b", rates_b)
    if a.shape != b.shape:
        raise ValueError(f"rates_a {a.shape} và rates_b {b.shape} phải cùng shape")
    if draws < 1:
        raise ValueError("draws phải >= 1")
    _check_level(level)
    diff = a - b
    n_seeds, n_docs = diff.shape
    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    for k in range(draws):
        rows = rng.integers(0, n_seeds, size=n_seeds)
        cols = rng.integers(0, n_docs, size=n_docs)
        values[k] = diff[np.ix_(rows, cols)].mean()
    return _percentile_interval(float(diff.mean()), values, level)


def noncentral_t_cdf(t: float, df: float, nc: float, *, steps: int = 4000) -> float:
    """CDF của phân phối t không trung tâm, Pr(T ≤ t), tích phân Simpson theo biến chi."""
    if df < 1:
        raise ValueError(f"df phải >= 1, nhận {df}")
    if steps % 2:
        steps += 1
    upper = math.sqrt(df) + 12.0
    u = np.linspace(0.0, upper, steps + 1)
    density = np.zeros_like(u)
    density[1:] = np.exp(
        (df - 1.0) * np.log(u[1:]) - 0.5 * u[1:] ** 2
        - (0.5 * df - 1.0) * math.log(2.0) - math.lgamma(0.5 * df)
    )
    if df == 1:
        density[0] = math.sqrt(2.0 / math.pi)
    z = t * u / math.sqrt(df) - nc
    phi = 0.5 * np.array([math.erfc(-v / math.sqrt(2.0)) for v in z])
    weights = np.ones(steps + 1)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    return float(min(1.0, (upper / steps / 3.0) * np.dot(weights, phi * density)))


def paired_t_mde(n: int, *, alpha: float = D_ALPHA, power: float = 0.80) -> float:
    """Tính mức tác động phát hiện được của kiểm định t ghép cặp một phía bằng phân phối t không trung tâm."""
    if n < 2:
        raise ValueError(f"n phải >= 2, nhận {n}")
    if not 0.0 < power < 1.0:
        raise ValueError(f"power phải nằm trong (0, 1), nhận {power}")
    _check_level(1.0 - alpha)
    df = n - 1
    critical = t_ppf(1.0 - alpha, df)

    def achieved(effect: float) -> float:
        return 1.0 - noncentral_t_cdf(critical, df, effect * math.sqrt(n))

    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if achieved(mid) < power:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def d1_needs_extra_pairs(val_differences: ArrayLike, a1_val_mean_cer: float) -> bool:
    """Quyết định thêm hai cặp seed sau sáu cặp dựa trên MDE và CER của val."""
    d = _as_1d("val_differences", val_differences)
    if d.size != D1_DEFAULT_PAIRS:
        raise ValueError(f"Quy tắc xét sau đúng {D1_DEFAULT_PAIRS} cặp, nhận {d.size}")
    mde = D1_MDE_SD[D1_DEFAULT_PAIRS] * float(d.std(ddof=1))
    return mde > D1_EXTRA_PAIRS_FRACTION * a1_val_mean_cer


def transfer_threshold(n_pairs: int) -> int:
    """Số cặp tối thiểu A2 thắng A1 để chuyển sang mô hình chính: ⌈5n/6⌉."""
    if n_pairs < 1:
        raise ValueError(f"n_pairs phải dương, nhận {n_pairs}")
    return -(-5 * n_pairs // 6)


def transfer_rule_met(val_cer_a2: ArrayLike, val_cer_a1: ArrayLike) -> bool:
    """A2 có CER val thấp hơn A1 ở ít nhất ⌈5n/6⌉ trong n cặp đã xong (hòa không tính thắng)."""
    a2 = _as_1d("val_cer_a2", val_cer_a2)
    a1 = _as_1d("val_cer_a1", val_cer_a1)
    n = _check_lengths(val_cer_a2=a2, val_cer_a1=a1)
    return int(np.count_nonzero(a2 < a1)) >= transfer_threshold(n)
