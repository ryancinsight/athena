//! Overflow- and underflow-safe Euclidean norm.
//!
//! A plain sum of squares underflows when every entry is below
//! `sqrt(MIN_POSITIVE)` and overflows when one exceeds `sqrt(MAX)`, although
//! the norm itself is representable. The sum from the `dot` kernel is used
//! whenever it is accurate (finite, and at least `len * MIN_POSITIVE`, below
//! which the absolute rounding of subnormal squares exceeds the relative
//! rounding of the sum); otherwise the norm is recomputed by Blue's three-bin
//! scaled sum of squares as the reference LAPACK `dnrm2` implements it
//! (Anderson, *Algorithm 978: Safe Scaling in the Level 1 BLAS*, ACM TOMS
//! 44(1), 2017, doi 10.1145/3061665; Blue, *A Portable Fortran Program to Find
//! the Euclidean Norm of a Vector*, ACM TOMS 4(1), 1978, doi
//! 10.1145/355769.355771). Reference-LAPACK `BLAS/SRC/dnrm2.f90`, the
//! constants `tsml`, `tbig`, `ssml`, `sbig` and the accumulation loop, is the
//! locator for every threshold below. Each entry is squared in one of three
//! ranges: small entries after an exact power-of-two scale up, large entries
//! after an exact power-of-two scale down, and the rest unscaled, so scaling
//! adds no rounding.

use eunomia::{NumericElement, RealField};

/// Largest exponent magnitude probed when measuring a binary format. No
/// IEEE interchange format reaches it: binary128 has `emax = 16383`.
const PROBE_LIMIT: i32 = 1 << 15;

/// Exponents of the four Blue thresholds for one binary format.
///
/// With radix `2`, precision `p`, and the exponent bounds `emin` and `emax`
/// of the format (`f64::MIN_EXP` and `f64::MAX_EXP` for `f64`):
///
/// - `small = ceil((emin - 1) / 2)`, computed as `floor(emin / 2)`: entries
///   below `2^small` are scaled up;
/// - `big = floor((emax - p + 1) / 2)`: entries above `2^big` are scaled
///   down;
/// - `scale_up = -floor((emin - p) / 2)`: the scale-up factor is `2^scale_up`;
/// - `scale_down = -ceil((emax + p - 1) / 2)`: the scale-down factor is
///   `2^scale_down`.
///
/// For `f64` these are `-511`, `486`, `537` and `-538`; for `f32`, `-63`,
/// `52`, `75` and `-76`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BlueExponents {
    small: i32,
    big: i32,
    scale_up: i32,
    scale_down: i32,
}

impl BlueExponents {
    /// Measure the format of `T` and derive the thresholds.
    ///
    /// The precision follows from `EPSILON = 2^(1 - p)`. The exponent bounds
    /// follow from where exact scaling of one stops being finite and stops
    /// being nonzero: the largest finite power of two is `2^(emax - 1)` and
    /// the smallest subnormal is `2^(emin - p)`.
    fn of<T: RealField>() -> Self {
        let precision = precision::<T>();
        let largest = boundary(|k| T::ONE.scale_binary(k).is_finite(), 0, PROBE_LIMIT);
        let smallest = smallest_exponent::<T>();
        let max_exponent = largest + 1;
        let min_exponent = smallest + precision;
        Self {
            small: min_exponent.div_euclid(2),
            big: (max_exponent - precision + 1).div_euclid(2),
            scale_up: -(min_exponent - precision).div_euclid(2),
            scale_down: -(max_exponent + precision).div_euclid(2),
        }
    }
}

/// The radix-2 precision `p` of `T`, from `EPSILON = 2^(1 - p)`.
fn precision<T: RealField>() -> i32 {
    1 - T::EPSILON
        .binary_exponent()
        .expect("invariant: EPSILON is finite and nonzero")
}

/// The exponent of the smallest positive subnormal of `T`, `emin - p`.
fn smallest_exponent<T: RealField>() -> i32 {
    // IEEE formats have known subnormal exponents. Retain the dynamic
    // probe for other scalar types and when subnormals flush to zero.
    let ty = core::any::TypeId::of::<T>();
    if ty == core::any::TypeId::of::<f64>() && T::ONE.scale_binary(-1074) != T::ZERO {
        return -1074;
    }
    if ty == core::any::TypeId::of::<f32>() && T::ONE.scale_binary(-149) != T::ZERO {
        return -149;
    }
    boundary(|k| T::ONE.scale_binary(k) != T::ZERO, 0, -PROBE_LIMIT)
}

/// The last exponent between `inside` and `outside` for which `holds` is
/// true, given that it holds at `inside`, fails at `outside`, and changes
/// once between them.
fn boundary(holds: impl Fn(i32) -> bool, mut inside: i32, mut outside: i32) -> i32 {
    while (outside - inside).abs() > 1 {
        let middle = inside + (outside - inside) / 2;
        if holds(middle) {
            inside = middle;
        } else {
            outside = middle;
        }
    }
    inside
}

/// The Euclidean norm from `sum_of_squares`, the sum of the `len` squared
/// `values` computed by the `dot` kernel, finite whenever the true norm is.
///
/// The sum is trusted when it is finite and at least `len * MIN_POSITIVE`:
/// each underflowed square carries an absolute error of at most half the
/// smallest subnormal, `2^(emin - p) / 2`, so `len` of them stay below the
/// rounding `2^-p` of the sum itself once `sum >= len * 2^(emin - 1)`. A sum
/// that is zero, subnormal-sized, infinite or `NaN` is recomputed by
/// [`scaled_norm`] over `values()`. The floor rounds `len` up to a power of
/// two, so the test is conservative and needs no integer-to-float conversion.
/// In the trusted range the result is the base `sqrt(sum_of_squares)` bit for
/// bit.
pub(super) fn euclidean_norm<T: RealField, I: Iterator<Item = T>>(
    sum_of_squares: T,
    len: usize,
    values: impl FnOnce() -> I,
) -> T {
    let len_bits = i32::try_from(usize::BITS - len.saturating_sub(1).leading_zeros())
        .expect("invariant: a bit count is at most 64");
    let floor = T::ONE.scale_binary(smallest_exponent::<T>() + precision::<T>() - 1 + len_bits);
    if sum_of_squares.is_finite() && sum_of_squares >= floor {
        sum_of_squares.sqrt()
    } else {
        scaled_norm(values(), BlueExponents::of::<T>())
    }
}

/// Blue's scaled Euclidean norm of `values`.
///
/// Each accumulation is a sum of at most `n` squares, each below `4^k` for
/// its bin's bound, so the medium bin stays finite for `n` below `2^(p - 1)`
/// entries (`2^23` at `f32`), the same limit the reference routine has.
/// `NaN` entries propagate through the medium bin, and an infinite entry
/// gives an infinite norm through the large bin.
fn scaled_norm<T: RealField>(values: impl Iterator<Item = T>, exponents: BlueExponents) -> T {
    let small_bound = T::ONE.scale_binary(exponents.small);
    let big_bound = T::ONE.scale_binary(exponents.big);
    let scale_up = T::ONE.scale_binary(exponents.scale_up);
    let scale_down = T::ONE.scale_binary(exponents.scale_down);

    let mut small = T::ZERO;
    let mut medium = T::ZERO;
    let mut big = T::ZERO;
    let mut none_big = true;
    for value in values {
        let magnitude = NumericElement::abs(value);
        if magnitude > big_bound {
            let scaled = magnitude * scale_down;
            big += scaled * scaled;
            none_big = false;
        } else if magnitude < small_bound {
            if none_big {
                let scaled = magnitude * scale_up;
                small += scaled * scaled;
            }
        } else {
            medium += magnitude * magnitude;
        }
    }

    let medium_present = medium > T::ZERO || medium.is_nan();
    if big > T::ZERO {
        if medium_present {
            big += (medium * scale_down) * scale_down;
        }
        big.sqrt() * T::ONE.scale_binary(-exponents.scale_down)
    } else if small > T::ZERO {
        if medium_present {
            let medium = medium.sqrt();
            let small = small.sqrt() * T::ONE.scale_binary(-exponents.scale_up);
            let (low, high) = if small > medium {
                (medium, small)
            } else {
                (small, medium)
            };
            let ratio = low / high;
            high * (T::ONE + ratio * ratio).sqrt()
        } else {
            small.sqrt() * T::ONE.scale_binary(-exponents.scale_up)
        }
    } else {
        medium.sqrt()
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use eunomia::RealField;

    use super::{BlueExponents, euclidean_norm, precision, scaled_norm, smallest_exponent};

    fn power<T: RealField>(exponent: i32) -> T {
        T::ONE.scale_binary(exponent)
    }

    fn norm<T: RealField>(values: &[T]) -> T {
        scaled_norm(values.iter().copied(), BlueExponents::of::<T>())
    }

    fn scaled<T: RealField>(values: &[T], exponent: i32) -> Vec<T> {
        values.iter().map(|v| *v * power::<T>(exponent)).collect()
    }

    /// Reference-LAPACK `dnrm2` constants for `f64` (`dnrm2.f90`, the
    /// `tsml`, `tbig`, `ssml`, `sbig` assignments) and their `f32` values
    /// from the same formulas with `emin = -125`, `emax = 128`, `p = 24`.
    #[test]
    fn exponents_equal_the_published_blue_constants() {
        let exponents = |e: BlueExponents| [e.small, e.big, e.scale_up, e.scale_down];
        assert_eq!(
            exponents(BlueExponents::of::<f64>()),
            [-511, 486, 537, -538]
        );
        assert_eq!(exponents(BlueExponents::of::<f32>()), [-63, 52, 75, -76]);
    }

    /// `(3, 4)` scaled so each square underflows to zero or overflows: the
    /// scaled sum is the exact `25` and the norm is exactly `5 * 2^e`.
    fn pythagorean_norm_survives<T: RealField + core::fmt::Debug>(tiny: i32, huge: i32) {
        let three = T::from_f64(3.0);
        let four = T::from_f64(4.0);
        let five = T::from_f64(5.0);
        let tiny_values = scaled(&[three, four], tiny);
        let underflowed = tiny_values[0] * tiny_values[0];
        assert_eq!(underflowed, T::ZERO, "square underflows");
        assert_eq!(norm(&tiny_values), five * power::<T>(tiny));
        let huge_values = scaled(&[three, four], huge);
        let overflowed = huge_values[1] * huge_values[1];
        assert!(!overflowed.is_finite(), "square overflows");
        assert_eq!(norm(&huge_values), five * power::<T>(huge));
    }

    #[test]
    fn norm_survives_squares_that_underflow_or_overflow() {
        pythagorean_norm_survives::<f32>(-80, 70);
        pythagorean_norm_survives::<f64>(-600, 600);
    }

    /// Every entry of a vector lies in one bin, so the norm of a power-of-two
    /// rescaling is the rescaled norm bit for bit: `sqrt(S 4^j) = 2^j sqrt(S)`
    /// with `S` accumulated from identical mantissas in identical order.
    fn norm_is_equivariant_across_bins<T: RealField + core::fmt::Debug>(exponents: [i32; 6]) {
        let values: Vec<T> = [1.0, -2.0, 3.0, 0.5, -7.0, 1.25]
            .iter()
            .map(|v| T::from_f64(*v))
            .collect();
        let reference = norm(&values);
        for exponent in exponents {
            assert_eq!(
                norm(&scaled(&values, exponent)),
                reference * power::<T>(exponent),
                "2^{exponent}"
            );
        }
    }

    #[test]
    fn norm_is_equivariant_under_power_of_two_scaling_in_every_bin() {
        norm_is_equivariant_across_bins::<f32>([-80, -64, -40, 40, 60, 70]);
        norm_is_equivariant_across_bins::<f64>([-600, -520, -300, 300, 500, 600]);
    }

    /// A subnormal-only vector: `(3, 4)` times the smallest subnormal.
    fn subnormal_norm_is_exact<T: RealField + core::fmt::Debug>(smallest: i32) {
        let values = scaled(&[T::from_f64(3.0), T::from_f64(4.0)], smallest);
        assert_eq!(norm(&values), T::from_f64(5.0) * power::<T>(smallest));
    }

    #[test]
    fn norm_of_subnormals_is_exact() {
        subnormal_norm_is_exact::<f32>(-149);
        subnormal_norm_is_exact::<f64>(-1074);
    }

    /// A dominant entry absorbs a smaller bin: `2^L` against `1` rounds to
    /// `2^L`, and `1` against a vanishing small entry stays `1`.
    fn dominant_bin_absorbs_the_rest<T: RealField + core::fmt::Debug>(big: i32, small: i32) {
        let one = T::ONE;
        assert_eq!(norm(&[power::<T>(big), one]), power::<T>(big));
        assert_eq!(norm(&[one, power::<T>(small)]), one);
        assert_eq!(norm(&[power::<T>(small), one]), one);
    }

    #[test]
    fn norm_of_mixed_bins_is_the_dominant_bin() {
        dominant_bin_absorbs_the_rest::<f32>(70, -80);
        dominant_bin_absorbs_the_rest::<f64>(600, -600);
    }

    /// Entries in two bins both contribute: `|(2^a, 2^(a - 2))| = 2^a
    /// sqrt(1 + 1/16)`, with the pair in the small and medium bins, then in
    /// the medium and big bins (`big` is the largest unscaled exponent).
    #[test]
    fn norm_combines_entries_from_adjacent_bins() {
        fn pair<T: RealField + core::fmt::Debug>(high: i32) {
            let expected = power::<T>(high) * (T::ONE + T::from_f64(0.0625)).sqrt();
            assert_eq!(norm(&[power::<T>(high), power::<T>(high - 2)]), expected);
        }
        pair::<f32>(-62);
        pair::<f64>(-510);
        pair::<f32>(BlueExponents::of::<f32>().big + 2);
        pair::<f64>(BlueExponents::of::<f64>().big + 2);
    }

    /// Whether `euclidean_norm` read the values, with its result.
    fn recomputes<T: RealField>(sum: T, len: usize, values: &[T]) -> (bool, T) {
        let recomputed = Cell::new(false);
        let result = euclidean_norm(sum, len, || {
            recomputed.set(true);
            values.iter().copied()
        });
        (recomputed.get(), result)
    }

    /// A finite sum at or above `len * MIN_POSITIVE` (`len` rounded up to a
    /// power of two) is the answer's square; anything below, infinite or
    /// `NaN` is recomputed from the values. The values differ from the sum's
    /// own, so the result shows which path ran.
    fn sum_is_trusted_exactly_above_the_floor<T: RealField + core::fmt::Debug>(huge: i32) {
        let minimum_positive = smallest_exponent::<T>() + precision::<T>() - 1;
        let values = [power::<T>(minimum_positive / 2 + 4)];
        let (read, norm) = recomputes(power::<T>(minimum_positive + 1), 2, &values);
        assert!(!read, "sum at the floor of two entries");
        assert_eq!(norm, power::<T>(minimum_positive + 1).sqrt());
        let (read, norm) = recomputes(power::<T>(minimum_positive), 2, &values);
        assert!(read, "sum below the floor of two entries");
        assert_eq!(norm, values[0]);
        let (read, _) = recomputes(power::<T>(minimum_positive + 1), 3, &values);
        assert!(read, "three entries round up to four");
        let (read, _) = recomputes(power::<T>(minimum_positive + 2), 3, &values);
        assert!(!read, "sum at the floor of three entries");
        assert_eq!(recomputes(T::ZERO, 0, &[]), (true, T::ZERO), "empty vector");
        let big = [
            T::from_f64(3.0) * power::<T>(huge),
            T::from_f64(4.0) * power::<T>(huge),
        ];
        for sum in [T::from_f64(f64::INFINITY), T::from_f64(f64::NAN)] {
            let (read, norm) = recomputes(sum, 2, &big);
            assert!(read);
            assert_eq!(norm, T::from_f64(5.0) * power::<T>(huge));
        }
    }

    #[test]
    fn dot_sum_is_trusted_exactly_above_len_times_min_positive() {
        sum_is_trusted_exactly_above_the_floor::<f32>(70);
        sum_is_trusted_exactly_above_the_floor::<f64>(600);
    }

    fn special_values_propagate<T: RealField + core::fmt::Debug>(big: i32, small: i32) {
        assert_eq!(norm::<T>(&[]), T::ZERO);
        assert_eq!(norm(&[T::ZERO, -T::ZERO]), T::ZERO);
        assert!(norm(&[T::from_f64(f64::NAN), T::ONE]).is_nan());
        assert!(norm(&[power::<T>(big), T::from_f64(f64::NAN)]).is_nan());
        assert!(norm(&[T::from_f64(f64::NAN), power::<T>(small)]).is_nan());
        assert_eq!(
            norm(&[T::ONE, T::from_f64(f64::INFINITY)]),
            T::from_f64(f64::INFINITY)
        );
        assert_eq!(
            norm(&[T::from_f64(f64::NEG_INFINITY)]),
            T::from_f64(f64::INFINITY)
        );
    }

    #[test]
    fn norm_propagates_zero_nan_and_infinity() {
        special_values_propagate::<f32>(70, -80);
        special_values_propagate::<f64>(600, -600);
    }
}
