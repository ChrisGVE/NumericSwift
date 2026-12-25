//
//  QuantileSolver.swift
//  NumericSwift
//
//  Inversion of a distribution function on the positive axis.
//
//  Licensed under the Apache License, Version 2.0.
//

import Darwin

/// Solves cdf(x) = p for x in (0, upperBound].
///
/// Newton's method on the logarithm of the tail that holds the smaller probability, against
/// ln x. There the lower tail of the gamma, beta, and F distributions is nearly a straight
/// line, so quantiles many orders of magnitude below 1 are found as easily as central ones.
/// A bracket guards every step, and a step that would leave it is replaced by a bisection.
///
/// - Parameters:
///   - lower: The probability p below the quantile, 0 < p < 1.
///   - upper: The probability above it, 1 − p.
///   - start: First estimate of the quantile.
///   - upperBound: Largest value the quantile can have.
///   - cdf: Distribution function.
///   - sf: Survival function 1 − cdf, accurate where it is small.
///   - pdf: Density. It sets the length of the steps and not the result.
/// - Returns: The quantile; 0 when it is below the smallest positive number.
func positiveQuantile(
  lower: Double, upper: Double, start: Double, upperBound: Double = .greatestFiniteMagnitude,
  cdf: (Double) -> Double, sf: (Double) -> Double, pdf: (Double) -> Double
) -> Double {
  let useLower = lower <= upper
  let target = Darwin.log(useLower ? lower : upper)
  var low = Double.leastNonzeroMagnitude
  var high = upperBound
  var x = start > low && start < high ? start : low.squareRoot() * high.squareRoot()

  for _ in 0..<200 {
    let tail = useLower ? cdf(x) : sf(x)
    if tail.isNaN { return .nan }
    // Distance to the target, positive when x is too large.
    let excess = useLower ? Darwin.log(tail) - target : target - Darwin.log(tail)
    if excess == 0 { return x }
    if excess > 0 { high = x } else { low = x }

    let slope = pdf(x) * x / tail
    var next = x * Darwin.exp(-excess / slope)
    if !(slope > 0 && slope.isFinite && next > low && next < high) {
      next = low.squareRoot() * high.squareRoot()
    }
    if abs(next - x) <= 2 * x.ulp || high <= low.nextUp {
      // Nothing representable is left below the smallest positive number.
      return high <= Double.leastNonzeroMagnitude.nextUp ? 0 : next
    }
    x = next
  }
  return x
}
