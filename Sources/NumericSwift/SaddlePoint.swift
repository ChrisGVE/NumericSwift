//
//  SaddlePoint.swift
//  NumericSwift
//
//  Building blocks for binomial, Poisson, gamma, and beta weights with large
//  parameters, after C. Loader, "Fast and Accurate Computation of Binomial
//  Probabilities" (2000). Written with lgamma, such a weight is the difference of
//  numbers far larger than the result: digits are lost, or C(n, k) overflows.
//
//  Licensed under the Apache License, Version 2.0.
//

import Darwin

enum SaddlePoint {

  /// ln √(2π)
  static let logSqrtTwoPi = 0.918938533204672741780329736406

  /// Error of Stirling's formula: ln Γ(n+1) − [(n + ½)·ln n − n + ln √(2π)], for n > 0.
  static func stirlingError(_ n: Double) -> Double {
    guard n >= 10 else {
      return Darwin.lgamma(n + 1) - (n + 0.5) * Darwin.log(n) + n - logSqrtTwoPi
    }
    // Stirling series, B₂ₖ / (2k(2k−1)·n^(2k−1)). At n = 10 the first omitted term is 3e-17.
    let coefficients: [Double] = [
      1.0 / 12, -1.0 / 360, 1.0 / 1260, -1.0 / 1680, 1.0 / 1188, -691.0 / 360360, 1.0 / 156,
    ]
    let inverseSquare = 1 / (n * n)
    return coefficients.reversed().reduce(0) { $0 * inverseSquare + $1 } / n
  }

  /// Deviance n·ln(n/m) + m − n, which is 0 at m = n and positive elsewhere.
  ///
  /// - Parameters:
  ///   - n: Observed value, n > 0.
  ///   - mean: Expected value m ≥ 0.
  ///   - difference: m − n. A caller that can form it without cancellation passes it on.
  static func deviance(_ n: Double, mean: Double, difference: Double) -> Double {
    let u = difference / n
    guard abs(u) < 0.4 else {
      let ratio = n / mean
      // The quotient of two numbers far apart can leave the range of Double.
      let logRatio = ratio.isNormal ? Darwin.log(ratio) : Darwin.log(n) - Darwin.log(mean)
      return n * logRatio + difference
    }
    // u − ln(1+u) with v = u/(2+u) and ln(1+u) = 2·atanh(v): the leading terms cancel exactly.
    let v = u / (2 + u)
    let v2 = v * v
    var power = v
    var tail = 0.0
    for j in 1...40 {
      power *= v2
      let term = power / Double(2 * j + 1)
      tail += term
      if abs(term) <= abs(tail) * 1e-17 { break }
    }
    return n * (u * v - 2 * tail)
  }

  /// a·b − c·d with one rounding error at most in each product (Kahan). Near the mean of a
  /// distribution the two products agree in most of their digits.
  static func difference(_ a: Double, _ b: Double, _ c: Double, _ d: Double) -> Double {
    let product = c * d
    let error = fma(-c, d, product)
    return fma(a, b, -product) + error
  }

  /// Poisson weight e^(−mean)·mean^k / Γ(k+1), for real k ≥ 0 and mean > 0.
  static func poissonWeight(_ k: Double, mean: Double) -> Double {
    if k < 10 {
      return Darwin.exp(k * Darwin.log(mean) - mean - Darwin.lgamma(k + 1))
    }
    let exponent = stirlingError(k) + deviance(k, mean: mean, difference: mean - k)
    return Darwin.exp(-exponent) / Darwin.sqrt(2 * .pi * k)
  }

  /// Binomial weight C(n, k)·p^k·q^(n−k), for 0 < p < 1 and q = 1 − p.
  static func binomialWeight(_ k: Double, _ n: Double, p: Double, q: Double) -> Double {
    if k == 0 { return Darwin.exp(n * (p < 0.5 ? Darwin.log1p(-p) : Darwin.log(q))) }
    if k == n { return Darwin.exp(n * (q < 0.5 ? Darwin.log1p(-q) : Darwin.log(p))) }
    let rest = n - k
    let difference = Self.difference(rest, p, k, q)  // n·p − k
    let exponent =
      stirlingError(k) + stirlingError(rest) - stirlingError(n)
      + deviance(k, mean: n * p, difference: difference)
      + deviance(rest, mean: n * q, difference: -difference)
    return Darwin.exp(-exponent) * Darwin.sqrt(n / (2 * .pi * k * rest))
  }
}
