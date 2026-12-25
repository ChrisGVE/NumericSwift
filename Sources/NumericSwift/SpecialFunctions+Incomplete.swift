//
//  SpecialFunctions+Incomplete.swift
//  NumericSwift
//
//  Regularized incomplete beta and gamma functions. Below ``uniformLimit`` they are
//  evaluated by a series or a continued fraction, which need about √a terms near the
//  mean; above it by the leading terms of Temme's uniform expansion (DLMF 8.12, 8.18).
//
//  Licensed under the Apache License, Version 2.0.
//

import Darwin

/// Parameter size from which the uniform expansion is used. Its first omitted term is of
/// relative size 1/a^1.5 with a small coefficient, below 1e-14 here.
let uniformLimit = 1.0e8

/// Bound on the terms of a series or continued fraction. Below ``uniformLimit`` at most
/// about 1e5 are needed; the bound only makes sure that every call returns.
private let maxTerms = 2_000_000

/// Parameter size from which the beta function is replaced by its limit, the gamma function.
/// The relative error is about 1 / size.
let gammaLimit = 1.0e100

// MARK: - Incomplete beta

/// Regularized incomplete beta function I_x(a,b)
/// I_x(a,b) = B(x; a,b) / B(a,b)
///
/// - Returns: I_x(a,b), or NaN when x is outside [0, 1] or a or b is not positive and finite.
public func betainc(_ a: Double, _ b: Double, _ x: Double) -> Double {
  guard x >= 0 && x <= 1 else { return .nan }
  return regularizedBeta(a, b, x: x, y: 1 - x)
}

/// I_x(a,b) for a caller that knows both x and y = 1 − x. Passing y keeps its digits when x
/// is close to 1. I_y(b,a) is the complement 1 − I_x(a,b) without cancellation.
func regularizedBeta(_ a: Double, _ b: Double, x: Double, y: Double) -> Double {
  guard a > 0, b > 0, a.isFinite, b.isFinite, !x.isNaN, !y.isNaN else { return .nan }
  if x <= 0 { return 0 }
  if y <= 0 { return 1 }

  if min(a, b) > uniformLimit { return uniformBeta(a, b, x: x, y: y) }
  // The products in the fraction would leave the range of Double.
  if b > gammaLimit { return gammainc(a, -b * (x < 0.5 ? Darwin.log1p(-x) : Darwin.log(y))) }
  if a > gammaLimit { return gammaincc(b, -a * (y < 0.5 ? Darwin.log1p(-y) : Darwin.log(x))) }

  // The fraction converges quickly for x below (a+1)/(a+b+2); beyond it use
  // I_x(a,b) = 1 − I_y(b,a). Written with x and y, because for a very large a both x and that
  // point round to 1. Decided once: next to the point, rounding can put y above its own as well.
  if x * (b + 1) > y * (a + 1) {
    return 1 - betaFraction(b, a, x: y, y: x)
  }
  return betaFraction(a, b, x: x, y: y)
}

/// Continued fraction for I_x(a,b), contracted so that it uses y = 1 − x as well and keeps its
/// digits when x is next to 1 (Didonato and Morris 1992, equation 9; Lentz's method).
private func betaFraction(_ a: Double, _ b: Double, x: Double, y: Double) -> Double {
  let tiny = 1.0e-300
  func nonZero(_ value: Double) -> Double { abs(value) < tiny ? tiny : value }

  let offset = 1 - SaddlePoint.difference(b, x, a, y)  // a·y − b·x + 1
  func denominator(_ m: Double) -> Double {
    m + m * (b - m) * x / (a + 2 * m - 1)
      + (a + m) * (offset + m * (1 + y)) / (a + 2 * m + 1)
  }

  // The term for m = 0 without its middle part, which is 0/0 for a = 1.
  var fraction = nonZero(a * offset / (a + 1))
  var c = fraction
  var d = 0.0

  for m in 1...maxTerms {
    let dm = Double(m)
    let width = a + 2 * dm - 1
    let numerator =
      ((a + dm - 1) / width) * ((a + b + dm - 1) / width) * dm * (b - dm) * x * x
    let term = denominator(dm)
    d = 1 / nonZero(term + numerator * d)
    c = nonZero(term + numerator / c)
    let factor = c * d
    fraction *= factor
    if abs(factor - 1) < 1.0e-15 { break }
  }

  return betaPowerTerm(a, b, x: x, y: y) / fraction
}

/// x^a·y^b / B(a,b)
func betaPowerTerm(_ a: Double, _ b: Double, x: Double, y: Double) -> Double {
  let total = a + b
  let difference = SaddlePoint.difference(b, x, a, y)  // (a+b)·x − a
  let exponent =
    SaddlePoint.stirlingError(a) + SaddlePoint.stirlingError(b)
    - SaddlePoint.stirlingError(total)
    + SaddlePoint.deviance(a, mean: total * x, difference: difference)
    + SaddlePoint.deviance(b, mean: total * y, difference: -difference)
  return Darwin.exp(-exponent) * Darwin.sqrt(a / total * b / (2 * .pi))
}

/// Leading terms of the uniform expansion of I_x(a,b) for large a and b (DLMF 8.18.9).
private func uniformBeta(_ a: Double, _ b: Double, x: Double, y: Double) -> Double {
  let total = a + b
  // Parameters of this size give a step at x = a/(a+b), which depends on their ratio only.
  if total.isInfinite { return uniformBeta(a / 4, b / 4, x: x, y: y) }
  let difference = SaddlePoint.difference(b, x, a, y)
  let deviance =
    SaddlePoint.deviance(a, mean: total * x, difference: difference)
    + SaddlePoint.deviance(b, mean: total * y, difference: -difference)
  let z = (difference < 0 ? -1.0 : 1.0) * Darwin.sqrt(2 * deviance)

  let correction: Double
  if abs(z) < 1e-3 {
    correction = (b - a) / total / (3 * (a / total * b).squareRoot())
  } else {
    correction = 1 / z - (a / total * b).squareRoot() / difference
  }
  return 0.5 * Darwin.erfc(-z / 2.0.squareRoot())
    + Darwin.exp(-deviance) / (2 * .pi).squareRoot() * correction
}

// MARK: - Incomplete gamma

/// Lower regularized incomplete gamma function P(a, x)
/// P(a,x) = γ(a,x) / Γ(a)
public func gammainc(_ a: Double, _ x: Double) -> Double {
  regularizedGamma(a, x).lower
}

/// Upper regularized incomplete gamma function Q(a, x) = 1 - P(a, x)
///
/// Evaluated directly where Q is the smaller of the two, so a far tail keeps its digits.
public func gammaincc(_ a: Double, _ x: Double) -> Double {
  regularizedGamma(a, x).upper
}

/// P(a,x) and Q(a,x); the smaller one is computed, the other is its complement.
private func regularizedGamma(_ a: Double, _ x: Double) -> (lower: Double, upper: Double) {
  guard a > 0, x >= 0, a.isFinite || x.isFinite else { return (.nan, .nan) }
  if x == 0 || a.isInfinite { return (0, 1) }
  if x.isInfinite { return (1, 0) }

  if a > uniformLimit && abs(x - a) < 0.3 * a {
    return uniformGamma(a, x)
  }
  if x < a + 1 {
    if a < 0.5 {
      let upper = smallShapeUpper(a, x)
      return upper < 0.5 ? (1 - upper, upper) : (gammaSeries(a, x), upper)
    }
    let lower = gammaSeries(a, x)
    return (lower, 1 - lower)
  }
  let upper = gammaFraction(a, x)
  return (1 - upper, upper)
}

/// P(a,x) by its series; every term is positive and smaller than the one before.
private func gammaSeries(_ a: Double, _ x: Double) -> Double {
  var sum = 1.0
  var term = 1.0
  for n in 1...maxTerms {
    term *= x / (a + Double(n))
    sum += term
    if term < sum * 1.0e-16 { break }
  }
  return sum * SaddlePoint.poissonWeight(a, mean: x)
}

/// Q(a,x) for a < ½ and x < a + 1. P is close to 1 for small a, so 1 − P has few digits.
///
/// P = x^a/Γ(1+a) · (1 + a·Σ (−x)ⁿ/(n!(a+n))); both parts of 1 − P are formed without the 1.
private func smallShapeUpper(_ a: Double, _ x: Double) -> Double {
  var sum = 0.0
  var power = 1.0
  for n in 1...60 {
    power *= -x / Double(n)
    let term = power / (a + Double(n))
    sum += term
    if abs(term) <= abs(sum) * 1.0e-17 { break }
  }
  let exponent = a * Darwin.log(x) - logGammaOnePlus(a)
  return -Darwin.expm1(exponent) - Darwin.exp(exponent) * a * sum
}

/// ζ(k)/k for k = 2…16.
private let zetaOverIndex = (2...16).map { zeta(Double($0)) / Double($0) }

/// ln Γ(1+a) for 0 < a < ½, with its digits for small a, where 1 + a has lost those of a.
private func logGammaOnePlus(_ a: Double) -> Double {
  guard a < 0.1 else { return Darwin.lgamma(1 + a) }
  // −γa + Σ ζ(k)·(−a)^k / k
  let sum = zetaOverIndex.reversed().reduce(0) { -a * ($0 + $1) }
  return -a * (MathConstants.eulerGamma + sum)
}

/// Q(a,x) by its continued fraction (DLMF 8.9.2), Lentz's method.
private func gammaFraction(_ a: Double, _ x: Double) -> Double {
  let tiny = 1.0e-300
  func nonZero(_ value: Double) -> Double { abs(value) < tiny ? tiny : value }

  var b = x + 1 - a
  var c = 1 / tiny
  var d = 1 / b
  var h = d

  for i in 1...maxTerms {
    let an = -Double(i) * (Double(i) - a)
    b += 2
    d = 1 / nonZero(an * d + b)
    c = nonZero(b + an / c)
    let factor = d * c
    h *= factor
    if abs(factor - 1) < 1.0e-15 { break }
  }

  // x^a·e^(−x)/Γ(a) = a · x^a·e^(−x)/Γ(a+1)
  return a * SaddlePoint.poissonWeight(a, mean: x) * h
}

/// Leading terms of the uniform expansion for large a (DLMF 8.12.3, 8.12.4).
private func uniformGamma(_ a: Double, _ x: Double) -> (lower: Double, upper: Double) {
  let difference = x - a
  let deviance = SaddlePoint.deviance(a, mean: x, difference: difference)
  let z = (difference < 0 ? -1.0 : 1.0) * Darwin.sqrt(2 * deviance)

  let correction =
    abs(z) < 1e-3 ? -1 / (3 * a.squareRoot()) : a.squareRoot() / difference - 1 / z
  let remainder = Darwin.exp(-deviance) / (2 * .pi).squareRoot() * correction
  return (
    0.5 * Darwin.erfc(-z / 2.0.squareRoot()) - remainder,
    0.5 * Darwin.erfc(z / 2.0.squareRoot()) + remainder
  )
}
