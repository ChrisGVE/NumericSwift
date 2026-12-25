//
//  SpecialFunctions+Zeta.swift
//  NumericSwift
//
//  Riemann zeta function for real and complex arguments, by Euler–Maclaurin summation
//  (DLMF 25.2.10) and the functional equation.
//
//  Licensed under the Apache License, Version 2.0.
//

import Darwin

/// B₂ₖ / (2k)! for k = 1…10.
private let bernoulliOverFactorial: [Double] = {
  let bernoulli: [Double] = [
    1.0 / 6, -1.0 / 30, 1.0 / 42, -1.0 / 30, 5.0 / 66,
    -691.0 / 2730, 7.0 / 6, -3617.0 / 510, 43867.0 / 798, -174611.0 / 330,
  ]
  var factorial = 1.0
  return bernoulli.enumerated().map { index, value in
    factorial *= Double((2 * index + 1) * (2 * index + 2))
    return value / factorial
  }
}()

/// Real part below which the functional equation is used. Between it and 0, 1 − s would lie
/// next to the pole at 1 and round, while the summation holds there as well.
private let reflectionLimit = -0.5

// MARK: - Real argument

/// Riemann zeta function ζ(s): Σ_{n=1}^∞ 1/n^s for s > 1, and its analytic continuation
/// elsewhere. Returns +∞ at the pole s = 1.
public func zeta(_ s: Double) -> Double {
  if s == 1 {
    return .infinity
  }
  if s == 0 {
    return -0.5
  }

  if s < reflectionLimit {
    if s.truncatingRemainder(dividingBy: 2) == 0 {
      return 0
    }
    let t: Double = 1.0 - s
    let sinTerm: Double = Darwin.sin(Double.pi * s / 2.0)
    if sinTerm == 0 { return 0 }
    let zt: Double = zeta(t)
    // Functional equation in log-space: tgamma(t) overflows to Inf for t > 171
    // (s < −170) while the product stays finite. Carry magnitude in logs, sign
    // separately (zeta(t) > 0 for t > 1, so only sinTerm sets the sign).
    let logMag: Double =
      s * Darwin.log(2.0) + (s - 1.0) * Darwin.log(Double.pi)
      + lgamma(t) + Darwin.log(abs(sinTerm)) + Darwin.log(zt)
    let sign: Double = sinTerm < 0 ? -1.0 : 1.0
    return sign * Darwin.exp(logMag)
  }

  if s < 1 {
    // The sum and the integral grow with the number of terms and nearly cancel here, so
    // few terms keep more digits. The remainder is below 1e-30 with 10 already.
    return zetaEulerMaclaurin(s, terms: 10)
  }

  if s < 10 {
    return zetaEulerMaclaurin(s, terms: 100)
  } else {
    var sum = 1.0
    for n in 2...100 {
      let term = Darwin.pow(Double(n), -s)
      sum += term
      if term < 1e-15 * sum {
        break
      }
    }
    return sum
  }
}

private func zetaEulerMaclaurin(_ s: Double, terms: Int) -> Double {
  let last = Double(terms)
  var sum = 0.0
  for n in 1...terms {
    sum += Darwin.pow(Double(n), -s)
  }

  let lastPower = Darwin.pow(last, -s)
  sum += last * lastPower / (s - 1)
  sum -= 0.5 * lastPower

  // s(s+1)…(s+2k−2) / N^(s+2k−1)
  var rising = s * lastPower / last
  for (index, coefficient) in bernoulliOverFactorial.enumerated() {
    let term = coefficient * rising
    sum += term
    if abs(term) < 1e-17 * abs(sum) { break }
    let k2 = Double(2 * index + 1)
    rising *= (s + k2) * (s + k2 + 1) / (last * last)
  }
  return sum
}

// MARK: - Complex argument

/// Largest |Im s| for which ``czeta(_:)`` is evaluated. The work grows with |Im s|.
private let czetaImaginaryLimit = 1.0e7

/// Complex Riemann zeta function ζ(s)
///
/// The number of terms grows with |Im s|, and so does the relative error: about 1e-11 at
/// |Im s| = 1e3 and 1e-9 at 1e6. Above |Im s| = 1e7 the function returns NaN, as
/// `scipy.special.zeta` does above its own limit of 1e9.
public func czeta(_ s: Complex) -> Complex {
  // Special case: pole at s = 1
  if s.isReal(tolerance: 1e-15) && abs(s.re - 1) < 1e-15 {
    return Complex(re: .infinity, im: 0)
  }

  // Pure real case
  if s.isReal(tolerance: 1e-15) {
    return Complex(zeta(s.re))
  }

  guard s.re.isFinite, abs(s.im) <= czetaImaginaryLimit else {
    return Complex(re: .nan, im: .nan)
  }

  // ζ(s̄) is the conjugate of ζ(s), so only the upper half plane is evaluated.
  if s.im < 0 {
    let mirrored = czeta(Complex(re: s.re, im: -s.im))
    return Complex(re: mirrored.re, im: -mirrored.im)
  }

  if s.re < reflectionLimit {
    return czetaReflection(s)
  }

  return czetaEulerMaclaurin(s)
}

/// ζ(s) = 2·(2π)^(s−1)·sin(πs/2)·Γ(1−s)·ζ(1−s), for Im s > 0.
///
/// In logarithms: sin and Γ leave the range of Double in opposite directions for large Im s.
private func czetaReflection(_ s: Complex) -> Complex {
  let halfPiS: Complex = (Double.pi / 2.0) * s
  let logSine: Complex
  if halfPiS.im < 20 {
    logSine = halfPiS.sin.log
  } else {
    // sin w = (i/2)·e^(−iw)·(1 − e^(2iw)), and the last factor is 1 here.
    logSine = Complex(re: halfPiS.im - Darwin.log(2.0), im: Double.pi / 2 - halfPiS.re)
  }

  let mirrored = Complex.one - s
  let logFactor: Complex =
    (s - 1.0) * Darwin.log(2 * Double.pi) + logSine + clgamma(mirrored)
  return 2.0 * logFactor.exp * czetaEulerMaclaurin(mirrored)
}

/// Euler–Maclaurin summation for Re s ≥ −½, s ≠ 1. The number of terms is chosen so that
/// each correction is smaller than the one before by a factor of about 40.
private func czetaEulerMaclaurin(_ s: Complex) -> Complex {
  /// n^(−s)
  func power(_ n: Double) -> Complex {
    let logN = Darwin.log(n)
    let magnitude = Darwin.exp(-s.re * logN)
    let angle = -s.im * logN
    return Complex(re: magnitude * Darwin.cos(angle), im: magnitude * Darwin.sin(angle))
  }

  let terms = 10 + Int(abs(s.im).rounded(.up))
  let last = Double(terms)

  // From the smallest term to the largest.
  var sum = Complex.zero
  for n in stride(from: terms - 1, through: 1, by: -1) {
    sum = sum + power(Double(n))
  }

  let lastPower = power(last)
  sum = sum + last * lastPower / (s - 1.0)
  sum = sum + 0.5 * lastPower

  // All corrections are added: for a small s they are proportional to s, so one that is
  // negligible beside the whole sum still counts in its small imaginary part.
  var rising: Complex = s * lastPower / last
  for (index, coefficient) in bernoulliOverFactorial.enumerated() {
    sum = sum + coefficient * rising
    let k2 = Double(2 * index + 1)
    rising = rising * (s + k2) * (s + (k2 + 1)) / (last * last)
  }
  return sum
}
