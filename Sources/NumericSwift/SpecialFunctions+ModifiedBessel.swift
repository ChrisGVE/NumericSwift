//
//  SpecialFunctions+ModifiedBessel.swift
//  NumericSwift
//
//  Modified Bessel functions of integer order.
//
//  Licensed under the Apache License, Version 2.0.
//

import Darwin

/// Partial results are divided by 2^rescaleExponent when they pass `rescaleThreshold`,
/// so that a finite value is found also when a factor of it is out of range.
private let rescaleThreshold = 0x1p800
private let rescaleExponent = 800

// MARK: - First kind

/// Modified Bessel function of the first kind: Iₙ(x)
///
/// Evaluated by its power series. All terms are positive, so no digits cancel; about x/2
/// of them are needed. The relative error grows with the order: up to about 3e-12 at 1e4 and
/// 1e-9 at 1e6.
public func besseli(_ n: Int, _ x: Double) -> Double {
  // `abs(Int.min)` traps; an order outside Int32 range is not meaningful → NaN.
  guard let order = Int32(exactly: n), x.isFinite else { return .nan }
  let absN = Int(order.magnitude)

  if x == 0 {
    return absN == 0 ? 1.0 : 0.0
  }

  let result = besseliSeries(absN, abs(x))

  // Iₙ is even in x for even n and odd in x for odd n: Iₙ(−x) = (−1)ⁿ Iₙ(x).
  if x < 0 && absN % 2 != 0 {
    return -result
  }
  return result
}

/// Iₙ(x) = (x/2)ⁿ/n! · Σ (x²/4)ᵏ / (k!·(n+1)…(n+k)), for n ≥ 0 and x > 0.
private func besseliSeries(_ n: Int, _ x: Double) -> Double {
  let order = Double(n)
  let halfX = x / 2

  // Leading term of the expansion for large order: far outside the range of Double the
  // answer is known without summing.
  let root = Darwin.hypot(order, x)
  let logEstimate =
    root + order * Darwin.log(x / (order + root)) - 0.5 * Darwin.log(2 * .pi * root)
  if logEstimate > 712 { return .infinity }
  if logEstimate < -750 && n > 0 { return 0 }

  // ln((x/2)ⁿ/n!) and the factor 1/√(2πn) that Stirling's formula leaves outside it.
  var logScale: Double
  var amplitude = 1.0
  if n < 10 {
    logScale = order * Darwin.log(halfX) - Darwin.lgamma(order + 1)
  } else {
    logScale =
      halfX - SaddlePoint.stirlingError(order)
      - SaddlePoint.deviance(order, mean: halfX, difference: halfX - order)
    amplitude = 1 / (2 * .pi * order).squareRoot()
  }

  var sum = 1.0
  var term = 1.0
  var k = 0.0
  repeat {
    k += 1
    term *= (halfX / k) * (halfX / (order + k))
    sum += term
    if sum > rescaleThreshold {
      sum = scalbn(sum, -rescaleExponent)
      term = scalbn(term, -rescaleExponent)
      logScale += Double(rescaleExponent) * M_LN2
    }
  } while term > sum * 1.0e-17

  // In two halves: the exponential alone can overflow where the product does not.
  let half = Darwin.exp(logScale / 2)
  return half * (amplitude * sum) * half
}

// MARK: - Second kind

/// Modified Bessel function of the second kind: Kₙ(x)
/// Note: Kₙ(x) is undefined for x ≤ 0
///
/// K₀ and K₁ come from their series for x ≤ 2 and from Steed's continued fraction above.
/// Higher orders follow by upward recurrence, which is stable for Kₙ.
public func besselk(_ n: Int, _ x: Double) -> Double {
  // `abs(Int.min)` traps; an order outside Int32 range is not meaningful → NaN.
  guard let order = Int32(exactly: n) else { return .nan }
  guard !x.isNaN else { return .nan }
  guard x > 0 else { return .infinity }
  // Below the smallest positive number for every order in range.
  if x > 1.0e15 { return 0 }

  // The value is previous/current · 2^exponent.
  var previous: Double
  var current: Double
  var exponent = 0
  if x <= 2 {
    previous = besselk0Small(x)
    current = besselk1Small(x)
  } else {
    (previous, current) = besselkScaled(x)
    // e^(−x) = 2^exponent · e^remainder, with ln 2 in two parts.
    let count = (-x / M_LN2).rounded(.down)
    let remainder = fma(-count, M_LN2, -x) - count * 2.319046813846299e-17
    let factor = Darwin.exp(remainder)
    previous *= factor
    current *= factor
    exponent = Int(count)
  }

  let absN = Int(order.magnitude)
  if absN == 0 { return scalbn(previous, exponent) }

  // Leading term of the expansion for large order: far outside the range of Double the
  // answer is known without the recurrence.
  let root = Darwin.hypot(Double(absN), x)
  let logEstimate =
    -root - Double(absN) * Darwin.log(x / (Double(absN) + root))
    + 0.5 * Darwin.log(.pi / (2 * root))
  if logEstimate > 712 { return .infinity }
  if logEstimate < -750 { return 0 }

  for m in 1..<max(absN, 1) {
    let next = previous + (2 * Double(m) / x) * current
    previous = current
    current = next
    if current > rescaleThreshold {
      if current.isInfinite { return .infinity }
      previous = scalbn(previous, -rescaleExponent)
      current = scalbn(current, -rescaleExponent)
      exponent += rescaleExponent
      // Kₙ grows with n: past the range of Double it stays there.
      if exponent > 1100 { return .infinity }
    }
  }
  return scalbn(current, exponent)
}

/// e^x·K₀(x) and e^x·K₁(x) for x ≥ 2: Steed's algorithm for the second continued fraction
/// of Temme (Numerical Recipes, section 6.7, with order 0).
private func besselkScaled(_ x: Double) -> (k0: Double, k1: Double) {
  let a1 = 0.25
  var b = 2 * (1 + x)
  var d = 1 / b
  var h = d
  var delta = d
  var q1 = 0.0
  var q2 = 1.0
  var c = a1
  var q = a1
  var a = -a1
  var s = 1 + q * delta

  for i in 2...10_000 {
    a -= Double(2 * (i - 1))
    c = -a * c / Double(i)
    let qNext = (q1 - b * q2) / a
    q1 = q2
    q2 = qNext
    q += c * qNext
    b += 2
    d = 1 / (b + a * d)
    delta = (b * d - 1) * delta
    h += delta
    let change = q * delta
    s += change
    if abs(change) < abs(s) * 1.0e-16 { break }
  }

  let k0 = (.pi / (2 * x)).squareRoot() / s
  return (k0, k0 * (x + 0.5 - a1 * h) / x)
}

private func besselk0Small(_ x: Double) -> Double {
  let halfX = x / 2.0
  let quarterX2 = halfX * halfX
  let gamma = MathConstants.eulerGamma

  let i0 = besseliSeries(0, x)

  var sum = 0.0
  var term = 1.0
  var psi = -gamma

  sum += term * psi

  for k in 1...50 {
    psi += 1.0 / Double(k)
    term *= quarterX2 / Double(k * k)
    sum += term * psi
    if abs(term) < 1.0e-15 * abs(sum) {
      break
    }
  }

  return -Darwin.log(halfX) * i0 + sum
}

private func besselk1Small(_ x: Double) -> Double {
  let halfX = x / 2.0
  let quarterX2 = halfX * halfX
  let gamma = MathConstants.eulerGamma

  let i1 = besseliSeries(1, x)

  var sum = 0.0
  var term = halfX
  var psiK = -gamma
  var psiK1 = 1.0 - gamma

  sum += term * (psiK + psiK1) / 2.0

  for k in 1...50 {
    psiK += 1.0 / Double(k)
    psiK1 += 1.0 / Double(k + 1)
    term *= quarterX2 / (Double(k) * Double(k + 1))
    sum += term * (psiK + psiK1) / 2.0
    if abs(term) < 1.0e-15 * abs(sum) {
      break
    }
  }

  return Darwin.log(halfX) * i1 + 1.0 / x - sum
}
