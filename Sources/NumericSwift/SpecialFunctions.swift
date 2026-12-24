//
//  SpecialFunctions.swift
//  NumericSwift
//
//  Special mathematical functions following scipy.special patterns.
//  Includes error functions, Bessel functions, gamma functions,
//  elliptic integrals, and more.
//
//  Licensed under the Apache License, Version 2.0.
//

import Foundation

// MARK: - Error Functions

/// Error function erf(x) = (2/√π) ∫₀ˣ e^(-t²) dt
public func erf(_ x: Double) -> Double {
  Darwin.erf(x)
}

/// Complementary error function erfc(x) = 1 - erf(x)
public func erfc(_ x: Double) -> Double {
  Darwin.erfc(x)
}

/// Inverse error function.
/// Returns y such that erf(y) = x. Domain: x ∈ (-1, 1)
///
/// Uses Winitzki approximation for initial guess followed by Halley refinement.
/// The relative error against SciPy is below 1e-14 up to `|x| = 0.9999` and grows
/// towards ±1, where `1 − |x|` has few digits left: about 1e-13 at `1 − 1e-6`,
/// 1e-9 at `1 − 1e-10` and 1e-6 at `1 − 1e-12`. See ``erfinvDiagnosed(_:)``.
public func erfinv(_ x: Double) -> Double {
  guard x > -1 && x < 1 else {
    if x == -1 { return -.infinity }
    if x == 1 { return .infinity }
    return .nan
  }
  if x == 0 { return 0 }

  let a = abs(x)

  // Winitzki approximation for initial guess
  // Based on: S. Winitzki, "A handy approximation for the error function and its inverse" (2008)
  let a2 = a * a
  let lnTerm = Darwin.log(1.0 - a2)
  let c = 2.0 / (.pi * 0.147) + lnTerm / 2.0
  let sqrtTerm = Darwin.sqrt(c * c - lnTerm / 0.147)
  var w = Darwin.sqrt(sqrtTerm - c)

  // Halley refinement for full double precision
  // Uses cubic convergence: w_new = w - f/(f' - f*f''/(2*f'))
  // where f(w) = erf(w) - a, f' = (2/sqrt(pi)) * exp(-w^2), f'' = -2w * f'
  let twoOverSqrtPi = 1.1283791670955126  // 2/sqrt(pi)

  for _ in 0..<4 {
    let erfW = Darwin.erf(w)
    let expW2 = Darwin.exp(-w * w)
    let f = erfW - a
    let fp = twoOverSqrtPi * expW2
    let fpp = -2.0 * w * fp
    let delta = f / (fp - f * fpp / (2.0 * fp))
    w -= delta
    if abs(delta) < 1e-16 * abs(w) { break }
  }

  return x >= 0 ? w : -w
}

/// Inverse complementary error function
/// Returns y such that erfc(y) = x. Domain: x ∈ (0, 2)
public func erfcinv(_ x: Double) -> Double {
  guard x > 0 && x < 2 else { return .nan }
  return erfinv(1.0 - x)
}

/// Argument distance from the unit boundary, `1 − |x|`, beyond which ``erfinv(_:)``'s
/// extreme-tail accuracy degrades below ~8 significant digits.
///
/// For `|x| > 1 − 1e-11` the Winitzki + Halley scheme loses precision in the
/// far tail (CLAUDE.md "Known Limitations" §1: ~5 digits for `|p| > 0.9999`,
/// degrading to total loss as `|x| → 1`). Measured against scipy.special.erfinv:
/// the relative error is ~1e-9 at `|x| = 1 − 1e-10` (still inside the envelope),
/// rises to ~1.5e-6 at `1 − 1e-12`, and diverges (absolute error > 2) by
/// `1 − 1e-15`. The cutoff is placed at `1e-11` so the reliable region (≥8
/// digits) stays in-envelope and the degraded far tail is flagged.
///
/// Public (mirroring ``LinAlg/solveConditionEnvelope``) so a caller can decide
/// in advance whether its `x` is inside the envelope — `1 − |x| < erfinvEnvelopeBoundary`
/// is the exact predicate ``erfinvDiagnosed(_:)`` uses to attach its diagnostic.
public let erfinvEnvelopeBoundary = 1e-11

/// Inverse error function with a recoverable accuracy diagnostic.
///
/// Returns the same value as ``erfinv(_:)`` wrapped in a ``Diagnosed`` so callers
/// can detect the documented extreme-tail precision loss without parsing the
/// numeric result. When `|x| > 1 − ``erfinvEnvelopeBoundary``` the returned
/// ``Diagnosed`` carries an ``NumericDiagnostic/outsideEnvelope(method:reason:)``
/// — the value is still the best-effort `erfinv`, but it may have fewer than ~8
/// correct significant digits in this regime.
///
/// In-envelope inputs (`|x| ≤ 1 − ``erfinvEnvelopeBoundary```) return an empty
/// diagnostic list; their relative error is below 1e-7, and below 1e-14 up to
/// `|x| = 0.9999`.
///
/// - Parameter x: The argument, `x ∈ (−1, 1)`.
/// - Returns: A ``Diagnosed`` pairing `erfinv(x)` with any extreme-tail diagnostic.
public func erfinvDiagnosed(_ x: Double) -> Diagnosed<Double> {
  let value = erfinv(x)
  // Only finite, in-domain arguments can be "outside the envelope"; the bare
  // ±1 / out-of-domain cases already return ±inf / NaN, which carry their own
  // signal and are not flagged here.
  guard x > -1, x < 1, x.isFinite else {
    return Diagnosed(value)
  }
  if 1.0 - abs(x) < erfinvEnvelopeBoundary {
    return Diagnosed(
      value,
      diagnostics: [
        .outsideEnvelope(
          method: "erfinv",
          reason: "|x| > 1 − 1e-11 — far-tail precision degrades below ~8 digits"
        )
      ]
    )
  }
  return Diagnosed(value)
}

// MARK: - Beta Functions

/// Beta function B(a,b) = Γ(a)Γ(b)/Γ(a+b)
public func beta(_ a: Double, _ b: Double) -> Double {
  Darwin.exp(lgamma(a) + lgamma(b) - lgamma(a + b))
}

/// Regularized incomplete beta function I_x(a,b)
/// I_x(a,b) = B(x; a,b) / B(a,b)
public func betainc(_ a: Double, _ b: Double, _ x: Double) -> Double {
  guard x >= 0 && x <= 1 else { return .nan }
  if x <= 0 { return 0 }
  if x >= 1 { return 1 }
  return regularizedIncompleteBeta(a: a, b: b, x: x)
}

/// Internal implementation of regularized incomplete beta
private func regularizedIncompleteBeta(a: Double, b: Double, x: Double) -> Double {
  // For x > (a+1)/(a+b+2), use the symmetry relation
  let symmetryPoint = (a + 1) / (a + b + 2)

  if x > symmetryPoint {
    return 1.0 - regularizedIncompleteBeta(a: b, b: a, x: 1.0 - x)
  }

  let bt: Double
  if x == 0 || x == 1 {
    bt = 0
  } else {
    let logBeta = lgamma(a + b) - lgamma(a) - lgamma(b)
    let logTerm = a * Darwin.log(x) + b * Darwin.log(1 - x)
    bt = Darwin.exp(logBeta + logTerm)
  }

  // Continued fraction using Lentz's method
  let eps = 1.0e-15
  let maxIterations = 200

  var c = 1.0
  var d = 1.0 - (a + b) * x / (a + 1)
  if abs(d) < 1.0e-30 { d = 1.0e-30 }
  d = 1.0 / d
  var h = d

  for m in 1...maxIterations {
    let m2 = 2 * m
    let dm = Double(m)
    let dm2 = Double(m2)

    // Even step
    var aa = dm * (b - dm) * x / ((a + dm2 - 1) * (a + dm2))
    d = 1.0 + aa * d
    if abs(d) < 1.0e-30 { d = 1.0e-30 }
    c = 1.0 + aa / c
    if abs(c) < 1.0e-30 { c = 1.0e-30 }
    d = 1.0 / d
    h *= d * c

    // Odd step
    aa = -(a + dm) * (a + b + dm) * x / ((a + dm2) * (a + dm2 + 1))
    d = 1.0 + aa * d
    if abs(d) < 1.0e-30 { d = 1.0e-30 }
    c = 1.0 + aa / c
    if abs(c) < 1.0e-30 { c = 1.0e-30 }
    d = 1.0 / d
    let del = d * c
    h *= del

    if abs(del - 1.0) < eps {
      break
    }
  }

  return bt * h / a
}

// MARK: - Bessel Functions (First Kind)

/// Bessel function of the first kind, order 0: J₀(x)
public func j0(_ x: Double) -> Double {
  Darwin.j0(x)
}

/// Bessel function of the first kind, order 1: J₁(x)
public func j1(_ x: Double) -> Double {
  Darwin.j1(x)
}

/// Bessel function of the first kind, order n: Jₙ(x)
public func jn(_ n: Int, _ x: Double) -> Double {
  // `Int32(n)` traps for an order outside Int32 range (e.g. Int.min); such orders
  // are not meaningful — return NaN rather than crash.
  guard let order = Int32(exactly: n) else { return .nan }
  return Darwin.jn(order, x)
}

// MARK: - Bessel Functions (Second Kind)

/// Bessel function of the second kind, order 0: Y₀(x)
/// Note: Y₀(x) is undefined for x ≤ 0
public func y0(_ x: Double) -> Double {
  guard x > 0 else { return -.infinity }
  return Darwin.y0(x)
}

/// Bessel function of the second kind, order 1: Y₁(x)
/// Note: Y₁(x) is undefined for x ≤ 0
public func y1(_ x: Double) -> Double {
  guard x > 0 else { return -.infinity }
  return Darwin.y1(x)
}

/// Bessel function of the second kind, order n: Yₙ(x)
/// Note: Yₙ(x) is undefined for x ≤ 0
public func yn(_ n: Int, _ x: Double) -> Double {
  guard x > 0 else { return -.infinity }
  // `Int32(n)` traps for an order outside Int32 range (e.g. Int.min).
  guard let order = Int32(exactly: n) else { return .nan }
  return Darwin.yn(order, x)
}

// MARK: - Modified Bessel Functions

/// Modified Bessel function of the first kind: Iₙ(x)
public func besseli(_ n: Int, _ x: Double) -> Double {
  // `abs(Int.min)` traps; an order outside Int32 range is not meaningful → NaN.
  guard let order = Int32(exactly: n) else { return .nan }
  let absN = Int(order.magnitude)

  if x == 0 {
    return absN == 0 ? 1.0 : 0.0
  }

  let absX = abs(x)

  let result: Double
  if absX <= 20.0 + Double(absN) {
    result = besseliSeries(absN, absX)
  } else {
    result = besseliAsymptotic(absN, absX)
  }

  // Iₙ is even in x for even n and odd in x for odd n: Iₙ(−x) = (−1)ⁿ Iₙ(x).
  if x < 0 && absN % 2 != 0 {
    return -result
  }
  return result
}

private func besseliSeries(_ n: Int, _ x: Double) -> Double {
  let halfX = x / 2.0
  let quarterX2 = halfX * halfX
  let eps = 1.0e-15
  let maxIterations = 200

  // Initial term Γ(n+1) in log-space: pow(halfX, n)/tgamma(n+1) overflows to 0/Inf
  // for n ≥ 171. exp(n·ln(halfX) − lgamma(n+1)) stays finite (halfX > 0 here).
  var term = Foundation.exp(Double(n) * Foundation.log(halfX) - lgamma(Double(n) + 1.0))
  var sum = term

  for k in 1...maxIterations {
    term *= quarterX2 / (Double(k) * Double(n + k))
    sum += term
    if abs(term) < abs(sum) * eps {
      break
    }
  }

  return sum
}

private func besseliAsymptotic(_ n: Int, _ x: Double) -> Double {
  let mu = 4.0 * Double(n * n)
  let x8 = 8.0 * x

  var sum = 1.0
  var term = 1.0
  let eps = 1.0e-15

  for k in 1...10 {
    let k2m1 = Double(2 * k - 1)
    term *= -(mu - k2m1 * k2m1) / (Double(k) * x8)
    let newSum = sum + term
    if abs(term) < abs(sum) * eps {
      break
    }
    sum = newSum
  }

  return Darwin.exp(x) / Darwin.sqrt(2.0 * .pi * x) * sum
}

/// Modified Bessel function of the second kind: Kₙ(x)
/// Note: Kₙ(x) is undefined for x ≤ 0
public func besselk(_ n: Int, _ x: Double) -> Double {
  // `abs(Int.min)` traps; an order outside Int32 range is not meaningful → NaN.
  guard let order = Int32(exactly: n) else { return .nan }
  let absN = Int(order.magnitude)

  guard x > 0 else { return .infinity }

  if x <= 2.0 {
    return besselkSmall(absN, x)
  } else {
    return besselkAsymptotic(absN, x)
  }
}

private func besselkSmall(_ n: Int, _ x: Double) -> Double {
  let k0 = besselk0Small(x)
  if n == 0 { return k0 }

  let k1 = besselk1Small(x)
  if n == 1 { return k1 }

  var kPrev = k0
  var kCurr = k1
  for m in 1..<n {
    let kNext = kPrev + (2.0 * Double(m) / x) * kCurr
    kPrev = kCurr
    kCurr = kNext
  }

  return kCurr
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

private func besselkAsymptotic(_ n: Int, _ x: Double) -> Double {
  let mu = 4.0 * Double(n * n)
  let x8 = 8.0 * x

  var sum = 1.0
  var term = 1.0
  let eps = 1.0e-15

  for k in 1...20 {
    let k2m1 = Double(2 * k - 1)
    term *= (mu - k2m1 * k2m1) / (Double(k) * x8)
    let newSum = sum + term
    if abs(term) < abs(sum) * eps {
      break
    }
    sum = newSum
  }

  return Darwin.sqrt(.pi / (2.0 * x)) * Darwin.exp(-x) * sum
}

// MARK: - Gamma Functions

/// Digamma function ψ(x) = d/dx ln(Γ(x)) = Γ'(x)/Γ(x)
public func digamma(_ x: Double) -> Double {
  var z = x
  var result = 0.0

  // Reflection formula for x < 0.5
  if z < 0.5 {
    return digamma(1.0 - z) - Double.pi / Darwin.tan(Double.pi * z)
  }

  // Recurrence relation to shift to larger value
  while z < 6.0 {
    result -= 1.0 / z
    z += 1.0
  }

  // Asymptotic expansion
  result += Darwin.log(z) - 0.5 / z

  let z2 = 1.0 / (z * z)
  result -= z2 * (1.0 / 12.0 - z2 * (1.0 / 120.0 - z2 * (1.0 / 252.0 - z2 * 1.0 / 240.0)))

  return result
}

/// Alias for digamma function
public func psi(_ x: Double) -> Double {
  digamma(x)
}

/// Lower regularized incomplete gamma function P(a, x)
/// P(a,x) = γ(a,x) / Γ(a)
public func gammainc(_ a: Double, _ x: Double) -> Double {
  guard a > 0 else { return .nan }
  guard x >= 0 else { return .nan }
  if x == 0 { return 0 }

  if x < a + 1 {
    return gammaincSeries(a, x)
  } else {
    return 1.0 - gammaincCF(a, x)
  }
}

/// Upper regularized incomplete gamma function Q(a, x) = 1 - P(a, x)
public func gammaincc(_ a: Double, _ x: Double) -> Double {
  1.0 - gammainc(a, x)
}

private func gammaincSeries(_ a: Double, _ x: Double) -> Double {
  let eps = 1.0e-15
  let maxIterations = 200

  var sum = 1.0 / a
  var term = 1.0 / a

  for n in 1...maxIterations {
    term *= x / (a + Double(n))
    sum += term
    if abs(term) < abs(sum) * eps {
      break
    }
  }

  return sum * Darwin.exp(-x + a * Darwin.log(x) - lgamma(a))
}

private func gammaincCF(_ a: Double, _ x: Double) -> Double {
  let eps = 1.0e-15
  let maxIterations = 200

  var b = x + 1.0 - a
  var c = 1.0 / 1.0e-30
  var d = 1.0 / b
  var h = d

  for i in 1...maxIterations {
    let an = -Double(i) * (Double(i) - a)
    b += 2.0
    d = an * d + b
    if abs(d) < 1.0e-30 { d = 1.0e-30 }
    c = b + an / c
    if abs(c) < 1.0e-30 { c = 1.0e-30 }
    d = 1.0 / d
    let del = d * c
    h *= del
    if abs(del - 1.0) < eps {
      break
    }
  }

  return Darwin.exp(-x + a * Darwin.log(x) - lgamma(a)) * h
}

// MARK: - Elliptic Integrals

/// Complete elliptic integral of the first kind K(m)
/// K(m) = ∫₀^(π/2) 1/√(1 - m·sin²θ) dθ
/// Domain: 0 ≤ m < 1
public func ellipk(_ m: Double) -> Double {
  guard m >= 0 && m < 1 else { return .nan }

  if m == 0 {
    return .pi / 2
  }

  // AGM iteration
  var a = 1.0
  var g = Darwin.sqrt(1.0 - m)
  let eps = 1.0e-15

  while abs(a - g) > eps * abs(a) {
    let aNew = (a + g) / 2.0
    g = Darwin.sqrt(a * g)
    a = aNew
  }

  return .pi / (2.0 * a)
}

/// Complete elliptic integral of the second kind E(m)
/// E(m) = ∫₀^(π/2) √(1 - m·sin²θ) dθ
/// Domain: 0 ≤ m ≤ 1
public func ellipe(_ m: Double) -> Double {
  guard m >= 0 && m <= 1 else { return .nan }

  if m == 0 {
    return .pi / 2
  }
  if m == 1 {
    return 1.0
  }

  var a = 1.0
  var g = Darwin.sqrt(1.0 - m)
  var c = Darwin.sqrt(m)
  var sum = c * c
  var power = 1.0
  let eps = 1.0e-15

  while abs(c) > eps {
    let aNew = (a + g) / 2.0
    c = (a - g) / 2.0
    g = Darwin.sqrt(a * g)
    a = aNew
    power *= 2
    sum += power * c * c
  }

  let k = .pi / (2 * a)
  return k * (1.0 - sum / 2)
}

// MARK: - Riemann Zeta Function

/// Riemann zeta function ζ(s) = Σ_{n=1}^∞ 1/n^s for s > 1
public func zeta(_ s: Double) -> Double {
  if s == 1 {
    return .infinity
  }
  if s == 0 {
    return -0.5
  }

  if s < 0 {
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
      s * Foundation.log(2.0) + (s - 1.0) * Foundation.log(Double.pi)
      + lgamma(t) + Foundation.log(abs(sinTerm)) + Foundation.log(zt)
    let sign: Double = sinTerm < 0 ? -1.0 : 1.0
    return sign * Foundation.exp(logMag)
  }

  if s < 1 {
    let eta = zetaEta(s)
    let factor = 1.0 - Darwin.pow(2, 1 - s)
    return eta / factor
  }

  if s < 10 {
    return zetaDirichlet(s)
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

private func zetaEta(_ s: Double) -> Double {
  var sum = 0.0
  var sign = 1.0
  for k in 1...200 {
    let term = sign / Darwin.pow(Double(k), s)
    sum += term
    sign = -sign
    if abs(term) < 1e-15 * abs(sum) && k > 10 {
      break
    }
  }
  return sum
}

private func zetaDirichlet(_ s: Double) -> Double {
  let N = 100
  var sum = 0.0

  for n in 1...N {
    sum += Darwin.pow(Double(n), -s)
  }

  let Ns = Darwin.pow(Double(N), s)
  let Ns1 = Darwin.pow(Double(N), s - 1)

  sum += 1.0 / ((s - 1) * Ns1)
  sum += 0.5 / Ns

  let bernoulli: [Double] = [
    1.0 / 6, -1.0 / 30, 1.0 / 42, -1.0 / 30, 5.0 / 66,
    -691.0 / 2730, 7.0 / 6, -3617.0 / 510, 43867.0 / 798, -174611.0 / 330,
  ]

  var Npow = Ns * Double(N)

  for (i, b2k) in bernoulli.enumerated() {
    let k2 = 2 * (i + 1)

    var factorial: Double = 1
    for j in 1...k2 {
      factorial *= Double(j)
    }

    var rising: Double = 1
    for j in 0..<(k2 - 1) {
      rising *= (s + Double(j))
    }

    let term = b2k * rising / (factorial * Npow)
    sum += term

    if abs(term) < 1e-16 * abs(sum) {
      break
    }

    Npow *= Double(N) * Double(N)
  }

  return sum
}

// MARK: - Lambert W Function

/// Lambert W function W(x) - principal branch
/// W(x) is the solution to w·e^w = x
/// Domain: x ≥ -1/e ≈ -0.36788
public func lambertw(_ x: Double) -> Double {
  let minVal = -1.0 / Darwin.M_E

  guard x >= minVal else { return .nan }

  if x == 0 {
    return 0
  }
  if x == Darwin.M_E {
    return 1
  }
  if abs(x - minVal) < 1e-15 {
    return -1
  }

  var w: Double
  if x < -0.25 {
    let p = Darwin.sqrt(2.0 * (Darwin.M_E * x + 1.0))
    w = -1.0 + p - p * p / 3.0 + 11.0 * p * p * p / 72.0
  } else if x < 3 {
    w = 0.5 * Darwin.log(1 + x)
    if w < 0 { w = 0 }
  } else {
    let lnx = Darwin.log(x)
    let lnlnx = Darwin.log(lnx)
    w = lnx - lnlnx + lnlnx / lnx
  }

  let eps = 1e-15
  let maxIterations = 50

  for _ in 0..<maxIterations {
    let ew = Darwin.exp(w)
    let wew = w * ew
    let f = wew - x
    let fp = ew * (w + 1)

    let correction = f * fp / (fp * fp - f * ew * (w + 2) / 2)
    w -= correction

    if abs(correction) < eps * (1 + abs(w)) {
      break
    }
  }

  return w
}

// MARK: - Complex Gamma Function

/// Lanczos coefficients for g=7, n=9
private let lanczosCoeffs: [Double] = [
  0.99999999999980993,
  676.5203681218851,
  -1259.1392167224028,
  771.32342877765313,
  -176.61502916214059,
  12.507343278686905,
  -0.13857109526572012,
  9.9843695780195716e-6,
  1.5056327351493116e-7,
]

/// Complex gamma function Γ(z)
public func cgamma(_ z: Complex) -> Complex {
  if z.im == 0 && z.re > 0 {
    return Complex(Darwin.tgamma(z.re))
  }

  // Reflection formula for Re(z) < 0.5
  if z.re < 0.5 {
    // sin(π·z) via Euler formula
    let piZ: Complex = Double.pi * z
    let posExp: Complex = (Complex.i * piZ).exp
    let negExp: Complex = (-Complex.i * piZ).exp
    let sinPiZ: Complex = (posExp - negExp) / (2.0 * Complex.i)

    // Γ(1-z)
    let g1z: Complex = cgammaPositive(Complex.one - z)

    // π / (sin(πz) · Γ(1-z))
    let denom: Complex = sinPiZ * g1z
    return Double.pi / denom
  }

  return cgammaPositive(z)
}

private func cgammaPositive(_ z: Complex) -> Complex {
  let g = 7.0
  let zShifted = z - 1

  // Sum of Lanczos series
  var sum = Complex(lanczosCoeffs[0])

  for i in 1..<lanczosCoeffs.count {
    let denom: Complex = zShifted + Double(i)
    let term: Complex = Complex(lanczosCoeffs[i]) / denom
    sum = sum + term
  }

  // t = z + g + 0.5
  let t: Complex = zShifted + (g + 0.5)

  // sqrt(2π) · t^(z+0.5) · e^(-t) · sum
  let sqrt2pi: Double = Darwin.sqrt(2.0 * Double.pi)

  let exponent: Complex = zShifted + 0.5
  let power: Complex = t.pow(exponent)
  let expNegT: Complex = (-t).exp

  let partial: Complex = power * expNegT
  return Complex(sqrt2pi) * partial * sum
}

/// Complex log-gamma function ln(Γ(z))
public func clgamma(_ z: Complex) -> Complex {
  if z.re < 0.5 {
    // log(Γ(z)) = log(π) - log(sin(πz)) - log(Γ(1-z))
    let piZ: Complex = Double.pi * z
    let posExp: Complex = (Complex.i * piZ).exp
    let negExp: Complex = (-Complex.i * piZ).exp
    let sinPiZ: Complex = (posExp - negExp) / (2.0 * Complex.i)

    let lgZ: Complex = clgammaPositive(Complex.one - z)

    let logPi: Complex = Complex(Darwin.log(Double.pi))
    return logPi - sinPiZ.log - lgZ
  }

  return clgammaPositive(z)
}

private func clgammaPositive(_ z: Complex) -> Complex {
  let g = 7.0
  let zShifted = z - 1

  var sum = Complex(lanczosCoeffs[0])

  for i in 1..<lanczosCoeffs.count {
    sum = sum + lanczosCoeffs[i] / (zShifted + Double(i))
  }

  let t = zShifted + g + 0.5

  let halfLog2pi: Double = 0.5 * Darwin.log(2.0 * Double.pi)

  // (z + 0.5) · log(t) - t + log(sum)
  let exponent: Complex = zShifted + 0.5
  let term: Complex = exponent * t.log

  let result: Complex = Complex(halfLog2pi) + term - t + sum.log
  return result
}

// MARK: - Complex Zeta Function

/// Complex Riemann zeta function ζ(s)
public func czeta(_ s: Complex) -> Complex {
  // Special case: pole at s = 1
  if s.isReal(tolerance: 1e-15) && abs(s.re - 1) < 1e-15 {
    return Complex(re: .infinity, im: 0)
  }

  // Pure real case
  if s.isReal(tolerance: 1e-15) {
    return Complex(zeta(s.re))
  }

  // For Re(s) < 0.5, use reflection formula
  if s.re < 0.5 {
    return czetaReflection(s)
  }

  return czetaDirichlet(s)
}

private func czetaReflection(_ s: Complex) -> Complex {
  // ζ(s) = 2^s · π^(s-1) · sin(πs/2) · Γ(1-s) · ζ(1-s)

  let twoS: Complex = Complex(2.0).pow(s)
  let piS1: Complex = Complex(Double.pi).pow(s - 1.0)

  // sin(πs/2)
  let halfPiS: Complex = (Double.pi / 2.0) * s
  let sinHalfPiS: Complex = halfPiS.sin

  // Γ(1-s)
  let gamma1s: Complex = cgamma(Complex.one - s)

  // ζ(1-s)
  let zeta1s: Complex = czetaDirichlet(Complex.one - s)

  let partial1: Complex = twoS * piS1
  let partial2: Complex = partial1 * sinHalfPiS
  let partial3: Complex = partial2 * gamma1s
  return partial3 * zeta1s
}

private func czetaDirichlet(_ s: Complex) -> Complex {
  // Use eta function approach
  let eta = czetaEta(s)

  // 2^(1-s)
  let twoFactor: Complex = Complex(2.0).pow(Complex.one - s)

  // 1 - 2^(1-s)
  let denom = Complex.one - twoFactor

  if denom.abs < 1e-30 {
    return Complex(re: .infinity, im: 0)
  }

  return eta / denom
}

private func czetaEta(_ s: Complex) -> Complex {
  var sum = Complex.zero
  var sign = 1.0

  let maxTerms = 500

  for n in 1...maxTerms {
    let nDouble: Double = Double(n)

    // n^(-s)
    let nComplex: Complex = Complex(nDouble).pow(-s)
    let term: Complex = Complex(sign) * nComplex

    sum = sum + term

    let termMag = term.abs
    let sumMag = sum.abs
    if termMag < 1e-15 * sumMag && n > 50 {
      break
    }

    sign = -sign
  }

  return sum
}
