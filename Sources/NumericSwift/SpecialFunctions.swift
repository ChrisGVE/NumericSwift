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

// MARK: - Beta Functions

/// Beta function B(a,b) = Γ(a)Γ(b)/Γ(a+b)
public func beta(_ a: Double, _ b: Double) -> Double {
  Darwin.exp(lgamma(a) + lgamma(b) - lgamma(a + b))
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
