//
//  SpecialFunctions+InverseError.swift
//  NumericSwift
//
//  Inverse error function and inverse complementary error function.
//
//  Licensed under the Apache License, Version 2.0.
//

import Darwin

/// 2/√π
private let twoOverSqrtPi = 1.1283791670955126

/// Inverse error function.
/// Returns y such that erf(y) = x. Domain: x ∈ (-1, 1)
///
/// The relative error against SciPy is below 1e-14 on the whole domain, up to the numbers of
/// type `Double` next to ±1. For an argument closer to 1 than that, use ``erfcinv(_:)`` with
/// the distance to 1.
public func erfinv(_ x: Double) -> Double {
  guard x > -1 && x < 1 else {
    if x == -1 { return -.infinity }
    if x == 1 { return .infinity }
    return .nan
  }
  let a = abs(x)
  // 1 − a is exact from ½ on.
  let w = a < 0.5 ? centralErfInverse(a) : tailErfcInverse(1 - a)
  return x < 0 ? -w : w
}

/// Inverse complementary error function
/// Returns y such that erfc(y) = x. Domain: x ∈ (0, 2); 0 and 2 give ±∞.
///
/// The relative error against SciPy is below 1e-14, also for the smallest x.
public func erfcinv(_ x: Double) -> Double {
  guard x > 0 && x < 2 else {
    if x == 0 { return .infinity }
    if x == 2 { return -.infinity }
    return .nan
  }
  // 1 − x is exact from ½ on.
  return x < 0.5 ? tailErfcInverse(x) : erfinv(1 - x)
}

/// Solves erf(w) = a for 0 ≤ a < ½, by Halley's method.
private func centralErfInverse(_ a: Double) -> Double {
  var w = a / twoOverSqrtPi
  for _ in 0..<8 {
    let newton = (Darwin.erf(w) - a) / (twoOverSqrtPi * Darwin.exp(-w * w))
    let step = newton / (1 + w * newton)
    w -= step
    if abs(step) <= 1e-16 * w { break }
  }
  return w
}

/// Solves erfc(w) = q for 0 < q ≤ ½, by Newton's method on ln erfc, which is nearly a parabola.
/// Comparing erfc(w) with q keeps the digits that erf(w) − (1 − q) loses.
private func tailErfcInverse(_ q: Double) -> Double {
  if q < 1e-290 { return farErfcInverse(q) }
  // First estimate: S. Winitzki, "A handy approximation for the error function and its
  // inverse" (2008), with ln(1 − x²) = ln(q·(2 − q)).
  let logTerm = Darwin.log(q) + Darwin.log(2 - q)
  let c = 2 / (.pi * 0.147) + logTerm / 2
  var w = ((c * c - logTerm / 0.147).squareRoot() - c).squareRoot()
  for _ in 0..<20 {
    let tail = Darwin.erfc(w)
    let step = Darwin.log(tail / q) * tail / (twoOverSqrtPi * Darwin.exp(-w * w))
    w += step
    if abs(step) <= 1e-16 * w { break }
  }
  return w
}

/// Solves erfc(w) = q for q < 1e-290, where erfc(w) comes close to the smallest positive number
/// and has few digits or none. Its logarithm is taken from the asymptotic series (DLMF 7.12.1).
/// The first omitted term is below 1e-14, because w > 25, and moves w by less than 1e-16.
private func farErfcInverse(_ q: Double) -> Double {
  let logQ = Darwin.log(q)
  var w = (-logQ).squareRoot()
  for _ in 0..<20 {
    let r = 1 / (2 * w * w)
    let series = -r * (1 - 3 * r * (1 - 5 * r * (1 - 7 * r * (1 - 9 * r))))
    let logTail = -w * w - Darwin.log(w * Double.pi.squareRoot()) + Darwin.log1p(series)
    let step = (logTail - logQ) / (2 * w)
    w += step
    if abs(step) <= 1e-16 * w { break }
  }
  return w
}

/// Distance of the argument from ±1, `1 − |x|`, below which ``erfinvDiagnosed(_:)`` reports
/// a loss of precision. It is 0 because ``erfinv(_:)`` has none: its relative error is below
/// 1e-14 for every argument.
public let erfinvEnvelopeBoundary = 0.0

/// Inverse error function in the form of the functions that report their limits.
///
/// Returns the value of ``erfinv(_:)`` in a ``Diagnosed``. The list of diagnostics is empty for
/// every argument, because ``erfinv(_:)`` keeps its precision up to ±1
/// (see ``erfinvEnvelopeBoundary``). Arguments outside [−1, 1] give NaN, and ±1 give ±∞.
///
/// - Parameter x: The argument, `x ∈ (−1, 1)`.
/// - Returns: A ``Diagnosed`` with `erfinv(x)` and no diagnostic.
public func erfinvDiagnosed(_ x: Double) -> Diagnosed<Double> {
  Diagnosed(erfinv(x))
}
