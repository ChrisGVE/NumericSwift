//
//  DiscreteDistributions.swift
//  NumericSwift
//
//  Discrete probability distributions following scipy.stats patterns.
//  Each distribution provides pmf, cdf, ppf (quantile), rvs (random sampling),
//  and moment functions (mean, variance).
//
//  Licensed under the Apache License, Version 2.0.
//

import Darwin

// MARK: - Quantile search

/// Smallest k in `first...last` for which `reached(k)` holds, where `reached` is false up to
/// some k and true from there on; `last` when it never holds.
///
/// The search widens in doubling steps of `spread` around `center` and then bisects, so its
/// length grows with the logarithm of the distance and not with the parameters.
private func smallestInteger(
  from first: Int, through last: Int, near center: Double, spread: Double,
  where reached: (Int) -> Bool
) -> Int {
  func clamped(_ value: Double) -> Int {
    if value <= Double(first) { return first }
    return Int(exactly: value.rounded(.down)).map { min($0, last) } ?? last
  }

  var step = max(spread, 1)
  var high = clamped(center)
  while high < last && !reached(high) {
    high = clamped(center + step)
    step *= 2
  }
  step = max(spread, 1)
  var low = high
  while low > first && reached(low) {
    low = clamped(center - step)
    step *= 2
  }
  if low == first && reached(first) { return first }

  // Not reached at low, reached at high (or high is last).
  while high - low > 1 {
    let middle = low + (high - low) / 2
    if reached(middle) { high = middle } else { low = middle }
  }
  return high
}

// MARK: - Bernoulli Distribution

/// Bernoulli distribution: single trial with success probability p.
public struct BernoulliDistribution {
  /// Probability of success (k=1).
  public let p: Double

  /// - Parameter p: Success probability, must satisfy 0 ≤ p ≤ 1.
  public init(p: Double) {
    precondition(p >= 0 && p <= 1, "BernoulliDistribution: p must be in [0, 1], got \(p)")
    self.p = p
  }

  /// Probability mass function.
  ///
  /// - Returns: p if k == 1, 1-p if k == 0, 0 otherwise.
  public func pmf(_ k: Int) -> Double {
    switch k {
    case 0: return 1.0 - p
    case 1: return p
    default: return 0.0
    }
  }

  /// Cumulative distribution function.
  public func cdf(_ k: Int) -> Double {
    if k < 0 { return 0.0 }
    if k == 0 { return 1.0 - p }
    return 1.0
  }

  /// Percent point function (inverse CDF). Returns smallest k such that cdf(k) >= q.
  ///
  /// Out-of-domain `q` (NaN, `< 0`, or `> 1`) returns `nil` rather than trapping,
  /// mirroring the continuous `ppf` NaN contract through the integer-typed
  /// "no valid value" sentinel (`nil`, as `LinAlg.svd`/`eig`/`pinv` use in 0.3.0).
  public func ppf(_ q: Double) -> Int? {
    guard q.isFinite, q >= 0, q <= 1 else { return nil }
    return (q <= 1.0 - p) ? 0 : 1
  }

  /// Single random variate.
  public func rvs() -> Int {
    Double.random(in: 0..<1) < p ? 1 : 0
  }

  /// Generate n random variates.
  public func rvs(_ n: Int) -> [Int] {
    guard n > 0 else { return [] }
    return (0..<n).map { _ in rvs() }
  }

  /// Distribution mean.
  public var mean: Double { p }

  /// Distribution variance.
  public var variance: Double { p * (1.0 - p) }
}

// MARK: - Binomial Distribution

/// Binomial distribution: number of successes in n independent Bernoulli trials.
public struct BinomialDistribution {
  /// Number of trials.
  public let n: Int
  /// Probability of success per trial.
  public let p: Double

  /// - Parameters:
  ///   - n: Number of trials, must be ≥ 0.
  ///   - p: Success probability per trial, must satisfy 0 ≤ p ≤ 1.
  public init(n: Int, p: Double) {
    precondition(n >= 0, "BinomialDistribution: n must be non-negative, got \(n)")
    precondition(p >= 0 && p <= 1, "BinomialDistribution: p must be in [0, 1], got \(p)")
    self.n = n
    self.p = p
  }

  /// Probability mass function, by Loader's saddle-point form: accurate for any `n`.
  public func pmf(_ k: Int) -> Double {
    guard k >= 0 && k <= n else { return 0.0 }
    if p == 0.0 { return k == 0 ? 1.0 : 0.0 }
    if p == 1.0 { return k == n ? 1.0 : 0.0 }
    return SaddlePoint.binomialWeight(Double(k), Double(n), p: p, q: 1.0 - p)
  }

  /// Cumulative distribution function, through the regularized incomplete beta function.
  public func cdf(_ k: Int) -> Double {
    if k < 0 { return 0.0 }
    if k >= n { return 1.0 }
    return regularizedBeta(Double(n - k), Double(k) + 1.0, x: 1.0 - p, y: p)
  }

  /// Percent point function: smallest k such that cdf(k) >= q.
  ///
  /// Out-of-domain `q` (NaN, `< 0`, or `> 1`) returns `nil` rather than trapping.
  public func ppf(_ q: Double) -> Int? {
    guard q.isFinite, q >= 0, q <= 1 else { return nil }
    if q <= 0 { return 0 }
    if q >= 1 { return n }
    return smallestInteger(from: 0, through: n, near: mean, spread: variance.squareRoot()) {
      cdf($0) >= q
    }
  }

  /// Single random variate (sum of n Bernoulli trials).
  public func rvs() -> Int {
    var successes = 0
    for _ in 0..<n {
      if Double.random(in: 0..<1) < p { successes += 1 }
    }
    return successes
  }

  /// Generate count random variates.
  public func rvs(_ count: Int) -> [Int] {
    guard count > 0 else { return [] }
    return (0..<count).map { _ in rvs() }
  }

  /// Distribution mean.
  public var mean: Double { Double(n) * p }

  /// Distribution variance.
  public var variance: Double { Double(n) * p * (1.0 - p) }
}

// MARK: - Poisson Distribution

/// Poisson distribution: number of events in a fixed interval with average rate mu.
public struct PoissonDistribution {
  /// Expected number of events (rate parameter).
  public let mu: Double

  /// - Parameter mu: Mean rate, must be finite, > 0, and `<= 2^62`.
  ///   The `2^62` bound keeps both `Int(mu)` (ppf) and the `Int(floor(...))` PTRS
  ///   sample cast safe: `Double(Int.max)` rounds up to `2^63` (unrepresentable as
  ///   Int), and the PTRS candidate can exceed `mu` by several·√mu, so the bound
  ///   leaves ample headroom below `Int.max`. (M14: an out-of-domain parameter is a
  ///   programmer error → precondition.)
  public init(mu: Double) {
    precondition(mu.isFinite && mu > 0 && mu <= Double(Int.max) / 2,
      "PoissonDistribution: mu must be finite, positive, and <= 2^62, got \(mu)")
    self.mu = mu
  }

  /// Probability mass function P(k) = exp(-mu) * mu^k / k!, by Loader's saddle-point form:
  /// accurate for any `mu`.
  public func pmf(_ k: Int) -> Double {
    guard k >= 0 else { return 0.0 }
    return SaddlePoint.poissonWeight(Double(k), mean: mu)
  }

  /// Cumulative distribution function, through the regularized incomplete gamma function.
  public func cdf(_ k: Int) -> Double {
    if k < 0 { return 0.0 }
    return gammaincc(Double(k) + 1.0, mu)
  }

  /// Percent point function: smallest k such that cdf(k) >= q.
  ///
  /// Out-of-domain `q` (NaN, `< 0`, or `> 1`) returns `nil` rather than trapping. So does
  /// `q == 1`: the support has no upper end, and the infinity that `scipy.stats.poisson.ppf`
  /// returns has no `Int` value.
  public func ppf(_ q: Double) -> Int? {
    guard q.isFinite, q >= 0, q < 1 else { return nil }
    if q <= 0 { return 0 }
    return smallestInteger(from: 0, through: .max, near: mu, spread: mu.squareRoot()) {
      cdf($0) >= q
    }
  }

  /// Single random variate.
  ///
  /// Uses Knuth's multiplication method for small `mu` (`< 10`), where it is exact
  /// and fast, and Hörmann's PTRS transformed-rejection method (1993) for `mu >= 10`.
  /// Knuth's `exp(-mu)` threshold underflows to 0 for `mu` beyond ~745 (making the
  /// loop run a fixed ~1075 iterations independent of `mu` — both wrong and O(mu)
  /// slow); PTRS is O(1) and correct across the large-`mu` regime. This mirrors
  /// numpy's `random_poisson` regime split.
  public func rvs() -> Int {
    if mu < 10 {
      // Knuth: exact and efficient for small mu (no exp(-mu) underflow here).
      let threshold = Darwin.exp(-mu)
      var k = 0
      var product = Double.random(in: 0..<1)
      while product > threshold {
        k += 1
        product *= Double.random(in: 0..<1)
      }
      return k
    }

    // Hörmann's PTRS (Transformed Rejection with Squeeze).
    let logMu = Darwin.log(mu)
    let smu = Darwin.sqrt(mu)
    let b = 0.931 + 2.53 * smu
    let a = -0.059 + 0.02483 * b
    let invAlpha = 1.1239 + 1.1328 / (b - 3.4)
    let vr = 0.9277 - 3.6224 / (b - 2.0)

    while true {
      let u = Double.random(in: 0..<1) - 0.5
      let v = Double.random(in: 0..<1)
      let us = 0.5 - Swift.abs(u)
      guard let k = Self.candidate((2.0 * a / us + b) * u + mu + 0.43) else { continue }

      if us >= 0.07 && v <= vr { return k }
      if us < 0.013 && v > us { continue }

      let lhs = Darwin.log(v) + Darwin.log(invAlpha) - Darwin.log(a / (us * us) + b)
      let rhs = -mu + Double(k) * logMu - lgamma(Double(k) + 1.0)
      if lhs <= rhs { return k }
    }
  }

  /// The integer part of a PTRS proposal, or nil when it is negative or not an `Int`. The
  /// proposal is infinite when the uniform draw is exactly at the end of its interval.
  static func candidate(_ proposal: Double) -> Int? {
    guard let k = Int(exactly: proposal.rounded(.down)), k >= 0 else { return nil }
    return k
  }

  /// Generate n random variates.
  public func rvs(_ n: Int) -> [Int] {
    guard n > 0 else { return [] }
    return (0..<n).map { _ in rvs() }
  }

  /// Distribution mean.
  public var mean: Double { mu }

  /// Distribution variance.
  public var variance: Double { mu }
}
