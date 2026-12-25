//
//  ValidInputRegressionTests.swift
//  NumericSwift
//
//  Valid input that gave a wrong value, or did not return, before 2026-12-25 (task NUM-13).
//
//  Reference values: SciPy 1.17.1 unless a test says mpmath. For very large parameters SciPy
//  itself loses digits; those values are 40-digit mpmath integrals of the density.
//
//  Licensed under the Apache License, Version 2.0.
//

import XCTest

@testable import NumericSwift

final class ValidInputRegressionTests: XCTestCase {

  private func assertClose(
    _ actual: Double, _ expected: Double, relative: Double = 1e-12, _ label: String,
    file: StaticString = #filePath, line: UInt = #line
  ) {
    XCTAssertEqual(
      actual, expected, accuracy: abs(expected) * relative, label, file: file, line: line)
  }

  // MARK: - Incomplete beta

  /// x one rounding step above (a+1)/(a+b+2): the symmetry step called itself without end.
  func testBetaincReturnsNextToTheSymmetryPoint() {
    assertClose(
      betainc(296.55822937731597, 295.3843667811667, 0.5009881953270751),
      0.4999135292119953, "betainc")
  }

  func testBetaincWithLargeParameters() {
    // mpmath
    assertClose(betainc(1e6, 1e6, 0.5001), 0.611351282137678, "1e6, 1e6")
    assertClose(betainc(1e10, 1e10, 0.500001), 0.61135129460711, "1e10, 1e10")
    assertClose(betainc(2e8, 1e12, 0.0002000001), 0.997713138780623, "2e8, 1e12")
    // At the mean, where the uniform expansion takes its limit form.
    assertClose(betainc(1e10, 1e10, 0.5), 0.5, "mean")
  }

  /// Beyond 1e154 the products in the continued fraction overflow; mpmath.
  func testBetaincWithOneHugeParameter() {
    assertClose(betainc(1, 1e160, 1e-161), 0.09516258196404043, "b 1e160")
    assertClose(FDistribution(dfn: 1e200, dfd: 1).cdf(5), 0.6547208460185769, "dfn 1e200")
    assertClose(TDistribution(df: 1e300).cdf(1), 0.8413447460685429, "df 1e300")
  }

  /// With one parameter from about 1e17 on, x and the point where the fraction changes sides
  /// both round to 1, and the slow side was taken. mpmath.
  func testBetaincWithOneParameterBeyondTheResolutionOfX() {
    assertClose(TDistribution(df: 1e17).cdf(0.001), 0.50039894221391106, "t")
    assertClose(FDistribution(dfn: 1e17, dfd: 1).cdf(1e6), 0.99920211557217787, "F")
    assertClose(betainc(0.05, 1e17, 1e-20), 0.72717922905292265, "beta")
  }

  /// Products and quotients of the arguments that leave the range of Double. mpmath.
  func testBetaincWhereIntermediateValuesLeaveTheRangeOfDouble() {
    assertClose(betainc(1e9, 1e200, 1e-191), 0.50000420522072604, "a·b·(a+b)")
    XCTAssertEqual(betainc(1e308, 1.2e308, 0.4), 0, "a+b, below the mean")
    XCTAssertEqual(betainc(1e308, 1.2e308, 0.5), 1, "a+b, above the mean")
    assertClose(betainc(0.5, 1, 1e-310), 9.9999999999999847e-156, "a/x")
    assertClose(FDistribution(dfn: 2, dfd: 1e101).cdf(1e-209), 1e-209, "dfd/(dfn·x)")
    assertClose(
      FDistribution(dfn: 1e10, dfd: 0.05).cdf(1e300), 0.99999997075881503, relative: 1e-15, "dfn·x")
  }

  func testBetaincRejectsParametersOutsideItsDomain() {
    XCTAssertTrue(betainc(-1.5, 2, 0.5).isNaN)
    XCTAssertTrue(betainc(2, .infinity, 0.5).isNaN)
    XCTAssertTrue(betainc(2, 2, .nan).isNaN)
  }

  func testStudentCdfWithLargeDegreesOfFreedom() {
    // mpmath
    assertClose(TDistribution(df: 1e6).cdf(-3), 0.0013499312707108985, "df 1e6")
    assertClose(
      TDistribution(df: 701761233335.541).cdf(-2.3142012899270274), 0.010328341627582272,
      "df 7e11")
    XCTAssertEqual(TDistribution(df: 5).cdf(-.infinity), 0)
    XCTAssertEqual(TDistribution(df: 5).cdf(.infinity), 1)
  }

  // MARK: - Incomplete gamma

  func testGammaincWithLargeShape() {
    assertClose(gammainc(1e4, 1e4), 0.5013298083399552, "1e4")
    assertClose(gammainc(1e6, 1e6), 0.5001329807608725, "1e6")
    assertClose(gammaincc(1e6, 1.002e6), 0.022804095898769836, "1e6, upper")
    assertClose(ChiSquaredDistribution(df: 20000).cdf(20000), 0.5013298083399552, "chi2")
    // On both sides of the switch to the uniform expansion at 1e8; mpmath.
    assertClose(gammaincc(9.9e7, 9.902e7), 0.022216981556415445, "9.9e7")
    assertClose(gammainc(1.01e8, 1.0097e8), 0.001416158938094854, "1.01e8")
    assertClose(gammainc(1.0001e8, 100_010_001), 0.5000531896443393, "1.0001e8")
    assertClose(gammainc(94188288214.51009, 94186498891.77773), 2.7659468934631897e-09, "9e10")
  }

  func testGammainccKeepsItsDigitsInTheUpperTail() {
    assertClose(gammaincc(1, 50), 1.9287498479639183e-22, "1, 50")
    assertClose(gammaincc(200, 300), 3.3711032555258874e-10, "200, 300")
    // Small shape: mpmath.
    assertClose(gammaincc(1.1e-12, 0.5787), 5.218736641181791e-13, "1.1e-12, 0.5787")
    assertClose(gammaincc(1e-10, 0.5), 5.597735948054988e-11, "1e-10, 0.5")
    assertClose(gammaincc(0.001, 1.0), 0.0002196083575855564, "0.001, 1.0")
    assertClose(gammaincc(0.05, 0.9), 0.013613573965436629, "0.05, 0.9")
    assertClose(gammaincc(0.2, 1.1), 0.045037994556164765, "0.2, 1.1")
    assertClose(gammaincc(0.45, 1.4), 0.08177467824139008, "0.45, 1.4")
    assertClose(gammaincc(0.45, 0.001), 0.9495806165688119, "0.45, 0.001")
    assertClose(gammaincc(1e-05, 1e-30), 0.0006847688921913424, "1e-05, 1e-30")
  }

  func testGammaincAtInfiniteArguments() {
    XCTAssertEqual(gammainc(2, .infinity), 1)
    XCTAssertEqual(gammaincc(2, .infinity), 0)
    XCTAssertEqual(gammainc(.infinity, 2), 0)
    XCTAssertTrue(gammainc(.infinity, .infinity).isNaN)
    XCTAssertTrue(gammainc(-1, 2).isNaN)
  }

  // MARK: - Modified Bessel functions

  func testBesselkBetweenTheSeriesAndLargeArguments() {
    // mpmath
    let cases: [(n: Int, x: Double, value: Double)] = [
      (0, 2.0, 0.11389387274953344), (1, 2.0, 0.13986588181652243),
      (0, 2.5, 0.06234755320036619), (1, 3, 0.040156431128194184),
      (5, 3, 0.9377736023868081), (50, 4, 2.489731738932574e+47),
      (0, 10, 1.778006231616765e-05), (10, 100, 7.6554279773881e-45),
      (2, 700, 4.6831281768188284e-306), (1000, 800, 2.1873066580240859e-103),
      (-5, 3, 0.9377736023868081),
    ]
    for (n, x, value) in cases { assertClose(besselk(n, x), value, "K_\(n)(\(x))") }
  }

  func testBesselkAtTheEndsOfItsRange() {
    XCTAssertEqual(besselk(Int(Int32.max), 1), .infinity)
    XCTAssertEqual(besselk(2, 1e-200), .infinity)
    XCTAssertEqual(besselk(0, 1e20), 0)
    XCTAssertTrue(besselk(0, .nan).isNaN)
    XCTAssertEqual(besselk(3, 1000), 0)
    // Known without 2^31 steps of the recurrence.
    XCTAssertEqual(besselk(Int(Int32.max), 1e12), 0)
  }

  func testBesseliWithLargeOrderOrArgument() {
    // mpmath
    let cases: [(n: Int, x: Double, value: Double)] = [
      (100, 121, 9.242837073444295e+33), (0, 21, 115513961.92215806),
      (5, 26, 9439265984.844795), (0, 700, 1.5295933476718737e+302),
      (100, 500, 1.163773286860437e+211), (3000, 2000, 11382239.42468636),
    ]
    for (n, x, value) in cases { assertClose(besseli(n, x), value, "I_\(n)(\(x))") }
    XCTAssertEqual(besseli(1000, 1500), .infinity)
    XCTAssertEqual(besseli(3, -1000), -.infinity)
    XCTAssertEqual(besseli(100_000, 1), 0)
  }

  // MARK: - Zeta

  func testZetaBetweenZeroAndOne() {
    // mpmath
    let cases: [(s: Double, value: Double)] = [
      (1e-6, -0.5000009189395364), (0.01, -0.5092907140398399), (0.1, -0.6030375198562418),
      (0.5, -1.4603545088095868), (0.9, -9.430114019402255), (0.999, -999.4228571557879),
    ]
    for (s, value) in cases { assertClose(zeta(s), value, "zeta(\(s))") }
  }

  func testComplexZeta() {
    // mpmath. The fourth point is a zero of 1 − 2^(1−s), by which the old form divided.
    let cases: [(s: Complex, value: Complex)] = [
      (Complex(re: 0.5, im: 14), Complex(re: 0.02224114260999359, im: -0.10325812326645006)),
      (Complex(re: 0.1, im: 3), Complex(re: 0.45748513482791187, im: -0.045723698181463164)),
      (Complex(re: 0.75, im: -20), Complex(re: 0.5846814242960432, im: 0.8432855290922587)),
      (
        Complex(re: 1, im: 9.064720283654388),
        Complex(re: 1.3465795428363172, im: 0.1098831367962695)
      ),
      (Complex(re: -3, im: 5), Complex(re: -0.0993951131828537, im: 0.5388200489854871)),
      (Complex(re: -1.5, im: 600), Complex(re: -1843.1817041135314, im: 9968.690181441274)),
      (Complex(re: 0.3, im: 1000), Complex(re: -0.9207244943042278, im: 2.211548152230102)),
    ]
    for (s, value) in cases {
      XCTAssertEqual((czeta(s) - value).abs, 0, accuracy: value.abs * 1e-11, "czeta(\(s))")
    }
    XCTAssertTrue(czeta(Complex(re: 0.5, im: 1e8)).re.isNaN, "beyond the documented limit")
  }

  /// 1 − s rounds next to the pole at 1, so the functional equation fails here. mpmath.
  func testZetaJustBelowZero() {
    for s in [-1e-17, -1e-16, -1e-15] { assertClose(zeta(s), -0.5, "zeta(\(s))") }
    assertClose(zeta(-1e-08), -0.49999999081061475, "zeta(-1e-08)")
    assertClose(zeta(-0.001), -0.49908206364523694, "zeta(-0.001)")
    assertClose(zeta(-0.3), -0.29381306812972124, "zeta(-0.3)")
    assertClose(zeta(-0.499), -0.20824737763023324, "zeta(-0.499)")
    assertClose(zeta(-0.501), -0.2075256685539158, "zeta(-0.501)")
    assertClose(zeta(-1.5), -0.025485201889833036, "zeta(-1.5)")
    let nearZero = czeta(Complex(re: -1e-15, im: 1e-14))
    assertClose(nearZero.re, -0.5, "czeta, re")
    assertClose(nearZero.im, -9.189385332046728e-15, "czeta, im")
  }

  /// The sine in the functional equation, next to its zeros at the even integers. mpmath.
  func testZetaNextToItsZerosOnTheRealAxis() {
    assertClose(zeta(-2 + 1e-9), -3.0448459610591668e-11, "zeta, next to -2")
    assertClose(zeta(-100.0000001), -7.0955639385148061e+70, "zeta, next to -100")
  }

  /// The imaginary part is proportional to Im s there and was lost beside a phase of π. mpmath.
  func testComplexZetaNextToTheNegativeRealAxis() {
    let cases: [(s: Complex, value: Complex)] = [
      (Complex(re: -3, im: 1e-12), Complex(re: 0.0083333333333333333, im: 5.378576357774301e-15)),
      (Complex(re: -2, im: 1e-9), Complex(re: 3.2881758093712602e-20, im: -3.0448457058393273e-11)),
      (Complex(re: -0.7, im: 1e-13), Complex(re: -0.14623719172590806, im: -2.6183048810080056e-14)),
      (Complex(re: -20.5, im: 2e-10), Complex(re: -108.21747505877606, im: 6.0115584594131004e-8)),
    ]
    for (s, value) in cases {
      assertClose(czeta(s).re, value.re, "czeta(\(s)).re")
      assertClose(czeta(s).im, value.im, "czeta(\(s)).im")
    }
  }

  /// The value is about (-6.1e549, 6.0e549).
  func testComplexZetaBeyondTheRangeOfDouble() {
    let value = czeta(Complex(re: -400, im: 3))
    XCTAssertEqual(value.re, -.infinity)
    XCTAssertEqual(value.im, .infinity)
  }

  // MARK: - Quantiles

  func testQuantilesFarBelowOne() {
    let gamma = GammaDistribution(shape: 0.5)
    assertClose(gamma.ppf(1e-10), 7.85398163397448e-21, "gamma, 1e-10")
    assertClose(gamma.ppf(0.001), 7.853985746312461e-07, "gamma, 0.001")
    assertClose(gamma.ppf(0.999), 5.413783085331366, "gamma, 0.999")
    assertClose(ChiSquaredDistribution(df: 1).ppf(0.001), 1.5707971492624921e-06, "chi2")
    assertClose(BetaDistribution(a: 1, b: 1000).ppf(0.5), 0.0006929070095474781, "beta")
    assertClose(BetaDistribution(a: 0.1, b: 0.1).ppf(0.001), 8.86928065555024e-28, "beta, 0.1")
  }

  func testBetaQuantileNextToOne() {
    let beta = BetaDistribution(a: 1000, b: 1)
    assertClose(beta.ppf(0.5), 0.9993070929904525, relative: 1e-15, "0.5")
    assertClose(beta.ppf(0.999), 0.9999989995001669, relative: 1e-15, "0.999")
  }

  /// For very large parameters the rounded density stopped the iteration far from the quantile.
  func testQuantilesWithHugeParametersInvertTheCdf() {
    for shape in [1e13, 1e15, 3e15, 1e16, 1e18] {
      let gamma = GammaDistribution(shape: shape)
      let chi2 = ChiSquaredDistribution(df: shape)
      let beta = BetaDistribution(a: shape, b: shape)
      let f = FDistribution(dfn: shape, dfd: shape)
      // The distribution covers few numbers of type Double here: 1 ulp moves the cdf by this much.
      let step = max(1e-9, 2 * shape.ulp / shape.squareRoot())
      for p in [0.001, 0.1, 0.5, 0.9, 0.975] {
        XCTAssertEqual(gamma.cdf(gamma.ppf(p)), p, accuracy: step, "gamma \(shape)")
        XCTAssertEqual(chi2.cdf(chi2.ppf(p)), p, accuracy: step, "chi2 \(shape)")
        XCTAssertEqual(beta.cdf(beta.ppf(p)), p, accuracy: step, "beta \(shape)")
        XCTAssertEqual(f.cdf(f.ppf(p)), p, accuracy: step, "F \(shape)")
      }
    }
    assertClose(ChiSquaredDistribution(df: 1e16).ppf(0.9), 1.000000018123876e16, relative: 1e-15, "chi2")
  }

  /// One parameter beside a very large one. mpmath.
  func testQuantilesWithOneHugeParameter() {
    assertClose(BetaDistribution(a: 0.05, b: 1e17).ppf(0.50001), 5.5761084169723817e-24, "beta")
    assertClose(FDistribution(dfn: 0.05, dfd: 1e200).ppf(0.001), 2.2919296209037124e-119, "F")
  }

  func testFQuantileWithTwoDenominatorDegreesOfFreedom() {
    let f = FDistribution(dfn: 3, dfd: 2)
    assertClose(f.ppf(1e-10), 1.4362901027939126e-07, "1e-10")
    assertClose(f.ppf(0.5), 1.1349429226128769, "0.5")
    assertClose(f.ppf(0.999), 999.166620347207, "0.999")
    assertClose(FDistribution(dfn: 1, dfd: 2).ppf(0.001), 2.0000020000020002e-06, "dfn 1")
  }

  // MARK: - Discrete distributions

  func testBinomialWithManyTrials() {
    let binomial = BinomialDistribution(n: 2000, p: 0.5)
    assertClose(binomial.pmf(1000), 0.017839011145854327, "pmf")
    assertClose(binomial.cdf(1000), 0.5089195055729272, "cdf")
    XCTAssertEqual(binomial.ppf(0.001), 931)
    XCTAssertEqual(binomial.ppf(0.5), 1000)
    XCTAssertEqual(binomial.ppf(0.999), 1069)

    let large = BinomialDistribution(n: 100_000, p: 0.3)
    assertClose(large.pmf(30000), 0.002752954648397429, relative: 1e-11, "large pmf")
    assertClose(large.cdf(29900), 0.24623934378813114, "large cdf")
    XCTAssertEqual(large.ppf(0.025), 29716)
  }

  /// The quantile is the smallest k with cdf(k) ≥ q, so the cdf at k leads back to k.
  func testDiscreteQuantilesInvertTheCdf() {
    let binomial = BinomialDistribution(n: 30, p: 0.2)
    for k in 0...12 { XCTAssertEqual(binomial.ppf(binomial.cdf(k)), k) }
    let poisson = PoissonDistribution(mu: 4.5)
    for k in 0...12 { XCTAssertEqual(poisson.ppf(poisson.cdf(k)), k) }
    XCTAssertEqual(BinomialDistribution(n: 0, p: 0.2).ppf(0.5), 0)
  }

  func testPoissonQuantileReturnsForEveryProbability() {
    for mu in [1.0, 2, 3, 10, 1000] {
      XCTAssertNil(PoissonDistribution(mu: mu).ppf(1), "no largest value, mu \(mu)")
    }
    XCTAssertEqual(PoissonDistribution(mu: 1).ppf(1.0.nextDown), 17)
    XCTAssertEqual(PoissonDistribution(mu: 2).ppf(1.0.nextDown), 22)
    XCTAssertEqual(PoissonDistribution(mu: 1000).ppf(0.999), 1099)
  }

  func testPoissonWithLargeRate() {
    // mpmath
    let poisson = PoissonDistribution(mu: 1e15)
    assertClose(poisson.pmf(1_000_000_000_000_000), 1.2615662610100799e-08, "pmf")
    XCTAssertEqual(poisson.cdf(1_000_000_000_000_000), 0.5, accuracy: 1e-7)
    XCTAssertNotNil(poisson.ppf(0.5))
    XCTAssertEqual(PoissonDistribution(mu: 1).cdf(.max), 1)
    XCTAssertNotNil(PoissonDistribution(mu: Double(Int.max) / 2).ppf(0.999))
  }

  /// A proposal that is infinite or negative is drawn again; as an `Int` it ended the program.
  func testPoissonProposalOutsideTheRangeOfInt() {
    XCTAssertNil(PoissonDistribution.candidate(-.infinity))
    XCTAssertNil(PoissonDistribution.candidate(.infinity))
    XCTAssertNil(PoissonDistribution.candidate(.nan))
    XCTAssertNil(PoissonDistribution.candidate(0x1p63))
    XCTAssertNil(PoissonDistribution.candidate(-0.5))
    XCTAssertEqual(PoissonDistribution.candidate(12.9), 12)
  }

  // MARK: - Correlation

  /// Rounding put r above 1 for collinear data, and the p-value became NaN.
  func testPearsonrOfCollinearData() throws {
    var generator = SplitMix(state: 13)
    for _ in 0..<500 {
      let x = (0..<7).map { _ in Double.random(in: -10...10, using: &generator) }
      let slope = Double.random(in: 0.1...5, using: &generator)
      let rising = try XCTUnwrap(pearsonr(x, x.map { slope * $0 + 1 }))
      XCTAssertEqual(rising.statistic, 1, accuracy: 1e-14)
      XCTAssertLessThanOrEqual(rising.statistic, 1)
      XCTAssertEqual(rising.pvalue, 0, accuracy: 1e-12)
      let falling = try XCTUnwrap(pearsonr(x, x.map { 1 - slope * $0 }))
      XCTAssertGreaterThanOrEqual(falling.statistic, -1)
      XCTAssertEqual(falling.pvalue, 0, accuracy: 1e-12)
    }
  }

  /// The squares of these data are not in the range of Double. scipy.stats.pearsonr of the
  /// unscaled data; the coefficient does not depend on the scale.
  func testPearsonrOfVeryLargeAndVerySmallData() throws {
    for scale in [1.0, 1e-90, 1e-170, 1e200] {
      let x = [1.0, 5, 3, 4].map { $0 * scale }
      let y = [2.0, 1, 7, 3].map { $0 * scale }
      let result = try XCTUnwrap(pearsonr(x, y))
      assertClose(result.statistic, -0.16698191642534493, "r, scale \(scale)")
      assertClose(result.pvalue, 0.833018083574655, "p, scale \(scale)")
    }
    let withNaN = try XCTUnwrap(pearsonr([1, .nan, 3, 4], [2, 1, 7, 3]))
    XCTAssertTrue(withNaN.statistic.isNaN && withNaN.pvalue.isNaN)
  }

  // MARK: - Number theory (reference: Python integers)

  func testDigitCountAtPowersOfTheBase() {
    XCTAssertEqual(NumberTheory.digitCount(1000), 4)
    XCTAssertEqual(NumberTheory.digitCount(999), 3)
    XCTAssertEqual(NumberTheory.digitCount(243, base: 3), 6)
    XCTAssertEqual(NumberTheory.digitCount(.max), 19)
    XCTAssertEqual(NumberTheory.digitCount(.max, base: 2), 63)
  }

  func testCarmichaelOfLargePrimePower() {
    XCTAssertEqual(NumberTheory.carmichael(4_052_555_153_018_976_267), 2_701_703_435_345_984_178)
    XCTAssertEqual(NumberTheory.carmichael(9), 6)
    XCTAssertEqual(NumberTheory.carmichael(561), 80)
  }

  func testModInverseWithLargeModulusAndNegativeValue() {
    XCTAssertEqual(NumberTheory.modInverse(4, .max), 2_305_843_009_213_693_952)
    XCTAssertEqual(NumberTheory.modInverse(-5, 7), 4)
    XCTAssertEqual(NumberTheory.modInverse(-1, 7), 6)
    XCTAssertEqual(NumberTheory.modInverse(3, 1), 0)
    XCTAssertNil(NumberTheory.modInverse(2, 4))
    XCTAssertNotNil(NumberTheory.modInverse(.min, .max))
  }

  // MARK: - Complex tangent (reference: numpy.tanh, numpy.tan)

  func testComplexTangentWithLargeArgument() {
    XCTAssertEqual(Complex(re: 1000, im: 1).tanh, Complex(re: 1, im: 0))
    XCTAssertEqual(Complex(re: -1000, im: 0).tanh, Complex(re: -1, im: 0))
    XCTAssertEqual(Complex(re: 1, im: 1000).tan, Complex(re: 0, im: 1))
    XCTAssertEqual(Complex(re: 1, im: -1000).tan, Complex(re: 0, im: -1))
    XCTAssertEqual(Complex(re: .infinity, im: .infinity).tanh.re, 1)
    // The two forms meet at |Re z| = 22.
    let below = Complex(re: 22, im: 1).tanh
    let above = Complex(re: 22.0.nextUp, im: 1).tanh
    XCTAssertEqual((below - above).abs, 0, accuracy: 1e-15)
    XCTAssertEqual(above.im, below.im, accuracy: abs(below.im) * 1e-12)
  }

  func testComplexTangentOfNaN() {
    for z in [Complex(re: .nan, im: 0), Complex(re: .nan, im: 1), Complex(re: 1, im: .nan)] {
      XCTAssertTrue(z.tanh.re.isNaN, "tanh(\(z))")
      XCTAssertTrue(Complex(re: z.im, im: z.re).tan.im.isNaN, "tan")
    }
    // As numpy: no part has a value, however large the real part is.
    for z in [Complex(re: 30, im: .nan), Complex(re: 30, im: .infinity)] {
      XCTAssertTrue(z.tanh.re.isNaN && z.tanh.im.isNaN, "tanh(\(z))")
      let t = Complex(re: z.im, im: z.re).tan
      XCTAssertTrue(t.re.isNaN && t.im.isNaN, "tan")
    }
  }

  /// sinh(z) / cosh(z) lost the digits of the imaginary part as |Re z| grew; at 22 + i none was left.
  func testComplexTangentKeepsTheDigitsOfItsSmallPart() {
    // mpmath
    let cases: [(z: Complex, value: Complex)] = [
      (Complex(re: 0.3, im: 0.4), Complex(re: 0.33825474326547145, im: 0.3811320742724429)),
      (Complex(re: -5.0, im: 1.0), Complex(re: -1.0000377833796008, im: 8.256719834229595e-05)),
      (Complex(re: 12.0, im: -1.0), Complex(re: 1.0000000000314202, im: -6.865440254283165e-11)),
      (Complex(re: 22.0, im: 1.0), Complex(re: 1.0, im: 1.4150727049306623e-19)),
      (Complex(re: 100.0, im: 3.0), Complex(re: 1.0, im: -7.733642749478173e-88)),
    ]
    for (z, value) in cases {
      let w = z.tanh
      assertClose(w.re, value.re, relative: 1e-14, "tanh(\(z)).re")
      assertClose(w.im, value.im, relative: 1e-14, "tanh(\(z)).im")
      // tan(z) = -i·tanh(iz)
      let t = Complex(re: z.im, im: -z.re).tan
      assertClose(t.re, value.im, relative: 1e-14, "tan, re")
      assertClose(t.im, -value.re, relative: 1e-14, "tan, im")
    }
  }
}

/// Generator with a fixed seed, so that the collinear data are the same in every run.
private struct SplitMix: RandomNumberGenerator {
  var state: UInt64
  mutating func next() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }
}
