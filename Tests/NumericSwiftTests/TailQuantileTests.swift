//
//  TailQuantileTests.swift
//  NumericSwiftTests
//
//  Quantiles and inverse error functions in the centre and far out in both tails. Reference
//  values: mpmath with 60 digits, for the exact value of each Double argument.
//

import XCTest

@testable import NumericSwift

final class TailQuantileTests: XCTestCase {
  private func assertClose(
    _ actual: Double, _ expected: Double, relative: Double, _ what: String, line: UInt = #line
  ) {
    XCTAssertEqual(actual, expected, accuracy: abs(expected) * relative, what, line: line)
  }

  func testErfinvUpToTheLastNumberBelowOne() {
    let rows: [(x: Double, y: Double)] = [
      (1e-300, 8.86226925452758e-301),
      (1e-20, 8.86226925452758e-21),
      (1e-08, 8.86226925452758e-09),
      (0.001, 0.0008862271574665521),
      (0.1, 0.08885599049425769),
      (0.3, 0.2724627147267543),
      (0.4999999, 0.4769361649459939),
      (0.5, 0.4769362762044699),
      (0.7, 0.7328690779592167),
      (0.9, 1.1630871536766743),
      (0.99, 1.8213863677184494),
      (0.9999, 2.75106390571208),
      (0.999999, 3.458910737275499),
      (0.9999999999, 4.572824958544925),
      (0.999999999999, 5.042031898572696),
      (0.999999999999999, 5.675915739744713),
      (0.9999999999999999, 5.8635847487551676),
    ]
    for row in rows {
      assertClose(erfinv(row.x), row.y, relative: 1e-14, "erfinv(\(row.x))")
      assertClose(erfinv(-row.x), -row.y, relative: 1e-14, "erfinv(\(-row.x))")
    }
  }

  func testErfcinvDownToTheSmallestArguments() {
    let rows: [(x: Double, y: Double)] = [
      (1e-300, 26.209469960516124),
      (1e-200, 21.37478304902626),
      (1e-100, 15.065574702592645),
      (1e-30, 8.148616223169865),
      (1e-17, 6.062693998163568),
      (1e-12, 5.042029745639059),
      (1e-08, 4.05223724387139),
      (0.0001, 2.7510639057120607),
      (0.01, 1.8213863677184496),
      (0.1, 1.163087153676674),
      (0.3, 0.7328690779592169),
      (0.49, 0.4881220505159588),
      (0.5, 0.4769362762044699),
      (0.51, 0.46586860023505733),
      (0.7, 0.2724627147267544),
      (0.9, 0.08885599049425767),
      (0.999, 0.0008862271574665529),
      (1.001, -0.0008862271574664545),
      (1.3, -0.2724627147267544),
      (1.5, -0.4769362762044699),
      (1.7, -0.7328690779592167),
      (1.9999, -2.75106390571208),
      (1.9999999999, -4.572824958544925),
    ]
    for row in rows { assertClose(erfcinv(row.x), row.y, relative: 1e-14, "erfcinv(\(row.x))") }
    XCTAssertEqual(erfcinv(0), .infinity)
    XCTAssertEqual(erfcinv(2), -.infinity)
    XCTAssertTrue(erfcinv(-0.1).isNaN)
    XCTAssertTrue(erfcinv(2.1).isNaN)
  }

  func testNormalQuantileInBothTails() {
    let rows: [(p: Double, x: Double)] = [
      (1e-300, -37.0470962993612),
      (1e-200, -30.20559417957964),
      (1e-100, -21.273453560965326),
      (1e-30, -11.464024688443615),
      (1e-17, -8.493793224109599),
      (1e-12, -7.034483825301132),
      (1e-08, -5.612001244174789),
      (0.0001, -3.7190164854556804),
      (0.01, -2.326347874040841),
      (0.1, -1.2815515655446004),
      (0.3, -0.5244005127080408),
      (0.49, -0.025068908258711057),
      (0.5, 0.0),
      (0.51, 0.025068908258711057),
      (0.7, 0.5244005127080407),
      (0.9, 1.2815515655446006),
      (0.999, 3.090232306167813),
    ]
    let normal = NormalDistribution()
    for row in rows { assertClose(normal.ppf(row.p), row.x, relative: 1e-14, "ppf(\(row.p))") }
    XCTAssertEqual(normal.ppf(0.5), 0)
    assertClose(normal.ppf(1 - 0x1p-40), -normal.ppf(0x1p-40), relative: 1e-14, "mirrored")
  }

  func testTQuantileInTheCentreAndInBothTails() {
    let rows: [(p: Double, df: Double, t: Double)] = [
      (1e-20, 0.5, -1.0284911563163402e+39),
      (1e-12, 0.5, -1.02849115631634e+23),
      (1e-06, 0.5, -102849115631.63402),
      (0.01, 0.5, -1028.4910104716218),
      (0.2499, 0.5, -1.5551657276995328),
      (0.2501, 0.5, -1.5523837677489423),
      (0.499999, 0.5, -3.708149354529025e-06),
      (0.500000000001, 0.5, 3.708067323960552e-12),
      (0.975, 0.5, 164.55767348048823),
      (0.999999, 0.5, 102849115625.71901),
      (1e-300, 1.0, -3.1830988618379066e+299),
      (1e-20, 1.0, -3.1830988618379067e+19),
      (1e-12, 1.0, -318309886183.79065),
      (1e-06, 1.0, -318309.8861827435),
      (0.01, 1.0, -31.820515953773956),
      (0.2499, 1.0, -1.0006285160055217),
      (0.2501, 1.0, -0.9993718787787191),
      (0.499999, 1.0, -3.141592653516074e-06),
      (0.500000000001, 1.0, 3.141523156156375e-12),
      (0.975, 1.0, 12.706204736174694),
      (0.999999, 1.0, 318309.88617359026),
      (1e-300, 3.0, -1.033110836044653e+100),
      (1e-20, 3.0, -4795275.720468973),
      (1e-12, 3.0, -10331.108244292485),
      (1e-06, 3.0, -103.29946778041935),
      (0.01, 3.0, -4.5407028585681335),
      (0.2499, 3.0, -0.7652809285322422),
      (0.2501, 3.0, -0.7645038571090321),
      (0.499999, 3.0, -2.7206990462830087e-06),
      (0.500000000001, 3.0, 2.7206388598084885e-12),
      (0.975, 3.0, 3.1824463052837086),
      (0.999999, 3.0, 103.29946777942897),
      (1e-300, 10.0, -2.564525718948198e+30),
      (1e-20, 10.0, -256.4346993185262),
      (1e-12, 10.0, -40.5320961786626),
      (1e-06, 10.0, -9.75199549094058),
      (0.01, 10.0, -2.763769458112696),
      (0.2499, 10.0, -0.7001464010341852),
      (0.2501, 10.0, -0.699477803602967),
      (0.499999, 10.0, -2.569978034864843e-06),
      (0.500000000001, 10.0, 2.5699211825956852e-12),
      (0.975, 10.0, 2.2281388519862744),
      (0.999999, 10.0, 9.751995490909854),
      (1e-300, 340.0, -137.8333577736712),
      (1e-20, 340.0, -9.886582369584628),
      (1e-12, 340.0, -7.304067100044332),
      (1e-06, 340.0, -4.8371565843040205),
      (0.01, 340.0, -2.3373653895972457),
      (0.2499, 340.0, -0.6755272791608117),
      (0.2501, 340.0, -0.6748968100485678),
      (0.499999, 340.0, -2.508472058712477e-06),
      (0.500000000001, 340.0, 2.508416567060137e-12),
      (0.975, 340.0, 1.9669657340892854),
      (0.999999, 340.0, 4.837156584297908),
      (1e-300, 1000.0, -54.291388553051746),
      (1e-20, 1000.0, -9.467044815255925),
      (1e-12, 1000.0, -7.1242289253144095),
      (1e-06, 1000.0, -4.781608620458351),
      (0.01, 1000.0, -2.330082674755513),
      (0.2499, 1000.0, -0.6750500707332538),
      (0.2501, 1000.0, -0.6744203254136677),
      (0.499999, 1000.0, -2.507255009869398e-06),
      (0.500000000001, 1000.0, 2.5071995451402483e-12),
      (0.975, 1000.0, 1.962339080826408),
      (0.999999, 1000.0, 4.781608620452438),
    ]
    for row in rows {
      let value = TDistribution(df: row.df).ppf(row.p)
      assertClose(value, row.t, relative: 1e-12, "p \(row.p), df \(row.df)")
      XCTAssertEqual(tPPF(row.p, row.df), value)
    }
    XCTAssertEqual(TDistribution(df: 4, loc: 3, scale: 2).ppf(0.5), 3)
  }

  /// Below 2.2e-308 erfc has few digits or is 0, and the quantile was NaN. mpmath.
  func testNormalTailOfSubnormalProbabilities() {
    assertClose(erfcinv(5e-324), 27.213293210812949, relative: 1e-15, "5e-324")
    assertClose(erfcinv(3.5e-323), 27.177540913435536, relative: 1e-15, "3.5e-323")
    assertClose(erfcinv(1e-320), 27.073153719853041, relative: 1e-15, "1e-320")
    assertClose(erfcinv(1e-314), 26.81696525479468, relative: 1e-15, "1e-314")
    assertClose(erfcinv(1e-309), 26.60159304184624, relative: 1e-15, "1e-309")
    assertClose(erfcinv(1e-295), 25.98907121227115, relative: 1e-15, "1e-295")
    assertClose(erfcinv(9.9e-291), 25.766985013172568, relative: 1e-15, "9.9e-291")
    assertClose(erfcinv(1.01e-290), 25.766597195416344, relative: 1e-15, "1.01e-290")
    XCTAssertEqual(NormalDistribution().ppf(5e-324), -38.467405617144346, accuracy: 1e-13)
  }

  /// The far formula rounded the product of a subnormal probability and df. mpmath.
  func testTQuantileOfTheSmallestProbability() {
    assertClose(TDistribution(df: 1.5).ppf(5e-324), -1.7992986474453173e+215, relative: 1e-12, "df 1.5")
    assertClose(TDistribution(df: 1.5).ppf(1e-315), -5.2194694326278397e+209, relative: 1e-12, "1e-315")
  }

  /// One parameter of the beta function beyond the resolution of its argument. mpmath.
  func testTQuantileForVeryLargeDegreesOfFreedom() {
    for df in [1e17, 1e30, 1e200] {
      assertClose(TDistribution(df: df).ppf(0.501), 0.0025066308995717662, relative: 1e-12, "df \(df)")
      assertClose(TDistribution(df: df).ppf(1e-20), -9.2623400897984076, relative: 1e-12, "df \(df)")
    }
  }

  func testInfiniteDegreesOfFreedomGiveTheNormalDistribution() {
    let t = TDistribution(df: .infinity)
    let normal = NormalDistribution()
    XCTAssertEqual(tPPF(0.975, .infinity), 1.9599639845400538, accuracy: 1e-15)
    for x in [-3.0, -0.5, 0, 2] {
      XCTAssertEqual(t.cdf(x), normal.cdf(x), accuracy: 1e-15)
      XCTAssertEqual(t.pdf(x), normal.pdf(x), accuracy: 1e-15)
    }
    XCTAssertEqual(t.ppf(0.1), normal.ppf(0.1))
  }

  func testTDensityForLargeDegreesOfFreedom() {
    let rows: [(x: Double, df: Double, density: Double)] = [
      (0.0, 340.0, 0.39864904873110935),
      (0.5, 340.0, 0.3516934354565),
      (2.0, 340.0, 0.05426647717840531),
      (5.0, 340.0, 2.222351230877447e-06),
      (20.0, 340.0, 1.0321382519317553e-58),
      (0.0, 341.0, 0.39864990833038344),
      (0.5, 341.0, 0.3516945253544337),
      (2.0, 341.0, 0.05426567615800901),
      (5.0, 341.0, 2.219856361642825e-06),
      (20.0, 341.0, 9.176496679934063e-59),
      (0.0, 1000.0, 0.39884255731385815),
      (0.5, 1000.0, 0.351938830615914),
      (2.0, 1000.0, 0.05408517400975593),
      (5.0, 1000.0, 1.7120122333122448e-06),
      (20.0, 1000.0, 2.9088386712354776e-74),
      (0.0, 100000.0, 0.3989412830469784),
      (0.5, 100000.0, 0.35206406153226333),
      (2.0, 100000.0, 0.05399191132737599),
      (5.0, 100000.0, 1.4888541243250869e-06),
      (20.0, 100000.0, 8.211106284177954e-88),
      (0.0, 10000000.0, 0.3989422704278758),
      (0.5, 10000000.0, 0.3520653141119521),
      (2.0, 10000000.0, 0.05399097596160442),
      (5.0, 10000000.0, 1.4867408492760154e-06),
      (20.0, 10000000.0, 5.542964794136436e-88),
    ]
    for row in rows {
      let t = TDistribution(df: row.df)
      assertClose(t.pdf(row.x), row.density, relative: 1e-12, "x \(row.x), df \(row.df)")
      assertClose(Foundation.exp(t.logpdf(row.x)), row.density, relative: 1e-12, "logpdf")
      XCTAssertEqual(tPDF(row.x, row.df), t.pdf(row.x))
    }
  }
}
