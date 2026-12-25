//
//  AlgorithmRegressionTests.swift
//  NumericSwift
//
//  Valid input that gave a wrong result without saying so, before 2026-12-25 (task NUM-12).
//  Reference values: SciPy 1.17.1 and scikit-learn 1.10.0.
//
//  Licensed under the Apache License, Version 2.0.
//

import XCTest
import simd

@testable import NumericSwift

final class AlgorithmRegressionTests: XCTestCase {

  // MARK: - Cubic spline (scipy.interpolate.CubicSpline)

  private func assertSpline(
    _ x: [Double], _ y: [Double], _ bc: SplineBoundaryCondition,
    _ expected: [(a: Double, b: Double, c: Double, d: Double)], line: UInt = #line
  ) {
    let pieces = computeSplineCoeffs(x: x, y: y, bc: bc)
    XCTAssertEqual(pieces.count, expected.count, line: line)
    for (piece, e) in zip(pieces, expected) {
      XCTAssertEqual(piece.a, e.a, accuracy: 1e-13, "a", line: line)
      XCTAssertEqual(piece.b, e.b, accuracy: 1e-13, "b", line: line)
      XCTAssertEqual(piece.c, e.c, accuracy: 1e-13, "c", line: line)
      XCTAssertEqual(piece.d, e.d, accuracy: 1e-13, "d", line: line)
    }
  }

  func testNaturalSplineAgreesWithSciPy() {
    assertSpline(
      [0, 1, 2, 3], [0, 1, 0, 1], .natural,
      [(0, 5.0 / 3, 0, -2.0 / 3), (1, -1.0 / 3, -2, 4.0 / 3), (0, -1.0 / 3, 2, -2.0 / 3)])
    assertSpline(
      [0, 1, 3, 4, 7], [1, -2, 0.5, 3, 1], .natural,
      [
        (1, -3.6936666666666667, 0, 0.6936666666666671),
        (-2, -1.6126666666666665, 2.081, -0.32483333333333325),
        (0.5, 2.8133333333333335, 0.13199999999999967, -0.44533333333333314),
        (3, 1.7413333333333332, -1.204, 0.13377777777777777),
      ])
  }

  func testSplineThroughTwoOrThreePoints() {
    assertSpline([0, 2], [1, 5], .natural, [(1, 2, 0, 0)])
    assertSpline([0, 2], [1, 5], .notAKnot, [(1, 2, 0, 0)])
    assertSpline(
      [0, 1, 3], [0, 1, -1], .natural, [(0, 4.0 / 3, 0, -1.0 / 3), (1, 1.0 / 3, -1, 1.0 / 6)])
    assertSpline(
      [0, 1, 3], [0, 1, -1], .notAKnot, [(0, 5.0 / 3, -2.0 / 3, 0), (1, 1.0 / 3, -2.0 / 3, 0)])
  }

  // MARK: - Silhouette score (sklearn.metrics.silhouette_score)

  func testSilhouetteScoreWithAClusterOfOnePoint() {
    XCTAssertEqual(
      Cluster.silhouetteScore([[0], [1], [10]], labels: [0, 0, 1]), 0.5962962962962962,
      accuracy: 1e-14)
    XCTAssertEqual(
      Cluster.silhouetteScore(
        [[0, 0], [1, 0], [5, 5], [6, 5], [20, 0]], labels: [0, 0, 1, 1, 2]), 0.6868685568070343,
      accuracy: 1e-14)
  }

  // MARK: - Rotation axis

  func testAxisOfSmallRotations() {
    let axes: [Vec3] = [
      Vec3(0, 0, 1), Vec3(0, -1, 0), Vec3(1.0 / 3, 2.0 / 3, -2.0 / 3), Vec3(1, 0, 0),
    ]
    for angle in [3.0, 1e-2, 1e-3, 1e-9, 1e-200] {
      for axis in axes {
        let result = Quat(angle: angle, axis: axis).axisAngle
        XCTAssertEqual(simd_distance(result.axis, axis), 0, accuracy: 1e-15, "\(angle) \(axis)")
        XCTAssertEqual(result.angle, angle, accuracy: angle * 1e-14, "\(axis)")
      }
    }
  }

  func testAxisWithoutARotation() {
    let none = Quat(ix: 0, iy: 0, iz: 0, r: 1).axisAngle
    XCTAssertEqual(none.axis, Vec3(1, 0, 0))
    XCTAssertEqual(none.angle, 0)
  }

  func testAxisOfARotationThatIsNotANumber() {
    let result = Quat(ix: .nan, iy: 0, iz: 0, r: 1).axisAngle
    XCTAssertTrue(result.axis.x.isNaN)
    XCTAssertTrue(result.angle.isNaN)
  }

  // MARK: - Quadrature with reversed limits (scipy.integrate.quad)

  func testQuadWithReversedLimits() {
    let sineSquared: (Double) -> Double = { sin($0) * sin($0) }
    XCTAssertEqual(quad(sineSquared, 50, 0).value, -25.126591410277438, accuracy: 1e-9)
    XCTAssertGreaterThanOrEqual(quad(sineSquared, 50, 0).error, 0)
    XCTAssertEqual(quad({ exp(-$0) }, .infinity, 0).value, -1, accuracy: 1e-9)
    XCTAssertEqual(quad({ exp($0) }, 0, -.infinity).value, -1, accuracy: 1e-9)
    XCTAssertEqual(
      quad({ exp(-$0 * $0) }, .infinity, -.infinity).value, -1.7724538509055159, accuracy: 1e-9)
    XCTAssertEqual(quad(sineSquared, 2, 2).value, 0)
  }

  // MARK: - BFGS
  //
  // SciPy reports success for an objective of plus or minus infinity with a zero gradient, and at
  // an infinite point when the gradient is given. This differs on purpose: there is no minimum.

  func testBFGSDoesNotReportSuccessWithoutAFiniteResult() {
    for value in [Double.nan, .infinity, -.infinity] {
      XCTAssertFalse(bfgs({ $0[0] * $0[0] }, x0: [1], grad: { _ in [value] }).success, "gradient")
      XCTAssertFalse(bfgs({ _ in value }, x0: [1], grad: { _ in [0] }).success, "objective")
    }
    // NaN next to a finite component, which hid it from the norm.
    XCTAssertFalse(bfgs({ $0[0] * $0[0] }, x0: [0, 1], grad: { _ in [0, .nan] }).success)
    XCTAssertFalse(bfgs({ log($0[0]) }, x0: [-1]).success, "no gradient given")
  }

  /// The second component does not enter the objective, so nothing else shows that it is NaN.
  func testBFGSDoesNotReportSuccessAtAPointThatIsNotFinite() {
    for value in [Double.nan, .infinity] {
      XCTAssertFalse(bfgs({ $0[0] * $0[0] }, x0: [1, value]).success, "\(value)")
      XCTAssertFalse(
        bfgs({ $0[0] * $0[0] }, x0: [1, value], grad: { [2 * $0[0], 0] }).success, "\(value)")
    }
  }

  func testBFGSStartsFromAnInfiniteObjective() {
    let result = bfgs(
      { $0[0] > 3 ? .infinity : $0[0] * $0[0] }, x0: [4], grad: { [2 * $0[0]] })
    XCTAssertTrue(result.success)
    XCTAssertEqual(result.x[0], 0, accuracy: 1e-5)
  }
}
