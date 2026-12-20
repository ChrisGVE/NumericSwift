//
//  ClusterDeprecationTests.swift
//  Tests/NumericSwiftTests/ClusterDeprecationTests.swift
//
//  Checks that the replacements named by the deprecated free functions in
//  Sources/NumericSwift/Cluster.swift are public and give the same results.
//
//  NumericSwift is imported WITHOUT `@testable` on purpose: a replacement that
//  is only `internal` then fails to compile here, as it would for a package user.
//
//  Licensed under the Apache License, Version 2.0.
//

import NumericSwift
import XCTest

final class ClusterDeprecationTests: XCTestCase {

    private let points: [[Double]] = [[0, 0], [3, 4], [-1, 2.5]]

    // The tests are themselves marked deprecated so that calling the old
    // functions does not raise a warning.

    @available(*, deprecated)
    func testEuclideanDistanceReplacement() {
        XCTAssertEqual(Spatial.euclideanDistance(points[0], points[1]), 5)
        XCTAssertEqual(
            euclideanDistance(points[1], points[2]),
            Spatial.euclideanDistance(points[1], points[2]))
    }

    @available(*, deprecated)
    func testSquaredEuclideanDistanceReplacement() {
        XCTAssertEqual(Spatial.squaredEuclideanDistance(points[0], points[1]), 25)
        XCTAssertEqual(
            squaredEuclideanDistance(points[1], points[2]),
            Spatial.squaredEuclideanDistance(points[1], points[2]))
    }

    @available(*, deprecated)
    func testPairwiseDistancesReplacement() {
        XCTAssertEqual(pairwiseDistances(points), Spatial.cdist(points, points))
    }
}
