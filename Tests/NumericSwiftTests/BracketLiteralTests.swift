//
//  BracketLiteralTests.swift
//  NumericSwiftTests
//
//  Bracket literals in `MathExpr.parse`: `[1, 2, 3]` is a vector (a column
//  matrix once evaluated) and `[[1, 2], [3, 4]]` a matrix (#27).
//
//  The tests have no `#if NUMERICSWIFT_MATHLEX`: the pure-Swift parser and
//  mathlex must accept, reject, and evaluate the same literals. The exceptions, at
//  the end, are the limit on nesting depth and implicit multiplication.
//
//  Licensed under the Apache License, Version 2.0.
//

import XCTest
@testable import NumericSwift

final class BracketLiteralTests: XCTestCase {

    // MARK: - Helpers

    private func evaluate(
        _ expression: String, _ values: [String: NumericValue] = [:]
    ) throws -> NumericValue {
        try MathExpr.evaluateUnified(MathExpr.parse(expression), values: values)
    }

    private func assertEvaluates(
        _ expression: String, to expected: NumericValue, values: [String: NumericValue] = [:],
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let result = try evaluate(expression, values)
        XCTAssertTrue(
            result.isApproximatelyEqual(to: expected),
            "'\(expression)' gave \(result), expected \(expected)", file: file, line: line)
    }

    private func column(_ data: [Double]) -> NumericValue {
        .matrix(LinAlg.Matrix(rows: data.count, cols: 1, data: data))
    }

    private func real(_ rows: [[Double]]) -> NumericValue {
        .matrix(LinAlg.Matrix(rows))
    }

    // MARK: - Shapes

    func testVectorIsAColumn() throws {
        try assertEvaluates("[1.0, 2.0, 3.0]", to: column([1, 2, 3]))
        try assertEvaluates("[1,2,3]", to: column([1, 2, 3]))
        try assertEvaluates("[7]", to: column([7]))
    }

    func testMatrixIsRowMajor() throws {
        try assertEvaluates("[[1.0,2.0],[3.0,4.0]]", to: real([[1, 2], [3, 4]]))
        try assertEvaluates("[[1, 2, 3], [4, 5, 6]]", to: real([[1, 2, 3], [4, 5, 6]]))
    }

    func testSingleRowAndSingleColumn() throws {
        try assertEvaluates("[[1, 2, 3]]", to: real([[1, 2, 3]]))
        try assertEvaluates("[[1], [2]]", to: column([1, 2]))
    }

    // MARK: - Elements

    func testElementsAreFullExpressions() throws {
        try assertEvaluates(
            "[-1, +2, 2 - 3, x^2, (1 + 2) * 3]", to: column([-1, 2, -1, 25, 9]),
            values: ["x": .scalar(5)])
        try assertEvaluates("[max(1, 2), min(3, 4)]", to: column([2, 3]))
    }

    func testComplexElementsPromoteTheLiteral() throws {
        try assertEvaluates(
            "[1+2i, 3+4i]",
            to: .complexMatrix(
                LinAlg.ComplexMatrix(rows: 2, cols: 1, real: [1, 3], imag: [2, 4])))
        try assertEvaluates(
            "[[1+i,2],[0,1-i]]",
            to: .complexMatrix(
                LinAlg.ComplexMatrix(rows: 2, cols: 2, real: [1, 2, 0, 1], imag: [1, 0, 0, -1])))
    }

    func testMatrixValuedElementIsAnEvaluationError() throws {
        let ast = try MathExpr.parse("[A, 1]")
        XCTAssertThrowsError(
            try MathExpr.evaluateUnified(ast, values: ["A": real([[1, 2], [3, 4]])])
        ) { error in
            guard case .invalidArguments = error as? MathExprError else {
                return XCTFail("expected .invalidArguments, got \(error)")
            }
        }
    }

    // MARK: - Arithmetic

    func testArithmeticOnLiterals() throws {
        try assertEvaluates("[1, 2] + [3, 4]", to: column([4, 6]))
        try assertEvaluates("[1, 2]-[3, 5]", to: column([-2, -3]))
        try assertEvaluates("-[1, 2]", to: column([-1, -2]))
        try assertEvaluates("2 * [1, 2]", to: column([2, 4]))
        try assertEvaluates("[2, 4] / 2 + [1, 1]", to: column([2, 3]))
        try assertEvaluates("[[1, 2], [3, 4]] * [5, 6]", to: column([17, 39]))
        try assertEvaluates(
            "[[2,0],[0,3]] * x", to: column([14, 24]), values: ["x": column([7, 8])])
    }

    func testLiteralsAsFunctionArguments() throws {
        try assertEvaluates("det([[1, 2], [3, 4]])", to: .scalar(-2))
        try assertEvaluates("dot([1, 2], [3, 4]) + 1", to: .scalar(12))
        try assertEvaluates("[det([[1, 2], [3, 4]]), 5]", to: column([-2, 5]))
    }

    func testScalarWrapperRejectsAMatrixResult() {
        XCTAssertThrowsError(try MathExpr.eval("[1, 2]"))
        XCTAssertEqual(try MathExpr.eval("trace([[1, 2], [3, 4]])"), 5)
    }

    // MARK: - AST utilities

    func testFindVariables() throws {
        let expression = "[[a, 1], [b + c, a]] * [d, 2]"
        let expected: Set<String> = ["a", "b", "c", "d"]
        XCTAssertEqual(try MathExpr.findVariables(in: expression), expected)
        XCTAssertEqual(MathExpr.findVariables(in: try MathExpr.parse(expression)), expected)
    }

    func testSubstitute() throws {
        let replacement: [String: MathLexExpression] = ["a": .integer(9)]
        let vector = MathExpr.substitute(try MathExpr.parse("[a, 1]"), with: replacement)
        XCTAssertTrue(
            try MathExpr.evaluateUnified(vector, values: [:]).isApproximatelyEqual(
                to: column([9, 1])))
        let matrix = MathExpr.substitute(try MathExpr.parse("[[a, 1], [2, a]]"), with: replacement)
        XCTAssertTrue(
            try MathExpr.evaluateUnified(matrix, values: [:]).isApproximatelyEqual(
                to: real([[9, 1], [2, 9]])))
    }

    /// Every matrix node that the evaluator handles is walked, whichever parser made it.
    func testUtilitiesWalkLinearAlgebraNodes() {
        let a = MathLexExpression.variable("a")
        let nodes: [MathLexExpression] = [
            .determinant(matrix: a), .trace(matrix: a), .rank(matrix: a),
            .conjugateTranspose(matrix: a), .matrixInverse(matrix: a),
            .dotProduct(left: a, right: a),
        ]
        for node in nodes {
            XCTAssertEqual(MathExpr.findVariables(in: node), ["a"], "\(node)")
            let renamed = MathExpr.substitute(node, with: ["a": .variable("b")])
            XCTAssertEqual(MathExpr.findVariables(in: renamed), ["b"], "\(node)")
        }
    }

    func testToStringParsesBack() throws {
        for expression in ["[1, 2, 3]", "[[1, 2], [3, 4]]", "[[1, 2]]", "[1 + 2, 3 * 4]"] {
            let text = try MathExpr.toString(expression)
            try assertEvaluates(text, to: try evaluate(expression))
        }
        XCTAssertEqual(try MathExpr.toString("[[1,2],[3,4]]"), "[[1, 2], [3, 4]]")
    }

    // MARK: - Rejected input

    func testMalformedLiteralsAreParseErrors() {
        let malformed = [
            "[", "]", "[]", "[[]]", "[1, 2", "1, 2]", "[1, 2,]", "[, 1]", "[1,, 2]", "[1 2]",
            "[1, 2)", "([1, 2)]", "[(1, 2]", "[(1, 2)]", "x[1]", "2 [1]",
            "[[1, 2], [3]]", "[[1, 2], 3]", "[3, [1, 2]]", "[[[1]]]",
        ]
        for expression in malformed {
            XCTAssertThrowsError(try MathExpr.parse(expression), "'\(expression)' parsed") {
                guard case .parseError = $0 as? MathExprError else {
                    return XCTFail("'\(expression)': expected .parseError, got \($0)")
                }
            }
        }
    }

    #if !NUMERICSWIFT_MATHLEX
    /// mathlex reads `[1, 2](3)` as a product, like `(1)(3)`; the pure-Swift
    /// parser has no implicit multiplication.
    func testNoImplicitMultiplicationAfterALiteral() {
        XCTAssertThrowsError(try MathExpr.parse("[1, 2](3)"))
    }

    /// The pure-Swift parser recurses once per level, so depth has a limit.
    func testDeepNestingIsAParseErrorNotACrash() {
        let depth = 50_000
        let expression = String(repeating: "[", count: depth) + "1"
            + String(repeating: "]", count: depth)
        XCTAssertThrowsError(try MathExpr.parse(expression)) {
            XCTAssertEqual(
                $0 as? MathExprError, .parseError("bracket literals are nested too deeply"))
        }
    }
    #endif
}
