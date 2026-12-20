//
//  MathLexWireFormatTests.swift
//  NumericSwiftTests
//
//  Decoding of the JSON that mathlex (0.4.0 and later) produces. The fixture
//  holds mathlex's own golden files, so a change of format shows up in the
//  default build, without the Rust library.
//
//  Licensed under the Apache License, Version 2.0.
//

import Foundation
import XCTest

@testable import NumericSwift

final class MathLexWireFormatTests: XCTestCase {

  private func decode(_ json: String) throws -> MathLexExpression {
    try JSONDecoder().decode(MathLexExpression.self, from: Data(json.utf8))
  }

  /// Every golden node decodes to the case its `kind` names.
  func testGoldenNodesDecodeToTheirKind() throws {
    let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
      .appendingPathComponent("Fixtures/mathlex-wire-format.json")
    let root = try JSONSerialization.jsonObject(with: Data(contentsOf: url))
    let nodes = try XCTUnwrap(root as? [String: [String: Any]])

    var kinds: Set<String> = []
    for (name, node) in nodes.sorted(by: { $0.key < $1.key }) {
      let kind = try XCTUnwrap(node["kind"] as? String, name)
      kinds.insert(kind)
      let data = try JSONSerialization.data(withJSONObject: node)
      do {
        let ast = try JSONDecoder().decode(MathLexExpression.self, from: data)
        XCTAssertEqual(MathExpr.nodeLabel(ast), kind, name)
      } catch {
        XCTFail("\(name): \(error)")
      }
    }
    XCTAssertEqual(nodes.count, 60)
    XCTAssertEqual(kinds.count, 53, "the fixture covers every mathlex node kind")
  }

  /// Payloads, not only kinds, survive: the decoded tree evaluates.
  func testDecodedTreeEvaluates() throws {
    // 2 ^ x - 1.5
    let ast = try decode(
      """
      {"kind":"Binary","value":{"op":{"kind":"Sub"},
        "left":{"kind":"Binary","value":{"op":{"kind":"Pow"},
          "left":{"kind":"Integer","value":2},"right":{"kind":"Variable","value":"x"}}},
        "right":{"kind":"Float","value":1.5}}}
      """)
    XCTAssertEqual(try MathExpr.evaluate(ast, variables: ["x": 3]), 6.5)
  }

  /// JSON has no NaN or infinity; mathlex writes such a float as null.
  func testNullFloatDecodesToNil() throws {
    guard case .float(let value) = try decode(#"{"kind":"Float","value":null}"#) else {
      return XCTFail("expected a float")
    }
    XCTAssertNil(value)
  }

  func testOptionalPayloadFieldsAcceptNull() throws {
    let json =
      #"{"kind":"Integral","value":{"integrand":{"kind":"Variable","value":"x"},"var":"x","bounds":null}}"#
    guard case .integral(_, let variable, let bounds) = try decode(json) else {
      return XCTFail("expected an integral")
    }
    XCTAssertEqual(variable, "x")
    XCTAssertNil(bounds)
  }

  func testUnknownKindsThrow() {
    XCTAssertThrowsError(try decode(#"{"kind":"NoSuchNode","value":1}"#))
    XCTAssertThrowsError(try decode(#"{"kind":"Constant","value":{"kind":"NoSuchConstant"}}"#))
  }
}
