//
//  MathExprFallbackParser.swift
//  NumericSwift
//
//  Pure-Swift tokenizer and shunting-yard parser that produces MathLexExpression
//  nodes. Compiled only when the MathLex Rust crate is NOT included
//  (NUMERICSWIFT_MATHLEX flag absent). Grammar covered:
//    - Integer and floating-point literals (including scientific notation)
//    - Imaginary literals: 2i, 5.0i
//    - Named constants: pi, e, inf, nan, i (imaginary unit when standalone)
//    - Variables (any identifier not in constants/functions)
//    - Binary operators: + - * / % ^ with standard precedence; ^ right-associative
//    - Unary minus (emits `.unary(.neg, x)`, MathLex shape) / unary plus (no-op)
//    - Function calls: name(arg, ...) for all functions supported by evalFunction
//    - Parentheses
//    - Bracket literals: [a, b] is a vector, [[a, b], [c, d]] a matrix
//
//  LaTeX parsing is NOT supported — MathExpr.parseLatex() requires the MathLex backend.
//
//  Licensed under the Apache License, Version 2.0.
//

#if !NUMERICSWIFT_MATHLEX

import Foundation

// MARK: - Internal token type (fallback only)

private enum FBToken: Equatable {
  case integer(Int64)
  case float(Double)
  case imaginary(Double)   // coefficient × i
  case constant(MathLexConstant)
  case variable(String)
  case function(String)
  case op(String)
  case lparen
  case rparen
  case lbracket
  case rbracket
  case comma
}

// MARK: - Fallback parser namespace

enum MathExprFallbackParser {

  // MARK: Known identifiers

  private static let knownFunctions: Set<String> = [
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
    "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "arcsinh", "arccosh", "arctanh",
    "exp", "log", "ln", "log10", "log2", "lg",
    "sqrt", "cbrt", "pow", "hypot",
    "abs", "sign", "sgn", "floor", "ceil", "round", "trunc",
    "min", "max", "clamp", "lerp",
    "rad", "deg",
  ]

  private static let constantMap: [String: MathLexConstant] = [
    "pi": .pi,
    "e": .e,
    "inf": .infinity,
    "infinity": .infinity,
    "nan": .nan,
    "i": .i,
  ]

  // MARK: - Tokenize

  fileprivate static func tokenize(_ expression: String) throws -> [FBToken] {  // swiftlint:disable:this function_body_length
    var tokens: [FBToken] = []
    var idx = expression.startIndex
    var bracketDepth = 0

    while idx < expression.endIndex {
      let ch = expression[idx]

      if ch.isWhitespace {
        idx = expression.index(after: idx)
        continue
      }

      // Numbers
      if ch.isNumber || (ch == "." && idx < expression.endIndex) {
        let (tok, next) = try parseNumber(expression, startingAt: idx)
        tokens.append(tok)
        idx = next
        continue
      }

      // Operators and punctuation
      switch ch {
      case "+", "-", "*", "/", "^", "%":
        tokens.append(.op(String(ch)))
        idx = expression.index(after: idx)
        continue
      case "(":
        tokens.append(.lparen)
        idx = expression.index(after: idx)
        continue
      case ")":
        tokens.append(.rparen)
        idx = expression.index(after: idx)
        continue
      case "[":
        bracketDepth += 1
        guard bracketDepth <= maxBracketDepth else {
          throw MathExprError.parseError("bracket literals are nested too deeply")
        }
        tokens.append(.lbracket)
        idx = expression.index(after: idx)
        continue
      case "]":
        bracketDepth -= 1
        tokens.append(.rbracket)
        idx = expression.index(after: idx)
        continue
      case ",":
        tokens.append(.comma)
        idx = expression.index(after: idx)
        continue
      default:
        break
      }

      // Identifiers
      if ch.isLetter || ch == "_" {
        let (ident, next) = parseIdentifier(expression, startingAt: idx)
        idx = next

        if let c = constantMap[ident] {
          // "i" followed directly by digits is impossible here (digits are parsed first),
          // but if we see bare "i" treat as imaginary constant
          tokens.append(.constant(c))
        } else if knownFunctions.contains(ident) {
          tokens.append(.function(ident))
        } else {
          tokens.append(.variable(ident))
        }
        continue
      }

      let offset = expression.distance(from: expression.startIndex, to: idx)
      throw MathExprError.parseError("unexpected character '\(ch)' at position \(offset)")
    }

    return tokens
  }

  // MARK: - Parse a number token

  private static func parseNumber(
    _ expr: String, startingAt start: String.Index
  ) throws -> (FBToken, String.Index) {
    var idx = start
    var raw = ""
    var hasDecimal = false
    var hasExp = false

    while idx < expr.endIndex {
      let c = expr[idx]
      if c.isNumber {
        raw.append(c)
        idx = expr.index(after: idx)
      } else if c == "." && !hasDecimal && !hasExp {
        raw.append(c)
        hasDecimal = true
        idx = expr.index(after: idx)
      } else if (c == "e" || c == "E") && !hasExp && !raw.isEmpty {
        raw.append(c)
        hasExp = true
        idx = expr.index(after: idx)
        if idx < expr.endIndex {
          let nc = expr[idx]
          if nc == "+" || nc == "-" {
            raw.append(nc)
            idx = expr.index(after: idx)
          }
        }
      } else {
        break
      }
    }

    // Check for imaginary suffix  e.g. "2i" or "3.5i"
    let hasImaginarySuffix: Bool
    if idx < expr.endIndex && expr[idx] == "i" {
      let after = expr.index(after: idx)
      hasImaginarySuffix = after >= expr.endIndex || !expr[after].isLetter
    } else {
      hasImaginarySuffix = false
    }

    if hasDecimal || hasExp {
      guard let v = Double(raw) else {
        throw MathExprError.parseError("invalid number '\(raw)'")
      }
      if hasImaginarySuffix {
        return (.imaginary(v), expr.index(after: idx))
      }
      return (.float(v), idx)
    } else {
      // Integer path — try Int64 first for exact representation
      if let n = Int64(raw) {
        if hasImaginarySuffix {
          return (.imaginary(Double(n)), expr.index(after: idx))
        }
        return (.integer(n), idx)
      }
      // Fallback to Double for very large integer literals
      guard let v = Double(raw) else {
        throw MathExprError.parseError("invalid number '\(raw)'")
      }
      if hasImaginarySuffix {
        return (.imaginary(v), expr.index(after: idx))
      }
      return (.float(v), idx)
    }
  }

  // MARK: - Parse an identifier

  private static func parseIdentifier(
    _ expr: String, startingAt start: String.Index
  ) -> (String, String.Index) {
    var idx = start
    var ident = ""
    while idx < expr.endIndex {
      let c = expr[idx]
      if c.isLetter || c.isNumber || c == "_" {
        ident.append(c)
        idx = expr.index(after: idx)
      } else {
        break
      }
    }
    return (ident, idx)
  }

  // MARK: - Shunting-yard → MathLexExpression

  private static let precedence: [String: Int] = [
    "+": 1, "-": 1,
    "*": 2, "/": 2, "%": 2,
    "u-": 2,  // unary minus: prefix, binds below `^` so `-x^2` == `-(x^2)`
    "^": 3,
  ]
  // `u-` is a prefix operator: it is pushed without closing anything, so a run of
  // unary minuses (`--x`) nests outermost-last. Only binary operators are looked up here.
  private static let rightAssociative: Set<String> = ["^"]

  /// Parse a run of tokens: a whole expression, or one element of a bracket literal.
  // swiftlint:disable:next cyclomatic_complexity function_body_length
  fileprivate static func parse(_ tokens: ArraySlice<FBToken>) throws -> MathLexExpression {
    var output: [MathLexExpression] = []
    var operators: [FBToken] = []
    var argCounts: [Int] = []
    var prev: FBToken? = nil

    var position = tokens.startIndex
    while position < tokens.endIndex {
      let token = tokens[position]
      position += 1
      switch token {
      case .integer(let n):
        output.append(.integer(n))

      case .float(let v):
        output.append(.float(v))

      case .imaginary(let coeff):
        // coeff*i — store as complex(real: 0, imaginary: float(coeff))
        output.append(.complex(real: .integer(0), imaginary: .float(coeff)))

      case .constant(let c):
        output.append(.constant(c))

      case .variable(let name):
        output.append(.variable(name))

      case .lbracket:
        // A literal is a single operand: parse it whole and continue after its `]`.
        let close = try closingBracket(in: tokens, openedAt: position - 1)
        output.append(try parseBracketLiteral(tokens[position..<close]))
        position = close + 1
        prev = .rbracket
        continue

      case .rbracket:
        throw MathExprError.parseError("unmatched bracket ']'")

      case .function:
        operators.append(token)
        argCounts.append(1)

      case .comma:
        while let top = operators.last {
          if case .lparen = top { break }
          try popOp(&operators, &output)
        }
        if !argCounts.isEmpty {
          argCounts[argCounts.count - 1] += 1
        }

      case .op(let opStrRaw):
        // Determine unary minus/plus
        var isUnary = false
        if opStrRaw == "-" || opStrRaw == "+" {
          if prev == nil {
            isUnary = true
          } else if let p = prev {
            switch p {
            case .lparen, .op, .comma: isUnary = true
            default: break
            }
          }
        }

        if isUnary {
          if opStrRaw == "+" {
            // unary "+" is a no-op
            prev = token
            continue
          }
          // unary "-" → dedicated prefix operator emitting `.unary(.neg, x)`,
          // matching the MathLex AST shape (not `.binary(.sub, 0, x)`).
          // It has no left operand, so it must not close the operators before it:
          // in `5*2^-1` the `^` and `*` still wait for their right operand.
          operators.append(.op("u-"))
          prev = token
          continue
        }

        let p1 = precedence[opStrRaw] ?? 0
        while let top = operators.last {
          guard case .op(let topOp) = top else { break }
          let p2 = precedence[topOp] ?? 0
          let shouldPop =
            rightAssociative.contains(opStrRaw) ? p1 < p2 : p1 <= p2
          if !shouldPop { break }
          try popOp(&operators, &output)
        }
        operators.append(.op(opStrRaw))

      case .lparen:
        // If previous token was a variable, convert it to a function call
        if case .variable = prev {
          if let last = output.last, case .variable(let name) = last {
            output.removeLast()
            operators.append(.function(name))
            argCounts.append(1)
          }
        }
        operators.append(token)

      case .rparen:
        while let top = operators.last {
          if case .lparen = top { break }
          try popOp(&operators, &output)
        }
        guard !operators.isEmpty, case .lparen = operators.last else {
          throw MathExprError.parseError("unmatched parenthesis")
        }
        operators.removeLast()  // discard lparen

        // Check if a function is waiting
        if let top = operators.last, case .function(let name) = top {
          operators.removeLast()
          let nArgs = argCounts.isEmpty ? 1 : argCounts.removeLast()
          guard output.count >= nArgs else {
            throw MathExprError.parseError("not enough arguments for '\(name)'")
          }
          let args = Array(output[(output.count - nArgs)...])
          output.removeLast(nArgs)
          output.append(.function(name: name, args: args))
        }
      }
      prev = token
    }

    while !operators.isEmpty {
      guard case .op = operators.last else {
        throw MathExprError.parseError("unmatched parenthesis")
      }
      try popOp(&operators, &output)
    }

    guard let result = output.first, output.count == 1 else {
      if output.isEmpty {
        throw MathExprError.parseError("empty expression")
      }
      throw MathExprError.parseError("malformed expression")
    }
    return result
  }

  // MARK: - Bracket literals

  /// Deepest nesting of bracket literals, e.g. through calls inside elements
  /// (`[det([[1, 2], [3, 4]]), 5]`). Each level recurses into `parse`, so the
  /// limit, checked by the tokenizer, keeps hostile input from exhausting the stack.
  private static let maxBracketDepth = 64

  /// Index of the `]` that closes the `[` at `open`.
  ///
  /// Parentheses are tracked too, so that `[1, 2)` and `[(1, 2]` are errors.
  private static func closingBracket(
    in tokens: ArraySlice<FBToken>, openedAt open: Int
  ) throws -> Int {
    var expectedClosers: [FBToken] = []
    for index in open..<tokens.endIndex {
      switch tokens[index] {
      case .lbracket: expectedClosers.append(.rbracket)
      case .lparen: expectedClosers.append(.rparen)
      case .rbracket, .rparen:
        guard expectedClosers.popLast() == tokens[index] else {
          throw MathExprError.parseError("mismatched brackets and parentheses")
        }
        if expectedClosers.isEmpty { return index }
      default: break
      }
    }
    throw MathExprError.parseError("unmatched bracket '['")
  }

  /// Parse the tokens between `[` and `]`.
  ///
  /// A literal whose elements are all bracket literals is a matrix with one row
  /// per element; otherwise it is a vector. The rules match mathlex: empty
  /// literals, rows of different lengths, rows mixed with plain elements, and
  /// more than two levels of brackets are errors.
  private static func parseBracketLiteral(
    _ contents: ArraySlice<FBToken>
  ) throws -> MathLexExpression {
    let elements = try splitElements(contents).map { element -> MathLexExpression in
      guard !element.isEmpty else {
        throw MathExprError.parseError("missing element in bracket literal")
      }
      return try parse(element)
    }

    var rows: [[MathLexExpression]] = []
    for element in elements {
      switch element {
      case .vector(let row): rows.append(row)
      case .matrix:
        throw MathExprError.parseError("bracket literals nest at most two levels deep")
      default: break
      }
    }
    if rows.isEmpty { return .vector(elements) }
    guard rows.count == elements.count else {
      throw MathExprError.parseError("every row of a matrix literal must be a bracketed list")
    }
    for (index, row) in rows.enumerated() where row.count != rows[0].count {
      throw MathExprError.parseError(
        "inconsistent matrix row lengths: row 0 has \(rows[0].count) columns, "
          + "row \(index) has \(row.count) columns")
    }
    return .matrix(rows)
  }

  /// Split the contents of a literal at the commas that are not inside a nested
  /// bracket or parenthesis.
  private static func splitElements(_ contents: ArraySlice<FBToken>) -> [ArraySlice<FBToken>] {
    var elements: [ArraySlice<FBToken>] = []
    var start = contents.startIndex
    var depth = 0
    for index in contents.indices {
      switch contents[index] {
      case .lbracket, .lparen: depth += 1
      case .rbracket, .rparen: depth -= 1
      case .comma where depth == 0:
        elements.append(contents[start..<index])
        start = index + 1
      default: break
      }
    }
    elements.append(contents[start...])
    return elements
  }

  // MARK: - Pop operator helper

  fileprivate static func popOp(
    _ operators: inout [FBToken],
    _ output: inout [MathLexExpression]
  ) throws {
    guard let top = operators.popLast(), case .op(let opStr) = top else {
      throw MathExprError.parseError("internal parser error: expected operator")
    }

    // Unary minus is a prefix operator: pop a single operand.
    if opStr == "u-" {
      guard let operand = output.popLast() else {
        throw MathExprError.parseError("malformed expression near unary '-'")
      }
      output.append(.unary(op: .neg, operand: operand))
      return
    }

    guard output.count >= 2 else {
      throw MathExprError.parseError("malformed expression near '\(opStr)'")
    }
    let right = output.removeLast()
    let left = output.removeLast()
    let bop: BinaryOp
    switch opStr {
    case "+": bop = .add
    case "-": bop = .sub
    case "*": bop = .mul
    case "/": bop = .div
    case "%": bop = .mod
    case "^": bop = .pow
    default:
      throw MathExprError.parseError("unknown operator '\(opStr)'")
    }
    output.append(.binary(op: bop, left: left, right: right))
  }

  // MARK: - Public entry point

  /// Parse an expression string into a MathLexExpression AST.
  static func parseExpression(_ expression: String) throws -> MathLexExpression {
    let tokens = try tokenize(expression)
    return try parse(tokens[...])
  }

  // MARK: - Find variables (AST walk, no mathlex needed)

  static func findVariables(in expression: String) throws -> Set<String> {
    let ast = try parseExpression(expression)
    return MathExpr.findVariables(in: ast)
  }
}

#endif  // !NUMERICSWIFT_MATHLEX
