# ``NumericSwift``

A comprehensive scientific computing library for Swift, inspired by SciPy.

## Overview

NumericSwift brings the power of scientific computing to Swift with an API inspired by SciPy and NumPy. It provides probability distributions, numerical integration, optimization algorithms, interpolation methods, special functions, linear algebra, clustering, and more.

### Design Philosophy

- **Complex numbers as first-class citizens** - Use `Double` or `Complex` interchangeably where mathematically appropriate
- **SciPy-inspired API** - Familiar function names and parameter orders for Python developers
- **Pure Swift with vDSP optimizations** - Leverages Apple's Accelerate framework for performance
- **Production quality** - Robust algorithms with proper edge case handling

## Topics

### Getting Started

- <doc:Installation>
- <doc:QuickStart>

### Core Types

- ``Complex``
- <doc:ComplexNumbers>
- ``LinAlg``
- ``NumericValue``

### Unified Numeric Pipeline (0.3.0)

- <doc:UnifiedPipeline>
- ``NumericDispatch``
- ``MathExpr/evaluateUnified(_:values:complexMode:)``

### Self-Aware Diagnostics (0.3.0)

- ``NumericDiagnostic``
- ``Diagnosed``

### Mathematical Functions

- <doc:SpecialFunctions>
- <doc:Statistics>
- <doc:NumberTheoryGuide>
- <doc:SeriesGuide>

### Numerical Methods

- <doc:Integration>
- <doc:Interpolation>
- <doc:Optimization>

### Probability and Statistics

- <doc:Distributions>
- <doc:Regression>

### Linear Algebra

- <doc:LinearAlgebra>

### Sparse Linear Algebra

- <doc:SparseGuide>
- ``Sparse``

### Data Analysis

- <doc:ClusterGuide>
- <doc:SpatialGuide>

### 2D/3D Geometry

- <doc:GeometryGuide>

### Tools and Utilities

- <doc:Constants>
- <doc:Utilities>
- <doc:MathExpressions>
