# Changelog

All notable changes to NumericSwift will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `MathExpr.parse` reads bracket literals: `[1, 2, 3]` is a vector and `[[1, 2], [3, 4]]` a matrix.
  With the MathLex parser this needs a mathlex version after 0.4.2 (#27).

### Fixed

- `dot(u, v)` works in expressions without MathLex, as documented. It threw `unknownFunction`;
  only the name `dotProduct` was registered.
- `MathExpr.findVariables(in:)` and `MathExpr.substitute(_:with:)` look inside vector, matrix, dot
  product, determinant, trace, rank, conjugate transpose, and inverse nodes. They skipped them,
  which affected expressions parsed by MathLex.
- A minus after `^` is read as the sign of the exponent. `5*2^-1` gave -25 instead of 2.5 and
  `2^-1` threw a parse error; only `2^(-1)` worked. In a build with MathLex as the parser, `2^-1`
  is still an error, because MathLex requires the parentheses.
- `betainc` returns for every valid input. For some values it called itself without end and the
  program stopped; the t, F, and beta distributions use it.
- `betainc`, `gammainc`, and `gammaincc` are accurate for large parameters, and with them the
  distribution functions of t, F, beta, gamma, and chi-squared. `gammaincc` keeps its digits in the
  upper tail, where it returned 0. Infinite arguments of the gamma functions give the limits.
- `besselk` is accurate for arguments above 2 (`besselk(0, 2.5)` gave 20.77 instead of 0.0623), and
  `besseli` for large orders.
- `zeta` is accurate between 0 and 1 (`zeta(0.5)` gave -1.375 instead of -1.460), and `czeta`
  everywhere up to an imaginary part of 1e7. Beyond that it returns NaN.
- The quantiles of the gamma, chi-squared, F, and beta distributions are no longer cut off at 0.001
  and 0.999, and `FDistribution.ppf` works with `dfd` = 2.
- `BinomialDistribution` works for more than about 1000 trials; `pmf` and `cdf` gave infinity.
- `PoissonDistribution.ppf(1)` returns nil, as there is no largest value. For some rates it did not
  return. `ppf` and `cdf` take about the same time for every rate, and `rvs` no longer stops the
  program in a very rare draw.
- `pearsonr` and `spearmanr` keep the coefficient within -1 and 1 for collinear data, where rounding
  made the p-value NaN.
- `NumberTheory.digitCount` is right at powers of the base, `carmichael` for prime powers above 2^53,
  and `modInverse` for negative values and for a modulus above 2^62, where it stopped the program.
- `Complex.tanh` and `Complex.tan` give the limit for large arguments instead of NaN, and keep the
  digits of a small second part (`tanh(22 + i)` lost its imaginary part).
- `computeSplineCoeffs` with the natural boundary condition has a second derivative of 0 at both
  ends; the interior equations leaked into the end rows. With 2 or 3 points the default condition
  gives the line or parabola through them, as SciPy does.
- `Cluster.silhouetteScore` counts the only point of a cluster as 0, as scikit-learn does, not as 1.
- `Quat.axisAngle` returns the axis of rotations within about 0.002 rad of 0 or of a full turn. It
  was always the x axis there, and the angle lost digits.
- `quad` with its limits in reverse order returns the negative of the integral in order. It stopped
  after one step and gave a wrong value.
- `bfgs` does not report success when the gradient is NaN, or the objective or the point is not
  finite.
- The conjugate transpose of a real matrix in an expression respects
  `LinAlg.maxEvaluatorMatrixElements`, as that of a complex matrix did.
- The documentation of `erfinv` states its measured precision. It claimed about 15 digits
  everywhere; close to ±1 there are fewer.

## [0.3.1] - 2026-06-19

Documentation brought up to date with 0.3.0, plus fixes for defects found in that release.

### Fixed

- `LinAlg.norm` returns NaN when any element is NaN. Orders 1 and ∞ ignored the NaN and
  returned a finite norm; order 2 did so for some positions of the NaN.
- `LinAlg.expm` throws `LinAlgError.invalidParameter` for a NaN element, as documented, instead
  of returning a NaN matrix (#23).
- `NDArray.norm()` (ArraySwift integration) returns the Frobenius norm of a 2-D array again, as
  documented. In 0.3.0 it returned the spectral norm (#24).
- The deprecation messages of `euclideanDistance`, `squaredEuclideanDistance`, and
  `pairwiseDistances` name public `Spatial` functions, and the one of `computeCentroid` says that
  it has no public replacement. They named functions that are internal to the package (#22).
- The MathLex parser (`NUMERICSWIFT_INCLUDE_MATHLEX=1`) works again. In 0.3.0 the build failed on
  a missing import, and the decoder expected the JSON of mathlex before 0.4.0, so every expression
  failed to parse. `MathLexExpression` now decodes the format of mathlex 0.4.0 and later only (#25).

### Documentation

- Backfill the `## [0.3.0]` changelog entry (the 0.3.0 release shipped without one) documenting
  the unified numeric pipeline, the self-aware diagnostics surface, the edge-input hardening
  sweep, and every behaviour/API change.
- README and DocC: the MathLex parser does not accept bracket literals such as `[1, 2, 3]`, as they
  said; matrices are read from LaTeX matrix environments.
- README: add a **Behavioral & API changes (0.3.0)** section surfacing the optional/`Int?`
  return-type changes and other non-source-compatible adjustments for upgraders.
- DocC: add a **Self-Aware Diagnostics** topic group exposing `NumericDiagnostic` and
  `Diagnosed` on the documentation landing page for Swift Package Index hosting.
- DocC: resolve **all** build warnings (stale symbol links, missing parameter docs,
  ambiguous references, and article/enum name-override warnings) — the documentation now
  builds warning-clean for Swift Package Index hosting. The six module guide articles were
  renamed to avoid name collisions with their enums (`Cluster.md` → `ClusterGuide.md`,
  `Geometry.md` → `GeometryGuide.md`, `NumberTheory.md` → `NumberTheoryGuide.md`,
  `Series.md` → `SeriesGuide.md`, `Sparse.md` → `SparseGuide.md`,
  `Spatial.md` → `SpatialGuide.md`).

## [0.3.0] - 2026-06-19

The unified numeric pipeline milestone, plus a multi-round adversarial hardening sweep across
the whole library. Source-compatible for the common path; see **Changed** for the behavioural
adjustments that affect edge-case and error-path callers.

### Added

- **Unified numeric pipeline.** A single recursive evaluator (`MathExpr.evaluateUnified`) routes
  scalars, complex numbers, real matrices, and complex matrices through one dispatch surface.
  - `NumericValue` — a public `Sendable` discriminated union over the four numeric kinds
    (`.scalar`, `.complex`, `.matrix`, `.complexMatrix`) with IEEE-754-aware equality, shape
    introspection, and a `Kind` enum.
  - `NumericDispatch` — a public `enum` namespace exposing `applyBinary`, `applyUnary`, and
    `applyFunction`, routing every `(op, kind)` pair in the dispatch truth table.
  - `MathExpr.evaluateUnified(_:values:complexMode:)` — single-pass AST evaluator backing the
    public `evaluate` / `evaluateComplex` wrappers.
  - Two-tier matrix size cap: `LinAlg.hardMaxMatrixElementCount` (`Int32.max`, `precondition`)
    and `LinAlg.maxEvaluatorMatrixElements` (default 4096², throwing `LinAlg.checkSoftCap`) to
    bound allocator pressure from expression-evaluation inputs.
  - `complexMatrix ^ scalar` — complex-matrix integer power via exponentiation-by-squaring
    (`cinv` for negative exponents).
  - `NumericValue`, `LinAlg.Matrix`, `LinAlg.ComplexMatrix`, and `LinAlg.LinAlgError` now declare
    `Sendable` conformance.
- **Self-aware diagnostics surface.** The library reports when it is used outside the envelope
  where its accuracy holds, without turning a usable best-effort answer into a thrown error.
  - `NumericDiagnostic` — non-fatal diagnostic enum (`outsideEnvelope`, `precisionDegraded`,
    `nonConvergence`).
  - `Diagnosed<T>` — wrapper carrying a best-effort value plus diagnostics and `isReliable`.
  - Result structs (`QuadResult`, `OLSResult`, `RootScalarResult`, …) gained a
    `diagnostics: [NumericDiagnostic]` field; bare-value APIs gained `*Diagnosed` companions
    (`erfinvDiagnosed`, `TDistribution.ppfDiagnosed`, `LinAlg.solveDiagnosed`/`lstsqDiagnosed`,
    the interpolation `eval*Diagnosed` family, `Series.taylorEvalDiagnosed`,
    `KDTree.queryDiagnosed`, …).
  - `brentq` Brent's-method root finder returning a `RootScalarResult`; `KNNResult` struct for
    spatial nearest-neighbour queries.
  - Public envelope-boundary constants (`LinAlg.solveConditionEnvelope`, `erfinvEnvelopeBoundary`,
    `TDistribution.ppfTailEnvelope`, …).
- **End-to-end self-awareness workbench** (`NumericSwiftWorkbenchKit` / `NumericSwiftWorkbench`):
  17 domains × ~100 oracle-backed cases checked against scipy/numpy/statsmodels/sklearn/sympy/cmath
  (1713 cases), wired into CI as a gate.
- Performance gate: four self-relative ratio gates in `NumericSwiftBench` (unified path vs direct
  `LinAlg`), all within threshold.
- DocC `UnifiedPipeline` article and topic group; expanded module articles (incl. `Sparse`).

### Changed

- **GitHub issue #1 fixed — `evaluateComplex` complex-context promotion.** In complex mode a
  negative-real `sqrt`/`log`/`ln` argument, and the `^` operator with a negative base and a
  non-integer exponent, are promoted to the complex **principal** value (numpy/SciPy convention:
  `sqrt(-1) = +i`, `log(-1) = +iπ`) instead of `NaN`. Real `evaluate` keeps the IEEE-754 NaN
  contract. The promotion set is deliberately narrow (`pow(x,y)` as a function, `log10`/`log2`,
  and inverse-trig still return `NaN` for negative reals).
- **`LinAlg.svd` now returns an optional** (`(s:U:Vt:)?`), returning `nil` on decomposition
  failure instead of trapping.
- **`LinAlg.eig` / `LinAlg.eigvals` now return optionals** (still `throws`; return `nil` on
  decomposition failure rather than trapping).
- **`LinAlg.pinv`** (instance and static) **now returns `Matrix?`** instead of a non-optional,
  returning `nil` when the underlying SVD fails.
- **Discrete `ppf` (Bernoulli, Binomial, Poisson) now returns `Int?`**, yielding `nil` for an
  out-of-domain `q` (`NaN`, `< 0`, `> 1`, `±inf`) rather than hitting a `precondition`. Parameter
  validation in the distribution initializers is unchanged.
- **`Double / Complex.zero` now returns `±inf`** (signed per C99 Annex G §G.5.1) instead of `NaN`.
- **Spatial distance metrics return `.nan` on dimension mismatch** (euclidean, manhattan,
  chebyshev, minkowski, cosine, correlation, mahalanobis, …) instead of trapping.
- **Poisson `rvs()` RNG changed** to Hörmann's PTRS (transformed rejection with squeeze) for
  `mu >= 10`; the generated stream differs from prior releases.

### Fixed

- Edge-input hardening sweep (~90 fixes) across the library, driven by a multi-round adversarial
  audit: out-of-domain, non-finite (`NaN`/`±inf`), boundary, and degenerate inputs now return
  documented sentinels (`nil` / `NaN` / diagnostics) instead of trapping or returning silently
  wrong results. Affected areas include distributions (ppf domain guards), linear algebra
  (decomposition/solve failure paths, size caps), spatial metrics, number theory cast boundaries,
  and the expression evaluator.

## [0.2.1] - 2026-05-29

### Added

- `LinAlg.Matrix.inverse() -> Matrix?`: convenience instance method wrapping `LinAlg.inv(self)`
- `LinAlg.Matrix.pinv(rcond:) -> Matrix`: convenience instance method wrapping `LinAlg.pinv(self, rcond:)`
- Pure-Swift fallback expression parser (`MathExprFallbackParser`): hand-rolled tokenizer and
  shunting-yard parser that produces the same `MathLexExpression` AST. Active by default. Covers
  the full arithmetic/function/variable grammar exercised by `MathExprTests`. No external
  dependencies required.

### Changed

- MathLex Rust crate is now **opt-in** (default OFF). Set `NUMERICSWIFT_INCLUDE_MATHLEX=1` to
  activate the Rust-backed parser with full LaTeX support. Without it the package resolves and
  builds as a standalone remote SPM dependency with no unsafe linker flags.
- `MathExpr.parseLatex(_:)` requires the MathLex backend; without it the method throws
  `MathExprError.parseError("LaTeX parsing requires the MathLex backend ...")`.

### Fixed

- `SpecialFunctions`: decompose compound `Complex`/`Double` expressions in `zeta`, `cgamma`,
  `cgammaPositive`, `clgamma`, `clgammaPositive`, `czeta`, and `czetaEta` into explicitly-typed
  locals to eliminate Swift type-checker overload-resolution timeouts (no algorithmic change)
- `Package.swift`: remove unconditional `../mathlex` path dependency and `.unsafeFlags` linker
  setting that blocked remote SPM consumption since 0.2.0

## [0.1.3] - 2026-01-17

### Fixed

- Resolve DocC cycle warnings in LinAlg documentation
  - Renamed LinAlg.md article to LinearAlgebra.md to avoid conflict with LinAlg type
  - Fixed overloaded function disambiguations for `diag(_:)` and `mul(_:_:)`
  - Corrected `solveTriangular` parameter documentation (trans instead of unitDiagonal)

### Documentation

- Documentation now builds with zero warnings for Swift Package Index compatibility

## [0.1.2] - 2026-01-17

### Added

- **ArraySwift Integration**: Comprehensive integration with ArraySwift library when compiled with `NUMERICSWIFT_INCLUDE_ARRAYSWIFT=1`
  - `LinAlg.Matrix` ↔ `NDArray` bidirectional conversion: `toNDArray()`, `Matrix(ndarray:)`
  - Linear algebra methods on `NDArray`: `solve(_:)`, `inv()`, `det()`, `rank()`, `trace()`, `norm()`
  - Matrix decompositions on `NDArray`: `lu()`, `qr()`, `svd()`, `eig()`, `cholesky()`
  - Statistics functions for `NDArray`: `sum`, `mean`, `median`, `variance`, `stddev`, `percentile`, `amin`, `amax`, `ptp`
  - Cumulative operations: `cumsum`, `cumprod`, `diff`
  - Utility functions: `clip`, `roundArray`, `floorArray`, `ceilArray`, `absArray`, `sqrtArray`, `logArray`, `expArray`
  - Trigonometric functions: `sinArray`, `cosArray`, `tanArray`

### Changed

- `Package.swift` test target now conditionally includes ArraySwift dependency and compile flag

### Tests

- Added 32 integration tests for ArraySwift functionality

## [0.1.1] - 2026-01-17

### Added

- Swift Package Index documentation support via `.spi.yml` manifest

### Fixed

- DocC documentation symbol links corrected to match actual function signatures
- Removed self-referential links that caused DocC cycle warnings
- Fixed overloaded function disambiguations (dblquad, tplquad, addConstant)
- Corrected tplquad parameter documentation format

## [0.1.0] - 2026-01-16

### Added

- **Complex Numbers**: Full arithmetic, transcendental functions, and polar form support
- **Constants**: Mathematical constants and physical constants (CODATA 2018)
- **Distributions**: Normal, T, Chi-squared, F, Gamma, Beta, Exponential, Uniform distributions
- **Integration**: Adaptive quadrature (`quad`), double/triple integrals, Romberg integration, ODE solvers (RK4, RK45)
- **Interpolation**: Cubic spline, PCHIP, Akima, Lagrange, barycentric interpolation
- **Optimization**: Bisection, Newton-Raphson, Brent's method, Nelder-Mead, curve fitting
- **Number Theory**: Primality testing, factorization, GCD/LCM, Euler's totient, Mobius function
- **Series**: Polynomial operations, Taylor series evaluation, power series summation
- **Special Functions**: Error functions (erf, erfc, erfinv), Bessel functions, gamma/beta functions, elliptic integrals, Lambert W, zeta function
- **Statistics**: Descriptive statistics, statistical tests (t-test, correlation), z-scores, skew, kurtosis
- **Linear Algebra**: Matrix type with LAPACK-backed decompositions (LU, QR, SVD, Cholesky), solvers
- **Cluster**: K-means, DBSCAN, hierarchical clustering with multiple linkage methods
- **Spatial**: KDTree for nearest neighbor queries, distance metrics, Voronoi, Delaunay
- **Geometry**: SIMD-backed vector/matrix types, coordinate transforms, ellipse fitting
- **Utilities**: vDSP-optimized array operations (exp, log, sin, cos, etc.)
- **MathExpr**: Mathematical expression parser and evaluator
- **Regression**: Linear/polynomial regression, nonlinear curve fitting, ARIMA time series

### Fixed

- `erfinv` now achieves ~14 digit precision across entire domain using Winitzki + Halley refinement
- `TDistribution.pdf` uses lgamma for numerical stability with large df values
- `TDistribution.ppf` improved with lgamma computation and tighter tolerance

### Known Limitations

- T-distribution ppf achieves ~5 digits precision at extreme tails (|p| > 0.9999); central and near-tail regions achieve full precision

### Dependencies

- Requires Swift 5.9+, iOS 15+ / macOS 12+
- Uses Apple Accelerate framework for LAPACK/BLAS/vDSP operations
- Optional ArraySwift integration via `NUMERICSWIFT_INCLUDE_ARRAYSWIFT=1` environment variable
