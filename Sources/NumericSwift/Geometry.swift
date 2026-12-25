//
//  Geometry.swift
//  NumericSwift
//
//  High-performance 2D/3D geometry using SIMD.
//
//  Licensed under the Apache License, Version 2.0.
//

import Foundation
import simd

// MARK: - Type Aliases

/// 2D vector type.
public typealias Vec2 = simd_double2

/// 3D vector type.
public typealias Vec3 = simd_double3

/// 4D vector type.
public typealias Vec4 = simd_double4

/// Quaternion type.
public typealias Quat = simd_quatd

/// 4x4 matrix type.
public typealias Mat4 = simd_double4x4

// MARK: - Vec2 Extensions

extension Vec2 {
    /// Create a Vec2 from an array.
    public init?(_ array: [Double]) {
        guard array.count >= 2 else { return nil }
        self.init(array[0], array[1])
    }

    /// Angle of the vector from positive x-axis.
    public var angle: Double {
        atan2(y, x)
    }

    /// 2D cross product (returns z-component of 3D cross).
    public func cross(_ other: Vec2) -> Double {
        x * other.y - y * other.x
    }

    /// Rotate vector by angle (radians).
    public func rotated(by theta: Double) -> Vec2 {
        let c = cos(theta)
        let s = sin(theta)
        return Vec2(x * c - y * s, x * s + y * c)
    }

    /// Project onto another vector.
    public func projected(onto other: Vec2) -> Vec2 {
        let lenSq = simd_length_squared(other)
        guard lenSq > 0 else { return Vec2.zero }
        return other * (simd_dot(self, other) / lenSq)
    }

    /// Perpendicular vector (90° counter-clockwise).
    public var perpendicular: Vec2 {
        Vec2(-y, x)
    }

    /// Convert to polar coordinates (r, theta).
    public var polar: (r: Double, theta: Double) {
        (simd_length(self), atan2(y, x))
    }

    /// Create from polar coordinates.
    public static func fromPolar(r: Double, theta: Double) -> Vec2 {
        Vec2(r * cos(theta), r * sin(theta))
    }
}

// MARK: - Vec3 Extensions

extension Vec3 {
    /// Create a Vec3 from an array.
    public init?(_ array: [Double]) {
        guard array.count >= 3 else { return nil }
        self.init(array[0], array[1], array[2])
    }

    /// Rotate vector around axis by angle.
    public func rotated(around axis: Vec3, by angle: Double) -> Vec3 {
        let q = Quat(angle: angle, axis: simd_normalize(axis))
        return q.act(self)
    }

    /// Project onto another vector.
    public func projected(onto other: Vec3) -> Vec3 {
        let lenSq = simd_length_squared(other)
        guard lenSq > 0 else { return Vec3.zero }
        return other * (simd_dot(self, other) / lenSq)
    }

    /// Convert to spherical coordinates (r, theta, phi).
    ///
    /// Uses the **physics / ISO 80000-2** convention:
    /// - `r`: radial distance, `r ≥ 0`
    /// - `theta`: polar angle measured from the +z axis, in `[0, π]`
    /// - `phi`: azimuthal angle in the xy-plane measured from +x, in `(-π, π]`
    ///
    /// Formulas: `r = ‖self‖`, `theta = acos(z / r)`, `phi = atan2(y, x)`.
    ///
    /// The result is consistent with ``Geometry/sphericalToCart(r:theta:phi:)`` and
    /// ``Geometry/cartToSpherical(x:y:z:)``. At the poles (theta = 0 or π) the azimuthal
    /// angle phi is mathematically undefined; this implementation returns `phi = 0`.
    /// At the origin (r = 0) both angles are returned as 0.
    ///
    /// > Breaking Change: Prior to this fix, `Vec3.spherical` used the **math**
    /// > convention (theta = azimuthal in xy-plane, phi = polar from z). The
    /// > return values of `.y` (theta) and `.z` (phi) are now swapped relative
    /// > to that old convention. Code that read `vec.spherical.y` as the
    /// > azimuthal angle must now read `vec.spherical.z` instead, and vice versa.
    public var spherical: (r: Double, theta: Double, phi: Double) {
        let r = simd_length(self)
        guard r > 0 else { return (0, 0, 0) }
        let theta = acos(z / r)
        let phi = atan2(y, x)
        return (r, theta, phi)
    }

    /// Create a `Vec3` from spherical coordinates (physics / ISO 80000-2 convention).
    ///
    /// - Parameters:
    ///   - r: Radial distance (`r ≥ 0`).
    ///   - theta: Polar angle from the +z axis, in `[0, π]`.
    ///   - phi: Azimuthal angle in the xy-plane from +x, in `(-π, π]`.
    ///
    /// Formulas: `x = r·sin(θ)·cos(φ)`, `y = r·sin(θ)·sin(φ)`, `z = r·cos(θ)`.
    ///
    /// This is the inverse of ``spherical``.
    public static func fromSpherical(r: Double, theta: Double, phi: Double) -> Vec3 {
        let sinTheta = sin(theta)
        return Vec3(r * sinTheta * cos(phi), r * sinTheta * sin(phi), r * cos(theta))
    }

    /// Convert to cylindrical coordinates (r, theta, z).
    public var cylindrical: (r: Double, theta: Double, z: Double) {
        (sqrt(x * x + y * y), atan2(y, x), z)
    }

    /// Create from cylindrical coordinates.
    public static func fromCylindrical(r: Double, theta: Double, z: Double) -> Vec3 {
        Vec3(r * cos(theta), r * sin(theta), z)
    }
}

// MARK: - Quaternion Extensions

extension Quat {
    /// Create from Euler angles (ZYX order).
    public static func fromEuler(roll: Double, pitch: Double, yaw: Double) -> Quat {
        let cy = cos(yaw * 0.5)
        let sy = sin(yaw * 0.5)
        let cp = cos(pitch * 0.5)
        let sp = sin(pitch * 0.5)
        let cr = cos(roll * 0.5)
        let sr = sin(roll * 0.5)

        return Quat(
            ix: sr * cp * cy - cr * sp * sy,
            iy: cr * sp * cy + sr * cp * sy,
            iz: cr * cp * sy - sr * sp * cy,
            r: cr * cp * cy + sr * sp * sy
        )
    }

    /// Convert to Euler angles (roll, pitch, yaw).
    public var euler: (roll: Double, pitch: Double, yaw: Double) {
        let sinrCosp = 2.0 * (real * imag.x + imag.y * imag.z)
        let cosrCosp = 1.0 - 2.0 * (imag.x * imag.x + imag.y * imag.y)
        let roll = atan2(sinrCosp, cosrCosp)

        let sinp = 2.0 * (real * imag.y - imag.z * imag.x)
        let pitch = abs(sinp) >= 1 ? copysign(.pi / 2, sinp) : asin(sinp)

        let sinyCosp = 2.0 * (real * imag.z + imag.x * imag.y)
        let cosyCosp = 1.0 - 2.0 * (imag.y * imag.y + imag.z * imag.z)
        let yaw = atan2(sinyCosp, cosyCosp)

        return (roll, pitch, yaw)
    }

    /// Convert to axis-angle representation, with the angle in [0, 2π].
    ///
    /// Without a rotation every axis is right, and the result is the x axis.
    public var axisAngle: (axis: Vec3, angle: Double) {
        // From the vector part: close to 1 the real part has few digits left for the angle.
        // Scaled by its largest component, whose square may be too small for a Double.
        let largest = max(abs(imag.x), abs(imag.y), abs(imag.z))
        guard imag != .zero else { return (Vec3(1, 0, 0), 2.0 * atan2(0, real)) }
        let scaled = imag / largest
        let length = simd_length(scaled)
        return (scaled / length, 2.0 * atan2(length * largest, real))
    }

    /// Convert to 4x4 rotation matrix.
    public var matrix: Mat4 {
        let x = imag.x, y = imag.y, z = imag.z, w = real
        let xx = x * x, yy = y * y, zz = z * z
        let xy = x * y, xz = x * z, yz = y * z
        let wx = w * x, wy = w * y, wz = w * z

        return Mat4(columns: (
            Vec4(1 - 2*(yy + zz), 2*(xy + wz), 2*(xz - wy), 0),
            Vec4(2*(xy - wz), 1 - 2*(xx + zz), 2*(yz + wx), 0),
            Vec4(2*(xz + wy), 2*(yz - wx), 1 - 2*(xx + yy), 0),
            Vec4(0, 0, 0, 1)
        ))
    }

    /// Dot product of quaternions.
    public func dot(_ other: Quat) -> Double {
        real * other.real + imag.x * other.imag.x + imag.y * other.imag.y + imag.z * other.imag.z
    }
}

// MARK: - Mat4 Extensions

extension Mat4 {
    /// Create translation matrix.
    public static func translation(_ t: Vec3) -> Mat4 {
        Mat4(columns: (
            Vec4(1, 0, 0, 0),
            Vec4(0, 1, 0, 0),
            Vec4(0, 0, 1, 0),
            Vec4(t.x, t.y, t.z, 1)
        ))
    }

    /// Create rotation matrix around X axis.
    public static func rotationX(_ angle: Double) -> Mat4 {
        let c = cos(angle), s = sin(angle)
        return Mat4(columns: (
            Vec4(1, 0, 0, 0),
            Vec4(0, c, s, 0),
            Vec4(0, -s, c, 0),
            Vec4(0, 0, 0, 1)
        ))
    }

    /// Create rotation matrix around Y axis.
    public static func rotationY(_ angle: Double) -> Mat4 {
        let c = cos(angle), s = sin(angle)
        return Mat4(columns: (
            Vec4(c, 0, -s, 0),
            Vec4(0, 1, 0, 0),
            Vec4(s, 0, c, 0),
            Vec4(0, 0, 0, 1)
        ))
    }

    /// Create rotation matrix around Z axis.
    public static func rotationZ(_ angle: Double) -> Mat4 {
        let c = cos(angle), s = sin(angle)
        return Mat4(columns: (
            Vec4(c, s, 0, 0),
            Vec4(-s, c, 0, 0),
            Vec4(0, 0, 1, 0),
            Vec4(0, 0, 0, 1)
        ))
    }

    /// Create rotation matrix around arbitrary axis.
    public static func rotation(angle: Double, axis: Vec3) -> Mat4 {
        let q = Quat(angle: angle, axis: simd_normalize(axis))
        return q.matrix
    }

    /// Create scale matrix.
    public static func scale(_ s: Vec3) -> Mat4 {
        Mat4(diagonal: Vec4(s.x, s.y, s.z, 1))
    }

    /// Apply transformation to a 3D point.
    public func apply(_ point: Vec3) -> Vec3 {
        let v4 = self * Vec4(point.x, point.y, point.z, 1)
        return Vec3(v4.x, v4.y, v4.z)
    }
}

// MARK: - Coordinate Conversions


// MARK: - Geometry Namespace

/// Coordinate conversions, geometric operations, and curve fitting.
///
/// SIMD types (`Vec2`, `Vec3`, `Vec4`, `Mat4`, `Quat`) and their operators
/// remain top-level for ergonomic use; this namespace groups free functions.
///
/// ## Overview
///
/// ```swift
/// let r    = Geometry.deg2rad(45.0)
/// let hull = Geometry.convexHull2D(points)
/// let fit  = Geometry.circleFitTaubin(pts)
/// ```
public enum Geometry {
    /// Convert degrees to radians.
    ///
    /// - Parameter degrees: Angle in degrees
    /// - Returns: Angle in radians
    public static func deg2rad(_ degrees: Double) -> Double {
        degrees * .pi / 180.0
    }

    /// Convert radians to degrees.
    ///
    /// - Parameter radians: Angle in radians
    /// - Returns: Angle in degrees
    public static func rad2deg(_ radians: Double) -> Double {
        radians * 180.0 / .pi
    }

    /// Convert polar coordinates to Cartesian.
    ///
    /// - Parameters:
    ///   - r: Radius
    ///   - theta: Angle in radians
    /// - Returns: Tuple (x, y)
    public static func polarToCart(r: Double, theta: Double) -> (x: Double, y: Double) {
        (r * cos(theta), r * sin(theta))
    }

    /// Convert Cartesian coordinates to polar.
    ///
    /// - Parameters:
    ///   - x: X coordinate
    ///   - y: Y coordinate
    /// - Returns: Tuple (r, theta) where theta is in radians
    public static func cartToPolar(x: Double, y: Double) -> (r: Double, theta: Double) {
        (sqrt(x * x + y * y), atan2(y, x))
    }

    /// Convert spherical coordinates to Cartesian.
    ///
    /// Uses physics convention:
    /// - theta: polar angle (from z-axis) in radians
    /// - phi: azimuthal angle (from x-axis in xy-plane) in radians
    ///
    /// - Parameters:
    ///   - r: Radius
    ///   - theta: Polar angle (from z-axis) in radians
    ///   - phi: Azimuthal angle (from x-axis in xy-plane) in radians
    /// - Returns: Tuple (x, y, z)
    public static func sphericalToCart(r: Double, theta: Double, phi: Double) -> (x: Double, y: Double, z: Double) {
        let sinTheta = sin(theta)
        let x = r * sinTheta * cos(phi)
        let y = r * sinTheta * sin(phi)
        let z = r * cos(theta)
        return (x, y, z)
    }

    /// Convert Cartesian coordinates to spherical.
    ///
    /// Uses physics convention:
    /// - theta: polar angle (from z-axis) in radians
    /// - phi: azimuthal angle (from x-axis in xy-plane) in radians
    ///
    /// - Parameters:
    ///   - x: X coordinate
    ///   - y: Y coordinate
    ///   - z: Z coordinate
    /// - Returns: Tuple (r, theta, phi) where angles are in radians
    public static func cartToSpherical(x: Double, y: Double, z: Double) -> (r: Double, theta: Double, phi: Double) {
        let r = sqrt(x * x + y * y + z * z)
        let theta = r > 0 ? acos(z / r) : 0
        let phi = atan2(y, x)
        return (r, theta, phi)
    }

    // MARK: - Geometric Calculations

    /// Compute distance between two 2D points.
    public static func distance2D(_ a: Vec2, _ b: Vec2) -> Double {
        simd_distance(a, b)
    }

    /// Compute distance between two 3D points.
    public static func distance3D(_ a: Vec3, _ b: Vec3) -> Double {
        simd_distance(a, b)
    }

    /// Compute angle between two 2D vectors.
    public static func angleBetween2D(_ a: Vec2, _ b: Vec2) -> Double {
        let dot = simd_dot(a, b)
        let lenA = simd_length(a)
        let lenB = simd_length(b)
        guard lenA > 0 && lenB > 0 else { return 0 }
        return acos(max(-1, min(1, dot / (lenA * lenB))))
    }

    /// Compute angle between two 3D vectors.
    public static func angleBetween3D(_ a: Vec3, _ b: Vec3) -> Double {
        let dot = simd_dot(a, b)
        let lenA = simd_length(a)
        let lenB = simd_length(b)
        guard lenA > 0 && lenB > 0 else { return 0 }
        return acos(max(-1, min(1, dot / (lenA * lenB))))
    }

    /// Compute convex hull of 2D points using Graham scan.
    /// Returns points in counter-clockwise order.
    public static func convexHull2D(_ points: [Vec2]) -> [Vec2] {
        guard points.count >= 3 else { return points }

        // Find bottom-most point (leftmost if tie)
        var start = points[0]
        var startIdx = 0
        for (i, p) in points.enumerated() {
            if p.y < start.y || (p.y == start.y && p.x < start.x) {
                start = p
                startIdx = i
            }
        }

        var remaining = points
        remaining.remove(at: startIdx)

        // Sort by polar angle
        remaining.sort { a, b in
            let angleA = atan2(a.y - start.y, a.x - start.x)
            let angleB = atan2(b.y - start.y, b.x - start.x)
            if abs(angleA - angleB) < 1e-10 {
                return simd_distance_squared(start, a) < simd_distance_squared(start, b)
            }
            return angleA < angleB
        }

        // Graham scan
        var hull = [start]

        func ccw(_ a: Vec2, _ b: Vec2, _ c: Vec2) -> Double {
            (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
        }

        for p in remaining {
            while hull.count >= 2 && ccw(hull[hull.count - 2], hull[hull.count - 1], p) <= 0 {
                hull.removeLast()
            }
            hull.append(p)
        }

        return hull
    }

    /// Test if a point is inside a polygon using ray casting.
    public static func pointInPolygon(_ point: Vec2, _ polygon: [Vec2]) -> Bool {
        guard polygon.count >= 3 else { return false }

        var inside = false
        var j = polygon.count - 1
        for i in 0..<polygon.count {
            if ((polygon[i].y > point.y) != (polygon[j].y > point.y)) &&
               (point.x < (polygon[j].x - polygon[i].x) * (point.y - polygon[i].y) / (polygon[j].y - polygon[i].y) + polygon[i].x) {
                inside = !inside
            }
            j = i
        }
        return inside
    }

    /// Line-line intersection in 2D.
    /// Returns nil if lines are parallel.
    public static func lineIntersection2D(p1: Vec2, p2: Vec2, p3: Vec2, p4: Vec2) -> Vec2? {
        let d1 = p2 - p1
        let d2 = p4 - p3
        let cross = d1.x * d2.y - d1.y * d2.x

        guard abs(cross) > 1e-10 else { return nil }

        let d3 = p3 - p1
        let t = (d3.x * d2.y - d3.y * d2.x) / cross

        return p1 + d1 * t
    }

    /// Compute area of a triangle.
    public static func triangleArea2D(_ p1: Vec2, _ p2: Vec2, _ p3: Vec2) -> Double {
        abs((p2.x - p1.x) * (p3.y - p1.y) - (p3.x - p1.x) * (p2.y - p1.y)) / 2.0
    }

    /// Compute area of a 3D triangle.
    public static func triangleArea3D(_ p1: Vec3, _ p2: Vec3, _ p3: Vec3) -> Double {
        simd_length(simd_cross(p2 - p1, p3 - p1)) / 2.0
    }

    /// Compute centroid of 2D points.
    public static func centroid2D(_ points: [Vec2]) -> Vec2? {
        guard !points.isEmpty else { return nil }
        var sum = Vec2.zero
        for p in points {
            sum += p
        }
        return sum / Double(points.count)
    }

    /// Compute centroid of 3D points.
    public static func centroid3D(_ points: [Vec3]) -> Vec3? {
        guard !points.isEmpty else { return nil }
        var sum = Vec3.zero
        for p in points {
            sum += p
        }
        return sum / Double(points.count)
    }

    /// Result of circle from 3 points.
    public struct CircleResult {
        public let center: Vec2
        public let radius: Double
    }

    /// Compute circle through 3 points.
    /// Returns nil if points are collinear.
    public static func circleFrom3Points(_ p1: Vec2, _ p2: Vec2, _ p3: Vec2) -> CircleResult? {
        let ax = p1.x, ay = p1.y
        let bx = p2.x, by = p2.y
        let cx = p3.x, cy = p3.y

        let d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        guard abs(d) > 1e-10 else { return nil }

        let ux = ((ax*ax + ay*ay) * (by - cy) + (bx*bx + by*by) * (cy - ay) + (cx*cx + cy*cy) * (ay - by)) / d
        let uy = ((ax*ax + ay*ay) * (cx - bx) + (bx*bx + by*by) * (ax - cx) + (cx*cx + cy*cy) * (bx - ax)) / d
        let center = Vec2(ux, uy)
        let radius = simd_distance(center, p1)

        return CircleResult(center: center, radius: radius)
    }

    /// Result of plane from 3 points.
    public struct PlaneResult {
        public let normal: Vec3
        public let d: Double  // ax + by + cz + d = 0

        public init(normal: Vec3, d: Double) {
            self.normal = normal
            self.d = d
        }
    }

    /// Compute plane through 3 points.
    public static func planeFrom3Points(_ p1: Vec3, _ p2: Vec3, _ p3: Vec3) -> PlaneResult? {
        let v1 = p2 - p1
        let v2 = p3 - p1
        let normal = simd_normalize(simd_cross(v1, v2))
        guard !normal.x.isNaN else { return nil }
        let d = -simd_dot(normal, p1)
        return PlaneResult(normal: normal, d: d)
    }

    /// Compute signed distance from point to plane.
    public static func pointPlaneDistance(_ point: Vec3, _ plane: PlaneResult) -> Double {
        simd_dot(plane.normal, point) + plane.d
    }

    /// Line-plane intersection.
    /// Returns nil if line is parallel to plane.
    public static func linePlaneIntersection(linePoint: Vec3, lineDir: Vec3, plane: PlaneResult) -> Vec3? {
        let denom = simd_dot(plane.normal, lineDir)
        guard abs(denom) > 1e-10 else { return nil }

        let t = -(simd_dot(plane.normal, linePoint) + plane.d) / denom
        return linePoint + lineDir * t
    }

    /// Plane-plane intersection.
    /// Returns a line (point + direction) or nil if parallel.
    public static func planePlaneIntersection(_ plane1: PlaneResult, _ plane2: PlaneResult) -> (point: Vec3, direction: Vec3)? {
        let direction = simd_cross(plane1.normal, plane2.normal)
        let lenSq = simd_length_squared(direction)
        guard lenSq > 1e-10 else { return nil }

        // Find a point on the intersection line
        let n1 = plane1.normal, d1 = plane1.d
        let n2 = plane2.normal, d2 = plane2.d

        // Solve for point where planes intersect (set one coordinate to 0)
        let absDir = Vec3(abs(direction.x), abs(direction.y), abs(direction.z))
        var point = Vec3.zero

        if absDir.z >= absDir.x && absDir.z >= absDir.y {
            // Set z = 0, solve for x, y
            let det = n1.x * n2.y - n1.y * n2.x
            if abs(det) > 1e-10 {
                point = Vec3(
                    (-d1 * n2.y + d2 * n1.y) / det,
                    (-n1.x * d2 + n2.x * d1) / det,
                    0
                )
            }
        } else if absDir.y >= absDir.x {
            // Set y = 0
            let det = n1.x * n2.z - n1.z * n2.x
            if abs(det) > 1e-10 {
                point = Vec3(
                    (-d1 * n2.z + d2 * n1.z) / det,
                    0,
                    (-n1.x * d2 + n2.x * d1) / det
                )
            }
        } else {
            // Set x = 0
            let det = n1.y * n2.z - n1.z * n2.y
            if abs(det) > 1e-10 {
                point = Vec3(
                    0,
                    (-d1 * n2.z + d2 * n1.z) / det,
                    (-n1.y * d2 + n2.y * d1) / det
                )
            }
        }

        return (point, simd_normalize(direction))
    }

    /// Result of sphere from 4 points.
    public struct SphereResult {
        public let center: Vec3
        public let radius: Double
    }

    /// Compute sphere through 4 points.
    /// Returns nil if points are coplanar.
    public static func sphereFrom4Points(_ p1: Vec3, _ p2: Vec3, _ p3: Vec3, _ p4: Vec3) -> SphereResult? {
        // Use determinant method
        let a = p2 - p1
        let b = p3 - p1
        let c = p4 - p1

        let det = simd_dot(a, simd_cross(b, c))
        guard abs(det) > 1e-10 else { return nil }

        let a2 = simd_length_squared(a)
        let b2 = simd_length_squared(b)
        let c2 = simd_length_squared(c)

        let u = simd_cross(b, c) * a2 + simd_cross(c, a) * b2 + simd_cross(a, b) * c2
        let center = p1 + u / (2.0 * det)
        let radius = simd_distance(center, p1)

        return SphereResult(center: center, radius: radius)
    }

    // MARK: - Circle Fitting

    /// Result of circle fitting.
    public struct CircleFitResult: Sendable {
        public let center: Vec2
        public let radius: Double
        public let residuals: [Double]

        /// Diagnostics emitted while fitting (e.g. an
        /// ``NumericDiagnostic/outsideEnvelope(method:reason:)`` when the input
        /// points are collinear or fewer than three, making the circle ill-posed).
        ///
        /// Empty for a well-posed fit. The associated `center`/`radius` are still
        /// a best-effort answer when a diagnostic is present, but a caller should
        /// treat a non-empty `diagnostics` (specifically an `outsideEnvelope`
        /// entry) as a signal that the result may be unreliable.
        public let diagnostics: [NumericDiagnostic]

        /// Create a circle-fit result.
        ///
        /// - Parameters:
        ///   - center: Best-fit circle centre in 2D.
        ///   - radius: Best-fit circle radius; `≥ 0`.
        ///   - residuals: Per-point signed distances from the fitted circle (positive = outside).
        ///   - diagnostics: Diagnostics emitted while fitting; defaults
        ///     to empty so existing call sites remain source-compatible.
        public init(
            center: Vec2,
            radius: Double,
            residuals: [Double],
            diagnostics: [NumericDiagnostic] = []
        ) {
            self.center = center
            self.radius = radius
            self.residuals = residuals
            self.diagnostics = diagnostics
        }
    }

    /// Relative collinearity threshold for circle fitting.
    ///
    /// The fit is flagged ill-posed when the points' deviation from their
    /// best-fit line, measured by the smaller spread eigenvalue normalised by the
    /// overall scatter, drops below this value. A unique circle is undetermined
    /// when the points lie on (or arbitrarily close to) a single line.
    private static let circleFitCollinearityThreshold = 1e-9

    /// Detect a degenerate circle-fit configuration (collinear or fewer than 3
    /// points) and, if found, return the ``NumericDiagnostic`` the fitters emit.
    ///
    /// Collinearity is measured scale-independently: the points' 2×2 scatter
    /// (covariance) matrix is formed about the centroid and its two eigenvalues
    /// λ₁ ≥ λ₂ ≥ 0 are computed in closed form. The ratio λ₂ / λ₁ is the relative
    /// transverse spread; it is ~0 for points on a line and O(1) for points
    /// scattered around a circle. Below ``circleFitCollinearityThreshold`` the
    /// circle is ill-posed (no unique solution / huge condition number).
    ///
    /// - Returns: `nil` for a well-posed configuration; otherwise the
    ///   `outsideEnvelope` diagnostic the fit should surface (named by `method`).
    private static func circleFitEnvelopeDiagnostic(
        _ points: [Vec2],
        method: String
    ) -> NumericDiagnostic? {
        let n = points.count
        if n < 3 {
            return .outsideEnvelope(
                method: method,
                reason: "fewer than 3 points (\(n)) — a circle is undetermined"
            )
        }

        // Centroid-relative scatter matrix [[sxx, sxy], [sxy, syy]].
        var meanX = 0.0, meanY = 0.0
        for p in points { meanX += p.x; meanY += p.y }
        meanX /= Double(n); meanY /= Double(n)

        var sxx = 0.0, syy = 0.0, sxy = 0.0
        for p in points {
            let dx = p.x - meanX, dy = p.y - meanY
            sxx += dx * dx
            syy += dy * dy
            sxy += dx * dy
        }

        let trace = sxx + syy
        // All points coincide → no spread at all.
        guard trace > 0 else {
            return .outsideEnvelope(
                method: method,
                reason: "all points coincide — a circle is undetermined"
            )
        }

        // Eigenvalues of a symmetric 2×2: (trace ± sqrt(trace² − 4·det)) / 2.
        // The scatter matrix is positive semidefinite by construction (a sum of
        // outer products), so det ≥ 0 and 0 ≤ lambdaMin ≤ lambdaMax. With
        // trace > 0 (guarded above) lambdaMax is strictly positive, so the ratio
        // is well-defined; the guard and the clamp below only defend against
        // floating-point round-off pushing det slightly negative.
        let det = sxx * syy - sxy * sxy
        let disc = max(0.0, trace * trace - 4.0 * det)
        let root = sqrt(disc)
        let lambdaMax = (trace + root) / 2.0
        let lambdaMin = max(0.0, (trace - root) / 2.0)
        guard lambdaMax > 0 else {
            return .outsideEnvelope(
                method: method,
                reason: "degenerate scatter matrix — a circle is undetermined"
            )
        }
        let relativeTransverseSpread = lambdaMin / lambdaMax

        if relativeTransverseSpread < circleFitCollinearityThreshold {
            return .outsideEnvelope(
                method: method,
                reason: "points are collinear or near-collinear "
                    + "(relative transverse spread \(relativeTransverseSpread) < "
                    + "\(circleFitCollinearityThreshold)) — a circle is undetermined"
            )
        }
        return nil
    }

    /// Build a degenerate best-effort ``CircleFitResult`` for an ill-posed input.
    ///
    /// The centre is the point centroid (or the origin when there are no points)
    /// and the radius is `0`; the supplied `diagnostic` is the signal that this is
    /// not a real fit. Used by the fitters when the input is too small or
    /// collinear to determine a circle.
    private static func degenerateCircleFit(
        _ points: [Vec2],
        diagnostic: NumericDiagnostic
    ) -> CircleFitResult {
        var cx = 0.0, cy = 0.0
        for p in points { cx += p.x; cy += p.y }
        let n = Double(max(points.count, 1))
        return CircleFitResult(
            center: Vec2(cx / n, cy / n),
            radius: 0,
            residuals: [],
            diagnostics: [diagnostic]
        )
    }

    /// Fit circle to points using algebraic method (Kasa).
    ///
    /// When the input is ill-posed — fewer than three points, or points that lie
    /// on (or arbitrarily close to) a single line — the returned
    /// ``CircleFitResult/diagnostics`` carries an
    /// ``NumericDiagnostic/outsideEnvelope(method:reason:)`` entry. The numeric
    /// `center`/`radius` are still computed best-effort where the linear system
    /// remains solvable; the diagnostic is the signal that they may be unreliable.
    public static func circleFitAlgebraic(_ points: [Vec2]) -> CircleFitResult? {
        let n = points.count
        let envelopeDiag = circleFitEnvelopeDiagnostic(points, method: "circleFitAlgebraic")
        guard n >= 3 else {
            // Insufficient data — a circle is undetermined. Surface the diagnostic
            // on a degenerate best-effort result (centroid, zero radius) rather
            // than a bare nil so the signal reaches the caller.
            guard let diag = envelopeDiag else { return nil }
            return degenerateCircleFit(points, diagnostic: diag)
        }

        // Build matrices for Ax = b
        // Equation: x² + y² = 2*cx*x + 2*cy*y + (r² - cx² - cy²)
        var sumX = 0.0, sumY = 0.0, sumXX = 0.0, sumYY = 0.0, sumXY = 0.0
        var sumXXX = 0.0, sumYYY = 0.0, sumXYY = 0.0, sumXXY = 0.0

        for p in points {
            let x = p.x, y = p.y
            sumX += x
            sumY += y
            sumXX += x * x
            sumYY += y * y
            sumXY += x * y
            sumXXX += x * x * x
            sumYYY += y * y * y
            sumXYY += x * y * y
            sumXXY += x * x * y
        }

        let nd = Double(n)

        // Solve 3x3 system
        let a11 = sumXX, a12 = sumXY, a13 = sumX
        let a21 = sumXY, a22 = sumYY, a23 = sumY
        let a31 = sumX, a32 = sumY, a33 = nd

        let b1 = sumXXX + sumXYY
        let b2 = sumXXY + sumYYY
        let b3 = sumXX + sumYY

        // Cramer's rule
        let det = a11 * (a22 * a33 - a23 * a32) - a12 * (a21 * a33 - a23 * a31) + a13 * (a21 * a32 - a22 * a31)
        guard abs(det) > 1e-10 else {
            // Singular normal equations. If this is the known ill-posed regime
            // (collinear / near-collinear), surface a degenerate best-effort
            // result carrying the diagnostic rather than a bare nil, so the
            // signal reaches the caller.
            if let diag = envelopeDiag {
                return CircleFitResult(
                    center: Vec2(sumX / nd, sumY / nd),
                    radius: 0,
                    residuals: [],
                    diagnostics: [diag]
                )
            }
            return nil
        }

        let detA = b1 * (a22 * a33 - a23 * a32) - a12 * (b2 * a33 - a23 * b3) + a13 * (b2 * a32 - a22 * b3)
        let detB = a11 * (b2 * a33 - a23 * b3) - b1 * (a21 * a33 - a23 * a31) + a13 * (a21 * b3 - b2 * a31)
        let detC = a11 * (a22 * b3 - b2 * a32) - a12 * (a21 * b3 - b2 * a31) + b1 * (a21 * a32 - a22 * a31)

        let A = detA / det
        let B = detB / det
        let C = detC / det

        let cx = A / 2.0
        let cy = B / 2.0
        let radius = sqrt(C + cx * cx + cy * cy)

        let center = Vec2(cx, cy)

        // Compute residuals
        var residuals = [Double]()
        for p in points {
            let dist = simd_distance(p, center)
            residuals.append(dist - radius)
        }

        return CircleFitResult(
            center: center,
            radius: radius,
            residuals: residuals,
            diagnostics: envelopeDiag.map { [$0] } ?? []
        )
    }

    /// Fit circle using Taubin method (more robust).
    ///
    /// When the input is ill-posed — fewer than three points, or points that lie
    /// on (or arbitrarily close to) a single line — the returned
    /// ``CircleFitResult/diagnostics`` carries an
    /// ``NumericDiagnostic/outsideEnvelope(method:reason:)`` entry. The numeric
    /// `center`/`radius` are still computed best-effort where the eigenproblem
    /// remains solvable; the diagnostic is the signal that they may be unreliable.
    public static func circleFitTaubin(_ points: [Vec2]) -> CircleFitResult? {
        let n = points.count
        let envelopeDiag = circleFitEnvelopeDiagnostic(points, method: "circleFitTaubin")
        guard n >= 3 else {
            // Insufficient data — a circle is undetermined. Surface the diagnostic
            // on a degenerate best-effort result rather than a bare nil.
            guard let diag = envelopeDiag else { return nil }
            return degenerateCircleFit(points, diagnostic: diag)
        }

        // Center data
        var meanX = 0.0, meanY = 0.0
        for p in points {
            meanX += p.x
            meanY += p.y
        }
        meanX /= Double(n)
        meanY /= Double(n)

        // Compute moments
        var Mxx = 0.0, Myy = 0.0, Mxy = 0.0
        var Mxz = 0.0, Myz = 0.0, Mzz = 0.0

        for p in points {
            let xi = p.x - meanX
            let yi = p.y - meanY
            let zi = xi * xi + yi * yi

            Mxx += xi * xi
            Myy += yi * yi
            Mxy += xi * yi
            Mxz += xi * zi
            Myz += yi * zi
            Mzz += zi * zi
        }

        Mxx /= Double(n)
        Myy /= Double(n)
        Mxy /= Double(n)
        Mxz /= Double(n)
        Myz /= Double(n)
        Mzz /= Double(n)

        // Coefficients of characteristic polynomial
        let Mz = Mxx + Myy
        let Cov_xy = Mxx * Myy - Mxy * Mxy
        let Var_z = Mzz - Mz * Mz

        let A3 = 4.0 * Mz
        let A2 = -3.0 * Mz * Mz - Mzz
        let A1 = Var_z * Mz + 4.0 * Cov_xy * Mz - Mxz * Mxz - Myz * Myz
        let A0 = Mxz * (Mxz * Myy - Myz * Mxy) + Myz * (Myz * Mxx - Mxz * Mxy) - Var_z * Cov_xy

        // Newton's method for finding root
        var y = A0
        var x = 0.0

        for _ in 0..<20 {
            let Dy = A1 + x * (2.0 * A2 + x * 3.0 * A3)
            let xnew = x - y / Dy
            if abs(xnew - x) < 1e-12 { break }
            x = xnew
            y = A0 + x * (A1 + x * (A2 + x * A3))
        }

        // Compute parameters
        let det = x * x - x * Mz + Cov_xy
        guard abs(det) > 1e-10 else {
            // Degenerate eigenproblem. For the known ill-posed regime (collinear
            // / near-collinear) surface a best-effort centroid result carrying the
            // diagnostic rather than a bare nil, so the signal reaches the caller.
            if let diag = envelopeDiag {
                return CircleFitResult(
                    center: Vec2(meanX, meanY),
                    radius: 0,
                    residuals: [],
                    diagnostics: [diag]
                )
            }
            return nil
        }

        let cx = (Mxz * (Myy - x) - Myz * Mxy) / det / 2.0 + meanX
        let cy = (Myz * (Mxx - x) - Mxz * Mxy) / det / 2.0 + meanY
        let radius = sqrt((cx - meanX) * (cx - meanX) + (cy - meanY) * (cy - meanY) + Mz + 2.0 * x)

        let center = Vec2(cx, cy)

        // Compute residuals
        var residuals = [Double]()
        for p in points {
            let dist = simd_distance(p, center)
            residuals.append(dist - radius)
        }

        return CircleFitResult(
            center: center,
            radius: radius,
            residuals: residuals,
            diagnostics: envelopeDiag.map { [$0] } ?? []
        )
    }

    // MARK: - Sphere Fitting

    /// Result of sphere fitting.
    public struct SphereFitResult {
        public let center: Vec3
        public let radius: Double
        public let residuals: [Double]
    }

    /// Fit sphere to points using algebraic method.
    public static func sphereFitAlgebraic(_ points: [Vec3]) -> SphereFitResult? {
        let n = points.count
        guard n >= 4 else { return nil }

        // Build normal equations: Ax = b
        // x² + y² + z² = 2*cx*x + 2*cy*y + 2*cz*z + (r² - cx² - cy² - cz²)
        var sumX = 0.0, sumY = 0.0, sumZ = 0.0
        var sumXX = 0.0, sumYY = 0.0, sumZZ = 0.0
        var sumXY = 0.0, sumXZ = 0.0, sumYZ = 0.0
        var sumXXX = 0.0, sumYYY = 0.0, sumZZZ = 0.0
        var sumXYY = 0.0, sumXZZ = 0.0
        var sumYXX = 0.0, sumYZZ = 0.0
        var sumZXX = 0.0, sumZYY = 0.0

        for p in points {
            let x = p.x, y = p.y, z = p.z
            sumX += x
            sumY += y
            sumZ += z
            sumXX += x * x
            sumYY += y * y
            sumZZ += z * z
            sumXY += x * y
            sumXZ += x * z
            sumYZ += y * z
            sumXXX += x * x * x
            sumYYY += y * y * y
            sumZZZ += z * z * z
            sumXYY += x * y * y
            sumXZZ += x * z * z
            sumYXX += y * x * x
            sumYZZ += y * z * z
            sumZXX += z * x * x
            sumZYY += z * y * y
        }

        let nd = Double(n)

        // Build 4x4 system
        var A = [[Double]](repeating: [Double](repeating: 0, count: 4), count: 4)
        var b = [Double](repeating: 0, count: 4)

        A[0][0] = sumXX; A[0][1] = sumXY; A[0][2] = sumXZ; A[0][3] = sumX
        A[1][0] = sumXY; A[1][1] = sumYY; A[1][2] = sumYZ; A[1][3] = sumY
        A[2][0] = sumXZ; A[2][1] = sumYZ; A[2][2] = sumZZ; A[2][3] = sumZ
        A[3][0] = sumX;  A[3][1] = sumY;  A[3][2] = sumZ;  A[3][3] = nd

        b[0] = sumXXX + sumXYY + sumXZZ
        b[1] = sumYXX + sumYYY + sumYZZ
        b[2] = sumZXX + sumZYY + sumZZZ
        b[3] = sumXX + sumYY + sumZZ

        // Gaussian elimination
        guard let solution = solveLinearSystem4x4(A, b) else { return nil }

        let cx = solution[0] / 2.0
        let cy = solution[1] / 2.0
        let cz = solution[2] / 2.0
        let radius = sqrt(solution[3] + cx * cx + cy * cy + cz * cz)

        let center = Vec3(cx, cy, cz)

        // Compute residuals
        var residuals = [Double]()
        for p in points {
            let dist = simd_distance(p, center)
            residuals.append(dist - radius)
        }

        return SphereFitResult(center: center, radius: radius, residuals: residuals)
    }

    /// Solve 4x4 linear system using Gaussian elimination.
    private static func solveLinearSystem4x4(_ A: [[Double]], _ b: [Double]) -> [Double]? {
        var aug = A
        var rhs = b

        // Forward elimination
        for i in 0..<4 {
            // Find pivot
            var maxIdx = i
            for j in (i+1)..<4 {
                if abs(aug[j][i]) > abs(aug[maxIdx][i]) {
                    maxIdx = j
                }
            }

            // Swap rows
            if maxIdx != i {
                aug.swapAt(i, maxIdx)
                rhs.swapAt(i, maxIdx)
            }

            guard abs(aug[i][i]) > 1e-10 else { return nil }

            // Eliminate
            for j in (i+1)..<4 {
                let factor = aug[j][i] / aug[i][i]
                for k in i..<4 {
                    aug[j][k] -= factor * aug[i][k]
                }
                rhs[j] -= factor * rhs[i]
            }
        }

        // Back substitution
        var x = [Double](repeating: 0, count: 4)
        for i in stride(from: 3, through: 0, by: -1) {
            var sum = rhs[i]
            for j in (i+1)..<4 {
                sum -= aug[i][j] * x[j]
            }
            x[i] = sum / aug[i][i]
        }

        return x
    }

    // MARK: - B-Spline

    /// Evaluate B-spline basis function.
    ///
    /// Uses the Cox-de Boor recursion formula. Handles the right endpoint (t = last knot)
    /// correctly for clamped B-splines by including t in the last interval.
    public static func bsplineBasis(i: Int, degree: Int, t: Double, knots: [Double]) -> Double {
        // A basis function is 0 for an out-of-support / malformed request. Guard the
        // indices used below (knots[i], knots[i+1], knots[i+degree], knots[i+degree+1])
        // so a negative i/degree or too-short knot vector returns 0 instead of trapping.
        guard degree >= 0, i >= 0, i + degree + 1 < knots.count else { return 0.0 }
        if degree == 0 {
            // Standard half-open interval check: [knots[i], knots[i+1])
            // Exception: include right endpoint when t equals the last knot value
            // This ensures partition of unity property holds at t=1 for clamped splines
            let inInterval = knots[i] <= t && t < knots[i + 1]
            let atRightEndpoint = i + 1 < knots.count &&
                                  abs(t - knots.last!) < 1e-10 &&
                                  t <= knots[i + 1]
            return (inInterval || atRightEndpoint) ? 1.0 : 0.0
        }

        var result = 0.0

        let denom1 = knots[i + degree] - knots[i]
        if abs(denom1) > 1e-10 {
            result += (t - knots[i]) / denom1 * bsplineBasis(i: i, degree: degree - 1, t: t, knots: knots)
        }

        let denom2 = knots[i + degree + 1] - knots[i + 1]
        if abs(denom2) > 1e-10 {
            result += (knots[i + degree + 1] - t) / denom2 * bsplineBasis(i: i + 1, degree: degree - 1, t: t, knots: knots)
        }

        return result
    }

    /// Generate uniform knot vector for B-spline.
    public static func bsplineUniformKnots(n: Int, degree: Int) -> [Double] {
        // Negative n/degree would make `m = n + degree + 1` a negative array count.
        guard n >= 0, degree >= 0 else { return [] }
        let m = n + degree + 1
        var knots = [Double](repeating: 0, count: m)

        for i in 0..<m {
            if i <= degree {
                knots[i] = 0.0
            } else if i >= m - degree - 1 {
                knots[i] = 1.0
            } else {
                knots[i] = Double(i - degree) / Double(n - degree)
            }
        }

        return knots
    }

    /// Evaluate B-spline curve at parameter t.
    public static func bsplineEvaluate(controlPoints: [Vec2], degree: Int, t: Double, knots: [Double]? = nil) -> Vec2 {
        let n = controlPoints.count
        let actualKnots = knots ?? bsplineUniformKnots(n: n, degree: degree)

        var result = Vec2.zero
        for i in 0..<n {
            let basis = bsplineBasis(i: i, degree: degree, t: t, knots: actualKnots)
            result += controlPoints[i] * basis
        }
        return result
    }

    /// Evaluate B-spline curve at parameter t (3D).
    public static func bsplineEvaluate3D(controlPoints: [Vec3], degree: Int, t: Double, knots: [Double]? = nil) -> Vec3 {
        let n = controlPoints.count
        let actualKnots = knots ?? bsplineUniformKnots(n: n, degree: degree)

        var result = Vec3.zero
        for i in 0..<n {
            let basis = bsplineBasis(i: i, degree: degree, t: t, knots: actualKnots)
            result += controlPoints[i] * basis
        }
        return result
    }

    /// Evaluate B-spline derivative at parameter t.
    public static func bsplineDerivative(controlPoints: [Vec2], degree: Int, t: Double, knots: [Double]? = nil) -> Vec2 {
        let n = controlPoints.count
        guard degree >= 1, n >= 2 else { return Vec2.zero }

        let actualKnots = knots ?? bsplineUniformKnots(n: n, degree: degree)
        // A custom knot vector shorter than n+degree+1 traps actualKnots[i+degree+1].
        guard actualKnots.count >= n + degree + 1 else { return Vec2.zero }

        // Compute derivative control points
        var derivCP = [Vec2]()
        for i in 0..<(n - 1) {
            let denom = actualKnots[i + degree + 1] - actualKnots[i + 1]
            if abs(denom) > 1e-10 {
                let dp = (controlPoints[i + 1] - controlPoints[i]) * (Double(degree) / denom)
                derivCP.append(dp)
            } else {
                derivCP.append(Vec2.zero)
            }
        }

        // Evaluate derivative B-spline
        return bsplineEvaluate(controlPoints: derivCP, degree: degree - 1, t: t, knots: Array(actualKnots.dropFirst().dropLast()))
    }

    /// Evaluate B-spline derivative at parameter t (3D version).
    public static func bsplineDerivative3D(controlPoints: [Vec3], degree: Int, t: Double, knots: [Double]? = nil) -> Vec3 {
        let n = controlPoints.count
        guard degree >= 1, n >= 2 else { return Vec3.zero }

        let actualKnots = knots ?? bsplineUniformKnots(n: n, degree: degree)
        guard actualKnots.count >= n + degree + 1 else { return Vec3.zero }

        // Compute derivative control points
        var derivCP = [Vec3]()
        for i in 0..<(n - 1) {
            let denom = actualKnots[i + degree + 1] - actualKnots[i + 1]
            if abs(denom) > 1e-10 {
                let dp = (controlPoints[i + 1] - controlPoints[i]) * (Double(degree) / denom)
                derivCP.append(dp)
            } else {
                derivCP.append(Vec3.zero)
            }
        }

        // Evaluate derivative B-spline
        return bsplineEvaluate3D(controlPoints: derivCP, degree: degree - 1, t: t, knots: Array(actualKnots.dropFirst().dropLast()))
    }

    /// Evaluate higher-order B-spline derivative at parameter t.
    ///
    /// - Parameters:
    ///   - controlPoints: Array of 2D control points.
    ///   - degree: Degree of the B-spline.
    ///   - t: Parameter value (typically 0 to 1).
    ///   - knots: Optional knot vector. If nil, uniform clamped knots are generated.
    ///   - order: Order of derivative (1 = first derivative, 2 = second, etc.).
    /// - Returns: The derivative vector at t.
    public static func bsplineDerivativeOrder(controlPoints: [Vec2], degree: Int, t: Double, knots: [Double]? = nil, order: Int = 1) -> Vec2 {
        let n = controlPoints.count
        guard degree >= order, n >= 2, order >= 1 else { return Vec2.zero }

        var actualKnots = knots ?? bsplineUniformKnots(n: n, degree: degree)
        guard actualKnots.count >= n + degree + 1 else { return Vec2.zero }
        var Q = controlPoints
        var p = degree

        // Iteratively compute derivative control points
        for _ in 0..<order {
            guard p >= 1 else { break }

            var newQ = [Vec2]()
            for i in 0..<(Q.count - 1) {
                let denom = actualKnots[i + p + 1] - actualKnots[i + 1]
                if abs(denom) > 1e-10 {
                    let dp = (Q[i + 1] - Q[i]) * (Double(p) / denom)
                    newQ.append(dp)
                } else {
                    newQ.append(Vec2.zero)
                }
            }
            Q = newQ
            actualKnots = Array(actualKnots.dropFirst().dropLast())
            p -= 1
        }

        guard !Q.isEmpty else { return Vec2.zero }

        // Evaluate the derivative B-spline
        return bsplineEvaluate(controlPoints: Q, degree: p, t: t, knots: actualKnots)
    }

    /// Evaluate higher-order B-spline derivative at parameter t (3D version).
    public static func bsplineDerivativeOrder3D(controlPoints: [Vec3], degree: Int, t: Double, knots: [Double]? = nil, order: Int = 1) -> Vec3 {
        let n = controlPoints.count
        guard degree >= order, n >= 2, order >= 1 else { return Vec3.zero }

        var actualKnots = knots ?? bsplineUniformKnots(n: n, degree: degree)
        guard actualKnots.count >= n + degree + 1 else { return Vec3.zero }
        var Q = controlPoints
        var p = degree

        // Iteratively compute derivative control points
        for _ in 0..<order {
            guard p >= 1 else { break }

            var newQ = [Vec3]()
            for i in 0..<(Q.count - 1) {
                let denom = actualKnots[i + p + 1] - actualKnots[i + 1]
                if abs(denom) > 1e-10 {
                    let dp = (Q[i + 1] - Q[i]) * (Double(p) / denom)
                    newQ.append(dp)
                } else {
                    newQ.append(Vec3.zero)
                }
            }
            Q = newQ
            actualKnots = Array(actualKnots.dropFirst().dropLast())
            p -= 1
        }

        guard !Q.isEmpty else { return Vec3.zero }

        // Evaluate the derivative B-spline
        return bsplineEvaluate3D(controlPoints: Q, degree: p, t: t, knots: actualKnots)
    }

    // MARK: - Ellipse Fitting

    /// Result of ellipse fitting.
    public struct EllipseFitResult {
        /// Center x-coordinate.
        public let cx: Double
        /// Center y-coordinate.
        public let cy: Double
        /// Semi-major axis length.
        public let a: Double
        /// Semi-minor axis length.
        public let b: Double
        /// Rotation angle (radians).
        public let theta: Double
        /// Conic coefficients [A, B, C, D, E, F] for Ax² + Bxy + Cy² + Dx + Ey + F = 0.
        public let conic: [Double]
        /// Residuals for each input point.
        public let residuals: [Double]
        /// Root mean square error.
        public let rmse: Double
    }

    /// Fit ellipse to 2D points using Fitzgibbon's direct least squares method.
    /// Guarantees result is always an ellipse (not hyperbola/parabola).
    /// - Parameter points: Array of 2D points (minimum 5 required).
    /// - Returns: Ellipse fit result, or nil if fitting fails.
    public static func ellipseFitDirect(points: [Vec2]) -> EllipseFitResult? {
        guard points.count >= 5 else { return nil }

        let n = points.count

        // Center the data for numerical stability
        var meanX = 0.0, meanY = 0.0
        for p in points {
            meanX += p.x
            meanY += p.y
        }
        meanX /= Double(n)
        meanY /= Double(n)

        // Create centered points
        let centered = points.map { ($0.x - meanX, $0.y - meanY) }

        // Compute scatter matrix S = D' * D (6x6)
        var S = [[Double]](repeating: [Double](repeating: 0.0, count: 6), count: 6)

        for p in centered {
            let x = p.0, y = p.1
            let x2 = x * x
            let y2 = y * y
            let xy = x * y

            let d = [x2, xy, y2, x, y, 1.0]

            for i in 0..<6 {
                for j in 0..<6 {
                    S[i][j] += d[i] * d[j]
                }
            }
        }

        // Partition S into blocks
        var S1 = [[Double]](repeating: [Double](repeating: 0.0, count: 3), count: 3)
        var S2 = [[Double]](repeating: [Double](repeating: 0.0, count: 3), count: 3)
        var S3 = [[Double]](repeating: [Double](repeating: 0.0, count: 3), count: 3)

        for i in 0..<3 {
            for j in 0..<3 {
                S1[i][j] = S[i][j]
                S2[i][j] = S[i][j + 3]
                S3[i][j] = S[i + 3][j + 3]
            }
        }

        // Constraint matrix C1 for 4ac - b² = 1
        let C1: [[Double]] = [[0, 0, 2], [0, -1, 0], [2, 0, 0]]

        // Compute inverse of S3
        guard let S3inv = invert3x3(S3) else { return nil }

        // Compute T = -S3^(-1) * S2'
        var T = [[Double]](repeating: [Double](repeating: 0.0, count: 3), count: 3)
        for i in 0..<3 {
            for j in 0..<3 {
                for k in 0..<3 {
                    T[i][j] -= S3inv[i][k] * S2[j][k]
                }
            }
        }

        // Compute M = S1 + S2 * T
        var M = [[Double]](repeating: [Double](repeating: 0.0, count: 3), count: 3)
        for i in 0..<3 {
            for j in 0..<3 {
                M[i][j] = S1[i][j]
                for k in 0..<3 {
                    M[i][j] += S2[i][k] * T[k][j]
                }
            }
        }

        // Compute C1^(-1) * M
        guard let C1inv = invert3x3(C1) else { return nil }

        var C1invM = [[Double]](repeating: [Double](repeating: 0.0, count: 3), count: 3)
        for i in 0..<3 {
            for j in 0..<3 {
                for k in 0..<3 {
                    C1invM[i][j] += C1inv[i][k] * M[k][j]
                }
            }
        }

        // Find eigenvalues/eigenvectors
        guard let (eigenvalues, eigenvectors) = eigenDecomposition3x3(C1invM) else { return nil }

        // Find eigenvector for smallest positive eigenvalue with valid ellipse constraint
        var bestIdx = -1
        var bestEig = Double.infinity
        for i in 0..<min(eigenvalues.count, eigenvectors.count) {
            guard eigenvectors[i].count >= 3 else { continue }
            let a = eigenvectors[i][0]
            let b = eigenvectors[i][1]
            let c = eigenvectors[i][2]
            let constraint = 4 * a * c - b * b

            if constraint > 0 && eigenvalues[i] < bestEig && eigenvalues[i] > -1e-10 {
                bestEig = eigenvalues[i]
                bestIdx = i
            }
        }

        guard bestIdx >= 0 else { return nil }

        // Get conic coefficients
        let a1 = [eigenvectors[bestIdx][0], eigenvectors[bestIdx][1], eigenvectors[bestIdx][2]]

        // Recover linear coefficients
        var a2 = [0.0, 0.0, 0.0]
        for i in 0..<3 {
            for j in 0..<3 {
                a2[i] += T[i][j] * a1[j]
            }
        }

        let A = a1[0], B = a1[1], C = a1[2]
        let D0 = a2[0], E0 = a2[1], F0 = a2[2]

        // Un-center
        let D = D0 - 2 * A * meanX - B * meanY
        let E = E0 - 2 * C * meanY - B * meanX
        let F = F0 + A * meanX * meanX + C * meanY * meanY + B * meanX * meanY - D0 * meanX - E0 * meanY

        // Convert to parametric form
        let det = 4 * A * C - B * B
        guard abs(det) > 1e-15 else { return nil }

        let cx = (B * E - 2 * C * D) / det
        let cy = (B * D - 2 * A * E) / det

        let Fc = A * cx * cx + B * cx * cy + C * cy * cy + D * cx + E * cy + F

        // Rotation angle
        let theta: Double
        if abs(A - C) < 1e-15 {
            theta = B > 0 ? Double.pi / 4 : -Double.pi / 4
        } else {
            theta = 0.5 * atan2(B, A - C)
        }

        // Semi-axes
        let cos2t = cos(theta) * cos(theta)
        let sin2t = sin(theta) * sin(theta)
        let sincos = sin(theta) * cos(theta)

        let Ap = A * cos2t + B * sincos + C * sin2t
        let Cp = A * sin2t - B * sincos + C * cos2t

        guard Ap * Fc < 0 && Cp * Fc < 0 else { return nil }

        let semiMajor = sqrt(-Fc / min(Ap, Cp))
        let semiMinor = sqrt(-Fc / max(Ap, Cp))

        var finalTheta = theta
        if Ap > Cp {
            finalTheta += Double.pi / 2
        }

        // Normalize angle
        while finalTheta > Double.pi / 2 { finalTheta -= Double.pi }
        while finalTheta < -Double.pi / 2 { finalTheta += Double.pi }

        // Compute residuals
        var residuals = [Double]()
        var sumResidualsSq = 0.0
        for p in points {
            let val = A * p.x * p.x + B * p.x * p.y + C * p.y * p.y + D * p.x + E * p.y + F
            let grad = sqrt(pow(2 * A * p.x + B * p.y + D, 2) + pow(2 * C * p.y + B * p.x + E, 2))
            let residual = grad > 1e-10 ? val / grad : val
            residuals.append(residual)
            sumResidualsSq += residual * residual
        }

        let rmse = sqrt(sumResidualsSq / Double(n))

        return EllipseFitResult(
            cx: cx, cy: cy, a: semiMajor, b: semiMinor, theta: finalTheta,
            conic: [A, B, C, D, E, F], residuals: residuals, rmse: rmse
        )
    }

    // MARK: - Cubic Spline Coefficients

    /// Cubic spline segment coefficients.
    public struct CubicSplineSegment {
        /// Constant term.
        public let a: Double
        /// Linear coefficient.
        public let b: Double
        /// Quadratic coefficient.
        public let c: Double
        /// Cubic coefficient.
        public let d: Double
    }

    /// Result of cubic spline coefficient computation.
    public struct CubicSplineCoeffs {
        /// Knot positions (x values).
        public let knots: [Double]
        /// Values at knots (y values).
        public let values: [Double]
        /// Coefficients for each segment.
        public let coeffs: [CubicSplineSegment]
    }

    /// Compute cubic spline coefficients using natural boundary conditions.
    /// - Parameter points: Array of (x, y) points, must have at least 2 points.
    /// - Returns: Spline coefficients, or nil if computation fails.
    public static func cubicSplineCoeffs(points: [(x: Double, y: Double)]) -> CubicSplineCoeffs? {
        guard points.count >= 2 else { return nil }

        let sortedPoints = points.sorted { $0.x < $1.x }
        let n = sortedPoints.count - 1

        // Handle 2-point case (linear)
        if n == 1 {
            let h = sortedPoints[1].x - sortedPoints[0].x
            let slope = (sortedPoints[1].y - sortedPoints[0].y) / h
            return CubicSplineCoeffs(
                knots: sortedPoints.map { $0.x },
                values: sortedPoints.map { $0.y },
                coeffs: [CubicSplineSegment(a: sortedPoints[0].y, b: slope, c: 0, d: 0)]
            )
        }

        // Calculate interval widths
        var h = [Double](repeating: 0, count: n)
        for i in 0..<n {
            h[i] = sortedPoints[i + 1].x - sortedPoints[i].x
        }

        // Build tridiagonal system for natural cubic spline
        let systemSize = n - 1
        guard systemSize > 0 else { return nil }

        var dl = [Double](repeating: 0, count: systemSize - 1)
        var d = [Double](repeating: 0, count: systemSize)
        var du = [Double](repeating: 0, count: systemSize - 1)
        var b = [Double](repeating: 0, count: systemSize)

        for i in 0..<systemSize {
            let hi = h[i]
            let hi1 = h[i + 1]
            d[i] = 2 * (hi + hi1)

            let di0 = (sortedPoints[i + 1].y - sortedPoints[i].y) / hi
            let di1 = (sortedPoints[i + 2].y - sortedPoints[i + 1].y) / hi1
            b[i] = 6 * (di1 - di0)

            if i > 0 { dl[i - 1] = hi }
            if i < systemSize - 1 { du[i] = hi1 }
        }

        // Solve tridiagonal system using Thomas algorithm
        // Forward sweep
        for i in 1..<systemSize {
            let w = dl[i - 1] / d[i - 1]
            d[i] -= w * du[i - 1]
            b[i] -= w * b[i - 1]
        }

        // Back substitution
        b[systemSize - 1] /= d[systemSize - 1]
        for i in stride(from: systemSize - 2, through: 0, by: -1) {
            b[i] = (b[i] - du[i] * b[i + 1]) / d[i]
        }

        // M[0] = 0 and M[n] = 0 (natural spline)
        var M = [Double](repeating: 0, count: n + 1)
        for i in 0..<systemSize {
            M[i + 1] = b[i]
        }

        // Calculate coefficients
        var coeffs = [CubicSplineSegment]()
        for i in 0..<n {
            let hi = h[i]
            let yi = sortedPoints[i].y
            let yi1 = sortedPoints[i + 1].y
            let mi = M[i]
            let mi1 = M[i + 1]

            let a = yi
            let bi = (yi1 - yi) / hi - hi * (2 * mi + mi1) / 6
            let c = mi / 2
            let di = (mi1 - mi) / (6 * hi)

            coeffs.append(CubicSplineSegment(a: a, b: bi, c: c, d: di))
        }

        return CubicSplineCoeffs(
            knots: sortedPoints.map { $0.x },
            values: sortedPoints.map { $0.y },
            coeffs: coeffs
        )
    }

    // MARK: - B-Spline Fitting

    /// Result of B-spline least squares fitting.
    public struct BSplineFitResult {
        /// Fitted control points.
        public let controlPoints: [Vec2]
        /// Knot vector.
        public let knots: [Double]
        /// Spline degree.
        public let degree: Int
        /// Residuals (distances from data points to fitted curve).
        public let residuals: [Double]
        /// Root mean square error.
        public let rmse: Double
        /// Maximum error.
        public let maxError: Double
        /// Parameter values for each data point.
        public let parameters: [Double]
    }

    /// Result of 3D B-spline least squares fitting.
    public struct BSplineFitResult3D {
        /// Fitted control points.
        public let controlPoints: [Vec3]
        /// Knot vector.
        public let knots: [Double]
        /// Spline degree.
        public let degree: Int
        /// Residuals (distances from data points to fitted curve).
        public let residuals: [Double]
        /// Root mean square error.
        public let rmse: Double
        /// Maximum error.
        public let maxError: Double
        /// Parameter values for each data point.
        public let parameters: [Double]
    }

    /// Parameterization method for B-spline fitting.
    public enum BSplineParameterization {
        case uniform
        case chordLength
        case centripetal
    }

    /// Fit B-spline to 2D data points using least squares.
    /// - Parameters:
    ///   - points: Array of 2D data points.
    ///   - degree: B-spline degree (1-5).
    ///   - numControlPoints: Number of control points (must be >= degree + 1).
    ///   - parameterization: Method for computing parameter values.
    /// - Returns: Fit result, or nil if fitting fails.
    public static func bsplineFit(
        points: [Vec2],
        degree: Int,
        numControlPoints: Int,
        parameterization: BSplineParameterization = .chordLength
    ) -> BSplineFitResult? {
        let nData = points.count
        guard nData >= numControlPoints, numControlPoints >= degree + 1, degree >= 1, degree <= 5 else {
            return nil
        }

        // Generate parameter values
        var t = [Double](repeating: 0, count: nData)

        switch parameterization {
        case .uniform:
            for i in 0..<nData {
                t[i] = Double(i) / Double(nData - 1)
            }
        case .chordLength, .centripetal:
            var chordLengths = [0.0]
            for i in 1..<nData {
                let dist = simd_distance(points[i], points[i-1])
                let d = parameterization == .centripetal ? sqrt(dist) : dist
                chordLengths.append(chordLengths.last! + d)
            }
            let totalLength = chordLengths.last!
            if totalLength > 1e-15 {
                for i in 0..<nData {
                    t[i] = chordLengths[i] / totalLength
                }
            } else {
                for i in 0..<nData {
                    t[i] = Double(i) / Double(nData - 1)
                }
            }
        }

        // Generate clamped uniform knot vector
        let m = numControlPoints + degree + 1
        var knots = [Double](repeating: 0, count: m)
        for i in 0..<m {
            if i <= degree {
                knots[i] = 0.0
            } else if i >= m - degree - 1 {
                knots[i] = 1.0
            } else {
                let interior = i - degree
                let numInterior = m - 2 * (degree + 1) + 1
                knots[i] = Double(interior) / Double(numInterior)
            }
        }

        // Build design matrix
        var A = [Double](repeating: 0, count: nData * numControlPoints)
        for i in 0..<nData {
            for j in 0..<numControlPoints {
                A[i + j * nData] = bsplineBasis(i: j, degree: degree, t: t[i], knots: knots)
            }
        }

        // Solve least squares for x and y separately using normal equations
        // A'A * x = A'b
        var AtA = [Double](repeating: 0, count: numControlPoints * numControlPoints)
        for i in 0..<numControlPoints {
            for j in 0..<numControlPoints {
                var sum = 0.0
                for k in 0..<nData {
                    sum += A[k + i * nData] * A[k + j * nData]
                }
                AtA[i + j * numControlPoints] = sum
            }
        }

        // Solve for x coordinates
        var Atbx = [Double](repeating: 0, count: numControlPoints)
        for i in 0..<numControlPoints {
            var sum = 0.0
            for k in 0..<nData {
                sum += A[k + i * nData] * points[k].x
            }
            Atbx[i] = sum
        }

        guard let xCoords = solvePositiveDefinite(AtA, Atbx, n: numControlPoints) else { return nil }

        // Solve for y coordinates
        var Atby = [Double](repeating: 0, count: numControlPoints)
        for i in 0..<numControlPoints {
            var sum = 0.0
            for k in 0..<nData {
                sum += A[k + i * nData] * points[k].y
            }
            Atby[i] = sum
        }

        guard let yCoords = solvePositiveDefinite(AtA, Atby, n: numControlPoints) else { return nil }

        // Build control points
        var controlPoints = [Vec2]()
        for j in 0..<numControlPoints {
            controlPoints.append(Vec2(xCoords[j], yCoords[j]))
        }

        // Compute residuals
        var residuals = [Double]()
        var sumResidualsSq = 0.0
        var maxResidual = 0.0

        for i in 0..<nData {
            let fitted = bsplineEvaluate(controlPoints: controlPoints, degree: degree, t: t[i], knots: knots)
            let dist = simd_distance(fitted, points[i])
            residuals.append(dist)
            sumResidualsSq += dist * dist
            maxResidual = max(maxResidual, dist)
        }

        let rmse = sqrt(sumResidualsSq / Double(nData))

        return BSplineFitResult(
            controlPoints: controlPoints,
            knots: knots,
            degree: degree,
            residuals: residuals,
            rmse: rmse,
            maxError: maxResidual,
            parameters: t
        )
    }

    /// Fit B-spline to 3D data points using least squares.
    public static func bsplineFit3D(
        points: [Vec3],
        degree: Int,
        numControlPoints: Int,
        parameterization: BSplineParameterization = .chordLength
    ) -> BSplineFitResult3D? {
        let nData = points.count
        guard nData >= numControlPoints, numControlPoints >= degree + 1, degree >= 1, degree <= 5 else {
            return nil
        }

        // Generate parameter values
        var t = [Double](repeating: 0, count: nData)

        switch parameterization {
        case .uniform:
            for i in 0..<nData {
                t[i] = Double(i) / Double(nData - 1)
            }
        case .chordLength, .centripetal:
            var chordLengths = [0.0]
            for i in 1..<nData {
                let dist = simd_distance(points[i], points[i-1])
                let d = parameterization == .centripetal ? sqrt(dist) : dist
                chordLengths.append(chordLengths.last! + d)
            }
            let totalLength = chordLengths.last!
            if totalLength > 1e-15 {
                for i in 0..<nData {
                    t[i] = chordLengths[i] / totalLength
                }
            } else {
                for i in 0..<nData {
                    t[i] = Double(i) / Double(nData - 1)
                }
            }
        }

        // Generate knot vector
        let m = numControlPoints + degree + 1
        var knots = [Double](repeating: 0, count: m)
        for i in 0..<m {
            if i <= degree {
                knots[i] = 0.0
            } else if i >= m - degree - 1 {
                knots[i] = 1.0
            } else {
                let interior = i - degree
                let numInterior = m - 2 * (degree + 1) + 1
                knots[i] = Double(interior) / Double(numInterior)
            }
        }

        // Build design matrix
        var A = [Double](repeating: 0, count: nData * numControlPoints)
        for i in 0..<nData {
            for j in 0..<numControlPoints {
                A[i + j * nData] = bsplineBasis(i: j, degree: degree, t: t[i], knots: knots)
            }
        }

        // Build A'A
        var AtA = [Double](repeating: 0, count: numControlPoints * numControlPoints)
        for i in 0..<numControlPoints {
            for j in 0..<numControlPoints {
                var sum = 0.0
                for k in 0..<nData {
                    sum += A[k + i * nData] * A[k + j * nData]
                }
                AtA[i + j * numControlPoints] = sum
            }
        }

        // Solve for each coordinate
        var coords = [[Double]](repeating: [], count: 3)
        for dim in 0..<3 {
            var Atb = [Double](repeating: 0, count: numControlPoints)
            for i in 0..<numControlPoints {
                var sum = 0.0
                for k in 0..<nData {
                    let val: Double
                    switch dim {
                    case 0: val = points[k].x
                    case 1: val = points[k].y
                    default: val = points[k].z
                    }
                    sum += A[k + i * nData] * val
                }
                Atb[i] = sum
            }
            guard let solution = solvePositiveDefinite(AtA, Atb, n: numControlPoints) else { return nil }
            coords[dim] = solution
        }

        // Build control points
        var controlPoints = [Vec3]()
        for j in 0..<numControlPoints {
            controlPoints.append(Vec3(coords[0][j], coords[1][j], coords[2][j]))
        }

        // Compute residuals
        var residuals = [Double]()
        var sumResidualsSq = 0.0
        var maxResidual = 0.0

        for i in 0..<nData {
            let fitted = bsplineEvaluate3D(controlPoints: controlPoints, degree: degree, t: t[i], knots: knots)
            let dist = simd_distance(fitted, points[i])
            residuals.append(dist)
            sumResidualsSq += dist * dist
            maxResidual = max(maxResidual, dist)
        }

        let rmse = sqrt(sumResidualsSq / Double(nData))

        return BSplineFitResult3D(
            controlPoints: controlPoints,
            knots: knots,
            degree: degree,
            residuals: residuals,
            rmse: rmse,
            maxError: maxResidual,
            parameters: t
        )
    }

    // MARK: - Private Helper Functions

    /// Invert a 3x3 matrix.
    private static func invert3x3(_ m: [[Double]]) -> [[Double]]? {
        let a = m[0][0], b = m[0][1], c = m[0][2]
        let d = m[1][0], e = m[1][1], f = m[1][2]
        let g = m[2][0], h = m[2][1], i = m[2][2]

        let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
        guard abs(det) > 1e-15 else { return nil }

        let invDet = 1.0 / det

        return [
            [(e * i - f * h) * invDet, (c * h - b * i) * invDet, (b * f - c * e) * invDet],
            [(f * g - d * i) * invDet, (a * i - c * g) * invDet, (c * d - a * f) * invDet],
            [(d * h - e * g) * invDet, (b * g - a * h) * invDet, (a * e - b * d) * invDet]
        ]
    }

    /// Eigendecomposition of a 3x3 matrix using characteristic polynomial.
    private static func eigenDecomposition3x3(_ m: [[Double]]) -> (eigenvalues: [Double], eigenvectors: [[Double]])? {
        let a = m[0][0], b = m[0][1], c = m[0][2]
        let d = m[1][0], e = m[1][1], f = m[1][2]
        let g = m[2][0], h = m[2][1], i = m[2][2]

        let trace = a + e + i
        let minor1 = e * i - f * h
        let minor2 = a * i - c * g
        let minor3 = a * e - b * d
        let sumMinors = minor1 + minor2 + minor3
        let det = a * minor1 - b * (d * i - f * g) + c * (d * h - e * g)

        guard let roots = solveCubic(1.0, -trace, sumMinors, -det) else { return nil }

        var eigenvectors = [[Double]]()

        for lambda in roots {
            let A_lambda = [
                [m[0][0] - lambda, m[0][1], m[0][2]],
                [m[1][0], m[1][1] - lambda, m[1][2]],
                [m[2][0], m[2][1], m[2][2] - lambda]
            ]

            let r1 = [A_lambda[0][0], A_lambda[0][1], A_lambda[0][2]]
            let r2 = [A_lambda[1][0], A_lambda[1][1], A_lambda[1][2]]
            let r3 = [A_lambda[2][0], A_lambda[2][1], A_lambda[2][2]]

            var v = cross3(r1, r2)
            var norm = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

            if norm < 1e-10 {
                v = cross3(r1, r3)
                norm = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            }

            if norm < 1e-10 {
                v = cross3(r2, r3)
                norm = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            }

            if norm < 1e-10 {
                v = [1, 0, 0]
                norm = 1
            }

            eigenvectors.append([v[0] / norm, v[1] / norm, v[2] / norm])
        }

        return (roots, eigenvectors)
    }

    /// Cross product of two 3-vectors.
    private static func cross3(_ a: [Double], _ b: [Double]) -> [Double] {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    }

    /// Solve cubic equation ax³ + bx² + cx + d = 0.
    private static func solveCubic(_ a: Double, _ b: Double, _ c: Double, _ d: Double) -> [Double]? {
        guard abs(a) > 1e-15 else {
            return solveQuadratic(b, c, d)
        }

        let p = b / a, q = c / a, r = d / a
        let p1 = q - p * p / 3
        let q1 = 2 * p * p * p / 27 - p * q / 3 + r
        let discriminant = q1 * q1 / 4 + p1 * p1 * p1 / 27

        var roots = [Double]()

        // Use Foundation's cbrt for real cube root
        func realCbrt(_ x: Double) -> Double {
            x >= 0 ? pow(x, 1.0/3.0) : -pow(-x, 1.0/3.0)
        }

        if discriminant > 1e-15 {
            let sqrtD = sqrt(discriminant)
            let u = realCbrt(-q1 / 2 + sqrtD)
            let v = realCbrt(-q1 / 2 - sqrtD)
            roots.append(u + v - p / 3)
        } else if discriminant < -1e-15 {
            let rho = sqrt(-p1 * p1 * p1 / 27)
            let theta = acos(-q1 / 2 / rho)
            let m = 2.0 * realCbrt(rho)
            roots.append(m * cos(theta / 3) - p / 3)
            roots.append(m * cos((theta + 2 * Double.pi) / 3) - p / 3)
            roots.append(m * cos((theta + 4 * Double.pi) / 3) - p / 3)
        } else {
            if abs(q1) < 1e-15 {
                roots.append(-p / 3)
            } else {
                let u = realCbrt(-q1 / 2)
                roots.append(2 * u - p / 3)
                roots.append(-u - p / 3)
            }
        }

        return roots.isEmpty ? nil : roots
    }

    /// Solve quadratic equation ax² + bx + c = 0.
    private static func solveQuadratic(_ a: Double, _ b: Double, _ c: Double) -> [Double]? {
        guard abs(a) > 1e-15 else {
            guard abs(b) > 1e-15 else { return nil }
            return [-c / b]
        }

        let discriminant = b * b - 4 * a * c
        if discriminant < -1e-15 {
            return []
        } else if discriminant < 1e-15 {
            return [-b / (2 * a)]
        } else {
            let sqrtD = sqrt(discriminant)
            return [(-b + sqrtD) / (2 * a), (-b - sqrtD) / (2 * a)]
        }
    }

    /// Solve positive definite system using Cholesky decomposition.
    private static func solvePositiveDefinite(_ A: [Double], _ b: [Double], n: Int) -> [Double]? {
        // Cholesky decomposition: A = L * L^T
        var L = [Double](repeating: 0, count: n * n)

        for i in 0..<n {
            for j in 0...i {
                var sum = 0.0
                if i == j {
                    for k in 0..<j {
                        sum += L[j * n + k] * L[j * n + k]
                    }
                    let val = A[j * n + j] - sum
                    guard val > 1e-15 else { return nil }
                    L[j * n + j] = sqrt(val)
                } else {
                    for k in 0..<j {
                        sum += L[i * n + k] * L[j * n + k]
                    }
                    L[i * n + j] = (A[i * n + j] - sum) / L[j * n + j]
                }
            }
        }

        // Forward substitution: L * y = b
        var y = [Double](repeating: 0, count: n)
        for i in 0..<n {
            var sum = b[i]
            for j in 0..<i {
                sum -= L[i * n + j] * y[j]
            }
            y[i] = sum / L[i * n + i]
        }

        // Backward substitution: L^T * x = y
        var x = [Double](repeating: 0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var sum = y[i]
            for j in (i + 1)..<n {
                sum -= L[j * n + i] * x[j]
            }
            x[i] = sum / L[i * n + i]
        }

        return x
    }

}

// MARK: - Type Aliases (backward compatibility — non-deprecated)

public typealias CircleResult = Geometry.CircleResult
public typealias PlaneResult = Geometry.PlaneResult
public typealias SphereResult = Geometry.SphereResult
public typealias CircleFitResult = Geometry.CircleFitResult
public typealias SphereFitResult = Geometry.SphereFitResult
public typealias EllipseFitResult = Geometry.EllipseFitResult
public typealias CubicSplineSegment = Geometry.CubicSplineSegment
public typealias CubicSplineCoeffs = Geometry.CubicSplineCoeffs
public typealias BSplineFitResult = Geometry.BSplineFitResult
public typealias BSplineFitResult3D = Geometry.BSplineFitResult3D
public typealias BSplineParameterization = Geometry.BSplineParameterization

// MARK: - Deprecated shims (backward compatibility)

/// - Note: Deprecated. Use ``Geometry/deg2rad(_:)`` instead.
@available(*, deprecated, message: "Use Geometry.deg2rad instead")
public func deg2rad(_ degrees: Double) -> Double { Geometry.deg2rad(degrees) }

/// - Note: Deprecated. Use ``Geometry/rad2deg(_:)`` instead.
@available(*, deprecated, message: "Use Geometry.rad2deg instead")
public func rad2deg(_ radians: Double) -> Double { Geometry.rad2deg(radians) }

/// - Note: Deprecated. Use ``Geometry/polarToCart(r:theta:)`` instead.
@available(*, deprecated, message: "Use Geometry.polarToCart instead")
public func polarToCart(r: Double, theta: Double) -> (x: Double, y: Double) {
    Geometry.polarToCart(r: r, theta: theta)
}

/// - Note: Deprecated. Use ``Geometry/cartToPolar(x:y:)`` instead.
@available(*, deprecated, message: "Use Geometry.cartToPolar instead")
public func cartToPolar(x: Double, y: Double) -> (r: Double, theta: Double) {
    Geometry.cartToPolar(x: x, y: y)
}

/// - Note: Deprecated. Use ``Geometry/sphericalToCart(r:theta:phi:)`` instead.
@available(*, deprecated, message: "Use Geometry.sphericalToCart instead")
public func sphericalToCart(r: Double, theta: Double, phi: Double) -> (x: Double, y: Double, z: Double) {
    Geometry.sphericalToCart(r: r, theta: theta, phi: phi)
}

/// - Note: Deprecated. Use ``Geometry/cartToSpherical(x:y:z:)`` instead.
@available(*, deprecated, message: "Use Geometry.cartToSpherical instead")
public func cartToSpherical(x: Double, y: Double, z: Double) -> (r: Double, theta: Double, phi: Double) {
    Geometry.cartToSpherical(x: x, y: y, z: z)
}

/// - Note: Deprecated. Use ``Geometry/distance2D(_:_:)`` instead.
@available(*, deprecated, message: "Use Geometry.distance2D instead")
public func distance2D(_ a: Vec2, _ b: Vec2) -> Double { Geometry.distance2D(a, b) }

/// - Note: Deprecated. Use ``Geometry/distance3D(_:_:)`` instead.
@available(*, deprecated, message: "Use Geometry.distance3D instead")
public func distance3D(_ a: Vec3, _ b: Vec3) -> Double { Geometry.distance3D(a, b) }

/// - Note: Deprecated. Use ``Geometry/angleBetween2D(_:_:)`` instead.
@available(*, deprecated, message: "Use Geometry.angleBetween2D instead")
public func angleBetween2D(_ a: Vec2, _ b: Vec2) -> Double { Geometry.angleBetween2D(a, b) }

/// - Note: Deprecated. Use ``Geometry/angleBetween3D(_:_:)`` instead.
@available(*, deprecated, message: "Use Geometry.angleBetween3D instead")
public func angleBetween3D(_ a: Vec3, _ b: Vec3) -> Double { Geometry.angleBetween3D(a, b) }

/// - Note: Deprecated. Use ``Geometry/convexHull2D(_:)`` instead.
@available(*, deprecated, message: "Use Geometry.convexHull2D instead")
public func convexHull2D(_ points: [Vec2]) -> [Vec2] { Geometry.convexHull2D(points) }

/// - Note: Deprecated. Use ``Geometry/pointInPolygon(_:_:)`` instead.
@available(*, deprecated, message: "Use Geometry.pointInPolygon instead")
public func pointInPolygon(_ point: Vec2, _ polygon: [Vec2]) -> Bool {
    Geometry.pointInPolygon(point, polygon)
}

/// - Note: Deprecated. Use ``Geometry/lineIntersection2D(p1:p2:p3:p4:)`` instead.
@available(*, deprecated, message: "Use Geometry.lineIntersection2D instead")
public func lineIntersection2D(p1: Vec2, p2: Vec2, p3: Vec2, p4: Vec2) -> Vec2? {
    Geometry.lineIntersection2D(p1: p1, p2: p2, p3: p3, p4: p4)
}

/// - Note: Deprecated. Use ``Geometry/triangleArea2D(_:_:_:)`` instead.
@available(*, deprecated, message: "Use Geometry.triangleArea2D instead")
public func triangleArea2D(_ p1: Vec2, _ p2: Vec2, _ p3: Vec2) -> Double {
    Geometry.triangleArea2D(p1, p2, p3)
}

/// - Note: Deprecated. Use ``Geometry/triangleArea3D(_:_:_:)`` instead.
@available(*, deprecated, message: "Use Geometry.triangleArea3D instead")
public func triangleArea3D(_ p1: Vec3, _ p2: Vec3, _ p3: Vec3) -> Double {
    Geometry.triangleArea3D(p1, p2, p3)
}

/// - Note: Deprecated. Use ``Geometry/centroid2D(_:)`` instead.
@available(*, deprecated, message: "Use Geometry.centroid2D instead")
public func centroid2D(_ points: [Vec2]) -> Vec2? { Geometry.centroid2D(points) }

/// - Note: Deprecated. Use ``Geometry/centroid3D(_:)`` instead.
@available(*, deprecated, message: "Use Geometry.centroid3D instead")
public func centroid3D(_ points: [Vec3]) -> Vec3? { Geometry.centroid3D(points) }

/// - Note: Deprecated. Use ``Geometry/circleFrom3Points(_:_:_:)`` instead.
@available(*, deprecated, message: "Use Geometry.circleFrom3Points instead")
public func circleFrom3Points(_ p1: Vec2, _ p2: Vec2, _ p3: Vec2) -> CircleResult? {
    Geometry.circleFrom3Points(p1, p2, p3)
}

/// - Note: Deprecated. Use ``Geometry/planeFrom3Points(_:_:_:)`` instead.
@available(*, deprecated, message: "Use Geometry.planeFrom3Points instead")
public func planeFrom3Points(_ p1: Vec3, _ p2: Vec3, _ p3: Vec3) -> PlaneResult? {
    Geometry.planeFrom3Points(p1, p2, p3)
}

/// - Note: Deprecated. Use ``Geometry/pointPlaneDistance(_:_:)`` instead.
@available(*, deprecated, message: "Use Geometry.pointPlaneDistance instead")
public func pointPlaneDistance(_ point: Vec3, _ plane: PlaneResult) -> Double {
    Geometry.pointPlaneDistance(point, plane)
}

/// - Note: Deprecated. Use ``Geometry/linePlaneIntersection(linePoint:lineDir:plane:)`` instead.
@available(*, deprecated, message: "Use Geometry.linePlaneIntersection instead")
public func linePlaneIntersection(linePoint: Vec3, lineDir: Vec3, plane: PlaneResult) -> Vec3? {
    Geometry.linePlaneIntersection(linePoint: linePoint, lineDir: lineDir, plane: plane)
}

/// - Note: Deprecated. Use ``Geometry/planePlaneIntersection(_:_:)`` instead.
@available(*, deprecated, message: "Use Geometry.planePlaneIntersection instead")
public func planePlaneIntersection(_ plane1: PlaneResult, _ plane2: PlaneResult) -> (point: Vec3, direction: Vec3)? {
    Geometry.planePlaneIntersection(plane1, plane2)
}

/// - Note: Deprecated. Use ``Geometry/sphereFrom4Points(_:_:_:_:)`` instead.
@available(*, deprecated, message: "Use Geometry.sphereFrom4Points instead")
public func sphereFrom4Points(_ p1: Vec3, _ p2: Vec3, _ p3: Vec3, _ p4: Vec3) -> SphereResult? {
    Geometry.sphereFrom4Points(p1, p2, p3, p4)
}

/// - Note: Deprecated. Use ``Geometry/circleFitAlgebraic(_:)`` instead.
@available(*, deprecated, message: "Use Geometry.circleFitAlgebraic instead")
public func circleFitAlgebraic(_ points: [Vec2]) -> CircleFitResult? { Geometry.circleFitAlgebraic(points) }

/// - Note: Deprecated. Use ``Geometry/circleFitTaubin(_:)`` instead.
@available(*, deprecated, message: "Use Geometry.circleFitTaubin instead")
public func circleFitTaubin(_ points: [Vec2]) -> CircleFitResult? { Geometry.circleFitTaubin(points) }

/// - Note: Deprecated. Use ``Geometry/sphereFitAlgebraic(_:)`` instead.
@available(*, deprecated, message: "Use Geometry.sphereFitAlgebraic instead")
public func sphereFitAlgebraic(_ points: [Vec3]) -> SphereFitResult? { Geometry.sphereFitAlgebraic(points) }

/// - Note: Deprecated. Use ``Geometry/bsplineBasis(i:degree:t:knots:)`` instead.
@available(*, deprecated, message: "Use Geometry.bsplineBasis instead")
public func bsplineBasis(i: Int, degree: Int, t: Double, knots: [Double]) -> Double {
    Geometry.bsplineBasis(i: i, degree: degree, t: t, knots: knots)
}

/// - Note: Deprecated. Use ``Geometry/bsplineUniformKnots(n:degree:)`` instead.
@available(*, deprecated, message: "Use Geometry.bsplineUniformKnots instead")
public func bsplineUniformKnots(n: Int, degree: Int) -> [Double] {
    Geometry.bsplineUniformKnots(n: n, degree: degree)
}

/// - Note: Deprecated. Use ``Geometry/bsplineEvaluate(controlPoints:degree:t:knots:)`` instead.
@available(*, deprecated, message: "Use Geometry.bsplineEvaluate instead")
public func bsplineEvaluate(controlPoints: [Vec2], degree: Int, t: Double, knots: [Double]? = nil) -> Vec2 {
    Geometry.bsplineEvaluate(controlPoints: controlPoints, degree: degree, t: t, knots: knots)
}

/// - Note: Deprecated. Use ``Geometry/bsplineEvaluate3D(controlPoints:degree:t:knots:)`` instead.
@available(*, deprecated, message: "Use Geometry.bsplineEvaluate3D instead")
public func bsplineEvaluate3D(controlPoints: [Vec3], degree: Int, t: Double, knots: [Double]? = nil) -> Vec3 {
    Geometry.bsplineEvaluate3D(controlPoints: controlPoints, degree: degree, t: t, knots: knots)
}

/// - Note: Deprecated. Use ``Geometry/bsplineDerivative(controlPoints:degree:t:knots:)`` instead.
@available(*, deprecated, message: "Use Geometry.bsplineDerivative instead")
public func bsplineDerivative(controlPoints: [Vec2], degree: Int, t: Double, knots: [Double]? = nil) -> Vec2 {
    Geometry.bsplineDerivative(controlPoints: controlPoints, degree: degree, t: t, knots: knots)
}

/// - Note: Deprecated. Use ``Geometry/bsplineDerivative3D(controlPoints:degree:t:knots:)`` instead.
@available(*, deprecated, message: "Use Geometry.bsplineDerivative3D instead")
public func bsplineDerivative3D(controlPoints: [Vec3], degree: Int, t: Double, knots: [Double]? = nil) -> Vec3 {
    Geometry.bsplineDerivative3D(controlPoints: controlPoints, degree: degree, t: t, knots: knots)
}

/// - Note: Deprecated. Use ``Geometry/bsplineDerivativeOrder(controlPoints:degree:t:knots:order:)`` instead.
@available(*, deprecated, message: "Use Geometry.bsplineDerivativeOrder instead")
public func bsplineDerivativeOrder(controlPoints: [Vec2], degree: Int, t: Double, knots: [Double]? = nil, order: Int = 1) -> Vec2 {
    Geometry.bsplineDerivativeOrder(controlPoints: controlPoints, degree: degree, t: t, knots: knots, order: order)
}

/// - Note: Deprecated. Use ``Geometry/bsplineDerivativeOrder3D(controlPoints:degree:t:knots:order:)`` instead.
@available(*, deprecated, message: "Use Geometry.bsplineDerivativeOrder3D instead")
public func bsplineDerivativeOrder3D(controlPoints: [Vec3], degree: Int, t: Double, knots: [Double]? = nil, order: Int = 1) -> Vec3 {
    Geometry.bsplineDerivativeOrder3D(controlPoints: controlPoints, degree: degree, t: t, knots: knots, order: order)
}

/// - Note: Deprecated. Use ``Geometry/ellipseFitDirect(points:)`` instead.
@available(*, deprecated, message: "Use Geometry.ellipseFitDirect instead")
public func ellipseFitDirect(points: [Vec2]) -> EllipseFitResult? { Geometry.ellipseFitDirect(points: points) }

/// - Note: Deprecated. Use ``Geometry/cubicSplineCoeffs(points:)`` instead.
@available(*, deprecated, message: "Use Geometry.cubicSplineCoeffs instead")
public func cubicSplineCoeffs(points: [(x: Double, y: Double)]) -> CubicSplineCoeffs? {
    Geometry.cubicSplineCoeffs(points: points)
}

/// - Note: Deprecated. Use ``Geometry/bsplineFit(points:degree:numControlPoints:parameterization:)`` instead.
@available(*, deprecated, message: "Use Geometry.bsplineFit instead")
public func bsplineFit(
    points: [Vec2],
    degree: Int,
    numControlPoints: Int,
    parameterization: BSplineParameterization = .chordLength
) -> BSplineFitResult? {
    Geometry.bsplineFit(points: points, degree: degree, numControlPoints: numControlPoints, parameterization: parameterization)
}

/// - Note: Deprecated. Use ``Geometry/bsplineFit3D(points:degree:numControlPoints:parameterization:)`` instead.
@available(*, deprecated, message: "Use Geometry.bsplineFit3D instead")
public func bsplineFit3D(
    points: [Vec3],
    degree: Int,
    numControlPoints: Int,
    parameterization: BSplineParameterization = .chordLength
) -> BSplineFitResult3D? {
    Geometry.bsplineFit3D(points: points, degree: degree, numControlPoints: numControlPoints, parameterization: parameterization)
}
