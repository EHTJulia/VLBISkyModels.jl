export ProjectedJet

"""
    ProjectedJet(; k, radius, inc, slope, core, thickness, interior, limbratio, base)

Sky brightness of a limb-brightened jet, whose edge is a surface of revolution projected on the sky.

The edge has the radius `R(Z) = radius * Z^k` at the distance `Z` from the launch point along the
jet axis, which is inclined by `inc` to the line of sight. The launch point is the origin and the
projected axis points along +Y. Lengths are in units of the distance where the jet's radius is
`radius`, so with

    modify(ProjectedJet(; ...), Stretch(z0), Rotate(pa), Shift(x, y))

the jet has the radius `radius * z0` at the distance `z0`, its projected axis has the position angle
`pa` east of north, and it is launched at `(x, y)`.

At the projected distance `Y` along the axis, the outline of the surface on the sky is `X² = W²(Y)` with

    W²(Y) = max_Z [R(Z)² - ((Z sin(inc) - Y) / cos(inc))²].

The outline closes at a tip behind the launch point, at `Y < 0`, where `W = 0`. The brightness is

    I(X, Y) = (1 + (X² + Y²) / core²)^(-slope / 2) * [interior * P(v) + g(X) * L(v)]

where `v` is the distance from the outline in units of the limb thickness, negative inside,

    v = d / ℓ
    d = (X² - W²) / √(4X² + (dW²/dY)²)
    ℓ = thickness * √((W² + √(W⁴ + a⁴)) / 2)

`L` is the profile across a limb, `P` goes from 1 deep inside the jet to 0 outside,

    L(v) = 1 / (1 + v²)²
    P(v) = ((1 - v / √(1 + v²)) / 2)²

and `g` is the relative brightness around the outline,

    g(X) = [1 + (limbratio - 1) * (1 + X / √(X² + a²)) / 2] * [base + (1 - base) * X² / (X² + a²)]

Its first factor goes from 1 on the limb at -X to `limbratio` on the limb at +X. The second goes from
`base` on the axis, where the outline closes, to 1 on the limbs.

`d` is the distance from the outline to first order. `a` is the radius of curvature of the outline
at the tip, `a = |dW²/dY| / 2` there. It keeps `ℓ`, which is `thickness * W` for `W ≫ a`, from vanishing
at the tip. Behind the tip, where the surface has no outline, `W²` continues smoothly to negative values.

The model describes the shape of the emission only: it has no Doppler boosting and no light bending.

# Notes

- The flux is not normalized, and it is infinite for a small `slope`, so `flux(m)` throws. Use
  `flux(intensitymap(m, grid))` for the flux in a field of view.
- The brightness falls as a power law away from the limbs and never vanishes.

# Fields
$(FIELDS)
"""
struct ProjectedJet{T} <: GeometricModel{T}
    """Exponent of the jet's radius with distance, `0 < k < 1`; 1/2 is a parabola"""
    k::T
    """Radius of the jet at unit distance from the launch point"""
    radius::T
    """Inclination of the axis to the line of sight in radians, `0 < inc < π/2`"""
    inc::T
    """Power-law slope of the brightness with distance from the launch point"""
    slope::T
    """Distance from the launch point inside which the brightness stops rising"""
    core::T
    """Thickness of the limbs relative to the local half-width of the outline"""
    thickness::T
    """Brightness inside the jet relative to the limb at -X"""
    interior::T
    """Brightness of the limb at +X relative to the limb at -X"""
    limbratio::T
    """Brightness of the outline on the axis relative to its limbs"""
    base::T
    ProjectedJet{T}(k, radius, inc, slope, core, thickness, interior, limbratio, base) where {T} =
        new{T}(k, radius, inc, slope, core, thickness, interior, limbratio, base)
end
function ProjectedJet(; k, radius, inc, slope, core, thickness, interior, limbratio, base)
    args = promote(k, radius, inc, slope, core, thickness, interior, limbratio, base)
    _check_projected_jet(args...)
    return ProjectedJet{typeof(first(args))}(args...)
end

# Traced numbers and `DomainParams` have no value to check at construction.
_check_projected_jet(args...) = nothing
function _check_projected_jet(k::AbstractFloat, radius, inc, slope, core, thickness, interior, limbratio, base)
    @argcheck 0 < k < 1 "ProjectedJet needs 0 < k < 1, got k = $k"
    @argcheck 0 < inc < π / 2 "ProjectedJet needs 0 < inc < π/2 radians, got inc = $inc"
    @argcheck radius > 0 "ProjectedJet needs radius > 0, got radius = $radius"
    @argcheck core > 0 "ProjectedJet needs core > 0, got core = $core"
    @argcheck thickness > 0 "ProjectedJet needs thickness > 0, got thickness = $thickness"
    return nothing
end

visanalytic(::Type{<:ProjectedJet}) = NotAnalytic()
radialextent(::ProjectedJet{T}) where {T} = convert(paramtype(T), 5)
flux(::ProjectedJet) = throw(
    ArgumentError("the flux of a ProjectedJet depends on the field of view: use flux(intensitymap(m, grid))")
)

# The point of the surface on the outline at `s` along the projected axis has x = Z sin(inc), the root
# of x - s = κ x^(2k - 1). At the tip, x = `xtip`, s = `stip` < 0 and W² = 0. `rtip` is the outline's
# radius of curvature there.
@inline function _outline_constants(k, radius, inc)
    si, ci = sincos(inc)
    κ = ci^2 * k * radius^2 * si^(-2k)
    xtip = (k * κ)^inv(2 - 2k)
    return (; κ, ci2 = ci^2, xtip, stip = -xtip * (1 - k) / k, rtip = xtip / (k * ci^2))
end

@inline function _outline_newton(x, s, k, κ, n)
    for _ in 1:n
        q = κ * x^(2k - 1)
        x = x - (x - s - q) / (1 - (2k - 1) * q / x)
    end
    return x
end

# W²(s) and its derivative.
#
# Newton's method converges monotonically for every k in (0, 1) from the start used here, the tangent
# of x(s) at the tip, where dx/ds = k / (1 - k); it is the root for k = 1/2. The first iterations are
# held constant under Enzyme, which keeps the gradient program small. The last two are enough for the
# exact first and second derivatives, since each iteration squares the error of its start.
#
# Before the tip, where there is no outline, W² continues to negative values with the slope and
# curvature it has at the tip, and with a slope that stays positive. The brightness then has a
# continuous gradient in the parameters as the tip crosses a point.
@inline function _outline_width2(s, k, c)
    Δ = s - c.stip
    Δin = max(Δ, zero(Δ))
    sin_ = c.stip + Δin
    x0 = EnzymeCore.ignore_derivatives(_outline_newton(c.xtip + Δin * k / (1 - k), sin_, k, c.κ, 6))
    x = _outline_newton(x0, sin_, k, c.κ, 2)
    y = x - sin_
    slope = 2y / c.ci2
    a = -c.stip
    u = -min(Δ, zero(Δ)) / a
    bend = 2 * (2k - 1) / ((1 - k) * c.ci2) * a
    W2 = y * (x / k - y) / c.ci2 - slope * a * u + bend * a * (u - log1p(u))
    return W2, slope - bend * u / (1 + u)
end

@inline function intensity_point(m::ProjectedJet, p)
    x, y = _getxy(p)
    @unpack_params k, radius, inc, slope, core, thickness, interior, limbratio, base = m(p)
    c = _outline_constants(k, radius, inc)
    W2, dW2 = _outline_width2(y, k, c)
    rtip2 = c.rtip^2
    d = (x^2 - W2) / sqrt(4 * x^2 + dW2^2)
    v = d / (thickness * sqrt((W2 + sqrt(W2^2 + rtip2^2)) / 2))
    limb = inv(1 + v^2)^2
    inside = ((1 - v / sqrt(1 + v^2)) / 2)^2
    side = 1 + (limbratio - 1) * (1 + x / sqrt(x^2 + rtip2)) / 2
    g = side * (base + (1 - base) * x^2 / (x^2 + rtip2))
    return (1 + (x^2 + y^2) / core^2)^(-slope / 2) * (interior * inside + g * limb)
end
