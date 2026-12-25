# # The projected jet model
using VLBISkyModels

using Pkg #hide
Pkg.activate(joinpath(dirname(pathof(VLBISkyModels)), "..", "examples"); io = devnull) #hide

using CairoMakie

# [`ProjectedJet`](@ref VLBISkyModels.ProjectedJet) is the sky brightness of a jet with bright limbs.
# The shape of its outline and its brightness are specified separately:
#
#  - **The outline** is the exact projection on the sky of a surface of revolution whose radius grows
#    as a power of the distance from the launch point.
#  - **The brightness** around that outline is an empirical function with a few parameters. The model
#    does not integrate an emissivity along the line of sight, and it includes neither Doppler
#    boosting nor light bending.
#
# This page derives the outline, defines the brightness, and shows what each parameter does. The
# examples change one parameter at a time from these values:

defaults = (;
    k = 0.6, radius = 0.6, inc = deg2rad(17), slope = 1.5, core = 0.2,
    thickness = 0.2, interior = 0.1, limbratio = 0.6, base = 0.2,
)
jet(; kwargs...) = ProjectedJet(; merge(defaults, kwargs)...)
m = jet()

# ## The surface in three dimensions
#
# At the distance ``Z`` from the launch point, measured along the axis, the jet's cross section is a
# circle of radius
# ```math
# R(Z) = \rho Z^k, \qquad 0 < k < 1,
# ```
# where ``\rho`` is the parameter `radius`. A parabolic jet has ``k = 1/2``, and ``k = 1`` would be a
# cone. Papers that write ``Z \propto R^\alpha`` use ``\alpha = 1/k``. The unit of length is the distance at
# which the radius is ``\rho``.
#
# The axis is inclined by the angle ``i`` (`inc`) to the line of sight. On the sky, ``Y`` runs along
# the projected axis and ``X`` across it, with the launch point at the origin.
#
# ## Projection on the sky
#
# The source is distant, so all lines of sight are parallel. The point at the angle ``\varphi`` on the
# circle at ``Z`` appears at
# ```math
# X = R(Z) \sin\varphi, \qquad Y = Z \sin i + R(Z) \cos i \cos\varphi.
# ```
# Each circle is therefore an ellipse on the sky, centered at ``Y = Z \sin i``. The jet covers every
# point that one of these ellipses covers. At a given ``Y``, its half-width ``W`` is the largest
# ``|X|`` that any of them reaches:
# ```math
# W^2(Y) = \max_Z \left[R(Z)^2 - \left(\frac{Z \sin i - Y}{\cos i}\right)^2\right].
# ```
# The limbs are at ``X = \pm W(Y)``, where the line of sight grazes the surface. The functions below
# evaluate this definition directly, by a search over ``Z``:

const Zs = range(0, 60; length = 20_001)
R(Z; k, radius) = radius * Z^k
function halfwidth2(Y; k, radius, inc)
    return maximum(Z -> R(Z; k, radius)^2 - ((Z * sin(inc) - Y) / cos(inc))^2, Zs)
end

## Points along the outline, from the limb at -X around the tip to the limb at +X
function outline(Ys; kwargs...)
    W2 = halfwidth2.(Ys; kwargs...)
    inside = W2 .> 0
    W, Y = sqrt.(W2[inside]), Ys[inside]
    return [reverse(-W); W], [reverse(Y); Y]
end
nothing #hide

# The left panel shows the projected circles and their outline. The right panel shows the outline for
# other values of ``k``.

Ys = range(-1, 5; length = 1201)
shape = (; defaults.k, defaults.radius, defaults.inc)
φ = range(0, 2π; length = 181)

fig = Figure(; size = (800, 480))
ax1 = Axis(
    fig[1, 1]; xlabel = "X", ylabel = "Y", title = "Projected circles and outline",
    aspect = DataAspect(), xreversed = true, limits = (-3, 3, -1, 5)
)
for Z in range(0.25, 14; step = 0.75)
    r = R(Z; shape.k, shape.radius)
    lines!(
        ax1, r .* sin.(φ), Z * sin(shape.inc) .+ r * cos(shape.inc) .* cos.(φ);
        color = ("#257de0", 0.45), linewidth = 1
    )
end
lines!(ax1, outline(Ys; shape...)...; color = :black, linewidth = 2)
scatter!(ax1, [0], [0]; color = :black, marker = :cross, markersize = 12)

ax2 = Axis(
    fig[1, 2]; xlabel = "X", ylabel = "Y", title = "Outline for other k",
    aspect = DataAspect(), xreversed = true, limits = (-3, 3, -1, 5)
)
for (k, color) in zip((0.4, 0.6, 0.8), ("#84b9f3", "#257de0", "#0e3d7e"))
    lines!(ax2, outline(Ys; k, shape.radius, shape.inc)...; color, linewidth = 2, label = "k = $k")
end
scatter!(ax2, [0], [0]; color = :black, marker = :cross, markersize = 12)
Legend(fig[2, 2], ax2; orientation = :horizontal, framevisible = false)
fig

# The crosses mark the launch point. The outline closes at a tip behind it, at ``Y < 0``. Circles
# closer to the launch point than the one that forms the tip lie entirely inside the outline: the jet
# opens there by more than the viewing angle, ``dR/dZ > \tan i``, so the line of sight looks into it.
#
# ## Solving for the outline
#
# A search over ``Z`` at every pixel would be slow, and its derivatives would not be smooth. The
# condition for the maximum gives the outline from one equation instead. With ``u = Z \sin i``, the
# position of the circle's center on the sky, it is
# ```math
# u - Y = \kappa u^{2k - 1}, \qquad \kappa = k \rho^2 \cos^2 i \, (\sin i)^{-2k}.
# ```
# The half-width and its derivative follow from ``y = u - Y``:
# ```math
# W^2 = \frac{y (u/k - y)}{\cos^2 i}, \qquad \frac{dW^2}{dY} = \frac{2y}{\cos^2 i}.
# ```
# The outline closes where ``W = 0``, at
# ```math
# u_{\rm tip} = (k\kappa)^{1/(2 - 2k)}, \qquad Y_{\rm tip} = -u_{\rm tip} \frac{1 - k}{k},
# ```
# and its radius of curvature there is
# ```math
# a = \frac{1}{2} \left.\frac{dW^2}{dY}\right|_{\rm tip} = \frac{u_{\rm tip}}{k \cos^2 i}.
# ```
#
# For ``k = 1/2`` the equation gives ``u = Y + \kappa`` and ``W^2 = \kappa (2Y + \kappa) / \cos^2 i``: a
# parabolic jet is also a parabola on the sky. Far from the launch point,
# ``W \to \rho (Y / \sin i)^k`` for any ``k``. The width follows the same power of distance as the jet,
# and ``\rho`` and ``i`` enter only through ``\rho / (\sin i)^k``, so an image constrains them poorly
# separately.
#
# For other values of ``k`` the equation is solved by Newton's method, with a fixed number of
# iterations that starts from the tangent to ``u(Y)`` at the tip,
# ``u_{\rm tip} + (Y - Y_{\rm tip})\, k / (1 - k)``. Enzyme differentiates only the last two of the eight
# iterations. Each iteration squares the error of its start, so two are enough for exact first and
# second derivatives.
#
# ## Brightness
#
# The brightness is
# ```math
# I(X, Y) = \left(1 + \frac{X^2 + Y^2}{r_c^2}\right)^{-p/2} \left[f P(v) + g(X) L(v)\right],
# ```
# where ``p`` is `slope`, ``r_c`` is `core` and ``f`` is `interior`. The first factor is flat within
# ``r_c`` of the launch point and falls as ``r^{-p}`` beyond it.
#
# **Distance from the outline.** ``v`` is the distance from the outline in units of the limb thickness
# ``\ell``, negative inside the jet:
# ```math
# v = \frac{d}{\ell}, \qquad d = \frac{X^2 - W^2}{\sqrt{4X^2 + (dW^2/dY)^2}}, \qquad
# \ell = \eta \sqrt{\frac{W^2 + \sqrt{W^4 + a^4}}{2}}.
# ```
# ``d`` is the distance to first order, which is accurate near the outline. ``\eta`` is `thickness`, so
# ``\ell`` is this fraction of the half-width where ``W \gg a``. The length ``a`` keeps ``\ell`` from
# vanishing at the tip.
#
# **Limbs and interior.** ``L`` is the profile across a limb, and ``P`` fills the jet:
# ```math
# L(v) = \frac{1}{(1 + v^2)^2}, \qquad P(v) = \left[\frac{1}{2}\left(1 - \frac{v}{\sqrt{1 + v^2}}\right)\right]^2.
# ```
# The full width at half maximum of ``L`` is ``1.29\,\ell``. ``P`` is 1 deep inside the jet and 1/4 on
# the outline. Both fall as ``v^{-4}`` outside.
#
# **Brightness around the outline.** ``g`` sets the ratio of the two limbs and dims the closed end:
# ```math
# g(X) = \left[1 + \frac{q - 1}{2}\left(1 + \frac{X}{\sqrt{X^2 + a^2}}\right)\right]
#        \left[b + (1 - b) \frac{X^2}{X^2 + a^2}\right],
# ```
# where ``q`` is `limbratio` and ``b`` is `base`. The first factor goes from 1 on the limb at ``-X`` to
# ``q`` on the limb at ``+X``. The second goes from ``b`` on the axis to 1 on the limbs. Both change over
# the length ``a``, so near the tip the ratio of the limbs is closer to 1 than ``q``.

v = range(-4, 4; length = 401)
fig = Figure(; size = (640, 340))
ax = Axis(fig[1, 1]; xlabel = "Distance from the outline, v (negative inside)", ylabel = "Relative brightness")
lines!(ax, v, @.(1 / (1 + v^2)^2); color = "#257de0", linewidth = 2, label = "Limb, L(v)")
lines!(ax, v, @.(((1 - v / sqrt(1 + v^2)) / 2)^2); color = "#f47230", linewidth = 2, label = "Interior, P(v)")
Legend(fig[1, 2], ax; framevisible = false)
fig

# This is the resulting image, with the outline from the search over ``Z`` drawn on top. The color
# scale is logarithmic and covers a factor of 1000.

grid = imagepixels(6.0, 6.0, 300, 300, 0.0, -2.0)

function showjet!(pos, m; title = "", kwargs...)
    img = intensitymap(m, grid)
    ax = Axis(pos; aspect = DataAspect(), xreversed = true, title, limits = (-3, 3, -1, 5), kwargs...)
    hm = heatmap!(
        ax, collect(img.X), collect(img.Y), parent(img) ./ maximum(img);
        colormap = :afmhot, colorscale = log10, colorrange = (1.0e-3, 1)
    )
    return ax, hm
end

fig = Figure(; size = (560, 480))
ax, hm = showjet!(fig[1, 1], m; xlabel = "X", ylabel = "Y")
lines!(ax, outline(Ys; shape...)...; color = :black, linewidth = 1.5, linestyle = :dash)
Colorbar(fig[1, 2], hm; label = "Brightness relative to the maximum")
fig

# ## What each parameter does
#
# Each row changes one parameter and keeps the others at the values above. All panels use the color
# scale of the previous figure, and each is relative to its own maximum.

function compare(sweeps)
    fig = Figure(; size = (720, 235 * length(sweeps)))
    for (row, (name, values, label)) in enumerate(sweeps), (col, value) in enumerate(values)
        ax, _ = showjet!(fig[row, col], jet(; name => value); title = label(value))
        hidedecorations!(ax)
    end
    return fig
end
nothing #hide

# **Shape of the outline:** `k`, `radius` and `inc`. A larger viewing angle shows the jet more from the
# side, which makes it narrower on the sky and moves the tip toward the launch point.

compare(
    [
        (:k, (0.4, 0.6, 0.8), x -> "k = $x"),
        (:radius, (0.3, 0.6, 0.9), x -> "radius = $x"),
        (:inc, deg2rad.((10, 17, 40)), x -> "inc = $(round(Int, rad2deg(x)))°"),
    ]
)

# **Limbs and interior:** `thickness`, `interior`, `limbratio` and `base`. East, ``+X``, is to the left.

compare(
    [
        (:thickness, (0.1, 0.2, 0.4), x -> "thickness = $x"),
        (:interior, (0.0, 0.1, 0.5), x -> "interior = $x"),
        (:limbratio, (0.1, 0.6, 1.0), x -> "limbratio = $x"),
        (:base, (0.0, 0.2, 1.0), x -> "base = $x"),
    ]
)

# **Brightness with distance:** `slope` and `core`.

compare(
    [
        (:slope, (0.5, 1.5, 3.0), x -> "slope = $x"),
        (:core, (0.1, 0.2, 1.0), x -> "core = $x"),
    ]
)

# ## Placing the jet on the sky
#
# `Stretch` sets the unit of length, `Rotate` the position angle of the projected axis east of north,
# and `Shift` the launch point. Here the radius is ``0.6 \times 100`` μas at 100 μas from the launch
# point, and the axis is at a position angle of 288°. The limb at ``+X`` is then the northern one.

msky = modify(m, Stretch(μas2rad(100.0)), Rotate(deg2rad(288)))
gsky = imagepixels(μas2rad(600.0), μas2rad(600.0), 256, 256, μas2rad(200.0), μas2rad(-65.0))
img = intensitymap(msky, gsky)
peak = maximum(img) / prod(rad2μas.(values(pixelsizes(img))))
imageviz(img; colormap = :afmhot, colorscale = log10, colorrange = (1.0e-3 * peak, peak))

# The model is not normalized, and its flux is infinite for a shallow `slope`, so `flux(m)` throws an
# error. The flux in a field of view is

flux(img)

# Its Fourier transform is not analytic. The visibilities come from a numerical transform of the
# image, as described in [Modeling with non-analytic Fourier transforms](@ref), so they depend on the
# field of view. The figure compares the field above with one that extends 600 μas farther west.

gwide = imagepixels(μas2rad(1200.0), μas2rad(600.0), 512, 256, μas2rad(500.0), μas2rad(-65.0))
guv = UnstructuredDomain((U = range(0, 8.0e9; length = 400), V = zeros(400)))

fig = Figure(; size = (720, 340))
ax = Axis(
    fig[1, 1]; xlabel = "East-west baseline (Gλ)", ylabel = "Visibility amplitude (Jy)",
    yscale = log10, yticks = LogTicks(-4:0)
)
for (g, label, color) in ((gsky, "600 μas", "#257de0"), (gwide, "1200 μas", "#f47230"))
    vis = visibilitymap(msky, FourierDualDomain(g, guv, NFFTAlg()))
    lines!(ax, vis.U ./ 1.0e9, abs.(vis); color, linewidth = 2, label)
end
Legend(fig[1, 2], ax, "East-west field"; framevisible = false)
fig

# The jet is still bright at the western edge of both fields. That sharp edge adds the ripples, which are
# faster and weaker for the wider field. In a fit, the field of view has to be large enough for the
# ripples to be small compared with the uncertainties of the data.
