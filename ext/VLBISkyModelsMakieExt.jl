module VLBISkyModelsMakieExt

using VLBISkyModels
using Makie
using DimensionalData
using ComradeBase: basedim
using StaticArrays

const DD = DimensionalData

# Renamed in PR https://github.com/rafaqz/DimensionalData.jl/pull/1117
@static if pkgversion(DD) < v"0.29.25"
    const DDM = Base.get_extension(DD, :DimensionalDataMakie)
else
    const DDM = Base.get_extension(DD, :DimensionalDataMakieExt)
end


import VLBISkyModels: polimage, polimage!, imageviz

Makie.convert_single_argument(m::ComradeBase.StructuredMap) = parent(m)


function Makie.convert_arguments(
        P::Type{Image}, img::IntensityMap{<:StokesParams};
        xdim = nothing, ydim = nothing
    )
    return Makie.convert_arguments(P, DimArray(stokes(img, :I)); xdim, ydim)
end

function Makie.convert_arguments(
        P::Type{Heatmap}, img::IntensityMap{<:StokesParams};
        xdim = nothing, ydim = nothing
    )
    return Makie.convert_arguments(P, DimArray(stokes(img, :I)); xdim, ydim)
end

function Makie.convert_arguments(
        P::Type{Contour}, img::IntensityMap{<:StokesParams};
        xdim = nothing, ydim = nothing
    )
    return Makie.convert_arguments(P, DimArray(stokes(img, :I)); xdim, ydim)
end

function Makie.convert_arguments(
        P::Type{Contourf}, img::IntensityMap{<:StokesParams};
        xdim = nothing, ydim = nothing
    )
    return Makie.convert_arguments(P, DimArray(stokes(img, :I)); xdim, ydim)
end

function Makie.convert_arguments(
        P::Type{Spy}, img::IntensityMap{<:StokesParams};
        xdim = nothing, ydim = nothing
    )
    return Makie.convert_arguments(P, DimArray(stokes(img, :I)); xdim, ydim)
end


function DDM.axis_attributes(::Type{P}, dd::IntensityMap; xdim, ydim) where {P <: Union{Heatmap, Image, Surface, Contour, Contourf, Contour3d, Spy}}
    dims_axes = DDM.obs_f(i -> DDM.get_dimensions_of_makie_axis(i, (xdim, ydim)), dd)
    lookup_attributes = DDM.get_axis_ticks(Makie.to_value(dims_axes))

    return merge(
        lookup_attributes,
        (;
            xlabel = DDM.obs_f(i -> DD.label(i[1]), dims_axes),
            ylabel = DDM.obs_f(i -> DD.label(i[2]), dims_axes),
            title = DDM.obs_f(DD.refdims_title, dd),
            xreversed = true,
        )
    )
end

const VectorDim = Union{AbstractVector, DD.Dimension}

function Makie.convert_arguments(
        t::ImageLike, g::VLBISkyModels.AbstractRectiGrid,
        m::VLBISkyModels.AbstractModel
    )
    img = intensitymap(m, g)
    return convert_arguments(t, img)
end

function Makie.convert_arguments(
        t::Union{ImageLike, CellGrid}, g::VLBISkyModels.AbstractRectiGrid,
        m::VLBISkyModels.AbstractModel
    )
    img = intensitymap(m, g)
    return convert_arguments(t, img)
end

function Makie.convert_arguments(
        t::Union{ImageLike, CellGrid}, X, Y,
        m::VLBISkyModels.AbstractModel
    )
    g = RectiGrid((; X, Y))
    img = intensitymap(m, g)
    return convert_arguments(t, img)
end

function Makie.convert_arguments(
        t::Type{T}, g::VLBISkyModels.AbstractRectiGrid,
        m::VLBISkyModels.AbstractModel
    ) where {T <: Union{Spy, Contour, Contourf}}
    img = intensitymap(m, g)
    return convert_arguments(t, img)
end

function Makie.convert_arguments(
        t::Type{T}, X, Y,
        m::VLBISkyModels.AbstractModel
    ) where {T <: Union{Spy, Contour, Contourf}}
    g = RectiGrid((; X, Y))
    img = intensitymap(m, g)
    return convert_arguments(t, img)
end


function polintensity(s::StokesParams)
    return sqrt(s.Q^2 + s.U^2 + s.V^2)
end

"""
    polimage(img::IntensityMap{<:StokesParams};
                colormap = :cmr_gothic,
                colorrange = Makie.automatic,
                pcolorrange=Makie.automatic,
                pcolormap=Makie.automatic,
                nvec = 30,
                min_frac = 0.1,
                min_pol_frac=0.2,
                length_norm=1.0,
                adjust_length=false,
                length_ref=Makie.automatic,
                plot_total=true,
                tick_width=0.25,
                marker_border=0.12,
                marker_strokecolor=:black)

Plot a polarized intensity map using the image `img`.

The plot follows the conventions from [EHTC M87 Paper VII](https://iopscience.iop.org/article/10.3847/2041-8213/abe71d).

The polarized image will consist of a set. The attribute `plot_total` changes what polarized
quantities are considered.

**If `plot_total = true`**

 - The total polarization will be considered and the markers will be given by ellipses.
 - The orientation of the ellipse is equal to the EVPA.
 - The area of the ellipse is proportional to `|V|²`.
 - The semi-major axis is related to the total polarized intensity times the `length_norm`
   (see marker length below).
 - The color of the ellipse is given by the fractional total polarization times the
sign of Stokes `V`.

**If `plot_total = false`**

 - Only the linear polarization is considered and the markers will be ticks.
 - The orientation of the ticks is equal to the EVPA.
 - The length of the ticks is equal to the total linear polarized intensity,
   i.e. `√(Q² + U²)` times the `length_norm` (see marker length below).
 - The color of the tick is given by the fractional linear polarization.

**Marker length**

 - If `adjust_length = false` every marker has the same length, `0.75 * length_norm` times the
   marker spacing; ellipses keep their axis ratio. The length then does not depend on the image,
   so images of the same field (e.g. posterior samples) have identical marker lengths.
 - If `adjust_length = true` the marker length grows linearly with the polarized intensity of
   its pixel, on a scale where a polarized intensity of `length_ref` corresponds to
   `length_norm` marker spacings. `length_ref = Makie.automatic` uses the peak polarized
   intensity of `img`, which differs between images; pass a number to put several images on
   one scale.

**Marker width**

 - Linear-polarization ticks are `tick_width` marker spacings wide, and ellipses are at least
   that wide. Like the length, the width is a fixed fraction of the marker spacing, so it scales
   with the field of view and `nvec`.
 - Ellipses are rings that fill the fraction `marker_width` of their radius; `marker_width = 1`
   draws filled ellipses.
 - Each marker has a `marker_strokecolor` border `marker_border` tick widths thick, drawn
   along each of its edges; 0 draws no border. The border is in data units like the marker, so
   it keeps the same proportion to the marker at any `nvec`, field of view or figure size.
 - `marker_strokewidth` is deprecated and warns when given; it draws the border as a Makie
   stroke `marker_strokewidth` screen units wide instead of `marker_border`.


!!! warning
    The polarized plotting is intrinsically defined using astronomer/EHT polarization conventions
    This means that in order to have the polarization ticks plotted in a way that makes sense
    you need to have `xreversed=true` when defining your axis.

"""
Makie.@recipe PolImage (img::IntensityMap{<:StokesParams},) begin
    "Sets the color range of the polarization"
    pcolorrange = Makie.automatic
    "Polarized color map"
    pcolormap = Makie.automatic
    "Number of polarization markers along the longer image axis; the shorter axis gets the same spacing"
    nvec = 30
    "Minimal flux density fraction to show ticks"
    min_frac = 0.1
    "Minimal polarization fraction to show ticks"
    min_pol_frac = 0.1
    "Renormalize the tick length"
    length_norm = 1.0
    "If true the marker length grows with the polarized intensity; if false all markers have one length"
    adjust_length = false
    "Polarized intensity (per pixel) whose marker is `length_norm` marker spacings long when `adjust_length = true`; automatic uses the image peak"
    length_ref = Makie.automatic
    "If true plot the total polarization, if false only plot the linear polarization"
    plot_total = true
    "Width of a linear-polarization tick, and the least width of an ellipse, in marker spacings"
    tick_width = 0.25
    "Thickness of the border drawn along each edge of a polarization marker, in tick widths; 0 draws no border"
    marker_border = 0.12
    "Color of the border drawn around each polarization marker"
    marker_strokecolor = :black
    "Fraction of each ellipse's radius that its ring fills; 1 draws filled ellipses"
    marker_width = 0.5
    "Deprecated: draws the border as a Makie stroke this many screen units wide"
    marker_strokewidth = nothing
    Makie.mixin_generic_plot_attributes()...
    Makie.mixin_colormap_attributes()...
    "Total intensity colormap"
    colormap = :cmr_gothic
end

# Default marker colormaps, chosen to stand apart from the default intensity colormap
# :cmr_gothic, whose hues are all violet and blue: every marker color differs by at least 28
# (CIEDE2000) from each color in the upper 70% of :cmr_gothic, where markers are drawn. The
# signed map runs red (negative V) to yellow to teal (positive V); its two ends stay
# distinguishable under deuteranopia.
const POL_TOTAL_COLORMAP = Makie.cgrad(["#c62828", "#ffe14d", "#00897b"])
const POL_LINEAR_COLORMAP = :autumn1

# The image fills the axis, as for `heatmap`: plotting into an `Axis` drops its limit margins.
Makie.needs_tight_limits(::PolImage) = true


function polparams(x, y, s, xmin, ptot)
    ptot && return ellipse_params(x, y, s, xmin)
    return lin_params(x, y, s, xmin)
end

function ellipse_params(x, y, s, xmin)
    e = polellipse(s)
    p = Point2((x), (y))
    len = Vec2(e.b, e.a)
    col = polintensity(s) / s.I * sign(s.V)
    rot = evpa(s)
    return p, len, col, rot
end

function lin_params(x, y, s, xmin)
    l = linearpol(s)
    p = Point2((x), (y))
    len = Vec2f(xmin / 1.5, xmin / 1.5 + abs(l))
    col = abs(l) / s.I
    rot = evpa(s)
    return p, len, col, rot
end

function Makie.plot!(plot::PolImage{<:Tuple{<:IntensityMap{<:StokesParams}}})
    # @extract plot (X, Y, img)

    img = plot[1]

    map!(plot.attributes, [:img], :imgI) do img
        return stokes(img, :I)
    end

    map!(plot.attributes, [:img], :pa) do img
        return -ComradeBase.posang(axisdims(img))
    end


    map!(
        plot.attributes,
        [
            :img, :nvec, :min_frac, :min_pol_frac, :length_norm, :plot_total, :adjust_length,
            :length_ref, :tick_width, :marker_border,
        ],
        [:p, :len, :col, :rot, :lenmul, :blen]
    ) do img, nvec, Icut, pcut, length_norm, ptot, adjust_length, length_ref, tick_width, border

        X = img.X
        Y = img.Y
        fovx = last(X) - first(X)
        fovy = last(Y) - first(Y)
        dx = max(fovx, fovy)
        # One marker spacing on both axes, so a long, narrow image is not crowded across its
        # short axis; the marker length below is scaled to this spacing.
        Xvec = range(X[begin + 1], X[end - 1]; length = max(1, round(Int, nvec * fovx / dx)))
        Yvec = range(Y[begin + 1], Y[end - 1]; length = max(1, round(Int, nvec * fovy / dx)))

        maxI = maximum((stokes(img, :I)))
        if ptot
            maxL = maximum(polintensity, img)
        else
            maxL = maximum(x -> abs(linearpol(x)), img)
        end

        p = Point2{typeof(dx)}[]
        len = Vec2{typeof(dx)}[]
        col = eltype(stokes(img, :I))[]
        rot = eltype(stokes(img, :I))[]

        spacing = dx / nvec
        lref = length_ref === Makie.automatic ? maxL : length_ref
        lref > 0 || throw(ArgumentError("length_ref must be positive, got $lref"))
        tick_width > 0 || throw(ArgumentError("tick_width must be positive, got $tick_width"))
        border >= 0 || throw(ArgumentError("marker_border must be nonnegative, got $border"))
        lenmul = spacing / lref .* length_norm
        width = tick_width * spacing
        # The border's thickness on each side, in data units.
        b = border * width
        fixedlen = 0.75 * length_norm * spacing
        dimg = img
        rm = rotmat(axisdims(img))
        for y0 in Yvec
            for x0 in Xvec
                s = dimg[X = Near(x0), Y = Near(y0)]
                xyr = rm * SVector(x0, y0)
                x = xyr[1]
                y = xyr[2]
                psi, leni, coli, roti = polparams(x, y, s, lref ./ length_norm ./ 5, ptot)

                if ptot
                    pol = polintensity(s)
                else
                    pol = abs(linearpol(s))
                end

                if (pol / maxL > pcut && s.I / maxI > Icut)
                    push!(p, psi)
                    l = lenmul .* leni
                    # Fixed length: rescale so the long axis is `fixedlen`, keeping the
                    # marker's width (ticks) or axis ratio (ellipses).
                    if !adjust_length
                        l = ptot ? l .* (fixedlen / l[2]) : typeof(l)(l[1], fixedlen)
                    end
                    # Ticks are `width` wide, and ellipses at least that wide, so nearly
                    # linear polarization still draws a visible marker.
                    l = typeof(l)(ptot ? max(l[1], width) : width, l[2])
                    push!(len, l)
                    push!(col, coli)
                    push!(rot, -roti)
                end
            end
        end

        # Each marker's border is drawn beneath it, larger by `b` on every side.
        blen = [l .+ 2b for l in len]
        return p, len, col, rot, lenmul, blen
    end

    # p = lift(x -> getindex(x, 1), points)
    # len = lift(x -> getindex(x, 2), points)
    # col = lift(x -> getindex(x, 3), points)
    # rot = lift(x -> -getindex(x, 4), points)
    # lenmul = lift(x -> getindex(x, 5), points)

    map!(plot.attributes, [:pcolorrange, :plot_total, :img], :pc) do pcr, pt, img
        if pcr != Makie.automatic
            return pcr
        end
        if pt
            maxp = min(maximum(x -> polintensity(x) / (x.I + eps()), img), 0.9090909)
            return (-1.01 * maxp, 1.01 * maxp)
        else
            maxp = min(maximum(x -> abs(linearpol(x)) / (x.I + eps()), img), 0.9090909)
            return (0.0, 1.01 * maxp)
        end
    end

    # The deprecated `marker_strokewidth` draws the border as a Makie stroke, in screen units,
    # instead of beneath each marker.
    map!(
        plot.attributes, [:marker_strokewidth, :marker_border, :visible],
        [:stroked, :strokew, :showborder]
    ) do sw, border, visible
        isnothing(sw) || Base.depwarn(
            "polimage's `marker_strokewidth` is deprecated and will be removed: " *
                "`marker_border` sets the border in tick widths", :polimage; force = true
        )
        stroked = !isnothing(sw)
        return stroked, stroked ? sw : 0.0, visible && !stroked && border > 0
    end

    # All shapes are one unit across and centered on the origin, so `markersize` is the
    # marker's extent in data units and each marker is centered on its sample point.
    unitcircle = Makie.GeometryBasics.decompose(Point2f, Circle(Point2f(0), 0.5))
    unitsquare = Makie.Polygon(Makie.GeometryBasics.decompose(Point2f, Rect(-0.5, -0.5, 1.0, 1.0)))

    map!(plot.attributes, [:plot_total, :marker_width], :mrk) do pt, mw
        0 < mw <= 1 || throw(ArgumentError("marker_width must be in (0, 1], got $mw"))
        pt || return unitsquare
        mw == 1 && return Makie.Polygon(unitcircle)
        return Makie.Polygon(unitcircle, [unitcircle .* Float32(1 - mw)])
    end

    # A ring's border runs along both its outer and inner edges. The hole of the border shape,
    # relative to its size, differs between markers, so each ellipse has its own border shape.
    map!(plot.attributes, [:plot_total, :marker_width, :len, :blen], :bmrk) do pt, mw, len, blen
        pt || return unitsquare
        return map(len, blen) do l, bl
            # Semi-axes of the border's hole, in data units: the marker's hole less the border.
            h = (1 - mw) .* l ./ 2 .- (bl .- l) ./ 2
            all(>(0), h) || return Makie.Polygon(unitcircle)
            return Makie.Polygon(unitcircle, [unitcircle .* Point2f(2 .* h ./ bl)])
        end
    end

    map!(plot.attributes, [:pcolormap, :plot_total], :pcm) do pcm, pt
        if pcm != Makie.automatic
            return pcm
        end
        return pt ? POL_TOTAL_COLORMAP : POL_LINEAR_COLORMAP
    end

    # len2 = lift(plot.adjust_length, len, plot.length_norm) do al, l, lm
    #     (!al && length(l) > 0) && return maximum(l)
    #     return l
    # end

    hm = heatmap!(
        plot, plot.attributes, plot.imgI
    )

    # The heatmap is drawn on the grid's own axes and turned onto the sky about the origin,
    # matching `domainpoints`; the markers are already placed at sky positions.
    on(plot.pa; update = true) do pa
        rotate!(hm, pa)
    end


    # All borders are drawn before any marker, so no border covers a neighboring marker.
    scatter!(
        plot, plot.p;
        marker = plot.bmrk,
        markersize = plot.blen,
        markerspace = :data,
        rotation = plot.rot,
        color = plot.marker_strokecolor,
        visible = plot.showborder,
    )

    scatter!(
        plot, plot.p;
        marker = plot.mrk,
        markersize = plot.len,
        markerspace = :data,
        rotation = plot.rot,
        colorrange = plot.pc,
        color = plot.col,
        colormap = plot.pcm,
        strokecolor = plot.marker_strokecolor,
        strokewidth = plot.strokew,
    )


    return plot
end

"""
    imageviz(img::IntensityMap; scale_length = rad2μas(fieldofview(img).X / 4), backgroundcolor = nothing, kwargs...)

A default image visualization for a `IntensityMap`. The scale bar has length `scale_length`
in μas, and `backgroundcolor = nothing` uses the first color of the colormap.

**If `eltype(img) <: Real`** i.e. an image of a single stokes parameter
this will plot the image with a colorbar in units of Jy/μas². The plot will
accept any `kwargs` that are a supported by the `Makie.Image` type an can
be queried by typing `?image` in the REPL

**If `eltype(img) <: StokesParams`** i.e. full polarized image
this will use `polimage`. The plot will
accept any `kwargs` that are a supported by the `PolImage` type an can
be queried by typing `?polimage` in the REPL.

!!! tip
    To customize the image, i.e. specify a specific axis we recommend to use
    `image` and `polimage` directly.

"""
function imageviz(
        img::IntensityMap;
        scale_length = rad2μas(fieldofview(img).X / 4),
        backgroundcolor = nothing,
        kwargs...
    )
    dkwargs = Dict(kwargs)
    if eltype(img) <: Real
        res = get(dkwargs, :size, (625, 500))
        cmap = get(dkwargs, :colormap, :cmr_sepia)
    else
        res = get(dkwargs, :size, (640, 600))
        cmap = get(dkwargs, :colormap, :cmr_gothic)
    end

    bkgcolor = isnothing(backgroundcolor) ? Makie.to_colormap(cmap)[begin] : backgroundcolor

    delete!(dkwargs, :size)
    fig = Figure(; size = res)
    ax = Axis(
        fig[1, 1]; xreversed = true, aspect = DataAspect(), tellheight = true,
        tellwidth = true, backgroundcolor = bkgcolor
    )
    hidedecorations!(ax)

    dxdy = prod(rad2μas.(values(pixelsizes(img))))
    gua = rebuild(axisdims(img); dims = (X(rad2μas(img.X)), Y(rad2μas(img.Y))))
    imguas = IntensityMap(
        parent(img) ./ dxdy,
        gua
    )
    pl = _imgviz!(fig, ax, imguas; scale_length, dkwargs...)
    resize_to_layout!(fig)
    return pl
end

function _imgviz!(
        fig, ax, img::IntensityMap{<:Real}; scale_length = fieldofview(img).X / 4,
        kwargs...
    )
    colorrange_default = (minimum(img), maximum(img))
    dkwargs = Dict(kwargs)
    crange = get(dkwargs, :colorrange, colorrange_default)
    delete!(dkwargs, :colorrange)
    cmap = get(dkwargs, :colormap, :cmr_sepia)
    delete!(dkwargs, :colormap)

    hm = heatmap!(ax, img; colorrange = crange, colormap = cmap, dkwargs...)
    rotate!(hm, -ComradeBase.posang(axisdims(img)))

    color = Makie.to_colormap(cmap)[end]
    add_scalebar!(ax, img, scale_length, color)

    Colorbar(fig[1, 2], hm; label = "Brightness (Jy/μas²)", tellheight = true)
    colgap!(fig.layout, 15)

    xl, xu, yl, yu = sky_limits(img)

    # Flip x l and u for astronomer conventions
    xlims!(ax, (xu, xl))
    ylims!(ax, (yl, yu))
    trim!(fig.layout)

    return Makie.FigureAxisPlot(fig, ax, hm)
end

function _imgviz!(
        fig, ax, img::IntensityMap{<:StokesParams};
        scale_length = fieldofview(img).X / 4, kwargs...
    )
    colorrange_default = (0.0, maximum(stokes(img, :I)))
    dkwargs = Dict(kwargs)
    crange = get(dkwargs, :colorrange, colorrange_default)
    delete!(dkwargs, :colorrange)
    cmap = get(dkwargs, :colormap, :cmr_gothic)
    delete!(dkwargs, :colormap)
    delete!(dkwargs, :size)

    pt = get(dkwargs, :plot_total, true)

    hm = polimage!(ax, img; colorrange = crange, colormap = cmap, dkwargs...)

    color = Makie.to_colormap(cmap)[end]
    add_scalebar!(ax, img, scale_length, color)

    Colorbar(
        fig[1, 2], getfield(hm, :plots)[1]; label = "Brightness (Jy/μas²)",
        tellheight = true
    )

    if pt
        plabel = "Signed Fractional Total Polarization sign(V)|mₜₒₜ|"
    else
        plabel = "Fractional Linear Polarization |m|"
    end
    # The markers are the last child plot of `polimage`, drawn over their borders.
    Colorbar(
        fig[2, 1], getfield(hm, :plots)[end]; tellwidth = true, tellheight = true,
        label = plabel, vertical = false, flipaxis = false
    )
    colgap!(fig.layout, 15)
    rowgap!(fig.layout, 15)
    trim!(fig.layout)

    xl, xu, yl, yu = sky_limits(img)

    xlims!(ax, (xu, xl))
    ylims!(ax, (yl, yu))
    return Makie.FigureAxisPlot(fig, ax, hm)
end

# The sky-frame bounding box `(xmin, xmax, ymin, ymax)` of the pixel centers of `img`.
function sky_limits(img)
    rm = rotmat(axisdims(img))
    X, Y = img.X, img.Y
    corners = (
        rm * SVector(first(X), first(Y)), rm * SVector(last(X), first(Y)),
        rm * SVector(first(X), last(Y)), rm * SVector(last(X), last(Y)),
    )
    xs = map(first, corners)
    ys = map(last, corners)
    return minimum(xs), maximum(xs), minimum(ys), maximum(ys)
end

# The scale bar sits just inside the corner of the image's sky-frame bounding box at the
# largest x and smallest y, which is the lower left of the plot since the x axis is reversed.
function add_scalebar!(ax, img, scale_length, color)
    xl, xu, yl, yu = sky_limits(img)
    fovx = xu - xl
    fovy = yu - yl
    x0 = xu
    y0 = yl

    sl = (scale_length)
    barx = [x0 - fovx / 32, x0 - fovx / 32 - sl]
    bary = fill(y0 + fovy / 32, 2)

    lines!(ax, barx, bary; color = color)
    return text!(
        ax, (barx[1] + (barx[2] - barx[1]) / 2), bary[1] + fovy / 64;
        text = "$(round(Int, sl)) μas",
        align = (:center, :bottom), color = color
    )
end


end
