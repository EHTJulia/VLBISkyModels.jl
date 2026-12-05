export centroid_mean, center_image, convolve!, convolve, regrid, smooth

function centroid_mean(imgs::AbstractVector{<:IntensityMap})
    mimg = mapreduce(+, imgs) do img
        return center_image(img)
    end
    return mimg ./ length(imgs)
end

"""
    center_image(img::IntensityMap)

centers the `img` such that the centroid of the image is approximately at the origin. `img`
must be a single (X, Y) image.
"""
function center_image(img::ComradeBase.SpatialIntensityMap)
    x, y = centroid(img)
    return modify(img, Shift(-x, -y))
end
function center_image(img::IntensityMap)
    throw(ArgumentError("center_image centers a single (X, Y) image, got dims $(map(DD.name, dims(img)))"))
end

# This is an internal struct that is use to modify IntensityMaps so that we can hook into
# VLBISkyModels image modifier interface.
struct InterpolatedImage{I, P} <: AbstractModel
    img::I
    itp::P
end

function InterpolatedImage(img::IntensityMap)
    itp = RectangleGrid(map(ComradeBase.basedim, dims(axisdims(img)))...)
    return InterpolatedImage{typeof(img), typeof(itp)}(img, itp)
end

function InterpolatedImage(img::IntensityMap, itp::RectangleGrid)
    return InterpolatedImage{typeof(img), typeof(itp)}(img, itp)
end

imanalytic(::Type{<:InterpolatedImage}) = IsAnalytic()
visanalytic(::Type{<:InterpolatedImage}) = NotAnalytic()
ispolarized(::Type{<:InterpolatedImage}) = NotPolarized()
ispolarized(::Type{<:InterpolatedImage{<:StokesMap}}) = IsPolarized()

@inline function intensity_point(m::InterpolatedImage, p)
    g = axisdims(m.img)
    dx, dy = pixelsizes(g)
    X, Y = g.X, g.Y
    rm = rotmat(g)'
    X2 = _rotatex(p.X, p.Y, rm)
    Y2 = _rotatey(p.X, p.Y, rm)
    (X[begin] > X2 || X2 > X[end]) && return zero(eltype(m.img))
    (Y[begin] > Y2 || Y2 > Y[end]) && return zero(eltype(m.img))
    # - sign is because we need to move into the frame of the vertical-horizontal image
    p2 = merge(p, (; X = X2, Y = Y2))
    return _interpolate(m.itp, m.img, SVector(myselect(p2, keys(g)))) / (dx * dy)
end


_interpolate(itp, img::IntensityMap, x) = interpolate(itp, img, x)
function _interpolate(itp, img::StokesMap, x)
    return StokesParams(
        interpolate(itp, stokes(img, :I), x), interpolate(itp, stokes(img, :Q), x),
        interpolate(itp, stokes(img, :U), x), interpolate(itp, stokes(img, :V), x)
    )
end
function ModifiedModel(
        img::IntensityMap,
        transforms::NTuple{N, ModelModifier}
    ) where {N}
    ms = ModifiedModel(InterpolatedImage(img), transforms)
    return intensitymap(ms, axisdims(img))
end

"""
    modify(img::IntensityMap, transforms...)

This modifies the `img` by applying the `transforms...` returning a transformed `IntensityMap`

!!! note
Unlike when `modify` is applied to a `<:AbstractModel` this returns an already modified image.
"""
modify(img::IntensityMap, transforms...) = ModifiedModel(img, transforms)

"""
    convolve!(img::IntensityMap, m::AbstractModel)

Convolves an `img` with a given analytic model `m`. This is useful for blurring the
image with some model. For instance to convolve a image with a Gaussian you would do
```julia
convolve!(img, Gaussian())
```

# Notes
This method does not automatically pad your image. If there is substantial flux density at the boundaries
you will start to see artifacts.
"""
function convolve!(img::IntensityMap{<:Real}, m::AbstractModel)
    # short circuit if fill array since convolve is invariant
    ComradeBase.baseimage(img) isa FillArrays.Fill && return img

    @assert visanalytic(typeof(m)) isa IsAnalytic "Convolving model must have an analytic Fourier transform currently"
    p = plan_rfft(baseimage(img), 1:2)

    # plan_rfft uses just the positive first axis to respect real conjugate symmetry
    (; X, Y) = img
    u = U(rfftfreq(size(img, 1), inv(step(X))))
    v = V(fftfreq(size(img, 2), inv(step(Y))))
    ds = (u, v, dims(axisdims(img))[3:end]...)
    griduv = rebuild(axisdims(img); dims = ds)
    puv = domainpoints(griduv)

    # TODO maybe ask a user to pass a vis buffer as well?
    vis = p * baseimage(img)

    # Conjugate because Comrade uses +2πi exponent
    vis .*= conj.(visibility_point.(Ref(m), puv))
    pinv = plan_irfft(vis, size(img, 1), 1:2)
    mul!(baseimage(img), pinv, vis)
    return img
end

"""
    convolve(img::IntensityMap, m::AbstractModel)

Convolves an `img` with a given analytic model `m`. This is useful for blurring the
image with some model. For instance to convolve a image with a Gaussian you would do
```julia
convolve(img, Gaussian())
```

For the inplace version of the function see [`convolve!`](@ref)

# Notes
This method does not automatically pad your image. If there is substantial flux density at the boundaries
you will start to see artifacts.
"""
function convolve(img::IntensityMap{<:Real}, m::AbstractModel)
    cimg = copy(img)
    return convolve!(cimg, m)
end

function convolve!(img::StokesMap, m::AbstractModel)
    I, Q, U, V = _stokesviews(img)
    convolve!(I, m)
    convolve!(Q, m)
    convolve!(U, m)
    convolve!(V, m)
    return img
end

convolve(img::StokesMap, m::AbstractModel) = convolve!(copy(img), m)

"""
    smooth(img::IntensityMap, σ::Number)

Smooths the `img` using a symmetric Gaussian with standard deviation `σ`.

For more flexible convolution please see [`convolve`](@ref).
"""
function smooth(img::IntensityMap, σ::Number)
    return convolve(img, modify(Gaussian(), Stretch(σ)))
end


# """
#     $(SIGNATURES)

# Regrids the spatial parts of an image `img` on the new domain `g`
# """
# function regrid(img::IntensityMap, g::RectiGrid)
#     map(eachslice(img; dims=(:))) do simg
#         return regrid(simg, g)
#     end
# end

"""
    $(SIGNATURES)

Regrids the spatial parts of an image `img` on the new domain `g`. The other dims of `g`
(`Fr`, `Ti`) must match those of `img` by name and value, in any order.
"""
function regrid(img::IntensityMap, g::AbstractRectiGrid)
    planes(d) = Dict(DD.name(x) => collect(DD.lookup(x)) for x in DD.otherdims(dims(d), (X, Y)))
    planes(axisdims(img)) == planes(g) || throw(
        ArgumentError(
            "regrid changes only X and Y, so the other dims must match: the image has " *
                "$(planes(axisdims(img))), the grid has $(planes(g))"
        )
    )
    fimg = VLBISkyModels.InterpolatedImage(img)
    return intensitymap(fimg, g)
end
