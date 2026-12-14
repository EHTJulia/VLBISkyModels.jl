using VLBISkyModels
using Reactant: unwrapped_eltype
using ReactantCore
using ComradeBase: DD, X, Y, Rec

function VLBISkyModels._jlnuft!(out, A::NUFFTSetPts, b::Reactant.AnyTracedRArray{<:Real})
    VLBISkyModels._jlnuft!(out, A, complex.(b))
    return nothing
end

function VLBISkyModels._jlnuft!(out, A::NUFFTSetPts, b::Reactant.AnyTracedRArray{<:Complex})
    _checkondevice(A)
    execute_nufft!(out, A, b)
    return nothing
end

# Host plan arrays read while tracing are embedded in the compiled program as constants.
function _checkondevice(pts::NUFFTSetPts)
    first(pts.frac) isa Reactant.AnyTracedRArray || throw(
        ArgumentError(
            "the NUFFT plan is on the host; build the dual domain from a visibility domain moved " *
                "to the device with `Reactant.to_rarray`, or place it with `todevice(domain, layout)`"
        )
    )
    return nothing
end

function VLBISkyModels.plan_nuft_spatial(
        alg::VLBISkyModels.ReactantNUFFTAlg, imgdomain::ComradeBase.AbstractRectiGrid, visdomain::ComradeBase.StructuredDomain
    )
    (; U, V) = visdomain
    dx, dy = pixelsizes(imgdomain)
    rm = ComradeBase.rotmat(imgdomain)'
    # No sign flip because we will use the FINUFFT +1 sign convention
    pl = plan_nufft(unwrapped_eltype(U), 2, size(imgdomain)[1:2]; iflag = +1, opts = alg)
    # The point data live where the coordinates do: on the host for host arrays, so that
    # `todevice` can place them on the devices directly.
    U isa Reactant.AbstractConcreteArray && return @jit _setpoints(pl, U, V, rm, dx, dy)
    return _setpoints(pl, U, V, rm, dx, dy)
end

function _setpoints(pl, U, V, rm, dx, dy)
    twopi = convert(unwrapped_eltype(U), 2π)
    u = twopi .* VLBISkyModels._rotatex.(U, V, Ref(rm)) .* dx
    v = twopi .* VLBISkyModels._rotatey.(U, V, Ref(rm)) .* dy
    return set_nufft_points(pl, (u, v))
end

Base.adjoint(plan::NUFFTSetPts) = plan # Not needed Reactant is too smart for this
VLBISkyModels.vissize(plan::NUFFTSetPts) = plan.M

# A multi-plane image grid: one point set over every visibility, and the plane each point
# reads. A dim of the visibility domain that matches an image dim one-to-one (column `j`
# reads plane `j`) is a gather batching dim, listed in `batched` by its position among the
# image's plane dims; `plane` has the domain's shape plus one trailing dim holding the
# point's index along each plane dim, `1` along a batched one. Without such dims the domain
# is one flat dim of points.
struct PlaneStack{P, I, B}
    points::P
    plane::I
    batched::B
end

Base.adjoint(p::PlaneStack) = p

function VLBISkyModels.plan_nuft(
        alg::VLBISkyModels.ReactantNUFFTAlg, imgdomain::ComradeBase.AbstractRectiGrid,
        visdomain::ComradeBase.StructuredDomain, indices
    )
    plane = _planeindex(indices, length(visdomain), ndims(imgdomain) - 2)
    plane, batched = _batchplanes(plane, imgdomain, visdomain)
    pts = VLBISkyModels.plan_nuft_spatial(alg, imgdomain, VLBISkyModels._pointlist(visdomain))
    if ReactantCore.within_compile()
        return PlaneStack(pts, Reactant.promote_to(Reactant.TracedRArray{Int, ndims(plane)}, plane), batched)
    elseif pts.frac[1] isa Reactant.AbstractConcreteArray
        return PlaneStack(pts, Reactant.to_rarray(plane), batched)
    end
    return PlaneStack(pts, plane, batched)
end

# Each point's index along every plane dim, `(M, K)`.
function _planeindex((iminds, visinds), M, K)
    plane = zeros(Int, M, K)
    for i in eachindex(iminds, visinds)
        plane[visinds[i], :] .= reshape(collect(Tuple(iminds[i])), 1, :)
    end
    return plane
end

# A visibility dim batches with the image plane dim of the same name when it has the same
# length and its column j reads plane j; otherwise each point keeps its own plane indices.
function _batchplanes(plane, imgdomain, visdomain)
    pdims = DD.otherdims(imgdomain, (X, Y))
    pnames = map(DD.name, pdims)
    vdims = DD.otherdims(visdomain, Rec)
    batched = map(d -> something(findfirst(==(DD.name(d)), pnames), 0), vdims)
    sz = size(visdomain)
    full = reshape(plane, sz..., length(pnames))
    onetoone = all(eachindex(batched)) do i
        k = batched[i]
        k > 0 && sz[i + 1] == length(pdims[k]) || return false
        cols = selectdim(full, ndims(full), k)
        return all(I -> cols[I] == I[i + 1], CartesianIndices(cols))
    end
    (isempty(batched) || !onetoone) && return plane, ()
    for k in batched
        selectdim(full, ndims(full), k) .= 1
    end
    return full, batched
end

function VLBISkyModels._nuft(
        p::VLBISkyModels.NUFTPlan{<:VLBISkyModels.ReactantNUFFTAlg, <:PlaneStack},
        img::Reactant.AnyTracedRArray
    )
    s = VLBISkyModels.getplan(p)
    _checkondevice(s.points)
    fk = complex.(img)
    # The result may be a lazy `ReshapedArray`, which is slow to read back from the device.
    out = similar(fk, s.points.M)
    return copyto!(out, execute_type2(s.points, fk, s.plane, s.batched))
end

# A plane stack split across devices. Points are laid out as `(local, PT, PF)`, the
# column-major order of the partitioned visibility domain with its host dims merged; see
# `interp_partitions` for `batched`.
struct PartitionedPlaneStack{P, S, F, B}
    plan::P
    start::S
    frac::F
    batched::B
end

function VLBISkyModels._nuft(
        p::VLBISkyModels.NUFTPlan{<:VLBISkyModels.ReactantNUFFTAlg, <:PartitionedPlaneStack},
        img::Reactant.AnyTracedRArray
    )
    s = VLBISkyModels.getplan(p)
    ri = interp_partitions(s.plan, _type2_grid(s.plan, complex.(img)), s.start, s.frac, s.batched)
    r = reshape(ri, p.visshape..., 2)
    c = map(_ -> Colon(), p.visshape)
    return complex.(r[c..., 1], r[c..., 2])
end

# The plans are built on the host for the partitioned visibility domain and placed by the layout.
function ComradeBase._placederived(d::VLBISkyModels.FourierDualDomain, hostvis, layout::ComradeBase.ShardLayout)
    img = ComradeBase.imgdomain(d)
    fwd, rev = _shardplans(VLBISkyModels.create_plans(VLBISkyModels.algorithm(d), img, hostvis)..., img, hostvis, layout)
    d = VLBISkyModels.@set d.plan_forward = fwd
    return VLBISkyModels.@set d.plan_reverse = rev
end

_shardplans(fwd, rev, _, _, layout) = map(p -> _replicate(p, Reactant.Sharding.Replicated(layout.mesh)), (fwd, rev))

# An image plane dim that `layout` splits along `Ti` (`Fr`) pairs with the points' `PT` (`PF`)
# dim, and each point indexes it within its partition. `vis` is the partitioned visibility
# domain on the host. The reverse plan shares the forward plan's points; only the phases differ.
function _shardplans(
        fwd::VLBISkyModels.NUFTPlan{<:VLBISkyModels.ReactantNUFFTAlg, <:PlaneStack}, rev, imgdomain, vis, layout
    )
    pts = VLBISkyModels.getplan(fwd).points
    pdims = DD.otherdims(imgdomain, (X, Y))
    names = map(DD.name, pdims)
    K = length(pdims)
    plane = reshape(_planeindex(VLBISkyModels.getindices(fwd), pts.M, K), :, size(vis)[(end - 1):end]..., K)
    valid = reshape(VLBISkyModels._fullcoord(ComradeBase.shapedcoords(vis).valid, size(vis)), size(plane)[1:3])
    batched = map((:Ti, :Fr)) do key
        ComradeBase.npartitions(layout, key) > 1 || return 0
        return something(findfirst(==(key), names), 0)
    end
    for (k, d) in zip(batched, (2, 3))
        iszero(k) && continue
        planes = selectdim(plane, 4, k)
        per = length(pdims[k]) ÷ size(planes, d)
        partition = reshape(axes(planes, d), ntuple(i -> i == d ? Colon() : 1, 3))
        all(.!valid .| (cld.(planes, per) .== partition)) || throw(
            ArgumentError("the partition scheme cuts the visibility domain's `$(names[k])` differently from the image's `$(names[k])` planes")
        )
        planes .= mod1.(planes, per)
    end

    spec = map(k -> ComradeBase.meshaxes(layout, k), (:Ti, :Fr))
    split = Reactant.Sharding.DimsSharding(layout.mesh, (2, 3), spec)
    stack = PartitionedPlaneStack(
        pts.plan, Reactant.to_rarray(windowstarts(pts, plane); sharding = split),
        map(f -> Reactant.to_rarray(reshape(f, size(plane)[1:3]); sharding = split), pts.frac), batched
    )
    p = VLBISkyModels.@set fwd.plan = stack
    vsplit = Reactant.Sharding.DimsSharding(layout.mesh, (ndims(vis) - 1, ndims(vis)), spec)
    placephases(q) = VLBISkyModels.@set p.phases = Reactant.to_rarray(reshape(q.phases, size(vis)); sharding = vsplit)
    return placephases(fwd), placephases(rev)
end

_replicate(x, _) = x
_replicate(x::Tuple, rep) = map(y -> _replicate(y, rep), x)
_replicate(x::Array, rep) = Reactant.to_rarray(x; sharding = rep)
function _replicate(p::VLBISkyModels.NUFTPlan, rep)
    p = VLBISkyModels.@set p.plan = _replicate(p.plan, rep)
    return VLBISkyModels.@set p.phases = _replicate(p.phases, rep)
end
function _replicate(p::NUFFTSetPts{T, D}, rep) where {T, D}
    perm, base, frac = _replicate((p.perm, p.base, p.frac), rep)
    return NUFFTSetPts{T, D, typeof(p.plan), typeof(perm), typeof(base), typeof(frac)}(p.plan, p.M, perm, base, frac)
end
