function testpol(m, uv)
    g = spatialgrid(5.0, 5.0, 128, 128)
    img = intensitymap(m, g)
    img2 = zero(img)
    intensitymap!(img2, m)

    @test all(==(1), img .≈ img2)

    @inferred visibilitymap(m, uv)

    v = visibilitymap(m, uv)

    Plots.plot(m)
    Plots.plot(img)
    polimage(img)
    polimage(img; plot_total = false)
    Plots.closeall()
    return v
end

@testset "Polarized Analytic" begin
    m = PolarizedModel(Gaussian(), 0.1 * Gaussian(), 0.1 * Gaussian(), 0.1 * Gaussian())
    g = spatialgrid(10.0, 10.0, 512, 512)
    s = map(length, dims(g))
    tsp = MultiDomainParams(0.1, PolySpectral(1.0, 230.0))
    mf = PolarizedModel(Gaussian(), tsp * Gaussian(), 0.1 * Gaussian(), 0.1 * Gaussian())
    @test ComradeBase.intensity_point(mf, (; X = 0.1, Y = 0.0, Fr = 230.0)) ≈
        ComradeBase.intensity_point(m, (; X = 0.1, Y = 0.0, Fr = 230.0))

    @test ComradeBase.visibility_point(mf, (; U = 0.1, V = 0.0, Fr = 230.0)) ≈
        ComradeBase.visibility_point(m, (; U = 0.1, V = 0.0, Fr = 230.0))

    u = fftshift(fftfreq(length(g.X), 1 / step(g.X)))
    uv = RectiGrid((U(u), V(-u)))
    uvus = StructuredDomain((U = randn(32), V = randn(32)))
    foo(x) = sum(
        norm,
        VLBISkyModels.visibilitymap_analytic(
            PolarizedModel(
                Gaussian(),
                x[1] * Gaussian(),
                x[2] * Gaussian(),
                x[3] * Gaussian()
            ),
            uvus
        )
    )
    x = rand(3)
    foo(x)
    testgrad(foo, x)

    testpol(m, uv)
end

@testset "Polarized Semi Analytic" begin
    m = PolarizedModel(
        ExtendedRing(8.0), 0.1 * Gaussian(), 0.1 * Gaussian(),
        0.1 * Gaussian()
    )
    g = spatialgrid(10.0, 10.0, 512, 512)
    s = map(length, dims(g))

    u = fftshift(fftfreq(length(g.X), 1 / step(g.X)))
    uv = StructuredDomain((U = u, V = -u))

    gff = FourierDualDomain(g, uv, FFTAlg())
    gnf = FourierDualDomain(g, uv, NFFTAlg())
    gdf = FourierDualDomain(g, uv, DFTAlg())

    vff = testpol(m, gff)
    vnf = testpol(m, gnf)
    vdf = testpol(m, gdf)

    @test isapprox(vff, vnf, atol = 1.0e-6)
    @test isapprox(vff, vdf, atol = 1.0e-6)
    @test isapprox(vnf, vdf, atol = 1.0e-6)
end

@testset "Polarized Modified" begin
    g = spatialgrid(5.0, 5.0, 128, 128)
    u = fftshift(fftfreq(length(g.X), 1 / step(g.X)))
    uv = StructuredDomain((U = u, V = -u))

    s = map(length, dims(g))
    m0 = PolarizedModel(
        ExtendedRing(2.0), 0.1 * Gaussian(), 0.1 * Gaussian(),
        0.1 * Gaussian()
    )
    m = shifted(m0, 0.1, 0.1)
    gnf = FourierDualDomain(g, uv, NFFTAlg())

    testpol(m, gnf)

    m = rotated(m0, 0.1)
    testpol(m, gnf)

    m = renormed(m0, 0.1)
    testpol(m, gnf)

    m = stretched(m0, 0.1, 0.4)
    testpol(m, gnf)
end

@testset "Polarized Combinators" begin
    m1 = PolarizedModel(Gaussian(), 0.1 * Gaussian(), 0.1 * Gaussian(), 0.1 * Gaussian())
    m2 = PolarizedModel(Disk(), shifted(Disk(), 0.1, 1.0), ZeroModel(), ZeroModel())
    g = spatialgrid(5.0, 5.0, 128, 128)
    u = fftshift(fftfreq(length(g.X), 1 / step(g.X)))
    uv = StructuredDomain((U = u, V = -u))

    testpol(convolved(m1, m2), uv)

    testpol(convolved(m1, Gaussian()), uv)
    testpol(convolved(stretched(m1, 0.5, 0.5), Gaussian()), uv)

    @test fluxdensity(Gaussian() + m1) ≈ StokesParams(2.0, 0.1, 0.1, 0.1)
    @test fluxdensity(m1 + 2 * Gaussian()) ≈ StokesParams(3.0, 0.1, 0.1, 0.1)
end

@testset "Polarized NonAnalytic" begin
    m = PolarizedModel(Gaussian(), 0.1 * Gaussian(), 0.1 * Gaussian(), 0.1 * Gaussian())
    mna = VLBISkyModels.NonAnalyticTest(m)
    g = spatialgrid(10.0, 10.0, 128, 128)
    guv = VLBISkyModels.uvgrid(g)
    v = visibilitymap(mna, guv)
    van = visibilitymap(m, guv)
    @test isapprox(maximum(norm, v .- van), 0.0, atol = 1.0e-5)
end

@testset "Polarized All Mod" begin
    m1 = PolarizedModel(Gaussian(), 0.1 * Gaussian(), 0.1 * Gaussian(), 0.1 * Gaussian())
    m2 = PolarizedModel(
        ExtendedRing(8.0), shifted(Disk(), 0.1, 1.0), ZeroModel(),
        ZeroModel()
    )
    m = convolved(convolved(m1, Gaussian()), m2) + convolved(Gaussian(), m1)
    g = spatialgrid(5.0, 5.0, 128, 128)
    s = map(length, dims(g))
    u = fftshift(fftfreq(length(g.X), 1 / step(g.X))) ./ 40
    uv = StructuredDomain((U = u, V = -u))
    gnf = FourierDualDomain(g, uv, NFFTAlg())

    testpol(m, gnf)
end

@testset "Rotation" begin
    m = PolarizedModel(Gaussian(), Gaussian(), ZeroModel(), 0.1 * Gaussian())
    g = spatialgrid(5.0, 5.0, 128, 128)
    img1 = intensitymap(m, g)
    @test size(VLBISkyModels.padimage(img1, FFTAlg(; padfac = 2))) == 2 .* size(img1)
    @test all(==(1), stokes(img1, :Q) .≈ stokes(img1, :I))
    @test all(==(1), stokes(img1, :U) .≈ 0.0 * stokes(img1, :I))
    @test all(==(1), stokes(img1, :V) .≈ 0.1 * stokes(img1, :I))

    # Now we rotate into perfect U
    img2 = intensitymap(rotated(m, π / 4), g)
    @test all(==(1), stokes(img2, :U) .≈ stokes(img1, :I))
    @test all(==(1), isapprox.(stokes(img2, :Q), 0.0, atol = 1.0e-16))
    @test all(==(1), stokes(img1, :V) .≈ stokes(img2, :V))

    # Now we rotate into perfectly -Q
    img3 = intensitymap(rotated(m, π / 2), g)
    @test all(==(1), stokes(img3, :Q) .≈ -stokes(img3, :I))
    @test all(==(1), isapprox.(stokes(img3, :U), 0.0, atol = 1.0e-16))
    @test all(==(1), stokes(img1, :V) .≈ stokes(img3, :V))

    # Now we rotate into perfectly -U
    img4 = intensitymap(rotated(m, 3π / 4), g)
    @test all(==(1), stokes(img4, :U) .≈ -stokes(img4, :I))
    @test all(==(1), isapprox.(stokes(img4, :Q), 0.0, atol = 1.0e-16))
    @test all(==(1), stokes(img1, :V) .≈ stokes(img4, :V))

    # Now make sure it is π periodic
    img5 = intensitymap(rotated(m, -π / 4), g)
    @test img4 ≈ img5
end

@testset "ContinuousImage" begin
    m = PolarizedModel(Gaussian(), Gaussian(), ZeroModel(), 0.1 * Gaussian())
    g = spatialgrid(10.0, 10.0, 24, 24)
    img = intensitymap(m, g)
    cimg = ContinuousImage(img, BicubicPulse(0.0))
    @test ComradeBase.ispolarized(typeof(cimg)) === ComradeBase.IsPolarized()
    @test ComradeBase.ispolarized(typeof(stokes(cimg, :I))) === ComradeBase.NotPolarized()

    img0 = intensitymap(cimg, g)

    rimg1 = intensitymap(rotated(cimg, π / 4), g)
    @test all(==(1), stokes(rimg1, :U) .≈ stokes(rimg1, :I))
    @test all(==(1), isapprox.(stokes(rimg1, :Q), 0.0, atol = 1.0e-16))
    @test all(==(1), stokes(rimg1, :V) .≈ 0.1 * stokes(rimg1, :I))

    u, v = randn(32) / 5, randn(32) / 5
    uv = StructuredDomain((U = u, V = v))
    gnf = FourierDualDomain(g, uv, NFFTAlg())
    gdf = FourierDualDomain(g, uv, DFTAlg())
    gff = FourierDualDomain(g, uv, FFTAlg())
    mimg = ContinuousImage(img, BSplinePulse{3}())
    vnf = visibilitymap(mimg, gnf)
    vdf = visibilitymap(mimg, gdf)
    vff = visibilitymap(mimg, gff)

    @test isapprox(maximum(norm, vnf .- vdf), 0.0, atol = 1.0e-6)
    @test isapprox(maximum(norm, vff .- vdf), 0.0, atol = 1.0e-3)
end

@testset "PoincareSphere2Map" begin
    m = PolarizedModel(Gaussian(), Gaussian(), ZeroModel(), 0.1 * Gaussian())
    g = spatialgrid(5.0, 5, 24, 24)

    img = intensitymap(m, g)

    sI = baseimage(stokes(img, :I))
    sQ = baseimage(stokes(img, :Q))
    sU = baseimage(stokes(img, :U))
    sV = baseimage(stokes(img, :V))

    p = sqrt.(sQ^2 + sU^2 + sV^2)
    Χ = (sQ ./ p, sU ./ p, sV ./ p)

    pimg = PoincareSphere2Map(sI, p ./ sI, Χ, g)
    cimg = ContinuousImage(pimg, BSplinePulse{3}())
    gfour = FourierDualDomain(
        g, StructuredDomain((U = randn(32) / 5, V = randn(32) / 5)),
        NFFTAlg()
    )
    visibilitymap(cimg, gfour)
    @test (baseimage(stokes(pimg, :I))) ≈ sI
    @test (baseimage(stokes(pimg, :Q))) ≈ sQ
    @test (baseimage(stokes(pimg, :U))) ≈ sU
    @test (baseimage(stokes(pimg, :V))) ≈ sV
end

@testset "PolExp2Map" begin
    m = PolarizedModel(Gaussian(), Gaussian(), ZeroModel(), 0.1 * Gaussian())
    g = spatialgrid(5.0, 5, 24, 24)

    img = intensitymap(m, g)
    pimg = PolExp2Map(randn(24, 24), randn(24, 24), randn(24, 24), randn(24, 24), g)
    @test pimg isa StokesMap
    @test mapreduce(*, baseimage(pimg)) do x
        v = (x.I^2 >= x.Q^2 + x.U^2 + x.V^2)
        return v
    end
end

@testset "polarized ContinuousImage is type stable and zero copy" begin
    g = spatialgrid(10.0, 10.0, 16, 16)
    img = IntensityMap(FieldDimArray{StokesParams}(rand(16, 16, 4)), g)
    cimg = @inferred ContinuousImage(img, BSplinePulse{3}())
    @test ComradeBase.ispolarized(typeof(cimg)) === ComradeBase.IsPolarized()
    pmap = @inferred VLBISkyModels.make_map(cimg)
    @test pmap isa StokesMap
    @test baseimage(pmap) === baseimage(img)
    @test @inferred(ComradeBase.intensity_point(cimg, (; X = 0.1, Y = 0.2))) isa StokesParams
    @test @inferred(intensitymap(cimg, g)) isa StokesMap
    guv = StructuredDomain((U = randn(20) ./ 5, V = randn(20) ./ 5))
    gf = FourierDualDomain(g, guv, NFFTAlg())
    vis = @inferred visibilitymap(cimg, gf)
    @test vis isa StokesMap
    for s in (:I, :Q, :U, :V)
        @test baseimage(stokes(vis, s)) ≈ baseimage(visibilitymap(ContinuousImage(stokes(img, s), BSplinePulse{3}()), gf))
    end
end

@testset "an unpolarized model adds to Stokes I" begin
    g = spatialgrid(10.0, 10.0, 32, 32)
    guv = StructuredDomain((; U = randn(50) ./ 5, V = randn(50) ./ 5))
    gf = FourierDualDomain(g, guv, NFFTAlg())
    unpol = 0.5 * shifted(Gaussian(), 1.0, 0.0)

    pm = PolarizedModel(Gaussian(), 0.1 * Gaussian(), 0.05 * Gaussian(), ZeroModel())
    v = visibilitymap(pm + unpol, guv)
    @test v isa StokesMap
    @test baseimage(stokes(v, :I)) ≈ baseimage(visibilitymap(Gaussian() + unpol, guv))
    @test baseimage(stokes(v, :Q)) ≈ baseimage(visibilitymap(0.1 * Gaussian(), guv))
    img = intensitymap(pm + unpol, g)
    @test baseimage(stokes(img, :I)) ≈ baseimage(intensitymap(Gaussian() + unpol, g))

    pimg = IntensityMap(FieldDimArray{StokesParams}(rand(32, 32, 4)), g)
    vn = visibilitymap(ContinuousImage(pimg, BSplinePulse{3}()) + unpol, gf)
    vI = visibilitymap(ContinuousImage(stokes(pimg, :I), BSplinePulse{3}()), gf)
    @test baseimage(stokes(vn, :I)) ≈ baseimage(vI) .+ baseimage(visibilitymap(unpol, guv))
    @test baseimage(stokes(vn, :U)) ≈ baseimage(visibilitymap(ContinuousImage(stokes(pimg, :U), BSplinePulse{3}()), gf))
end

@testset "StructArray Stokes parameters" begin
    g = spatialgrid(10.0, 10.0, 16, 16)
    P = rand(16, 16, 4)
    sa = StructArray{StokesParams{Float64}}((P[:, :, 1], P[:, :, 2], P[:, :, 3], P[:, :, 4]))
    csa = ContinuousImage(IntensityMap(sa, g), BSplinePulse{3}())
    cfd = ContinuousImage(IntensityMap(FieldDimArray{StokesParams}(P), g), BSplinePulse{3}())
    @test baseimage(VLBISkyModels.make_map(csa)) === sa
    @test intensitymap(csa, g) ≈ intensitymap(cfd, g)
    gf = FourierDualDomain(g, StructuredDomain((U = randn(20) ./ 5, V = randn(20) ./ 5)), NFFTAlg())
    @test visibilitymap(csa, gf) ≈ visibilitymap(cfd, gf)
end

@testset "in-place Stokes writes need component views" begin
    g = spatialgrid(10.0, 10.0, 8, 8)
    img = IntensityMap(fill(zero(StokesParams{Float64}), 8, 8), g)
    m = PolarizedModel(Gaussian(), ZeroModel(), ZeroModel(), ZeroModel())
    @test_throws "needs FieldDimArray or StructArray data" intensitymap!(img, m)
end

@testset "numeric FFT of a polarized model" begin
    g = spatialgrid(10.0, 10.0, 32, 32)
    guv = VLBISkyModels.uvgrid(g)
    mI, mU = stretched(Gaussian(), 2.0, 1.0), 0.2 * Gaussian()
    pm = PolarizedModel(mI, ZeroModel(), mU, ZeroModel())
    v = VLBISkyModels.visibilitymap_numeric(pm, guv)
    @test v isa StokesMap
    @test baseimage(stokes(v, :I)) ≈ baseimage(VLBISkyModels.visibilitymap_numeric(mI, guv))
    @test baseimage(stokes(v, :U)) ≈ baseimage(VLBISkyModels.visibilitymap_numeric(mU, guv))
    @test all(iszero, baseimage(stokes(v, :Q)))
    img = VLBISkyModels.intensitymap_numeric(pm, g)
    @test img isa StokesMap
    @test baseimage(stokes(img, :I)) ≈ baseimage(VLBISkyModels.intensitymap_numeric(mI, g))
    @test baseimage(stokes(img, :U)) ≈ baseimage(VLBISkyModels.intensitymap_numeric(mU, g))
end

@testset "polarized transforms equal per-component transforms" begin
    pulse = BSplinePulse{3}()
    gs = spatialgrid(10.0, 10.0, 8, 8)
    fr = Fr([230.0e9, 345.0e9])
    U, V = randn(12) ./ 20, randn(12) ./ 20
    cases = (
        ("one plane", gs, StructuredDomain((; U, V)), rand(8, 8, 4)),
        ("Fr planes", gs ⊗ fr, StructuredDomain((; U, V, Fr = repeat([230.0e9, 345.0e9], 6))), rand(8, 8, 2, 4)),
    )
    algs = (DFTAlg(), NFFTAlg(), FINUFFTAlg(), NonuniformFFTsAlg())
    for (lbl, g, dom, P) in cases, alg in algs
        @testset "$lbl, $(nameof(typeof(alg)))" begin
            gf = FourierDualDomain(g, dom, alg)
            img = IntensityMap(FieldDimArray{StokesParams}(P), g)
            vis = visibilitymap(ContinuousImage(img, pulse), gf)
            for s in (:I, :Q, :U, :V)
                @test baseimage(stokes(vis, s)) ≈ baseimage(visibilitymap(ContinuousImage(stokes(img, s), pulse), gf))
            end
            comps = ntuple(k -> selectdim(P, ndims(P), k), 4)
            sa = IntensityMap(StructArray{StokesParams{Float64}}(comps), g)
            @test visibilitymap(ContinuousImage(sa, pulse), gf) ≈ vis
            @inferred visibilitymap(ContinuousImage(img, pulse), gf)
        end
    end

    P0 = cases[2][4]
    for alg in (DFTAlg(), FINUFFTAlg())
        gd = FourierDualDomain(gs ⊗ fr, cases[2][3], alg)
        loss(P) = sum(abs2, parent(baseimage(visibilitymap(ContinuousImage(IntensityMap(FieldDimArray{StokesParams}(P), gs ⊗ fr), pulse), gd))))
        dP = Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), Const(loss), P0)[1]
        @test dP ≈ grad(central_fdm(5, 1), loss, P0)[1] rtol = 1.0e-6
    end
end
