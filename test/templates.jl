using Test
using LinearAlgebra
using Plots
include(joinpath(@__DIR__, "common.jl"))

function test_template(θ::ComradeBase.AbstractModel; npix = 128, fov = 120.0)
    @inferred ComradeBase.intensity_point(θ, (X = 0.0, Y = 0.0))
    @test ComradeBase.intensity_point(θ, (X = 0.0, Y = 0.0)) isa AbstractFloat
    @inferred ComradeBase.radialextent(θ)
    @test ComradeBase.radialextent(θ) isa AbstractFloat
    g = spatialgrid(fov, fov, npix, npix)
    # VLBISkyModels.__extract_tangent(θ)
    @inferred intensitymap(θ, g)
    fluxdensity(θ)
    return ComradeBase.visanalytic(typeof(θ))
end

@testset "GaussianRing" begin
    t = RingTemplate(RadialGaussian(0.1), AzimuthalUniform())
    test_template(t)
    test_template(GaussianRing(0.1))
    test_template(GaussianRing(5.0, 0.1, 0.1, 0.1))
    g = spatialgrid(fovx, fovy, npix, npix)

    @test intensitymap(modify(GaussianRing(0.1 / 5), Stretch(5.0), Shift(0.1, 0.1)), g) ≈
        intensitymap(GaussianRing(5.0, 0.1, 0.1, 0.1), g)

    foo(x) = sum(
        abs2,
        VLBISkyModels.intensitymap_analytic(
            GaussianRing(x[1], x[2], x[3], x[4]),
            g
        )
    )
    testgrad(foo, rand(4))

    ts = MultiDomainParams(0.1, PolySpectral(1.0, 230.0))
    t2 = RingTemplate(RadialGaussian(ts), AzimuthalUniform())
    @test ComradeBase.intensity_point(t, (; X = 0.1, Y = 0.0, Fr = 230.0)) ≈
        ComradeBase.intensity_point(t2, (; X = 0.1, Y = 0.0, Fr = 230.0))
end

@testset "EllipticalGaussianRing" begin
    t = modify(RingTemplate(RadialGaussian(0.1), AzimuthalUniform()), Stretch(0.5, 2.0))
    test_template(t)
    test_template(EllipticalGaussianRing(5.0, 0.1, 0.5, 0.0, 0.1, 0.1))
    g = spatialgrid(fovx, fovy, npix, npix)
    # @test intensitymap(modify(GaussianRing(0.1/5), Stretch(5.0), Shift(0.1, 0.1)), g) ==
    #       intensitymap(GaussianRing(5.0, 0.1, 0.1, 0.1), g)
    foo(x) = sum(
        abs2,
        VLBISkyModels.intensitymap_analytic(
            EllipticalGaussianRing(
                x[1], x[2],
                x[3], x[4],
                x[5], x[6]
            ), g
        )
    )
    # Fixed parameters: the finite-difference steps must keep τ < 1, where sqrt(1 - τ) is real.
    testgrad(foo, [0.6, 0.2, 0.3, 0.4, 0.1, -0.1])
end

@testset "RingTemplate" begin
    gr = RadialGaussian(0.1)
    dr = RadialDblPower(3.0, 5.0)
    jr = RadialJohnsonSU(0.5, 1.0)
    tr = RadialTruncExp(1.0)

    grf = RadialGaussian(MultiDomainParams(0.1, PolySpectral(1.0, 230.0)))
    drf = RadialDblPower(
        MultiDomainParams(3.0, PolySpectral(1.0, 230.0)),
        MultiDomainParams(5.0, PolySpectral(1.0, 230.0))
    )
    jrf = RadialJohnsonSU(
        MultiDomainParams(0.5, PolySpectral(1.0, 230.0)),
        MultiDomainParams(1.0, PolySpectral(1.0, 230.0))
    )
    trf = RadialTruncExp(MultiDomainParams(1.0, PolySpectral(1.0, 230.0)))

    for (r, rf) in zip((gr, dr, tr, jr), (grf, drf, trf, jrf))
        p = (; X = 0.5, Y = 0.0, Fr = 230.0)
        Azu = AzimuthalUniform()
        @test ComradeBase.intensity_point(RingTemplate(r, Azu), p) ≈
            ComradeBase.intensity_point(RingTemplate(rf, Azu), p)

        azc = AzimuthalCosine(0.5, 0.0)
        azcf1 = AzimuthalCosine(
            MultiDomainParams(0.5, PolySpectral(1.0, 230.0)),
            MultiDomainParams(1.0, PolySpectral(1.0, 230.0, -1.0))
        )
        azcf2 = AzimuthalCosine(MultiDomainParams(0.5, PolySpectral(1.0, 230.0)), 0.0)
        @test ComradeBase.intensity_point(RingTemplate(r, azc), p) ≈
            ComradeBase.intensity_point(RingTemplate(rf, azcf1), p)
        @test ComradeBase.intensity_point(RingTemplate(r, azc), p) ≈
            ComradeBase.intensity_point(RingTemplate(rf, azcf2), p)

        @inferred ComradeBase.intensity_point(RingTemplate(rf, azcf1), p)
        @inferred ComradeBase.intensity_point(RingTemplate(rf, azcf2), p)
    end

    rads = (gr, dr, tr, jr)
    g = spatialgrid(fovx, fovy, npix, npix)

    au = AzimuthalUniform()
    ac1 = AzimuthalCosine(0.5, π / 2)
    ac2 = AzimuthalCosine((0.5, 0.1), (0.0, π / 3))
    azs = (au, ac1, ac2)

    for r in rads, a in azs
        test_template(RingTemplate(r, a) + 0.1 * VLBISkyModels.Constant(1.0))
    end

    foo(x) = sum(
        abs2,
        VLBISkyModels.intensitymap_analytic(
            RingTemplate(
                RadialDblPower(
                    x[1],
                    x[2]
                ),
                AzimuthalCosine(
                    x[3],
                    x[4]
                )
            ),
            g
        )
    )
    testgrad(foo, rand(4))

    foo2(x) = sum(
        abs2,
        VLBISkyModels.intensitymap_analytic(
            RingTemplate(
                RadialDblPower(
                    x[1],
                    x[2]
                ),
                AzimuthalCosine(
                    (
                        x[3],
                        x[4],
                    ),
                    (
                        x[5],
                        x[6],
                    )
                )
            ),
            g
        )
    )
    testgrad(foo2, rand(6))
end

@testset "CosineRing" begin
    t = CosineRing(
        0.1, (0.1, 0.2, 0.3), (0.0, 0.25, 1.5), (0.5, 0.1, 0.2),
        (0.0, -0.25, -2.0)
    )
    test_template(t)
    t1 = CosineRing(0.1, (), (), (0.5,), (0.0,))
    test_template(t1)
    t2 = SlashedGaussianRing(0.1, 0.5)
    test_template(SlashedGaussianRing(10.0, 1.0, 0.5, 0.0, 0.0, 0.0))
    test_template(EllipticalSlashedGaussianRing(10.0, 1.0, 0.1, 0.5, 0.5, 0.0, 0.0, 0.0))
    t3 = CosineRing(0.1, (0.1,), (0.0,), (), ())
    test_template(t3)
    tsp = MultiDomainParams(0.1, PolySpectral(1.0, 230.0))
    tsp1 = MultiDomainParams(1.0, PolySpectral(1.0, 230.0, -1.0))

    t4 = CosineRing(tsp, (tsp,), (tsp1,), (), ())
    p = (; X = 1.0, Y = 0.0, Fr = 230.0)
    @test ComradeBase.intensity_point(t3, p) ≈
        ComradeBase.intensity_point(t4, p)

    g = spatialgrid(10.0, 10.0, 64, 64)
    img1 = intensitymap(t1, g)
    img2 = intensitymap(t2, g)
    @test img1 ≈ img2

    tr = CosineRing(
        5.0, 1.0, (0.1, 0.2, 0.3), (0.0, 0.25, 1.5), (0.5, 0.1, 0.2),
        (0.0, -0.25, -2.0), 1.0, 2.0
    )
    plot(tr)
end

@testset "CosineRing With floors" begin
    tr1 = CosineRingwFloor(
        5.0, 1.0, (0.1, 0.2, 0.3), (0.0, 0.25, 1.5), (0.5, 0.1, 0.2),
        (0.0, -0.25, -2.0), 0.0, 1.0, 2.0
    )
    CosineRingwFloor(5.0, 1.0, (), (), (0.5, 0.1, 0.2), (0.0, -0.25, -2.0), 0.0, 1.0, 2.0)
    CosineRingwFloor(5.0, 1.0, (0.1, 0.2, 0.3), (0.0, 0.25, 1.5), (), (), 0.0, 1.0, 2.0)
    test_template(tr1)

    tr2 = CosineRingwGFloor(
        5.0, 1.0, (0.1, 0.2, 0.3), (0.0, 0.25, 1.5), (0.5, 0.1, 0.2),
        (0.0, -0.25, -2.0), 0.0, 1.0, 1.0, 2.0
    )
    test_template(tr2)

    g = spatialgrid(10.0, 10.0, 64, 64)
    img1 = intensitymap(tr1, g)
    img2 = intensitymap(tr2, g)
    @test img1 ≈ img2
end

@testset "TemplateLogSpiral" begin
    θ = VLBISkyModels.LogSpiral(r0, τ, σ, δϕ, ξs, x0, y0)
    test_template(θ)
end

@testset "TemplateConstant" begin
    θ = VLBISkyModels.Constant(1.0)
    @test ComradeBase.intensity_point(θ, (1.0, 1.0)) == 1.0
    test_template(θ)
end

@testset "template flux density covers the radial extent" begin
    for t in (RingTemplate(RadialGaussian(0.1), AzimuthalUniform()), GaussianRing(0.2))
        r = ComradeBase.radialextent(t)
        @test fluxdensity(t) ≈ sum(intensitymap(t, spatialgrid(4r, 4r, 1024, 1024))) rtol = 1.0e-3
    end
end
