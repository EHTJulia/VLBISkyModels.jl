@testset "image modifiers" begin
    m = Gaussian()
    g = spatialgrid(20.0, 20.0, 128, 128)
    img = intensitymap(m, g)

    mp = PolarizedModel(Gaussian(), Gaussian(), ZeroModel(), Gaussian())

    pimg = intensitymap(mp, g)

    @testset "Rotate invariant" begin
        img2 = rotated(img, pi / 4)
        @test isapprox(img2, img, rtol = 1.0e-2)

        pimg2 = rotated(pimg, π / 4)
        @test isapprox(stokes(pimg2, :U), stokes(pimg, :Q), rtol = 1.0e-2)
        @test isapprox(stokes(pimg2, :Q), stokes(pimg, :U), atol = 1.0e-6)
        @test isapprox(stokes(pimg2, :V), stokes(pimg, :V), rtol = 1.0e-2)
        @test isapprox(stokes(pimg2, :I), img2, rtol = 1.0e-2)
    end

    @testset "Stretched" begin
        g = spatialgrid(20.0, 20.0, 128, 128)
        m2 = stretched(m, 2.0, 1.0)
        imgs = intensitymap(m2, g)
        imgs2 = stretched(img, 2.0, 1.0)
        @test isapprox(imgs2, imgs, rtol = 1.0e-2)

        pm2 = stretched(mp, 2.0, 1.0)
        pimgs = intensitymap(pm2, g)
        pimg2 = stretched(pimg, 2.0, 1.0)
        @test isapprox(pimg2, pimgs, rtol = 1.0e-2)
    end

    @testset "Stretch and rotate" begin
        g = spatialgrid(20.0, 20.0, 128, 128)

        m2 = modify(m, Stretch(2.0, 1.0), Rotate(π / 4))
        imgs = intensitymap(m2, axisdims(img))
        imgs2 = modify(img, Stretch(2.0, 1.0), Rotate(π / 4))
        @test isapprox(imgs2, imgs, rtol = 1.0e-2)

        pm2 = modify(mp, Stretch(2.0, 1.0), Rotate(π / 4))
        pimgs = intensitymap(pm2, g)
        pimg2 = modify(pimg, Stretch(2.0, 1.0), Rotate(π / 4))
        @test isapprox(pimg2, pimgs, rtol = 1.0e-2)
    end

    @testset "convolve" begin
        cimg = VLBISkyModels.convolve(img, Gaussian())
        img2 = modify(img, Stretch(√(2.0)))
        @test isapprox(cimg, img2, rtol = 1.0e-2)

        cpimg = VLBISkyModels.convolve(pimg, Gaussian())
        pimg2 = modify(pimg, Stretch(sqrt(2)))
        @test isapprox(cpimg, pimg2, rtol = 1.0e-2)

        simg = VLBISkyModels.smooth(img, 1.0)
        @test isapprox(simg, cimg, rtol = 1.0e-2)
    end

    @testset "regrid" begin
        g = spatialgrid(10.0, 10.0, 64, 64)
        rimg = regrid(img, g)
        @test size(rimg) == (64, 64)

        rpimg = regrid(pimg, g)
        @test size(rpimg) == (64, 64)

        # Non-spatial dims are matched by name, in any order, and must agree.
        xs = range(-5.0, 5.0; length = 8)
        frs = [230.0e9, 345.0e9]
        gTF = RectiGrid((X = xs, Y = xs, Fr = frs, Ti = [0.0, 1.0]))
        gFT = RectiGrid((X = xs, Y = xs, Ti = [0.0, 1.0], Fr = frs))
        data = zeros(8, 8, 2, 2)
        for k in 1:2, l in 1:2
            data[:, :, k, l] .= 10k + l
        end
        r = regrid(IntensityMap(data, gTF), gFT)
        @test [r[4, 4, i, j] for i in 1:2, j in 1:2] ≈ [10j + i for i in 1:2, j in 1:2]
        @test size(regrid(IntensityMap(data, gTF), RectiGrid((X = range(-5.0, 5.0; length = 16), Y = xs, Fr = frs, Ti = [0.0, 1.0])))) == (16, 8, 2, 2)

        cube = IntensityMap(rand(8, 8, 2), RectiGrid((X = xs, Y = xs, Fr = frs)))
        @test_throws "regrid changes only X and Y" regrid(cube, RectiGrid((X = xs, Y = xs, Ti = [0.0, 1.0])))
        @test_throws "regrid changes only X and Y" regrid(cube, RectiGrid((X = xs, Y = xs, Fr = [86.0e9, 230.0e9])))
        @test_throws "regrid changes only X and Y" regrid(cube, RectiGrid((X = xs, Y = xs)))
    end

    @testset "center image" begin
        img2 = shifted(img, 1.0, 1.0)
        pimg2 = shifted(pimg, 1.0, 1.0)

        img2_c = center_image(img2)
        @test isapprox(img, img2_c, rtol = 1.0e-2)

        pimg2_c = center_image(pimg2)
        @test isapprox(pimg, pimg2_c, rtol = 1.0e-2)

        imgs = [copy(img2) for _ in 1:10]
        cmimg = centroid_mean(imgs)
        @test isapprox(img, cmimg, rtol = 1.0e-2)

        cube = IntensityMap(rand(8, 8, 2), spatialgrid(10.0, 10.0, 8, 8) ⊗ Fr([1.0e11, 2.0e11]))
        @test_throws "center_image centers a single (X, Y) image, got dims (:X, :Y, :Fr)" center_image(cube)
    end
end
