# Base API

## Contents

```@contents
Pages = ["base_api.md"]
```

## Index

```@index
Pages = ["base_api.md"]
```

```@meta
CurrentModule = ComradeBase
```

## Model API

```@docs
ComradeBase.fluxdensity
ComradeBase.visibility
ComradeBase.dualmap
ComradeBase.visibilitymap
ComradeBase.visibilitymap!
ComradeBase.intensitymap
ComradeBase.intensitymap!
ComradeBase.allocate_vismap
ComradeBase.allocate_imgmap
ComradeBase.create_imgmap
ComradeBase.create_vismap
ComradeBase.amplitude(::Any, ::Any)
ComradeBase.amplitudemap
ComradeBase.bispectrum
ComradeBase.bispectrummap
ComradeBase.closure_phase
ComradeBase.closure_phasemap
ComradeBase.logclosure_amplitude
ComradeBase.logclosure_amplitudemap
PolarizedTypes.mpol(::ComradeBase.AbstractPolarizedModel, ::Any)
PolarizedTypes.polellipse(::ComradeBase.AbstractPolarizedModel, ::Any)
PolarizedTypes.polarization(::ComradeBase.AbstractPolarizedModel, ::Any)
PolarizedTypes.fracpolarization(::ComradeBase.AbstractPolarizedModel, ::Any)
```

### Model Interface

```@docs
ComradeBase.AbstractModel
ComradeBase.visanalytic
ComradeBase.imanalytic
ComradeBase.ispolarized
ComradeBase.radialextent
ComradeBase.DensityAnalytic
ComradeBase.IsAnalytic
ComradeBase.NotAnalytic
ComradeBase.visibility_point
ComradeBase.visibilitymap_analytic
ComradeBase.visibilitymap_analytic!
ComradeBase.visibilitymap_numeric
ComradeBase.visibilitymap_numeric!
ComradeBase.intensity_point
ComradeBase.intensitymap_analytic
ComradeBase.intensitymap_analytic!
ComradeBase.intensitymap_numeric
ComradeBase.intensitymap_numeric!
ComradeBase.DomainParams
ComradeBase.getparam
ComradeBase.@unpack_params
ComradeBase.build_param
ComradeBase.apply_param
ComradeBase.paramfield
ComradeBase.paramtype
ComradeBase.MultiDomainParams
```

### Image Domain

```@docs
ComradeBase.spatialgrid
ComradeBase.RectiGrid
ComradeBase.gridproduct
ComradeBase.frames
ComradeBase.frameindex
ComradeBase.StructuredDomain
ComradeBase.coords
ComradeBase.coordspans
ComradeBase.spatialdims
ComradeBase.dims
ComradeBase.named_dims
ComradeBase.axisdims
ComradeBase.domainpoints
ComradeBase.fieldofview
ComradeBase.pixelsizes
ComradeBase.phasecenter
ComradeBase.refinespatial
ComradeBase.executor
ComradeBase.Serial
ComradeBase.ThreadsEx
ComradeBase.ReactantEx
ComradeBase.header
ComradeBase.NoHeader
ComradeBase.MinimalHeader
ComradeBase.DualMap
ComradeBase.AbstractDualDomain
```

### Image Types

```@docs
ComradeBase.IntensityMap
ComradeBase.IntensityMap(::AbstractArray, ::AbstractRectiGrid)
ComradeBase.StructuredMap
ComradeBase.StokesMap
ComradeBase.CoherencyMap
ComradeBase.stokesmap
ComradeBase.coherencymap
ComradeBase.coherency
ComradeBase.baseimage
ComradeBase.centroid
ComradeBase.second_moment
ComradeBase.stokes
```

## Sharding

```@docs
ComradeBase.todevice
ComradeBase.ShardLayout
```

## Polarization

```@docs
ComradeBase.AbstractPolarizedModel
PolarizedTypes.StokesParams
PolarizedTypes.ElectricFieldBasis
PolarizedTypes.RPol
PolarizedTypes.LPol
PolarizedTypes.XPol
PolarizedTypes.YPol
PolarizedTypes.PolBasis
PolarizedTypes.CirBasis
PolarizedTypes.LinBasis
PolarizedTypes.CoherencyMatrix
PolarizedTypes.evpa
PolarizedTypes.linearpol
PolarizedTypes.innerprod
PolarizedTypes.basis_components
PolarizedTypes.basis_transform
PolarizedTypes.polarization
PolarizedTypes.fracpolarization
```

## Internal Methods not part of public API

```@docs
ComradeBase._visibilitymap
ComradeBase._visibilitymap!
ComradeBase.create_map
ComradeBase.@threaded
```
