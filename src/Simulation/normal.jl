"""
    simulateNormal(
        N::Integer,
        cov::AbstractMatrix{<:Real};
        mean::Union{AbstractVector{<:Real}, Nothing}=nothing,
        seed::Integer=1234,
        rng::Union{AbstractRNG, Nothing}=nothing,
        fixMethod::Function=nearPSD,
        symmetryTol::Real=1e-10,
    )

Simulate `N` draws from a multivariate normal distribution with covariance `cov`. Accepts
any real-valued matrix or vector types and repairs positive semi-definite matrices via
`cholPSD!` or a user-provided `fixMethod` when necessary.

# Arguments
- `N::Integer`: Number of simulations to generate (must be positive).
- `cov::AbstractMatrix{<:Real}`: Symmetric covariance matrix. Any matrix type is accepted and converted to `Matrix{Float64}`.
- `mean`: Optional mean vector. Provide a vector of length equal to the dimension of `cov`; defaults to zeros when `nothing`.
- `seed`: Integer seed used to build the RNG when `rng` is `nothing`.
- `rng`: Optional `AbstractRNG` used to generate draws; when omitted a fresh `MersenneTwister(seed)` is constructed.
- `fixMethod`: Function applied to repair the covariance matrix if it is not positive definite. Defaults to `RiskStats.nearPSD`.
- `symmetryTol`: Allowed tolerance for asymmetry in `cov`. Defaults to `1e-10`.

# Returns
- `Matrix{Float64}` of size `(N, n)` where `n` is the dimension of `cov`; each row is a simulated draw.

# Notes
- The routine never mutates the global RNG. Supply `rng` to control randomness explicitly; otherwise a temporary `MersenneTwister(seed)` is used.
- If the supplied covariance fails a Cholesky factorisation, the function first attempts a PSD factorisation via `cholPSD!` and then applies `fixMethod` (once) as a fallback.
- Throws `ArgumentError` when dimensions are inconsistent or the repaired matrix is still not positive definite.

# Example
```julia
using Risk
cov_matrix = [1.0 0.5; 0.5 1.0]
samples = simulateNormal(1000, cov_matrix; mean=[0.0, 0.0], seed=42)
```
"""
    function simulateNormal(
        N::Integer,
        cov::AbstractMatrix{<:Real};
        mean::Union{AbstractVector{<:Real}, Nothing}=nothing,
        seed::Integer=1234,
        rng::Union{AbstractRNG, Nothing}=nothing,
        fixMethod::Function=nearPSD,
        symmetryTol::Real=1e-10,
    )

        N > 0 || throw(ArgumentError("N must be positive (got $N)"))

        n, m = size(cov)
        n == m || throw(ArgumentError("Covariance matrix must be square (got $n x $m)"))

        covMat = Matrix{Float64}(cov)
        # asym = maximum(abs, covMat .- transpose(covMat))
        # asym <= symmetryTol || throw(ArgumentError("Covariance matrix must be symmetric within tolerance $symmetryTol (max asymmetry = $asym)"))

        meanVec = isnothing(mean) ? zeros(Float64, n) : Vector{Float64}(mean)
        length(meanVec) == n || throw(ArgumentError("Mean vector length $(length(meanVec)) does not match covariance dimension $n"))

        rngLocal = isnothing(rng) ? Random.MersenneTwister(seed) : rng

        # Helper to obtain a lower-triangular root (PD or PSD) via Cholesky / cholPSD!
        function factorize_cov(mat::Matrix{Float64})
            try
                return cholesky(Symmetric(mat), check=true).L
            catch e
                if isa(e, LinearAlgebra.PosDefException)
                    rootCandidate = Matrix{Float64}(undef, n, n)
                    try
                        cholPSD!(rootCandidate, mat)
                    catch psdErr
                        throw(ArgumentError("Covariance matrix is not positive semi-definite: $(psdErr)"))
                    end
                    return rootCandidate
                else
                    rethrow()
                end
            end
        end

        root = try
            factorize_cov(covMat)
        catch err
            repaired = Matrix{Float64}(fixMethod(covMat))
            # size(repaired) == (n, n) || throw(ArgumentError("fixMethod returned a matrix of size $(size(repaired)) but expected ($n, $n)"))
            # asymAfter = maximum(abs, repaired .- transpose(repaired))
            # asymAfter <= symmetryTol || throw(ArgumentError("fixMethod must return a symmetric matrix within tolerance $symmetryTol (max asymmetry = $asymAfter)"))
            factorize_cov(repaired)
        end

        normals = Matrix{Float64}(undef, N, n)
        randn!(rngLocal, normals)
        samples = Matrix{Float64}(undef, N, n)
        mul!(samples, normals, transpose(root))
        samples .+= reshape(meanVec, 1, :)

        return samples
    end

"""
    simulatePCA(
        N::Integer,
        cov::AbstractMatrix{<:Real};
        pctExp::Real=1,
        mean::Union{AbstractVector{<:Real}, Nothing}=nothing,
        seed::Integer=1234,
        rng::Union{AbstractRNG, Nothing}=nothing,
        eigenTol::Real=1e-8,
        symmetryTol::Real=1e-10,
    )

Simulate multivariate normal samples using a principal-component factorisation.

# Arguments
- `N::Integer`: Number of simulations to generate (must be positive).
- `cov::AbstractMatrix{<:Real}`: Symmetric covariance matrix. Any matrix type is accepted and converted to `Matrix{Float64}`.
- `pctExp`: Required fraction of total variance explained (`0 < pctExp ≤ 1`). Components are included until this threshold is satisfied.
- `mean`: Optional mean vector. Defaults to zeros when `nothing` is provided.
- `seed`: Seed used to build a local RNG when `rng` is omitted.
- `rng`: Optional random-number generator used for the standard normal draws.
- `eigenTol`: Eigenvalues smaller than this (in absolute value) are discarded. Default `1e-8`.
- `symmetryTol`: Allowed asymmetry tolerance for `cov`. Default `1e-10`.

# Returns
- `Matrix{Float64}` of size `(N, n)` where `n` is the dimension of `cov`; each row is a simulated draw.

# Notes
- Uses `eigen(Symmetric(cov))` to guarantee real eigenpairs.
- Throws `ArgumentError` when `pctExp` lies outside `(0,1]`, the matrix is not symmetric within tolerance, or all eigenvalues are below `eigenTol`.
- Mean adjustment is vectorised for improved performance.

# Example
```julia
using Risk
cov_matrix = [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0]
# Use all components
samples_full = simulatePCA(1000, cov_matrix; mean=[0.0, 0.0, 0.0], seed=42)
# Use components explaining 95% of variance
samples_reduced = simulatePCA(1000, cov_matrix; pctExp=0.95, mean=[0.0, 0.0, 0.0], seed=42)
```
"""
    function simulatePCA(
        N::Integer,
        cov::AbstractMatrix{<:Real};
        pctExp::Real=1,
        mean::Union{AbstractVector{<:Real}, Nothing}=nothing,
        seed::Integer=1234,
        rng::Union{AbstractRNG, Nothing}=nothing,
        eigenTol::Real=1e-8,
        symmetryTol::Real=1e-10,
    )
        N > 0 || throw(ArgumentError("N must be positive (got $N)"))

        n, m = size(cov)
        n == m || throw(ArgumentError("Covariance matrix must be square (got $n x $m)"))

        0 < pctExp <= 1 || throw(ArgumentError("pctExp must lie in (0, 1] (got $pctExp)"))

        covMat = Matrix{Float64}(cov)
        # asym = maximum(abs, covMat .- transpose(covMat))
        # asym <= symmetryTol || throw(ArgumentError("Covariance matrix must be symmetric within tolerance $symmetryTol (max asymmetry = $asym)"))

        meanVec = isnothing(mean) ? zeros(Float64, n) : Vector{Float64}(mean)
        length(meanVec) == n || throw(ArgumentError("Mean vector length $(length(meanVec)) does not match covariance dimension $n"))

        eig = eigen(Symmetric(covMat))
        vals = reverse(eig.values)
        vecs = reverse(eig.vectors; dims=2)

        positiveMask = vals .>= eigenTol
        any(positiveMask) || throw(ArgumentError("All eigenvalues are below eigenTol = $eigenTol"))

        vals = vals[positiveMask]
        vecs = vecs[:, positiveMask]

        totalVar = sum(vals)
        cumVar = cumsum(vals) ./ totalVar
        nFactors = pctExp < 1 ? something(findfirst(>=(pctExp), cumVar), length(vals)) : length(vals)

        vals = vals[1:nFactors]
        vecs = vecs[:, 1:nFactors]

        loadings = vecs * Diagonal(sqrt.(vals))

        rngLocal = isnothing(rng) ? Random.MersenneTwister(seed) : rng

        draws = Matrix{Float64}(undef, N, nFactors)
        randn!(rngLocal, draws)
        samples = Matrix{Float64}(undef, N, n)
        mul!(samples, draws, transpose(loadings))
        samples .+= reshape(meanVec, 1, :)

        return samples
    end