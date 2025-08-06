
"""
    ewCovar(X::AbstractMatrix, λ::Real)

Compute the exponentially weighted covariance matrix of the input data `X`.

# Arguments
- `X::AbstractMatrix`: A matrix where each column represents a variable and each row an observation.
- `λ::Real`: The decay factor (0 < λ < 1) controlling the weighting of recent observations.

# Returns
- `covar::Matrix`: The exponentially weighted covariance matrix.

# Description
This function calculates the covariance matrix using exponential weighting, giving more importance to recent observations. It is commonly used in financial applications to estimate time-varying covariance.

"""
function ewCovar(x,λ)
    m , _ = size(x)

    #Calculate the weights
    w = expW(m,λ)

    #Remove the weighted mean from the series and add the weights to the covariance calculation
    xm = sqrt.(w) .* (x .- w' * x)

    #covariance = (sqrt(w) # x)' * (sqrt(w) # x)  where # is elementwise multiplication.
    return xm' * xm
end

"""
    expW(m, λ)

Creates a vector of weights using an exponential decay factor `λ`, where more recent observations receive higher weights.

# Arguments
- `m`: The number of weights to generate (typically the number of observations).
- `λ`: The exponential weighting factor (lambda). Typically, this is a value between 0 and 1, where values closer to 1 give more weight to recent data.

# Returns
- The exponentially weighted result, which applies the exponential weighting scheme to the input `m` using the factor `λ`.

# Example
"""
function expW(m,λ)
    w = Vector{Float64}(undef,m)
    @inbounds for i in 1:m
        w[i] = (1-λ)*λ^(m-i)
    end
    #normalize weights to 1
    w = w ./ sum(w)
    return w
end

"""
    missingCov(x; skipMiss=true, fun=cov)

Compute the covariance matrix of a DataFrame or matrix `x` that may contain missing values.
If missing values are present, either skip rows with any missing values (`skipMiss=true`),
or compute pairwise covariances for each variable pair using only rows where both are present (`skipMiss=false`).
The function used for covariance calculation can be customized with the `fun` argument (default: `cov`).

# Arguments
- x: matrix containing data (may include missing values)
- skipMiss: If true, skip all rows with any missing values; if false, compute pairwise covariances
- fun: Covariance function to use (default: `cov`), use `cor` for correlation instead.

# Returns
- Covariance matrix (Array{Float64,2}) or result of `fun(x)` if no missing values
"""
function missingCov(x; skipMiss=true, fun=cov)
    n,m = size(x)
    nMiss = count.(ismissing, eachcol(x))
    #nothing missing, just calculate it.
    if 0==sum(nMiss)
        return fun(x)
    end

    idxMissing = Set.(findall.(ismissing,eachcol(x)))
    
    if skipMiss
        #Skipping Missing, get all the rows which have values and calculate the covariance
        rows = Set([i for i in 1:n])
        for c in 1:m
            for rm in idxMissing[c]
                delete!(rows,rm)
            end
        end
        rows = sort(collect(rows))
        return fun(x[rows,:])
    else
        #Pairwise, for each cell, calculate the covariance.
        out = Array{Float64,2}(undef,m,m)
        for i in 1:m
            for j in 1:i
                rows = Set([i for i in 1:n]) 
                for c in (i,j)
                    for rm in idxMissing[c]
                        delete!(rows,rm)
                    end
                end
                rows = sort(collect(rows))
                out[i,j] = fun(x[rows,[i,j]])[1,2]
                if i!=j
                    out[j,i] = out[i,j]
                end
            end
        end
        return out
    end
end

"""
    nearPSD(a; epsilon=0.0)

Computes the positive semi-definite (PSD) matrix near the input matrix `a`.  May not be the closest PSD matrix.

# Arguments
- `a`: A square matrix (typically a covariance or correlation matrix) that may not be positive semi-definite.
- `epsilon`: Optional. A small non-negative value added to the diagonal to ensure numerical stability. Default is `0.0`.

# Returns
- A matrix that is close to a positive semi-definite approximation of `a`.

# Notes
This function is useful in financial and statistical applications where covariance or correlation matrices must be positive semi-definite for further analysis or modeling.
"""
function nearPSD(a; epsilon=0.0)
    n = size(a,1)

    invSD = nothing
    out = copy(a)

    #calculate the correlation matrix if we got a covariance
    if count(x->x ≈ 1.0,diag(out)) != n
        invSD = diagm(1 ./ sqrt.(diag(out)))
        out = invSD * out * invSD
    end

    #SVD, update the eigen value and scale
    vals, vecs = eigen(out)
    vals = max.(vals,epsilon)
    T = 1 ./ (vecs .* vecs * vals)
    T = diagm(sqrt.(T))
    l = diagm(sqrt.(vals))
    B = T*vecs*l
    out = B*B'

    #Add back the variance
    if invSD !== nothing 
        invSD = diagm(1 ./ diag(invSD))
        out = invSD * out * invSD
    end
    return out
end


#Helper functions from Notes
function _getAplus(A)
    vals, vecs =eigen(A)
    vals = diagm(max.(vals,0))
    return vecs * vals*vecs'
end

function _getPS(A,W)
    W05 = sqrt.(W)
    iW = inv(W05)
    return (iW * _getAplus(W05*A*W05) * iW)
end

function _getPu(A,W)
    Aret = copy(A)
    for i in 1:size(Aret,1)
        Aret[i,i] = 1.0
    end
    return Aret
end

function wgtNorm(A,W)
    W05 = sqrt.(W)
    W05 = W05 * A * W05
    return sum(W05 .* W05)
end

"""
    highamNearestPSD(pc, W=nothing; epsilon=1e-9, maxIter=100, tol=1e-9)

Computes the nearest positive semi-definite (PSD) matrix to the input matrix `pc` using Higham's algorithm.

# Arguments
- `pc::AbstractMatrix`: The input matrix to be projected to the nearest PSD matrix.
- `W::Union{Nothing, AbstractMatrix}`: Optional weighting matrix. If not provided, no weighting is applied.
- `epsilon::Float64`: Small value added to the diagonal for numerical stability (default: 1e-9).
- `maxIter::Int`: Maximum number of iterations for the algorithm (default: 100).
- `tol::Float64`: Tolerance for convergence (default: 1e-9).

# Returns
- `psd_matrix::AbstractMatrix`: The nearest PSD matrix to `pc`.

# Notes
- This function implements Higham's iterative algorithm for finding the nearest PSD matrix.
- If the input matrix is already PSD, it will be returned unchanged.
- The algorithm may not converge for ill-conditioned matrices or if `maxIter` is too low.

# References
- Higham, N. J. (2002). Computing the nearest correlation matrix—a problem from finance. IMA Journal of Numerical Analysis, 22(3), 329-343.
"""
function highamNearestPSD(pc,W=nothing, epsilon=1e-9,maxIter=100,tol=1e-9)

    n = size(pc,1)
    if W === nothing
        W = diagm(fill(1.0,n))
    end

    deltaS = 0

    invSD = nothing
    
    Yk = copy(pc)

    #calculate the correlation matrix if we got a covariance
    if count(x->x ≈ 1.0,diag(Yk)) != n
        invSD = diagm(1 ./ sqrt.(diag(Yk)))
        Yk = invSD * Yk * invSD
    end

    Yo = copy(Yk)
    
    norml = typemax(Float64)
    i=1

    while i <= maxIter
        # println("$i - $norml")
        Rk = Yk .- deltaS
        #Ps Update
        Xk = _getPS(Rk,W)
        deltaS = Xk - Rk
        #Pu Update
        Yk = _getPu(Xk,W)
        #Get Norm
        norm = wgtNorm(Yk-Yo,W)
        #Smallest Eigenvalue
        minEigVal = min(real.(eigvals(Yk))...)

        # print("Yk: "); display(Yk)
        # print("Xk: "); display(Xk)
        # print("deltaS: "); display(deltaS)

        if abs(norm - norml) < tol && minEigVal > -epsilon
            # Norm converged and matrix is at least PSD
            break
        end
        # println("$norml -> $norm")
        norml = norm
        i += 1
    end
    if i < maxIter 
        println("Higham Converged in $i iterations.")
    else
        println("Higham Convergence failed after $(i-1) iterations")
    end

    #Add back the variance
    if invSD !== nothing 
        invSD = diagm(1 ./ diag(invSD))
        Yk = invSD * Yk * invSD
    end
    return Yk
end

"""
    cholPSD!(root, a; epsilon=-1e-8)

Computes the Cholesky decomposition of a symmetric positive semi-definite matrix `a` and stores the result in `root`. 
This function modifies `root` in-place. If the matrix is not strictly positive definite, a small value `epsilon` 
is used to adjust the diagonal for numerical stability.

# Arguments
- `root`: Pre-allocated matrix to store the resulting lower-triangular Cholesky factor.
- `a`: Symmetric positive semi-definite matrix to decompose.
- `epsilon`: (optional) Small value added to the diagonal to handle near-zero or negative eigenvalues. Default is `-1e-8`.

# Returns
- The modified `root` containing the Cholesky factor.

# Notes
- This function is intended for use with matrices that may be only positive semi-definite.
- The decomposition is performed in-place for efficiency.

# Example
"""
function cholPSD!(root,a, epsilon=-1e-8)
    n = size(a,1)
    #Initialize the root matrix with 0 values
    root .= 0.0

    #loop over columns
    for j in 1:n
        s = 0.0
        #if we are not on the first column, calculate the dot product of the preceeding row values.
        if j>1
            s =  root[j,1:(j-1)]'* root[j,1:(j-1)]
        end
  
        #Diagonal Element
        temp = a[j,j] .- s
        if 0 >= temp >= epsilon
            temp = 0.0
        end
        root[j,j] =  sqrt(temp);

        #Check for the 0 eigan value.  Just set the column to 0 if we have one
        if 0.0 == root[j,j]
            root[j,(j+1):n] .= 0.0
        else
            #update off diagonal rows of the column
            ir = 1.0/root[j,j]
            for i in (j+1):n
                s = root[i,1:(j-1)]' * root[j,1:(j-1)]
                root[i,j] = (a[i,j] - s) * ir 
            end
        end
    end
end