export kaczmarz
export Kaczmarz


mutable struct Kaczmarz{matT,R,U,RN, ST <: AbstractSolverState} <: AbstractRowActionSolver
  A::matT
  L2::R
  reg::Vector{RN}
  denom::Vector{U}
  rowindex::Vector{Int64}
  rowIndexCycle::Vector{Int64}
  randomized::Bool
  subMatrixSize::Int64
  probabilities::Vector{U}
  shuffleRows::Bool
  seed::Int64
  normalizeReg::AbstractRegularizationNormalization
  iterations::Int64
  state::ST
end

mutable struct KaczmarzState{T, vecT <: AbstractArray{T}} <: AbstractSolverState{Kaczmarz}
  u::vecT
  x::vecT
  vl::vecT
  εw::T
  τl::T
  αl::T
  iteration::Int64
  usedIndices::Vector{Int64}
end

mutable struct GreedyKaczmarzState{T, vecT <: AbstractArray{T}, matAHA <: AbstractMatrix{T}, U, vecU <: AbstractArray{U}, vecI <: AbstractArray{Int64}} <: AbstractSolverState{Kaczmarz}
  u::vecT
  x::vecT
  vl::vecT
  εw::T
  τl::T
  αl::T
  iteration::Int64
  usedIndices::Vector{Int64}
  U_k::vecI
  theta::Union{Nothing,Float64}
  e_k::U
  norms::vecU
  norm_size::Int64
  Fnorm::T
  r::vecT
  B::matAHA
  diff_vec_sq::vecU
  diff_numb::U
  diff_denom::U
  r_probs::vecU
end

"""
    KaczmarzState(x, M)

creates the state of a `Kaczmarz` solver with vectors like `x` (its array type, eltype and length) for an operator with
`M` rows.
"""
function KaczmarzState(x::AbstractVector{T}, M::Integer) where T
  u = fill!(similar(x, M), zero(T))
  return KaczmarzState(u, fill!(similar(x), zero(T)), similar(u), zero(T), zero(T), zero(T), 0, Int64[])
end

"""
    GreedyKaczmarzState(x, A, λ; theta = nothing)

creates the state of a greedy randomized `Kaczmarz` solver with vectors like `x` (its array type, eltype and length)
for the operator `A` and the (normalized) L2 parameter `λ`.
"""
function GreedyKaczmarzState(x::AbstractVector{T}, A, λ::Real; theta::Union{Nothing, Float64} = nothing) where T
  rT = real(T)
  M = size(A, 1)
  _, denom, _, norms = initgreedykaczmarz(A, λ)
  B = (A * adjoint(A)) + (λ * I) # Potentially do this lazily/matrix free?
  for k in 1:M
    B[:, k] = (B[:, k]) * denom[k]
  end
  Fnorm = T(1.0 / ((norm(A, 2)^2) + λ))
  u = fill!(similar(x, M), zero(T))
  return GreedyKaczmarzState(u, fill!(similar(x), zero(T)), similar(u), zero(T), zero(T), zero(T), 0, Int64[], zeros(Int64, M),
    theta, zero(rT), norms, M, Fnorm, similar(u), B, zeros(rT, M), zero(rT), zero(rT), zeros(rT, M))
end

function Adapt.adapt_structure(to, solver::Kaczmarz)
  # adapt each term, not the vector itself, which would become an array of terms on the target; as in the
  # constructor, an empty list keeps the eltype AbstractRegularization
  reg = identity.(AbstractRegularization[Adapt.adapt(to, r) for r in solver.reg])
  # the denominators, row schedules and probabilities are indexed on the host, so they are copied, not adapted
  return Kaczmarz(Adapt.adapt(to, solver.A), Adapt.adapt(to, solver.L2), reg, copy(solver.denom), copy(solver.rowindex),
    copy(solver.rowIndexCycle), solver.randomized, solver.subMatrixSize, copy(solver.probabilities), solver.shuffleRows,
    solver.seed, solver.normalizeReg, solver.iterations, Adapt.adapt(to, solver.state))
end
Adapt.adapt_structure(to, state::KaczmarzState) = KaczmarzState(Adapt.adapt(to, state.u), Adapt.adapt(to, state.x), Adapt.adapt(to, state.vl),
  state.εw, state.τl, state.αl, state.iteration, copy(state.usedIndices))
Adapt.adapt_structure(to, state::GreedyKaczmarzState) = GreedyKaczmarzState(Adapt.adapt(to, state.u), Adapt.adapt(to, state.x), Adapt.adapt(to, state.vl),
  state.εw, state.τl, state.αl, state.iteration, copy(state.usedIndices), copy(state.U_k), state.theta, state.e_k, Adapt.adapt(to, state.norms),
  state.norm_size, state.Fnorm, Adapt.adapt(to, state.r), Adapt.adapt(to, state.B), Adapt.adapt(to, state.diff_vec_sq), state.diff_numb,
  state.diff_denom, Adapt.adapt(to, state.r_probs))

"""
    Kaczmarz(A; reg = L2Regularization(0), normalizeReg = NoNormalization(), randomized=false, subMatrixFraction=0.15, shuffleRows=false, seed=1234, iterations=10, greedy_randomized=false, theta=Nothing)
    Kaczmarz(state, A; reg, normalizeReg, randomized, subMatrixFraction, shuffleRows, seed, iterations)

Creates a Kaczmarz object for the forward operator `A`. The first form creates the state, a [`KaczmarzState`](@ref) or
with `greedy_randomized = true` a [`GreedyKaczmarzState`](@ref), with vectors in the storage of `A` (see
[`solverprototype`](@ref)), and calls the second, which takes a given state, e.g. of another type
`<: AbstractSolverState{Kaczmarz}`. The type of the state is fixed: data `b` for `solve!` must fit its vectors; to move
the solver to another array type, use `Adapt.adapt`.

# Required Arguments
  * `A`                                                 - forward operator

# Optional Keyword Arguments
  * `reg::AbstractParameterizedRegularization`          - regularization term
  * `normalizeReg::AbstractRegularizationNormalization` - regularization normalization scheme; options are `NoNormalization()`, `MeasurementBasedNormalization()`, `SystemMatrixBasedNormalization()`
  * `randomized::Bool`                                    - randomize Kacmarz algorithm
  * `subMatrixFraction::Real`                             - fraction of rows used in randomized Kaczmarz algorithm
  * `shuffleRows::Bool`                                   - randomize Kacmarz algorithm
  * `seed::Int`                                           - seed for randomized algorithm
  * `iterations::Int`                                     - number of iterations
  * `greedy_randomized::Bool`                             - use greedy randomized kaczmarz
  * `theta::Float64`                                      - set relaxation parameter theta

# Moving a solver to another array backend

    Adapt.adapt(target, solver::Kaczmarz)

adapts the operator, the regularization terms and the state of the solver to `target` (e.g. `CuArray`), also after some
iterations. The row denominators, row schedules and probabilities stay on the host. The operator must support Adapt.jl.
Greedy Kaczmarz (`greedy_randomized=true`) only runs on the CPU: its state can be adapted, but iterating it with GPU arrays is not supported.

See also [`createLinearSolver`](@ref), [`solve!`](@ref).
"""
function Kaczmarz(A; reg = L2Regularization(zero(real(eltype(A)))), normalizeReg::AbstractRegularizationNormalization = NoNormalization(),
                  greedy_randomized::Bool = false, theta::Union{Nothing,Float64} = nothing, kwargs...)
  x = solverprototype(A, eltype(A), size(A, 2))
  if greedy_randomized
    L2, _ = kaczmarzregularization(reg, normalizeReg, A)
    state = GreedyKaczmarzState(x, A, λ(L2); theta)
  else
    state = KaczmarzState(x, size(A, 1))
  end
  return Kaczmarz(state, A; reg, normalizeReg, kwargs...)
end

function Kaczmarz(state::AbstractSolverState{<:Kaczmarz}, A
  ; reg=L2Regularization(zero(real(eltype(A)))), normalizeReg::AbstractRegularizationNormalization=NoNormalization(), randomized::Bool=false, subMatrixFraction::Real=0.15, shuffleRows::Bool=false, seed::Int=1234, iterations::Int=10
)
  T = real(eltype(A))
  L2, other = kaczmarzregularization(reg, normalizeReg, A)

  M = size(A, 1)
  # setup denom and rowindex
  A, denom, rowindex = initkaczmarz(A, λ(L2))
  subMatrixSize = round(Int, subMatrixFraction * M)
  rowIndexCycle = collect(1:length(rowindex))
  probabilities = randomized ? T.(rowProbabilities(A, rowindex)) : eltype(denom)[]

  return Kaczmarz(A, L2, other, denom, rowindex, rowIndexCycle,
                  randomized, subMatrixSize, probabilities, shuffleRows,
                  Int64(seed), normalizeReg, iterations, state)
end

# the L2 term and the other terms (projections and at most one further term) of the regularization of Kaczmarz
function kaczmarzregularization(reg, normalizeReg, A)
  T = real(eltype(A))
  reg = copy(isa(reg, AbstractVector) ? reg : [reg])
  reg = normalize(Kaczmarz, normalizeReg, reg, A, nothing)
  idx = findsink(L2Regularization, reg)
  if isnothing(idx)
    L2 = L2Regularization(zero(T))
  else
    L2 = reg[idx]
    deleteat!(reg, idx)
  end

  # Tikhonov matrix is only valid with NoNormalization or SystemMatrixBasedNormalization
  if λ(L2) isa AbstractVector && !(normalizeReg isa NoNormalization || normalizeReg isa SystemMatrixBasedNormalization)
    error("Tikhonov matrix for Kaczmarz is only valid with no or system matrix based normalization")
  end
  indices = findsinks(AbstractProjectionRegularization, reg)
  other = AbstractRegularization[reg[i] for i in indices]
  deleteat!(reg, indices)
  if length(reg) == 1
    push!(other, reg[1])
  elseif length(reg) > 1
    error("Kaczmarz does not allow for more than one additional regularization term, found $(length(reg))")
  end
  return L2, identity.(other)
end


"""
  init!(solver::Kaczmarz, b; x0 = 0)

(re-) initializes the Kacmarz iterator
"""
function init!(solver::Kaczmarz, state::KaczmarzState{T}, b::AbstractVector; x0 = 0) where T
  λ_prev = λ(solver.L2)
  solver.L2 = normalize(solver, solver.normalizeReg, solver.L2, solver.A, b)
  solver.reg = normalize(solver, solver.normalizeReg, solver.reg, solver.A, b)

  λ_ = λ(solver.L2)

  # λ changed => recompute denoms
  if λ_ != λ_prev
    # A must be unchanged, since we do not store the original SM
    _, solver.denom, solver.rowindex = initkaczmarz(solver.A, λ_)
    solver.rowIndexCycle = collect(1:length(solver.rowindex))
    if solver.randomized
      solver.probabilities = T.(rowProbabilities(solver.A, solver.rowindex))
    end
  end

  if solver.shuffleRows || solver.randomized
    Random.seed!(solver.seed)
  end
  if solver.randomized
    resize!(state.usedIndices, solver.subMatrixSize) .= 0
  else
    solver.shuffleRows && shuffle!(solver.rowIndexCycle)
    state.usedIndices = solver.rowIndexCycle
  end

  # start vector
  state.x .= x0
  state.vl .= 0

  state.u .= b
  if λ_ isa AbstractVector
    state.ɛw = one(T)
  else
    state.ɛw = sqrt(λ_)
  end
  state.iteration = 0
end

function init!(solver::Kaczmarz, state::GreedyKaczmarzState{T}, b::AbstractVector; x0 = 0) where T
  λ_prev = λ(solver.L2)
  solver.L2 = normalize(solver, solver.normalizeReg, solver.L2, solver.A, b)
  solver.reg = normalize(solver, solver.normalizeReg, solver.reg, solver.A, b)

  λ_ = λ(solver.L2)

  # λ changed
  if λ_ != λ_prev
    error("Measurement based regularization normalization is not supported for Greedy Kaczmarz")
  end

  Random.seed!(solver.seed)

  # start vector
  state.x .= x0
  state.vl .= 0
  resize!(state.usedIndices, solver.subMatrixSize) .= 0

  state.u .= b
  if λ_ isa AbstractVector
    state.ɛw = zero(T)
  else
    state.ɛw = sqrt(λ_)
  end
  state.iteration = 0

  state.r .= b
  if x0 != 0
    # If x0 is not set to zero Vector
    state.r .-= solver.A * state.x .- state.εw
  end

end


function solversolution(solver::Kaczmarz{matT, RN}) where {matT, R<:L2Regularization{<:AbstractVector}, RN <: Union{R, AbstractNestedRegularization{<:R}}}
  return solversolution(solver.state) .* (1 ./ sqrt.(λ(solver.L2)))
end
solversolution(solver::Kaczmarz) = solversolution(solver.state)
solverconvergence(solver::Kaczmarz) = solverconvergence(solver, solverstate(solver))
solverconvergence(solver::Kaczmarz, state::KaczmarzState) = (; :residual => norm(solver.A * solversolution(solver) - state.u))

function iterate(solver::Kaczmarz, state::KaczmarzState)
  if done(solver,state) return nothing end

  if solver.randomized
    StatsBase.sample!(Random.GLOBAL_RNG, solver.rowIndexCycle, weights(solver.probabilities), state.usedIndices, replace=false)
  end
  for i in state.usedIndices
    row = solver.rowindex[i]
    iterate_row_index(solver, state, solver.A, row, i)
  end

  for r in solver.reg
    prox!(r, state.x)
  end

  state.iteration += 1
  return state.x, state
end

function iterate(solver::Kaczmarz, state::GreedyKaczmarzState)
  if done(solver,state) return nothing end

  for i in 1:length(state.usedIndices)
    iterate_row_index(solver, state, solver.A, i)
  end

  for r in solver.reg
    prox!(r, state.x)
  end

  # Update residuals after proximal map application
  # More memory efficient state.r .= state.u - (solver.A * state.x) - (state.ɛw * state.vl)
  state.r .= state.u .- (state.ɛw .* state.vl)
  mul!(state.r, solver.A, state.x, -one(eltype(state.x)), one(eltype(state.x)))

  state.iteration += 1
  return state.x, state
end

function iterate_row_index(solver::Kaczmarz, state::KaczmarzState, A, row, index)
  state.τl = dot_with_matrix_row(A,state.x,row)
  state.αl = solver.denom[index]*(state.u[row]-state.τl-state.ɛw*state.vl[row])
  kaczmarz_update!(A,state.x,row,state.αl)
  state.vl[row] += state.αl*state.ɛw
end

function iterate_row_index(solver::Kaczmarz, state::GreedyKaczmarzState, A, index)
  row = prepareGreedyKaczmarz(solver, state)
  state.αl = solver.denom[row] * (state.r[row])
  kaczmarz_update!(A,state.x,row,state.αl)
  state.vl[row] += state.αl*state.ɛw
  state.r .-= ((state.r[row]) .* (view(state.B, :, row)))
  state.usedIndices[index] = row
end


@inline done(solver::Kaczmarz,state::AbstractSolverState{Kaczmarz}) = state.iteration>=solver.iterations


"""
This function calculates the probabilities of the rows of the system matrix
"""

function rowProbabilities(A, rowindex)
  normA² = rownorm²(A, 1:size(A, 1))
  p = zeros(length(rowindex))
  for i = 1:length(rowindex)
    j = rowindex[i]
    p[i] = rownorm²(A, j) / (normA²)
  end
  return p
end




### initkaczmarz ###
function initgreedykaczmarz(A, λ)
  T = real(eltype(A))
  denom = T[]
  norms = T[]
  rowindex = Int64[]
  for i = 1:size(A, 1)
    s² = rownorm²(A, i)
    if s² > 0
      norm = (s² + λ)
      push!(norms, norm)
      push!(denom, 1.0 / norm)
      push!(rowindex, i)
    end
  end
  return A, denom, rowindex, norms
end


"""
    initkaczmarz(A::AbstractMatrix,λ)

This function saves the denominators to compute αl in denom and the rowindices,
which lead to an update of x in rowindex.
"""
function initkaczmarz(A, λ)
  T = real(eltype(A))
  denom = T[]
  rowindex = Int64[]
  for i = 1:size(A, 1)
    s² = rownorm²(A, i)
    if s² > 0
      push!(denom, 1.0 / (s² + λ))
      push!(rowindex, i)
    end
  end
  return A, denom, rowindex
end
function initkaczmarz(A, λ::AbstractVector)
  # Instead of ||Ax - b||² + λ||x||² we solve ||Ax - b||² + λ||Lx||² where L is a diagonal matrix
  # See Per Christian Hansen: Rank-Deficient and Discrete Ill-Posed Problems, Chapter 2.3 Transformation to Standard Form
  # -> ||Âc - u||² + λ||c||² with Â = AL⁻¹, c = Lx
  # We put this into the standard extended system of equation with λ = 1
  # In the end we need to multiply the solution with L⁻¹ 
  λ = real(eltype(A)).(λ)
  A = initikhonov(A, λ)
  return initkaczmarz(A, one(eltype(λ)))
end

# A * inv(λ), specialised for diagm(λ)
initikhonov(A, λ::AbstractVector) =  transpose((1 ./ sqrt.(λ)) .* transpose(A)) # optimize structure for row access
initikhonov(prod::ProdOp{Tc, <:WeightingOp, matT}, λ) where {T, Tc<:Union{T, Complex{T}}, matT} = ProdOp(prod.A, initikhonov(prod.B, λ))

function prepareGreedyKaczmarz(solver::Kaczmarz, state::GreedyKaczmarzState)
  # Compute e_k
  state.r_probs .= abs2.(state.r)
  state.diff_numb = sum(state.r_probs)
  state.diff_denom = 1.0 / state.diff_numb
  # Inplace maximum(diff_vec_sq .* denom)
  max = maximum(Broadcast.instantiate(Broadcast.broadcasted(*, state.r_probs, solver.denom)))
  state.e_k = calcEk(state, max, state.theta)

  # Determine the index set of positive integers
  lower_bound_const = state.e_k * state.diff_numb
  # zero zeros below lower_bound_const and accumulate valid ones 
  @simd for i in eachindex(state.r_probs)
    val = @inbounds state.r_probs[i]
    tmp = @inbounds ifelse(val >= lower_bound_const * state.norms[i], val, zero(eltype(state.r_probs)))
    @inbounds state.r_probs[i] = tmp
  end
  r_sum = sum(state.r_probs)

  # Calculate the probability of selection
  r_denom = 1.0 / r_sum
  state.r_probs .*= r_denom

  # Select row
  return sample(Random.GLOBAL_RNG, ProbabilityWeights(state.r_probs, r_sum * r_denom))
end


function calcEk(state::GreedyKaczmarzState, max, theta::Nothing)
  return (0.5) * (((state.diff_denom) * max) + state.Fnorm)
end
function calcEk(state::GreedyKaczmarzState, max, theta::Float64)
  return ((theta * ((state.diff_denom) * max)) + ((1 - theta) * state.Fnorm))
end

### kaczmarz_update! ###

"""
    kaczmarz_update!(A::DenseMatrix{T}, x::Vector, k::Integer, beta) where T

This function updates x during the kaczmarz algorithm for dense matrices.
"""
function kaczmarz_update!(A::DenseMatrix{T}, x::Vector, k::Integer, beta) where {T}
  @simd for n = 1:size(A, 2)
    @inbounds x[n] += beta * conj(A[k, n])
  end
end

"""
    kaczmarz_update!(B::Transpose{T,S}, x::Vector,
                     k::Integer, beta) where {T,S<:DenseMatrix}

This function updates x during the kaczmarz algorithm for dense matrices.
"""
function kaczmarz_update!(B::Transpose{T,S}, x::V,
  k::Integer, beta) where {T,S<:DenseMatrix,V<:DenseVector}
  A = B.parent
  @inbounds @simd for n = 1:size(A, 1)
    x[n] += beta * conj(A[n, k])
  end
end

function kaczmarz_update!(prod::ProdOp{Tc, WeightingOp{T, vecT}}, x, k, beta) where {T, Tc<:Union{T, Complex{T}}, vecT}
  weight = prod.A.weights[k]
  kaczmarz_update!(prod.B, x, k, weight*beta) # only for real weights
end

# kaczmarz_update! with manual simd optimization
for (T, W, WS, shufflevectorMask, vσ) in [(Float32, :WF32, :WF32S, :shufflevectorMaskF32, :vσF32), (Float64, :WF64, :WF64S, :shufflevectorMaskF64, :vσF64)]
  eval(quote
    const $WS = VectorizationBase.pick_vector_width($T)
    const $W = Int(VectorizationBase.pick_vector_width($T))
    const $shufflevectorMask = Val(ntuple(k -> iseven(k - 1) ? k : k - 2, $W))
    const $vσ = Vec(ntuple(k -> (-1.0f0)^(k + 1), $W)...)
    function kaczmarz_update!(A::Transpose{Complex{$T},S}, b::V, k::Integer, beta::Complex{$T}) where {S<:DenseMatrix{Complex{$T}}, V<:DenseVector{Complex{$T}}}
      b = reinterpret($T, b)
      A = reinterpret($T, A.parent)

      N = length(b)
      Nrep, Nrem = divrem(N, 4 * $W) # main loop
      Mrep, Mrem = divrem(Nrem, $W) # last iterations
      idx = MM{$W}(1)
      iOffset = 4 * $W

      vβr = vbroadcast($WS, beta.re) * $vσ # vector containing (βᵣ,-βᵣ,βᵣ,-βᵣ,...)
      vβi = vbroadcast($WS, beta.im) # vector containing (βᵢ,βᵢ,βᵢ,βᵢ,...)

      GC.@preserve b A begin # protect A and y from GC
        vptrA = stridedpointer(A)
        vptrb = stridedpointer(b)
        for _ = 1:Nrep
          Base.Cartesian.@nexprs 4 i -> vb_i = vload(vptrb, ($W * (i - 1) + idx,))
          Base.Cartesian.@nexprs 4 i -> va_i = vload(vptrA, ($W * (i - 1) + idx, k))
          Base.Cartesian.@nexprs 4 i -> begin
            vb_i = muladd(va_i, vβr, vb_i)
            va_i = shufflevector(va_i, $shufflevectorMask)
            vb_i = muladd(va_i, vβi, vb_i)
            vstore!(vptrb, vb_i, ($W * (i - 1) + idx,))
          end
          idx += iOffset
        end

        for _ = 1:Mrep
          vb = vload(vptrb, (idx,))
          va = vload(vptrA, (idx, k))
          vb = muladd(va, vβr, vb)
          va = shufflevector(va, $shufflevectorMask)
          vb = muladd(va, vβi, vb)
          vstore!(vptrb, vb, (idx,))
          idx += $W
        end

        if Mrem != 0
          vloadMask = VectorizationBase.mask($T, Mrem)
          vb = vload(vptrb, (idx,), vloadMask)
          va = vload(vptrA, (idx, k), vloadMask)
          vb = muladd(va, vβr, vb)
          va = shufflevector(va, $shufflevectorMask)
          vb = muladd(va, vβi, vb)
          vstore!(vptrb, vb, (idx,), vloadMask)
        end
      end # GC.@preserve
    end
  end)
end

#=
@doc "This function updates x during the kaczmarz algorithm for dense matrices." ->
function kaczmarz_update!{T}(A::Matrix{T}, x::Vector{T}, k::Integer, beta::T)
  BLAS.axpy!(length(x), beta, pointer(A,sub2ind(size(A),1,k)), 1, pointer(x), 1)
end
=#

"""
    kaczmarz_update!(B::Transpose{T,S}, x::Vector,
                          k::Integer, beta) where {T,S<:SparseMatrixCSC}

This funtion updates x during the kaczmarz algorithm for sparse matrices.
"""
function kaczmarz_update!(B::Transpose{T,S}, x::Vector,
  k::Integer, beta) where {T,S<:SparseMatrixCSC}
  A = B.parent
  N = A.colptr[k+1] - A.colptr[k]
  for n = A.colptr[k]:N-1+A.colptr[k]
    @inbounds x[A.rowval[n]] += beta * conj(A.nzval[n])
  end
end
