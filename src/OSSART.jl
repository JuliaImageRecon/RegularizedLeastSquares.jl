export OSSART

mutable struct OSSART{matT, B, W, T, R, RN, ST <: AbstractSolverState} <: AbstractRowActionSolver
  A::matT
  blocks::B
  invrowsums::W
  invcolsums::W
  relaxation::T
  constr::Vector{R}
  reg::Vector{RN}
  normalizeReg::AbstractRegularizationNormalization
  iterations::Int64
  state::ST
end

mutable struct OSSARTState{T, vecT <: AbstractArray} <: AbstractSolverState{OSSART}
  x::vecT
  b::vecT
  r::vecT
  dx::vecT
  iteration::Int64
  ressq::T
end

"""
    OSSARTState(x, M, m)

creates the state of an `OSSART` solver with vectors like `x` (its array type, eltype and length) for an operator with
`M` rows and blocks of at most `m` rows.
"""
OSSARTState(x::AbstractVector{T}, M::Integer, m::Integer) where T =
  OSSARTState(similar(x), similar(x, M), similar(x, m), similar(x), 0, zero(real(T)))

function Adapt.adapt_structure(to, solver::OSSART)
  # adapt each term, not the vector itself, which would become an array of terms on the target
  constr = identity.(AbstractRegularization[Adapt.adapt(to, r) for r in solver.constr])
  reg = identity.(AbstractRegularization[Adapt.adapt(to, r) for r in solver.reg])
  return OSSART(Adapt.adapt(to, solver.A), Adapt.adapt(to, solver.blocks), map(w -> Adapt.adapt(to, w), solver.invrowsums),
    map(w -> Adapt.adapt(to, w), solver.invcolsums), solver.relaxation, constr, reg, solver.normalizeReg, solver.iterations,
    Adapt.adapt(to, solver.state))
end
Adapt.adapt_structure(to, state::OSSARTState) = OSSARTState(Adapt.adapt(to, state.x), Adapt.adapt(to, state.b),
  Adapt.adapt(to, state.r), Adapt.adapt(to, state.dx), state.iteration, state.ressq)

"""
    OSSART(A; blocks = RowBlockOp([A]), weights = nothing, relaxation = 1, reg = nothing, normalizeReg = NoNormalization(), iterations = 10)
    OSSART(state, A; blocks, weights, relaxation, reg, normalizeReg, iterations)

creates an `OSSART` object for the forward operator `A`: the ordered-subset simultaneous algebraic reconstruction
technique (Wang & Jiang 2004), with SIRT (one block, Gilbert 1972) and SART (blocks of one view, Andersen & Kak 1984)
as special cases. The rows of `A` are split into blocks `A_k`; one iteration is a pass through all blocks, each an
update

    x ← x + ω V_k⁻¹ A_kᴴ W_k⁻¹ (b_k − A_k x)

with `W_k` the row sums and `V_k` the column sums of `A_k` (their inverses zero where a sum is zero) and the
relaxation `ω ∈ (0, 2)`. For consistent data it converges to a solution. For inconsistent data, SIRT (one block)
converges to the weighted least-squares solution, the minimizer of `‖b − A x‖²` weighted by `W⁻¹`; with several blocks
the iterate after each pass converges to a point that depends on the blocks and lies near it, but is not it, also
for small `ω` (each block is normalized by its own column sums). The weights assume nonnegative entries, as in projectors and system matrices of emission tomography; for
matrices the sums of absolute values are used.

The blocks are a `RowBlockOp` of LinearOperatorCollection.jl with the size of `A`: the operators of the blocks with
their rows in `b`, e.g. `RowBlockOp(A, 10)` for 10 blocks of interleaved rows of a matrix. Without `blocks`, `A` is a
single block (SIRT).

# Required Arguments
  * `A`                                                 - forward operator

# Optional Keyword Arguments
  * `blocks::RowBlockOp`                                - the blocks of rows of `A`
  * `weights`                                           - vector of `(rowsums, colsums)` per block, of the lengths of the block's rows and of `size(A, 2)`; default: computed from the blocks (for operators that are no matrices as `op * ones` and `adjoint(op) * ones`, which requires nonnegative entries)
  * `relaxation::Real`                                  - relaxation parameter `ω ∈ (0, 2)`
  * `reg::AbstractRegularization`                       - regularization terms: projections (`PositiveRegularization`, `RealRegularization`) after each block, and at most one further term, applied with its proximal map after each pass (as in `Kaczmarz`). The alternation of OS-SART passes and a proximal step is a heuristic, not a minimization of data term plus regularization; this holds for L2 as well, whose proximal map shrinks `x` after each pass but does not give the Tikhonov solution that `CGNR` computes.
  * `normalizeReg::AbstractRegularizationNormalization` - regularization normalization scheme; options are `NoNormalization()`, `MeasurementBasedNormalization()`, `SystemMatrixBasedNormalization()`
  * `iterations::Int`                                   - number of passes through all blocks

References:
  * P. Gilbert, "Iterative methods for the three-dimensional reconstruction of an object from projections", J. Theor. Biol. 36(1), 105–117, 1972.
  * A. H. Andersen, A. C. Kak, "Simultaneous algebraic reconstruction technique (SART): a superior implementation of the ART algorithm", Ultrasonic Imaging 6(1), 81–94, 1984.
  * G. Wang, M. Jiang, "Ordered-subset simultaneous algebraic reconstruction techniques (OS-SART)", J. X-Ray Sci. Technol. 12(3), 169–177, 2004.

The residual that `solverconvergence` reports for a pass is `sqrt(Σ_k ‖b_k − A_k x‖²)`, each block's residual taken
before the update of that block. It shows the progress without an additional product with `A`, but it is not the
residual of the iterate after the pass (for one block, it is the residual of the iterate before the pass).

The first form creates the state, an [`OSSARTState`](@ref) with vectors in the storage of `A` (see
[`solverprototype`](@ref)), and calls the second, which takes a given state, e.g. of another type
`<: AbstractSolverState{OSSART}`. The type of the state is fixed: data `b` for `solve!` must fit its vectors; to move the
solver to another array type, use `Adapt.adapt`, which adapts the operator, the blocks, the weights, the regularization
terms and the state.

See also [`createLinearSolver`](@ref), [`solve!`](@ref).
"""
function OSSART(A; blocks::RowBlockOp = RowBlockOp([A]), kwargs...)
  m = maximum(length, blocks.rows)
  state = OSSARTState(solverprototype(A, eltype(A), size(A, 2)), size(A, 1), m)
  return OSSART(state, A; blocks, kwargs...)
end

function OSSART(state::AbstractSolverState{<:OSSART}, A; blocks::RowBlockOp = RowBlockOp([A]), weights = nothing,
                relaxation::Real = 1, reg = nothing, normalizeReg::AbstractRegularizationNormalization = NoNormalization(),
                iterations::Int = 10)
  0 < relaxation < 2 || throw(ArgumentError("the relaxation must lie in (0, 2), got $relaxation"))
  size(blocks) == size(A) || throw(DimensionMismatch("blocks of size $(size(blocks)) for an operator of size $(size(A))"))
  T = real(eltype(A))
  nblocks = length(blocks.ops)
  weights = isnothing(weights) ? [sart_weights(op) for op in blocks.ops] : weights
  length(weights) == nblocks || throw(ArgumentError("$(length(weights)) weights for $nblocks blocks"))
  for (k, (w, rows)) in enumerate(zip(weights, blocks.rows))
    length(w[1]) == length(rows) && length(w[2]) == size(A, 2) || throw(DimensionMismatch(
      "weights of block $k have lengths $(length(w[1])) and $(length(w[2])), expected $(length(rows)) and $(size(A, 2))"))
  end
  invrowsums = [inverse_or_zero(T, w[1]) for w in weights]
  invcolsums = [inverse_or_zero(T, w[2]) for w in weights]

  # Prepare regularization terms
  reg = isnothing(reg) ? AbstractRegularization[] : copy(isa(reg, AbstractVector) ? reg : [reg])
  reg = normalize(OSSART, normalizeReg, reg, A, nothing)
  indices = findsinks(AbstractProjectionRegularization, reg)
  constr = identity.(AbstractRegularization[reg[i] for i in indices])
  deleteat!(reg, indices)
  length(reg) > 1 && error("OSSART does not allow for more than one additional regularization term, found $(length(reg))")
  other = identity.(AbstractRegularization[r for r in reg])

  return OSSART(A, blocks, invrowsums, invcolsums, T(relaxation), constr, other, normalizeReg, iterations, state)
end

# the row and column sums of a block: of the absolute values for matrices, else `op * ones` and `adjoint(op) * ones`
sart_weights(op::AbstractMatrix) = (vec(sum(abs, op; dims = 2)), vec(sum(abs, op; dims = 1)))
function sart_weights(op)
  T = eltype(op)
  S = LinearOperatorCollection.LinearOperators.storage_type(op)
  rowsums = op * fill!(S(undef, size(op, 2)), one(T))
  colsums = adjoint(op) * fill!(S(undef, size(op, 1)), one(T))
  return (abs.(rowsums), abs.(colsums))
end

inverse_or_zero(::Type{T}, w) where T = map(v -> v > 0 ? inv(T(real(v))) : zero(T), w)

"""
    init!(solver::OSSART, b; x0 = 0)

(re-) initializes the OSSART iterator; `x0` is the start vector.
"""
function init!(solver::OSSART, state::OSSARTState{T}, b::AbstractVector; x0 = 0) where T
  solver.reg = normalize(solver, solver.normalizeReg, solver.reg, solver.A, b)
  state.x .= x0
  state.b .= b
  state.iteration = 0
  state.ressq = zero(T)
end

# the block residuals of the last pass, each before the update of its block (see the docstring)
solverconvergence(state::OSSARTState) = (; :residual => sqrt(state.ressq))

function iterate(solver::OSSART, state::OSSARTState)
  if done(solver, state) return nothing end
  state.ressq = zero(state.ressq)
  for (k, (op, rows)) in enumerate(zip(solver.blocks.ops, solver.blocks.rows))
    r = view(state.r, 1:length(rows))
    mul!(r, op, state.x)
    r .= view(state.b, rows) .- r
    state.ressq += real(sum(abs2, r))
    r .*= solver.invrowsums[k]
    mul!(state.dx, adjoint(op), r)
    state.x .+= solver.relaxation .* solver.invcolsums[k] .* state.dx
    for c in solver.constr
      prox!(c, state.x)
    end
  end
  for reg in solver.reg
    prox!(reg, state.x)
  end
  state.iteration += 1
  return state.x, state
end

@inline done(solver::OSSART, state::OSSARTState) = state.iteration >= solver.iterations

function isapplicable(::Type{T}, reg::Vector{<:AbstractRegularization}) where T <: OSSART
  applicable = true
  applicable &= length(findsinks(AbstractParameterizedRegularization, reg)) <= 1
  return applicable
end
