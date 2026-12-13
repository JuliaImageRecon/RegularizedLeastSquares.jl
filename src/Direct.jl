export PseudoInverse, DirectSolver
### Direct Solver ###

mutable struct DirectSolver{matT, R, PR, ST <: AbstractSolverState}  <: AbstractDirectSolver
  A::matT
  l2::R
  normalizeReg::AbstractRegularizationNormalization
  proj::Vector{PR}
  state::ST
end

mutable struct DirectSolverState{vecT} <: AbstractSolverState{DirectSolver}
  x::vecT
  b::vecT
  # Direct solvers perform a single "iteration". The flag marks if it has already been computed
  done::Bool
end
DirectSolverState(x::vecT, b::vecT) where vecT = DirectSolverState(x, b, false)

# the default state of a direct solver for the operator A: vectors in the storage of A
function directsolverstate(A)
  T = eltype(A)
  return DirectSolverState(solverprototype(A, T, size(A, 2)), fill!(solverprototype(A, T, size(A, 1)), zero(T)))
end

Adapt.adapt_structure(to, state::DirectSolverState) = DirectSolverState(Adapt.adapt(to, state.x), Adapt.adapt(to, state.b), state.done)

@inline done(solver::AbstractDirectSolver, state::DirectSolverState) = state.done

"""
    DirectSolver(A; reg, normalizeReg)
    DirectSolver(state, A; reg, normalizeReg)

creates a `DirectSolver` for `A` that solves the L2-regularized normal equations with an LU factorization at each solve.
The first form creates the state, a `DirectSolverState` with vectors in the storage of `A` (see
[`solverprototype`](@ref)), and calls the second, which takes a given state. The type of the state is fixed: data `b`
for `solve!` must fit its vectors; to move the solver to another array type, use `Adapt.adapt`.

# Moving a solver to another array backend

    Adapt.adapt(target, solver::DirectSolver)

adapts `A`, the L2 term, the projections and the state of the solver to `target` (e.g. `CuArray`). The LU factorization
is computed at each solve on the array type of `A`, so solving on `target` requires `lu` for that array type.
`A` and the regularization terms must support Adapt.jl, otherwise `Adapt.adapt` throws or leaves them unchanged, and arrays already on `target` may be shared with the original solver.
"""
DirectSolver(A; kwargs...) = DirectSolver(directsolverstate(A), A; kwargs...)

function DirectSolver(state::AbstractSolverState{<:AbstractDirectSolver}, A; reg::Vector{<:AbstractRegularization} = [L2Regularization(zero(real(eltype(A))))], normalizeReg::AbstractRegularizationNormalization = NoNormalization())
  T = real(eltype(A))
  reg = normalize(DirectSolver, normalizeReg, reg, A, nothing)
  idx = findsink(L2Regularization, reg)
  if isnothing(idx)
    L2 = L2Regularization(zero(T))
  else
    L2 = reg[idx]
    deleteat!(reg, idx)
  end

  indices = findsinks(AbstractProjectionRegularization, reg)
  other = AbstractRegularization[reg[i] for i in indices]
  deleteat!(reg, indices)
  if length(reg) == 1
    push!(other, reg[1])
  elseif length(reg) > 1
    error("PseudoInverse does not allow for more than one L2 regularization term, found $(length(reg))")
  end
  other = identity.(other)

  return DirectSolver(A, L2, normalizeReg, other, state)
end

function Adapt.adapt_structure(to, solver::DirectSolver)
  # adapt each term, not the vector itself, which would become an array of terms on the target
  proj = map(p -> Adapt.adapt(to, p), solver.proj)
  return DirectSolver(Adapt.adapt(to, solver.A), Adapt.adapt(to, solver.l2), Adapt.adapt(to, solver.normalizeReg), proj, Adapt.adapt(to, solver.state))
end

function init!(solver::DirectSolver, state::DirectSolverState, b::AbstractVector; x0=0)
  solver.l2 = normalize(solver, solver.normalizeReg, solver.l2, solver.A, b)
  state.b .= b
  state.x .= x0
  state.done = false
end

"""
  iterate(solver::DirectSolver, state::DirectSolverState)

computes the solution in a single iteration. Afterwards the solver is done and further calls return `nothing`.
"""
function iterate(solver::DirectSolver, state::DirectSolverState)
  if done(solver, state) return nothing end
  A = solver.A
  λ_ = λ(solver.l2)
  lufact = lu(A'*A .+ λ_)
  x = \(lufact,A' * state.b)

  for p in solver.proj
    prox!(p, x)
  end
  state.x .= x
  state.done = true
  return state.x, state
end

#type for Gauß elimination
mutable struct tikhonovLU
  S::Matrix
  LUfact
end

tikhonovLU(S::AbstractMatrix) = tikhonovLU(S, lufact(S'*S))

Base.size(A::tikhonovLU) = size(A.S)
Base.length(A::tikhonovLU) = length(A.S)

"""
This function can be used to calculate the singular values used for Tikhonov regularization.
"""
function setlambda(A::tikhonovLU, λ::Real)
  A.LUfact = lufact(A.S'*A.S + λ*speye(size(A,2),size(A,2)))
  return nothing
end


# Simple Tikonov regularized reconstruction
function directSolver(A::tikhonovLU, b::Vector; enforceReal=false, enforcePositive=false, kargs...)
  x = \(A.LUfact,A.S' * b)

  enforceReal ? enfReal!(x) : nothing
  enforcePositive ? enfPos!(x) : nothing

  return x
end

###  Pseudoinverse ###

mutable struct PseudoInverse{R, PR, ST <: AbstractSolverState}  <: AbstractDirectSolver
  svd::SVD
  l2::R
  normalizeReg::AbstractRegularizationNormalization
  proj::Vector{PR}
  state::ST
end

"""
    PseudoInverse(A; reg, normalizeReg)
    PseudoInverse(state, A; reg, normalizeReg)

creates a `PseudoInverse` solver that computes the SVD of `A` once and solves the Tikhonov-regularized problem with its factors.
The first form creates the state, a `DirectSolverState` with vectors in the storage of `A` (see
[`solverprototype`](@ref)), and calls the second, which takes a given state. The type of the state is fixed: data `b`
for `solve!` must fit its vectors; to move the solver to another array type, use `Adapt.adapt`.

# Moving a solver to another array backend

    Adapt.adapt(target, solver::PseudoInverse)

adapts the stored SVD factors, the L2 term, the projections and the state of the solver to `target` (e.g. `CuArray`).
The SVD is not recomputed. The regularization terms must support Adapt.jl, otherwise `Adapt.adapt` throws or leaves them
unchanged, and arrays already on `target` may be shared with the original solver.
"""
PseudoInverse(A; kwargs...) = PseudoInverse(directsolverstate(A), A; kwargs...)

function PseudoInverse(state::AbstractSolverState{<:AbstractDirectSolver}, A; reg::Vector{<:AbstractRegularization} = [L2Regularization(zero(real(eltype(A))))], normalizeReg::AbstractRegularizationNormalization = NoNormalization())
  T = real(eltype(A))
  reg = normalize(PseudoInverse, normalizeReg, reg, A, nothing)
  idx = findsink(L2Regularization, reg)
  if isnothing(idx)
    L2 = L2Regularization(zero(T))
  else
    L2 = reg[idx]
    deleteat!(reg, idx)
  end

  indices = findsinks(AbstractProjectionRegularization, reg)
  other = AbstractRegularization[reg[i] for i in indices]
  deleteat!(reg, indices)
  if length(reg) == 1
    push!(other, reg[1])
  elseif length(reg) > 1
    error("PseudoInverse does not allow for more than one L2 regularization term, found $(length(reg))")
  end
  other = identity.(other)

  return PseudoInverse(pseudoinverse_svd(A), L2, normalizeReg, other, state)
end
pseudoinverse_svd(A::AbstractMatrix) = svd(A)
pseudoinverse_svd(P::AbstractLinearOperator) = svd(Matrix(P))

function Adapt.adapt_structure(to, solver::PseudoInverse)
  # move the stored factors as they are, without a new decomposition
  F = solver.svd
  svd = SVD(Adapt.adapt(to, F.U), Adapt.adapt(to, F.S), Adapt.adapt(to, F.Vt))
  proj = map(p -> Adapt.adapt(to, p), solver.proj)
  return PseudoInverse(svd, Adapt.adapt(to, solver.l2), Adapt.adapt(to, solver.normalizeReg), proj, Adapt.adapt(to, solver.state))
end

function init!(solver::PseudoInverse, state::DirectSolverState, b::AbstractVector; x0=0)
  solver.l2 = normalize(solver, solver.normalizeReg, solver.l2, solver.svd, b)
  state.b .= b
  state.done = false
end

"""
  iterate(solver::PseudoInverse, state::DirectSolverState)

computes the solution in a single iteration. Afterwards the solver is done and further calls return `nothing`.
"""
function iterate(solver::PseudoInverse, state::DirectSolverState)
  if done(solver, state) return nothing end
  # Inversion by using the pseudoinverse of the SVD
  svd = solver.svd

  # Calculate singular values used for tikhonov regularization
  λ_ = λ(solver.l2)
  D = svd.S ./ (svd.S.*svd.S .+ λ_ )

  tmp = adjoint(svd.U)*state.b
  tmp .*= D
  x = svd.V * tmp

  for p in solver.proj
    prox!(p, x)
  end
  state.x .= x
  state.done = true
  return state.x, state
end