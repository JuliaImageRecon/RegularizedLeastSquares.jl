export FISTA

mutable struct FISTA{matA, matAHA, R, RN, ST <: AbstractSolverState} <: AbstractProximalGradientSolver
  A::matA
  AHA::matAHA
  reg::R
  proj::Vector{RN}
  normalizeReg::AbstractRegularizationNormalization
  verbose::Bool
  restart::Symbol
  iterations::Int64
  state::ST
end

mutable struct FISTAState{rT <: Real, vecT <: Union{AbstractVector{rT}, AbstractVector{Complex{rT}}}} <: AbstractSolverState{FISTA}
  x::vecT
  x₀::vecT
  xᵒˡᵈ::vecT
  res::vecT
  ρ::rT
  theta::rT
  thetaᵒˡᵈ::rT
  iteration::Int64
  relTol::rT
  norm_x₀::rT
  rel_res_norm::rT
end

"""
    FISTAState(x; rho, theta = 1, relTol = eps(real(eltype(x))))

creates the state of a `FISTA` solver with vectors like `x` (its array type, eltype and length) and step size `rho`.
"""
function FISTAState(x::AbstractVector{T}; rho::Real, theta::Real = 1, relTol::Real = eps(real(T))) where T
  rT = real(T)
  res = fill!(similar(x), rT(Inf)) # avoid spurious convergence in first iterations
  return FISTAState(similar(x), similar(x), similar(x), res, rT(rho), rT(theta), rT(theta), 0, rT(relTol), one(rT), rT(Inf))
end

function Adapt.adapt_structure(to, solver::FISTA)
  # adapt each projection term, not the vector itself, which would become an array of terms on the target
  proj = map(reg -> Adapt.adapt(to, reg), solver.proj)
  return FISTA(Adapt.adapt(to, solver.A), Adapt.adapt(to, solver.AHA), Adapt.adapt(to, solver.reg), proj,
    solver.normalizeReg, solver.verbose, solver.restart, solver.iterations, Adapt.adapt(to, solver.state))
end

Adapt.adapt_structure(to, state::FISTAState) = FISTAState(Adapt.adapt(to, state.x), Adapt.adapt(to, state.x₀), Adapt.adapt(to, state.xᵒˡᵈ), Adapt.adapt(to, state.res),
  state.ρ, state.theta, state.thetaᵒˡᵈ, state.iteration, state.relTol, state.norm_x₀, state.rel_res_norm)

"""
    FISTA(A; AHA=A'*A, reg=L1Regularization(zero(real(eltype(AHA)))), normalizeReg=NoNormalization(), iterations=50, verbose = false, rho = 0.95 / power_iterations(AHA), theta=1, relTol=eps(real(eltype(AHA))), restart = :none)
    FISTA( ; AHA=,     reg=L1Regularization(zero(real(eltype(AHA)))), normalizeReg=NoNormalization(), iterations=50, verbose = false, rho = 0.95 / power_iterations(AHA), theta=1, relTol=eps(real(eltype(AHA))), restart = :none)
    FISTA(state, A; AHA = A'*A, reg, normalizeReg, iterations, verbose, restart)

creates a `FISTA` object for the forward operator `A` or normal operator `AHA`. The first two forms create the state, a [`FISTAState`](@ref) with vectors in the storage of `AHA` (see
[`solverprototype`](@ref)), and call the third, which takes a given state, e.g. of another type
`<: AbstractSolverState{FISTA}`. The type of the state is fixed: data `b` for `solve!` must fit its vectors; to move
the solver to another array type, use `Adapt.adapt`.

# Required Arguments
  * `A`                                                 - forward operator
  OR
  * `AHA`                                               - normal operator (as a keyword argument)

# Optional Keyword Arguments
* `AHA`                                               - normal operator is optional if `A` is supplied
* `precon`                                            - preconditionner for the internal CG algorithm
* `reg::AbstractParameterizedRegularization`          - regularization term; can also be a vector of regularization terms
* `normalizeReg::AbstractRegularizationNormalization` - regularization normalization scheme; options are `NoNormalization()`, `MeasurementBasedNormalization()`, `SystemMatrixBasedNormalization()`
* `rho::Real`                                         - step size for gradient step; the default is `0.95 / max_eigenvalue` as determined with power iterations.
* `theta::Real`                                       - parameter for predictor-corrector step
* `relTol::Real`                                      - tolerance for stopping criterion
* `iterations::Int`                                   - maximum number of iterations
* `restart::Symbol`                                   - `:none`, `:gradient` options for restarting
* `verbose::Bool`                                     - print residual in each iteration

See also [`createLinearSolver`](@ref), [`solve!`](@ref).
"""
FISTA(; AHA, kwargs...) = FISTA(nothing; AHA = AHA, kwargs...)

function FISTA(A; AHA = A'*A, verbose = false, rho = 0.95 / power_iterations(AHA; verbose), theta = 1,
               relTol = eps(real(eltype(AHA))), kwargs...)
  state = FISTAState(solverprototype(AHA, eltype(AHA), size(AHA, 2)); rho, theta, relTol)
  return FISTA(state, A; AHA, verbose, kwargs...)
end

function FISTA(state::AbstractSolverState{<:FISTA}, A
             ; AHA = A'*A
             , reg = L1Regularization(zero(real(eltype(AHA))))
             , normalizeReg = NoNormalization()
             , iterations = 50
             , verbose = false
             , restart = :none
             )

  # Prepare regularization terms
  reg = copy(isa(reg, AbstractVector) ? reg : [reg])
  indices = findsinks(AbstractProjectionRegularization, reg)
  other = [reg[i] for i in indices]
  deleteat!(reg, indices)
  if length(reg) != 1
    error("FISTA does not allow for more additional regularization terms, found $(length(reg))")
  end
  other = identity.(other)
  reg = normalize(FISTA, normalizeReg, reg, A, nothing)

  return FISTA(A, AHA, reg[1], other, normalizeReg, verbose, restart, iterations, state)
end

"""
    init!(it::FISTA, b; x0 = 0, theta = 1)

(re-) initializes the FISTA iterator
"""
function init!(solver::FISTA, state::FISTAState{rT}, b::AbstractVector; x0 = 0, theta=1) where rT
  if solver.A === nothing
    state.x₀ .= b
  else
    mul!(state.x₀, adjoint(solver.A), b)
  end
  state.iteration = 0

  state.norm_x₀ = norm(state.x₀)

  state.x    .= x0
  state.xᵒˡᵈ .= 0 # makes no difference in 1st iteration what this is set to

  state.res[:] .= rT(Inf)
  state.theta = theta
  state.thetaᵒˡᵈ = theta
  state.rel_res_norm = rT(Inf)
  # normalization of regularization parameters
  solver.reg = normalize(solver, solver.normalizeReg, solver.reg, solver.A, state.x₀)
end

solverconvergence(state::FISTAState) = (; :residual => norm(state.res))


"""
  iterate(it::FISTA, iteration::Int=0)

performs one fista iteration.
"""
function iterate(solver::FISTA, state::FISTAState)
  if done(solver, state) return nothing end

  # momentum / Nesterov step
  # this implementation mimics BART, saving memory by first swapping x and xᵒˡᵈ before calculating x + α * (x - xᵒˡᵈ)
  tmp = state.xᵒˡᵈ
  state.xᵒˡᵈ = state.x
  state.x = tmp # swap x and xᵒˡᵈ
  state.x .*= ((1 - state.thetaᵒˡᵈ)/state.theta) # here we calculate -α * xᵒˡᵈ, where xᵒˡᵈ is now stored in x
  state.x .+= ((state.thetaᵒˡᵈ-1)/state.theta + 1) .* (state.xᵒˡᵈ) # add (α+1)*x, where x is now stored in xᵒˡᵈ

  # calculate residuum and do gradient step
  # solver.x .-= solver.ρ .* (solver.AHA * solver.x .- solver.x₀)
  mul!(state.res, solver.AHA, state.x)
  state.res .-= state.x₀
  state.x .-= state.ρ .* state.res

  state.rel_res_norm = norm(state.res) / state.norm_x₀
  solver.verbose && println("Iteration $(state.iteration); rel. residual = $(state.rel_res_norm)")

  # the two lines below are equivalent to the ones above and non-allocating, but require the 5-argument mul! function to implemented for AHA, i.e. if AHA is LinearOperator, it requires LinearOperators.jl v2
  # mul!(solver.x, solver.AHA, solver.xᵒˡᵈ, -solver.ρ, 1)
  # solver.x .+= solver.ρ .* solver.x₀

  # proximal map
  prox!(solver.reg, state.x, state.ρ * λ(solver.reg))

  for proj in solver.proj
    prox!(proj, state.x)
  end

  # gradient restart conditions
  if solver.restart == :gradient
    if real(state.res ⋅ (state.x .- state.xᵒˡᵈ) ) > 0 #if momentum is at an obtuse angle to the negative gradient
      solver.verbose && println("Gradient restart at iter $(state.iteration)")
      state.theta = 1
    end
  end

  # predictor-corrector update
  state.thetaᵒˡᵈ = state.theta
  state.theta = (1 + sqrt(1 + 4 * state.thetaᵒˡᵈ^2)) / 2

  state.iteration += 1
  # return the residual-norm as item and iteration number as state
  return state.x, state
end

@inline converged(::FISTA, state::FISTAState) = (state.rel_res_norm < state.relTol)

@inline done(solver::FISTA, state::FISTAState) = converged(solver, state) || state.iteration>=solver.iterations