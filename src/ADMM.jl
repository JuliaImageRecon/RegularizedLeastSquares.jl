export ADMM

mutable struct ADMM{matT,opT,R,ropT,P,preconT, rvecT, ST <: AbstractSolverState} <: AbstractPrimalDualSolver
  A::matT
  reg::Vector{R}
  regTrafo::Vector{ropT}
  proj::Vector{P}
  AHA::opT
  rho::rvecT
  precon::preconT
  normalizeReg::AbstractRegularizationNormalization
  vary_ρ::Symbol
  verbose::Bool
  iterations::Int64
  iterationsCG::Int64
  state::ST
end

mutable struct ADMMState{rT <: Real, rvecT <: AbstractVector{rT}, vecT <: Union{AbstractVector{rT}, AbstractVector{Complex{rT}}}, op} <: AbstractSolverState{ADMM}
  compositeAHA::op
  # fields and operators for x update
  β::vecT
  β_y::vecT
  # fields for primal & dual variables
  x::vecT
  xᵒˡᵈ::vecT
  z::Vector{vecT}
  zᵒˡᵈ::Vector{vecT}
  u::Vector{vecT}
  uᵒˡᵈ::Vector{vecT}
  # other paremters
  ρ::rvecT
  iteration::Int64
  # state variables for CG
  cgStateVars::CGStateVariables
  # convergence parameters
  rᵏ::rvecT
  sᵏ::rvecT
  ɛᵖʳⁱ::rvecT
  ɛᵈᵘᵃ::rvecT
  σᵃᵇˢ::rT
  Δ::rvecT
  absTol::rT
  relTol::rT
  tolInner::rT
end

"""
    ADMMState(x; AHA, regTrafo, rho = 1e-1, absTol = eps(real(eltype(x))), relTol = eps(real(eltype(x))), tolInner = 1e-5)

creates the state of an `ADMM` solver with vectors like `x` (its array type, eltype and length) for the normal
operator `AHA`, the transforms `regTrafo` of the regularization terms (a vector, one per term that is no projection) and
their penalty parameters `rho` (a number or one per term).
"""
function ADMMState(x::AbstractVector{T}; AHA, regTrafo::AbstractVector, rho = 1e-1, absTol::Real = eps(real(T)),
                   relTol::Real = eps(real(T)), tolInner::Real = 1e-5) where T
  rT = real(T)
  ρ = rho isa Number ? [rT(rho) for _ ∈ eachindex(regTrafo)] : rT.(rho)
  length(ρ) == length(regTrafo) || throw(ArgumentError("$(length(ρ)) values of rho for $(length(regTrafo)) transforms"))
  z = [similar(x, size(regTrafo[i], 1)) for i ∈ eachindex(regTrafo)]
  # the state variables for CG are stored here to prevent CG from allocating new fields at each call
  cgStateVars = CGStateVariables(zero(x), similar(x), similar(x))
  # convergence parameters
  rᵏ = Array{rT}(undef, length(regTrafo))
  return ADMMState(compositeNormal(AHA, regTrafo, ρ), similar(x), similar(x), similar(x), similar(x), z, similar.(z),
    similar.(z), similar.(z), ρ, 0, cgStateVars, rᵏ, similar(rᵏ), similar(rᵏ), similar(rᵏ), rT(0), similar(rᵏ), rT(absTol),
    rT(relTol), rT(tolInner))
end

"""
    ADMM(A; AHA = A'*A, precon = Identity(), reg = L1Regularization(zero(real(eltype(AHA)))), regTrafo = opEye(eltype(AHA), size(AHA,1)), normalizeReg = NoNormalization(), rho = 1e-1, vary_rho = :none, iterations = 10, iterationsCG = 10, absTol = eps(real(eltype(AHA))), relTol = eps(real(eltype(AHA))), tolInner = 1e-5, verbose = false)
    ADMM( ; AHA = ,     precon = Identity(), reg = L1Regularization(zero(real(eltype(AHA)))), regTrafo = opEye(eltype(AHA), size(AHA,1)), normalizeReg = NoNormalization(), rho = 1e-1, vary_rho = :none, iterations = 10, iterationsCG = 10, absTol = eps(real(eltype(AHA))), relTol = eps(real(eltype(AHA))), tolInner = 1e-5, verbose = false)
    ADMM(state, A; AHA = A'*A, precon, reg, regTrafo, normalizeReg, vary_rho, iterations, iterationsCG, verbose)

Creates an `ADMM` object for the forward operator `A` or normal operator `AHA`. The first two forms create the state, a [`ADMMState`](@ref) with vectors in the storage of `AHA` (see
[`solverprototype`](@ref)), sized for `regTrafo` and with the penalty parameters `rho`, and call the third, which
takes a given state, e.g. of another type `<: AbstractSolverState{ADMM}`. The type of the state is fixed: data `b`
for `solve!` must fit its vectors; to move the solver to another array type, use `Adapt.adapt`.

# Required Arguments
  * `A`                                                 - forward operator
  OR
  * `AHA`                                               - normal operator (as a keyword argument)

# Optional Keyword Arguments
  * `AHA`                                               - normal operator is optional if `A` is supplied
  * `precon`                                            - preconditionner for the internal CG algorithm
  * `reg::AbstractParameterizedRegularization`          - regularization term; can also be a vector of regularization terms
  * `regTrafo`                                          - transformation to a space in which `reg` is applied; if `reg` is a vector, `regTrafo` has to be a vector of the same length. Use `opEye(eltype(AHA), size(AHA,1))` if no transformation is desired.
  * `normalizeReg::AbstractRegularizationNormalization` - regularization normalization scheme; options are `NoNormalization()`, `MeasurementBasedNormalization()`, `SystemMatrixBasedNormalization()`
  * `rho::Real`                                         - penalty of the augmented Lagrangian
  * `vary_rho::Symbol`                                  - vary rho to balance primal and dual feasibility; options `:none`, `:balance`, `:PnP`
  * `iterations::Int`                                   - maximum number of (outer) ADMM iterations
  * `iterationsCG::Int`                                 - maximum number of (inner) CG iterations
  * `absTol::Real`                                      - absolute tolerance for stopping criterion
  * `relTol::Real`                                      - relative tolerance for stopping criterion
  * `tolInner::Real`                                    - relative tolerance for CG stopping criterion
  * `verbose::Bool`                                     - print residual in each iteration

ADMM differs from ISTA-type algorithms in the sense that the proximal operation is applied separately from the transformation to the space in which the penalty is applied. This is reflected by the interface which has `reg` and `regTrafo` as separate arguments. E.g., for a TV penalty, you should NOT set `reg=TVRegularization`, but instead use `reg=L1Regularization(λ), regTrafo=RegularizedLeastSquares.GradientOp(Float64; shape=(Nx,Ny,Nz))`.

# Moving a solver to another array backend

    Adapt.adapt(target, solver::ADMM)

adapts the operators, regularization terms, `regTrafo` and the single-column state of the solver to `target` (e.g. `CuArray`).
An already iterated solver continues from its iteration and its current `rho`. The per-term convergence values stay on the host.
Each operator and `regTrafo` must support Adapt.jl, otherwise `Adapt.adapt` throws or leaves it unchanged, and arrays already on `target`
may be shared with the original solver. The default `opEye` `regTrafo` is left as is, and a solver initialized with a matrix (multi-column state) cannot be adapted.

See also [`createLinearSolver`](@ref), [`solve!`](@ref).
"""
ADMM(; AHA, kwargs...) = ADMM(nothing; kwargs..., AHA = AHA)

function ADMM(A; AHA = A'*A, regTrafo = opEye(eltype(AHA), size(AHA,1), S = LinearOperators.storage_type(AHA)),
              rho = 1e-1, absTol::Real = eps(real(eltype(AHA))), relTol::Real = eps(real(eltype(AHA))),
              tolInner::Real = 1e-5, kwargs...)
  regTrafo = copy(isa(regTrafo, AbstractVector) ? regTrafo : [regTrafo])
  state = ADMMState(solverprototype(AHA, eltype(AHA), size(AHA, 2)); AHA, regTrafo, rho, absTol, relTol, tolInner)
  return ADMM(state, A; AHA, regTrafo, kwargs...)
end

function ADMM(state::AbstractSolverState{<:ADMM}, A
            ; AHA = A'*A
            , precon = Identity()
            , reg = L1Regularization(zero(real(eltype(AHA))))
            , regTrafo = opEye(eltype(AHA), size(AHA,1), S = LinearOperators.storage_type(AHA))
            , normalizeReg::AbstractRegularizationNormalization = NoNormalization()
            , vary_rho::Symbol = :none
            , iterations::Int = 10
            , iterationsCG::Int = 10
            , verbose = false
            )

  reg = copy(isa(reg, AbstractVector) ? reg : [reg])
  regTrafo = copy(isa(regTrafo, AbstractVector) ? regTrafo : [regTrafo])

  indices = findsinks(AbstractProjectionRegularization, reg)
  proj = [reg[i] for i in indices]
  proj = identity.(proj)
  deleteat!(reg, indices)
  #deleteat!(regTrafo, indices)

  @assert length(reg) == length(regTrafo) "reg and regTrafo must have the same length"

  # normalization parameters
  reg = normalize(ADMM, normalizeReg, reg, A, nothing)

  # the penalty parameters the state starts with; it varies its own copy
  return ADMM(A, reg, regTrafo, proj, AHA, copy(state.ρ), precon, normalizeReg, vary_rho, verbose, iterations, iterationsCG, state)
end

function compositeNormal(AHA, regTrafo, rho)
  compositeAHA = AHA
  for i ∈ eachindex(regTrafo)
    # Prepare compositeAHA += rho[i] * adjoint(regTrafo[i]) * regTrafo[i]
    # s.t. we can simply update rho inplace during iterations
    # NormalOp is not capable of 5-arg mul!, so we compute normal "normally"
    normal = adjoint(regTrafo[i]) * regTrafo[i]
    normalTimesRho = LinearOperator{eltype(normal)}(
      size(normal, 1),
      size(normal, 2),
      normal isa LinearOperator ? normal.symmetric : false,
      normal isa LinearOperator ? normal.hermitian : false,
      # NormalOp is not capable of 5-arg mul!
      (res, v, α, β) -> mul!(res, normal, v, rho[i] * α, β),
      (res, u, α, β) -> mul!(res, transpose(normal), u, rho[i] * α, β),
      (res, w, α, β) -> mul!(res, adjoint(normal), w, rho[i]' * α, β),
      S = LinearOperators.storage_type(normal),
    )
    compositeAHA += normalTimesRho
  end
  return compositeAHA
end

function Adapt.adapt_structure(to, solver::ADMM)
  AHA = Adapt.adapt(to, solver.AHA)
  # adapt each term, not the vector itself, which would become an array of terms on the target
  reg = map(r -> Adapt.adapt(to, r), solver.reg)
  regTrafo = map(t -> Adapt.adapt(to, t), solver.regTrafo)
  proj = map(p -> Adapt.adapt(to, p), solver.proj)
  # rho and the convergence values are indexed per term on the host, so they are copied, not adapted
  s = solver.state
  ρ = copy(s.ρ)
  cgStateVars = CGStateVariables(Adapt.adapt(to, s.cgStateVars.u), Adapt.adapt(to, s.cgStateVars.r), Adapt.adapt(to, s.cgStateVars.c))
  state = ADMMState(compositeNormal(AHA, regTrafo, ρ), Adapt.adapt(to, s.β), Adapt.adapt(to, s.β_y), Adapt.adapt(to, s.x), Adapt.adapt(to, s.xᵒˡᵈ),
    map(v -> Adapt.adapt(to, v), s.z), map(v -> Adapt.adapt(to, v), s.zᵒˡᵈ), map(v -> Adapt.adapt(to, v), s.u), map(v -> Adapt.adapt(to, v), s.uᵒˡᵈ),
    ρ, s.iteration, cgStateVars, copy(s.rᵏ), copy(s.sᵏ), copy(s.ɛᵖʳⁱ), copy(s.ɛᵈᵘᵃ), s.σᵃᵇˢ, copy(s.Δ), s.absTol, s.relTol, s.tolInner)
  return ADMM(Adapt.adapt(to, solver.A), reg, regTrafo, proj, AHA, solver.rho, Adapt.adapt(to, solver.precon), Adapt.adapt(to, solver.normalizeReg),
    solver.vary_ρ, solver.verbose, solver.iterations, solver.iterationsCG, state)
end

"""
  init!(solver::ADMM, b; x0 = 0)

(re-) initializes the ADMM iterator
"""
function init!(solver::ADMM, state::ADMMState, b::AbstractVector; x0 = 0)
  state.x .= x0

  # right hand side for the x-update
  if solver.A === nothing
    state.β_y .= b
  else
    mul!(state.β_y, adjoint(solver.A), b)
  end

  # primal and dual variables
  for i ∈ eachindex(solver.reg)
    state.z[i] .= solver.regTrafo[i] * state.x
    state.u[i] .= 0
  end

  # convergence parameter
  state.rᵏ .= Inf
  state.sᵏ .= Inf
  state.ɛᵖʳⁱ .= 0
  state.ɛᵈᵘᵃ .= 0
  state.σᵃᵇˢ = sqrt(length(b)) * state.absTol
  state.Δ .= Inf

  state.ρ .= solver.rho

  state.iteration = 0
  # normalization of regularization parameters
  solver.reg = normalize(solver, solver.normalizeReg, solver.reg, solver.A, b)
end

solverconvergence(state::ADMMState) = (; :primal => state.rᵏ, :dual => state.sᵏ)


"""
  iterate(it::ADMM, iteration::Int=0)

performs one ADMM iteration.
"""
function iterate(solver::ADMM, state::ADMMState)
  done(solver, state) && return nothing
  solver.verbose && println("Outer ADMM Iteration #$(state.iteration)")

  # 1. solve arg min_x 1/2|| Ax-b ||² + ρ/2 Σ_i||Φi*x+ui-zi||²
  # <=> (A'A+ρ Σ_i Φi'Φi)*x = A'b+ρΣ_i Φi'(zi-ui)
  state.β .= state.β_y
  AHA = state.compositeAHA
  for i ∈ eachindex(solver.reg)
    mul!(state.β, adjoint(solver.regTrafo[i]), state.z[i],  state.ρ[i], 1)
    mul!(state.β, adjoint(solver.regTrafo[i]), state.u[i], -state.ρ[i], 1)
  end
  solver.verbose && println("conjugated gradients: ")
  state.xᵒˡᵈ .= state.x
  cg!(state.x, AHA, state.β, Pl=solver.precon, maxiter=solver.iterationsCG, reltol=state.tolInner, statevars=state.cgStateVars, verbose=solver.verbose)

  for proj in solver.proj
    prox!(proj, state.x)
  end

  #  proximal map for regularization terms
  for i ∈ eachindex(solver.reg)
    # swap z and zᵒˡᵈ w/o copying data
    tmp = state.zᵒˡᵈ[i]
    state.zᵒˡᵈ[i] = state.z[i]
    state.z[i] = tmp

    # 2. update z using the proximal map of 1/ρ*g(x)
    mul!(state.z[i], solver.regTrafo[i], state.x)
    state.z[i] .+= state.u[i]
    if state.ρ[i] != 0
      prox!(solver.reg[i], state.z[i], λ(solver.reg[i])/2state.ρ[i]) # λ is divided by 2 to match the ISTA-type algorithms
    end

    # 3. update u
    state.uᵒˡᵈ[i] .= state.u[i]
    mul!(state.u[i], solver.regTrafo[i], state.x, 1, 1)
    state.u[i] .-= state.z[i]

    # update convergence criteria (one for each constraint)
    # The following commented lines are a readable calculation of the convergence criteria. However, they allocate a substantial amount of memory, and we use a less readable, but less allocating code that hijacks the variables xᵒˡᵈ and zᵒˡᵈ as they are unused at this stage of the iteration.
    # state.rᵏ[i] = norm(solver.regTrafo[i] * state.x - state.z[i])  # primal residual (x-z)
    # state.sᵏ[i] = norm(state.ρ[i] * adjoint(solver.regTrafo[i]) * (state.z[i] .- state.zᵒˡᵈ[i])) # dual residual (concerning f(x))

    # state.ɛᵖʳⁱ[i] = max(norm(solver.regTrafo[i] * state.x), norm(state.z[i]))
    # state.ɛᵈᵘᵃ[i] = norm(state.ρ[i] * adjoint(solver.regTrafo[i]) * state.u[i])

    # Δᵒˡᵈ = state.Δ[i]
    # state.Δ[i] = norm(state.x    .- state.xᵒˡᵈ   ) +
    #               norm(state.z[i] .- state.zᵒˡᵈ[i]) +
    #               norm(state.u[i] .- state.uᵒˡᵈ[i])

    state.xᵒˡᵈ .= state.x .- state.xᵒˡᵈ
    state.zᵒˡᵈ[i] .= state.z[i] .- state.zᵒˡᵈ[i]
    state.uᵒˡᵈ[i] .= state.u[i] .- state.uᵒˡᵈ[i]

    Δᵒˡᵈ = state.Δ[i]
    state.Δ[i] = norm(state.xᵒˡᵈ) + norm(state.zᵒˡᵈ[i]) + norm(state.uᵒˡᵈ[i])

    mul!(state.xᵒˡᵈ, adjoint(solver.regTrafo[i]), state.zᵒˡᵈ[i])
    state.sᵏ[i] = state.ρ[i] * norm(state.xᵒˡᵈ) # dual residual (concerning f(x))

    mul!(state.zᵒˡᵈ[i], solver.regTrafo[i], state.x)
    state.ɛᵖʳⁱ[i] = max(norm(state.zᵒˡᵈ[i]), norm(state.z[i]))

    state.zᵒˡᵈ[i] .-= state.z[i]
    state.rᵏ[i] = norm(state.zᵒˡᵈ[i])  # primal residual (x-z)

    mul!(state.xᵒˡᵈ, adjoint(solver.regTrafo[i]), state.u[i])
    state.ɛᵈᵘᵃ[i] = state.ρ[i] * norm(state.xᵒˡᵈ)


    if (solver.vary_ρ == :balance && state.rᵏ[i]/state.ɛᵖʳⁱ[i] > 10state.sᵏ[i]/state.ɛᵈᵘᵃ[i]) || # adapt ρ according to Boyd et al.
       (solver.vary_ρ == :PnP     && state.Δ[i]/Δᵒˡᵈ > 0.9) # adapt ρ according to Chang et al.
      state.ρ[i] *= 2
      state.u[i] ./= 2
    elseif solver.vary_ρ == :balance && state.sᵏ[i]/state.ɛᵈᵘᵃ[i] > 10state.rᵏ[i]/state.ɛᵖʳⁱ[i]
      state.ρ[i] /= 2
      state.u[i] .*= 2
    end

    if solver.verbose
      println("rᵏ[$i]/ɛᵖʳⁱ[$i] = $(state.rᵏ[i]/state.ɛᵖʳⁱ[i])")
      println("sᵏ[$i]/ɛᵈᵘᵃ[$i] = $(state.sᵏ[i]/state.ɛᵈᵘᵃ[i])")
      println("Δ[$i]/Δᵒˡᵈ[$i]  = $(state.Δ[i]/Δᵒˡᵈ)")
      println("new ρ[$i]      = $(state.ρ[i])")
      flush(stdout)
    end
  end

  state.iteration += 1
  return state.x, state
end

function converged(solver::ADMM, state::ADMMState)
  for i ∈ eachindex(solver.reg)
    (state.rᵏ[i] >= state.σᵃᵇˢ + state.relTol * state.ɛᵖʳⁱ[i]) && return false
    (state.sᵏ[i] >= state.σᵃᵇˢ + state.relTol * state.ɛᵈᵘᵃ[i]) && return false
  end
  return true
end

@inline done(solver::ADMM, state::ADMMState) = converged(solver, state) || state.iteration >= solver.iterations