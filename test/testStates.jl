# Solvers built from a given state: the state is used as given, keeps its type through solve!, and a state type of
# one's own adds a variant of a solver without type piracy.

# A variant of CGNR: CGNR iterations, counted by the state
mutable struct CountingCGNRState{S <: AbstractSolverState{CGNR}} <: AbstractSolverState{CGNR}
  inner::S
  count::Int
end
RegularizedLeastSquares.init!(solver::CGNR, state::CountingCGNRState, b::AbstractVector; kwargs...) =
  (state.count = 0; init!(solver, state.inner, b; kwargs...))
function RegularizedLeastSquares.iterate(solver::CGNR, state::CountingCGNRState)
  res = iterate(solver, state.inner)
  isnothing(res) && return nothing
  state.count += 1
  return res[1], state
end
RegularizedLeastSquares.solversolution(state::CountingCGNRState) = solversolution(state.inner)

@testset "Solvers from a state" begin
  Random.seed!(3)
  M, N = 24, 10
  A = rand(Float64, M, N)
  b = A * rand(Float64, N)
  x = similar(b, N)
  RLS = RegularizedLeastSquares
  opEye = RLS.LinearOperatorCollection.LinearOperators.opEye

  cases = [
    (CGNR,          RLS.CGNRState(x),                                            (; iterations = 5)),
    (FISTA,         RLS.FISTAState(x; rho = 0.01),                               (; reg = L1Regularization(1e-4), iterations = 5)),
    (OptISTA,       RLS.OptISTAState(x; rho = 0.01),                             (; reg = L1Regularization(1e-4), iterations = 5)),
    (POGM,          RLS.POGMState(x; rho = 0.01),                                (; reg = L1Regularization(1e-4), iterations = 5)),
    (ADMM,          RLS.ADMMState(x; AHA = A' * A, regTrafo = [opEye(Float64, N)], rho = 0.1),
                    (; reg = L1Regularization(1e-4), regTrafo = [opEye(Float64, N)], iterations = 3)),
    (SplitBregman,  RLS.SplitBregmanState(x; regTrafo = [opEye(Float64, N)], rho = 0.1),
                    (; reg = L1Regularization(1e-4), regTrafo = [opEye(Float64, N)], iterations = 3)),
    (Kaczmarz,      RLS.KaczmarzState(x, M),                                     (; iterations = 3)),
    (OSSART,        RLS.OSSARTState(x, M, M),                                    (; iterations = 3)),
    (DirectSolver,  RLS.DirectSolverState(similar(x), zeros(M)),                 (;)),
    (PseudoInverse, RLS.DirectSolverState(similar(x), zeros(M)),                 (;)),
  ]
  # the step sizes and penalty parameters of the default states, so both solvers do the same
  defaults = Dict(FISTA => (; rho = 0.01), OptISTA => (; rho = 0.01), POGM => (; rho = 0.01), ADMM => (; rho = 0.1),
                  SplitBregman => (; rho = 0.1))
  @testset "$solverType" for (solverType, state, kwargs) in cases
    S = solverType(state, A; kwargs...)
    @test solverstate(S) === state
    x_state = copy(solve!(S, b))
    @test solverstate(S) === state
    @test x_state ≈ solve!(solverType(A; kwargs..., get(defaults, solverType, (;))...), b)
  end

  @testset "a state type of one's own" begin
    state = CountingCGNRState(RLS.CGNRState(x), 0)
    S = CGNR(state, A; iterations = 4)
    @test solve!(S, b) ≈ solve!(CGNR(A; iterations = 4), b)
    @test state.count == 4
  end

  @testset "greedy randomized Kaczmarz" begin
    S = Kaczmarz(A; greedy_randomized = true, iterations = 5)
    @test solverstate(S) isa RLS.GreedyKaczmarzState
    state = RLS.GreedyKaczmarzState(x, A, 0.0)
    S_state = Kaczmarz(state, A; iterations = 5)
    @test solverstate(S_state) === state
    Random.seed!(4); x1 = copy(solve!(S_state, b))
    Random.seed!(4); @test x1 ≈ solve!(S, b)
  end

  @testset "default state in the storage of the operator" begin
    S = CGNR(adaptType(A); iterations = 3)
    @test solverstate(S).x isa adaptType
    @test Array(solve!(S, adaptType(b))) ≈ solve!(CGNR(A; iterations = 3), b)
  end
end
