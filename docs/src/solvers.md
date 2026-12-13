# Solvers
RegularizedLeastSquares.jl provides a variety of solvers, which are used in fields such as MPI and MRI. The following gives an overview of implemented solvers and roughly which regularization terms are applicable for them:

| Solver | Regularization |
|--------|----------------------|
| `Kaczmarz` (Also called Algebraic reconstruction technique) | $l_2^2$ and one additional term |
| Ordered-subset simultaneous algebraic reconstruction technique (`OSSART`, also SIRT and SART) | constraints and one additional term, also $l_2^2$ (applied after each iteration, a heuristic) |
| Conjugate Gradients Normal Residual method (`CGNR`) | $l_2^2$ |
| Fast Iterative Shrinkage Thresholding Algorithm (`FISTA`) | Any one term |
| Optimal Iterative Shrinkage Thresholding Algorithm (`OptISTA`)| Any one term |
|Proximal Optimized Gradient Method (`POGM`)| Any one term |
| Alternating Direction of Multipliers Method (`ADMM`) | Several terms |
|`SplitBregman`| Several terms |
|`DirectSolver`| $l_2^2$ |
|`PseudoInverse`| $l_2^2$ |

It is also possible to provide custom terms by implementing a proximal mapping. Generally, these algorithms are correct for regularization terms that are convex and possibly non-smooth. See [Regularization](generated/explanations/regularization.md), for more information on regularization terms. 

For convenience reasons, all solvers accept projection regularization terms, such as a constraint to the positive numbers. Depending on the solver, such a term is either considered during every iteration or just in the last iteration. 

A list of all available solvers can be returned by the `linearSolverList` function.

## Solver Construction
To create a solver, one can invoke the method `createLinearSolver` as in
```julia
solver = createLinearSolver(CGNR, A; reg=reg, kwargs...)
```
Here `A` denotes the operator and reg are the [Regularization](generated/explanations/regularization.md) terms to be used by the solver. All further solver parameters can be passed as keyword arguments and are solver specific. To make things more compact, it can be usefull to collect all parameters
in a `Dict{Symbol,Any}`. In this way, the code snippet above can be written as
```julia
params=Dict{Symbol,Any}()
params[:reg] = ...
...

solver = createLinearSolver(CGNR, A; params...)
```
This notation can be convenient when a large number of parameters are set manually.

It is also possible to construct a solver directly with its specific keyword arguments:

```julia
solver = CGNR(A, reg = reg, ...)
```

## Solver Usage
Once constructed, a solver can be used to approximate a solution to a given measurement vector:

```julia
x_approx = solve!(solver, b; kwargs...)
```
The keyword arguments can be used to supply an inital solution `x0`, one or more `callbacks` to interact and monitor the solvers state and more. See the How-To and the API for more information.

It is also possible to explicitly invoke the solvers iterations using Julias iterate interface:
```julia
init!(solver, b; kwargs...)
for (iteration, x_approx) in enumerate(solver)
    println("Iteration $iteration")
end
```
## Solver Internals
The solvers are organized in a type-hierarchy and inherit from:

```julia
abstract type AbstractLinearSolver
```

The type hierarchy is further differentiated into solver categories such as `AbstractRowAtionSolver`, `AbstractPrimalDualSolver` or `AbstractProximalGradientSolver`. 

The fields of a solver can be divided into two groups. The first group are intended to be immutable fields that do not change during iterations, the second group are mutable fields that do change. Examples of the first group are the operator itself and examples of the second group are the current solution or the number of the current iteration.

The second group is encapsulated in its own state struct, whose type is a parameter of the solver:
```julia
mutable struct Solver{matT, ..., ST <: AbstractSolverState} <: AbstractLinearSolver
  A::matT
  # Other "static" fields
  state::ST
end

mutable struct SolverState{T, tempT} <: AbstractSolverState{Solver}
  x::tempT
  rho::T
  # ...
  iteration::Int64
end
```
States are subtypes of the parametric `AbstractSolverState{S}` type. Each solver has a constructor that takes its
state, `Solver(state, A; kwargs...)`, and the usual constructor `Solver(A; kwargs...)` creates the default state and
calls it. The default state has vectors in the storage of the operator (see [`solverprototype`](@ref RegularizedLeastSquares.solverprototype)): a solver for a
GPU operator iterates on the GPU. The state of a solver does not change its type afterwards: the data `b` given to
`init!` or `solve!` must fit its vectors, and a solver is moved to another array type as a whole with `Adapt.adapt`.

The constructor with a state can be used to realize custom variants of an existing solver, without type piracy:
```julia
mutable struct VariantState{T, tempT} <: AbstractSolverState{Solver}
  x::tempT
  other::tempT
  # ...
  iteration::Int64
end

SolverVariant(A; kwargs...) = Solver(VariantState(...), A; kwargs...)

function init!(solver::Solver, state::VariantState, b::AbstractVector; kwargs...)
  # Custom initialization
end

function iterate(solver::Solver, state::VariantState)
  # Custom iteration
end
```