# API for Solvers
This page contains documentation of the public API of the RegularizedLeastSquares. In the Julia
REPL one can access this documentation by entering the help mode with `?`

## solve!
```@docs
RegularizedLeastSquares.solve!(::AbstractLinearSolver, ::Any)
RegularizedLeastSquares.init!(::AbstractLinearSolver, ::Any)

```

## ADMM
```@docs
RegularizedLeastSquares.ADMM
```

## CGNR
```@docs
RegularizedLeastSquares.CGNR
```

## Kaczmarz
```@docs
RegularizedLeastSquares.Kaczmarz
```

## OSSART
```@docs
RegularizedLeastSquares.OSSART
```

## FISTA
```@docs
RegularizedLeastSquares.FISTA
```

## OptISTA
```@docs
RegularizedLeastSquares.OptISTA
```

## POGM
```@docs
RegularizedLeastSquares.POGM
```

## SplitBregman
```@docs
RegularizedLeastSquares.SplitBregman
```

## Solver States
```@docs
RegularizedLeastSquares.solverprototype
RegularizedLeastSquares.ADMMState
RegularizedLeastSquares.CGNRState
RegularizedLeastSquares.KaczmarzState
RegularizedLeastSquares.GreedyKaczmarzState
RegularizedLeastSquares.OSSARTState
RegularizedLeastSquares.FISTAState
RegularizedLeastSquares.OptISTAState
RegularizedLeastSquares.POGMState
RegularizedLeastSquares.SplitBregmanState
```

## Miscellaneous
```@docs
RegularizedLeastSquares.solverstate
RegularizedLeastSquares.solversolution
RegularizedLeastSquares.solverconvergence
RegularizedLeastSquares.StoreSolutionCallback
RegularizedLeastSquares.StoreConvergenceCallback
RegularizedLeastSquares.CompareSolutionCallback
RegularizedLeastSquares.linearSolverList
RegularizedLeastSquares.createLinearSolver
RegularizedLeastSquares.applicableSolverList
RegularizedLeastSquares.isapplicable
```