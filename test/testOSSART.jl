# OS-SART: block updates normalized by row and column sums, constraints and one further term.
function testOSSART(; arrayType = Array)
  Random.seed!(1)
  M, N = 40, 12
  A = rand(Float64, M, N)
  x = rand(Float64, N)
  b = A * x

  # more blocks converge faster per pass (measured after 500 passes: 1.5e-3 with one block, 7e-10 with five)
  @testset "consistent system, $nblocks blocks" for nblocks in (1, 2, 3, 5)
    S = createLinearSolver(OSSART, arrayType(A); blocks = RowBlockOp(arrayType(A), nblocks), iterations = 2000)
    @test Array(solve!(S, arrayType(b))) ≈ x rtol = 1e-6
  end

  @testset "one pass of SIRT by hand" begin
    S = createLinearSolver(OSSART, arrayType(A); iterations = 1, relaxation = 0.8)
    r, c = vec(sum(A; dims = 2)), vec(sum(A; dims = 1))
    @test Array(solve!(S, arrayType(b))) ≈ 0.8 .* (A' * (b ./ r)) ./ c
  end

  @testset "blocks" begin
    # contiguous and random blocks converge as well
    for mode in (:contiguous, :random)
      S = createLinearSolver(OSSART, A; blocks = RowBlockOp(A, 4; mode), iterations = 500)
      @test solve!(S, b) ≈ x rtol = 1e-3
    end
    # blocks of an operator that is no matrix, and the default single block (SIRT)
    L = LinearOperator(A)
    S1 = createLinearSolver(OSSART, L; blocks = RowBlockOp([LinearOperator(A[1:20, :]), LinearOperator(A[21:M, :])]), iterations = 3)
    S2 = createLinearSolver(OSSART, A; blocks = RowBlockOp(A, 2; mode = :contiguous), iterations = 3)
    @test solve!(S1, b) ≈ solve!(S2, b)
    @test solve!(createLinearSolver(OSSART, L; iterations = 2), b) ≈ solve!(createLinearSolver(OSSART, A; iterations = 2), b)
    @test_throws DimensionMismatch OSSART(A; blocks = RowBlockOp(A[1:20, :], 2))
  end

  @testset "positivity" begin
    xs = randn(N)
    S = createLinearSolver(OSSART, arrayType(A); blocks = RowBlockOp(arrayType(A), 4), reg = PositiveRegularization(), iterations = 50)
    @test all(>=(0), Array(solve!(S, arrayType(A * xs))))
  end

  @testset "additional term after each pass" begin
    # with an L1 term the solution shrinks compared with the plain one
    S = createLinearSolver(OSSART, arrayType(A); blocks = RowBlockOp(arrayType(A), 2), iterations = 50)
    SL1 = createLinearSolver(OSSART, arrayType(A); blocks = RowBlockOp(arrayType(A), 2), reg = L1Regularization(0.01), iterations = 50)
    @test sum(abs, Array(solve!(SL1, arrayType(b)))) < sum(abs, Array(solve!(S, arrayType(b))))
    # L2 is one such term as well: its proximal map shrinks the solution after each pass
    SL2 = createLinearSolver(OSSART, arrayType(A); blocks = RowBlockOp(arrayType(A), 2), reg = L2Regularization(0.01), iterations = 50)
    @test sum(abs2, Array(solve!(SL2, arrayType(b)))) < sum(abs2, Array(solve!(S, arrayType(b))))
    @test_throws ErrorException OSSART(A; reg = [L1Regularization(0.1), L2Regularization(0.1)])
    @test_throws ErrorException OSSART(A; reg = [L1Regularization(0.1), TVRegularization(0.1; shape = (N,))])
    @test isapplicable(OSSART, [L2Regularization(0.1)]) && isapplicable(OSSART, [L1Regularization(0.1)])
    @test !isapplicable(OSSART, [L1Regularization(0.1), L2Regularization(0.1)])
  end

  @testset "warm start" begin
    S = createLinearSolver(OSSART, arrayType(A); blocks = RowBlockOp(arrayType(A), 3), iterations = 2)
    @test Array(solve!(S, arrayType(b); x0 = arrayType(x))) ≈ x
  end

  @testset "zero rows and columns" begin
    Az = copy(A)
    Az[5, :] .= 0
    Az[:, 3] .= 0
    S = createLinearSolver(OSSART, arrayType(Az); blocks = RowBlockOp(arrayType(Az), 2), iterations = 5)
    @test all(isfinite, Array(solve!(S, arrayType(Az * x))))
  end

  @testset "inconsistent data" begin
    bn = b .+ 0.1 .* randn(M)
    # SIRT converges to the weighted least-squares solution with weights W⁻¹ (inverse row sums)
    W = Diagonal(1 ./ vec(sum(A; dims = 2)))
    xls = (A' * W * A) \ (A' * W * bn)
    S = createLinearSolver(OSSART, arrayType(A); iterations = 20000)
    @test Array(solve!(S, arrayType(bn))) ≈ xls rtol = 1e-6
    # several blocks: a fixed point after each pass, near but not at that solution
    B = RowBlockOp(arrayType(A), 5)
    x1 = Array(solve!(createLinearSolver(OSSART, arrayType(A); blocks = B, iterations = 5000), arrayType(bn)))
    x2 = Array(solve!(createLinearSolver(OSSART, arrayType(A); blocks = B, iterations = 5001), arrayType(bn)))
    @test x2 ≈ x1 rtol = 1e-8
    @test !isapprox(x1, xls; rtol = 1e-3)
    @test x1 ≈ xls rtol = 0.5
  end

  @testset "residual" begin
    # one block: the residual of the iterate before the pass
    S = createLinearSolver(OSSART, arrayType(A); iterations = 1)
    solve!(S, arrayType(b))
    @test solverconvergence(S.state).residual ≈ norm(b)
    S = createLinearSolver(OSSART, arrayType(A); iterations = 2)
    x1 = Array(solve!(createLinearSolver(OSSART, arrayType(A); iterations = 1), arrayType(b)))
    solve!(S, arrayType(b))
    @test solverconvergence(S.state).residual ≈ norm(b - A * x1)
  end

  @testset "weights" begin
    B = RowBlockOp(A, 2; mode = :contiguous)
    w = [(vec(sum(A[r, :]; dims = 2)), vec(sum(A[r, :]; dims = 1))) for r in B.rows]
    @test solve!(createLinearSolver(OSSART, A; blocks = B, weights = w, iterations = 3), b) ≈
          solve!(createLinearSolver(OSSART, A; blocks = B, iterations = 3), b)
    @test_throws DimensionMismatch OSSART(A; blocks = B, weights = [(w[1][1], w[1][2]), (w[2][1][1:end-1], w[2][2])])
    @test_throws DimensionMismatch OSSART(A; blocks = B, weights = [(w[1][1], w[1][2][1:end-1]), w[2]])
    @test_throws ArgumentError OSSART(A; blocks = B, weights = w[1:1])
  end

  @test_throws ArgumentError OSSART(A; relaxation = 2)
end

@testset "OSSART: $arrayType" begin
  testOSSART(; arrayType)
end

# A partly iterated OSSART with blocks, a constraint and a further term, moved with Adapt.adapt, finishes with the
# same result as the CPU solver it was moved from
@testset "OSSART resumed after Adapt.adapt" begin
  Random.seed!(2)
  A = rand(Float32, 30, 10)
  b = A * rand(Float32, 10)
  S = OSSART(A; blocks = RowBlockOp(A, 3), reg = [PositiveRegularization(), L2Regularization(0.01f0)], iterations = 6)
  init!(S, b)
  for _ in 1:2 iterate(S) end
  S_adapted = Adapt.adapt(adaptType, S)
  @test S_adapted.state.x isa adaptType && S_adapted.state.r isa adaptType
  @test S_adapted.state.iteration == S.state.iteration
  @test all(op -> op isa adaptType, S_adapted.blocks.ops)
  for _ in S_adapted end
  for _ in S end
  @test Array(solversolution(S_adapted)) ≈ solversolution(S) rtol = 1e-4
end
