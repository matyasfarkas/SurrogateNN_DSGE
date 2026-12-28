# Run with --project=/path/to/SurrogateNN_Estimation.jl
using MacroModelling, AxisKeys, LinearAlgebra, JSON

@model edge_det begin
    k[0] = rho * k[-1] + e[x]
    q[1] = beta * q[0]
end
@parameters edge_det begin
    rho = 0.9
    beta = 0.95
end

function determinacy(model, beta)
    # D x(t+1) = E x(t) for the two uncoupled equations above.
    D = Matrix{Float64}(I, 2, 2)
    E = diagm([0.9, beta])
    decomposition = schur(E, D)
    count_inside = count(abs.(decomposition.α) .< abs.(decomposition.β))
    A, B, C = diagm([0., 1.]), diagm([1., -beta]), diagm([-0.9, 0.])
    solve(guess) = MacroModelling.solve_quadratic_matrix_equation(
        A, B, C, model.timings; initial_guess=guess, quadratic_matrix_equation_algorithm=:schur)[2]
    Dict("stable" => count_inside, "expected" => model.timings.nPast_not_future_and_mixed,
         "cold" => solve(zeros(0, 0)), "warm" => solve(diagm([0.9, 0.])))
end

results = Dict{String,Any}()
results["determinacy"] = [determinacy(edge_det, beta) for beta in (0.95, 1.05)]
println(results)

@model edge_bound begin
    k[0] = rho * k[-1] + drift + e[x]
    z[0] = rho * z[-1] + ez[x]
end
@parameters edge_bound begin
    rho = 0.5
    drift = 1.0
    k >= 0
end
data = KeyedArray([1.0 2.0]; Variable=[:k], Time=[1,2])
p = copy(edge_bound.parameter_values)
p[only(findall(==(:drift), edge_bound.parameters))] = -1.0
ll = get_loglikelihood(edge_bound, data, p; filter=:kalman,
                      quadratic_matrix_equation_algorithm=:schur, verbose=false)
results["bounded_likelihood"] = string(ll)
println("negative drift with k >= 0: ", ll)

@model edge_obc max_obc_horizon = 1 begin
    r[0] = max(rstar[0], floor_rate)
    rr[0] = max(floor_rate, rstar[0])
    rstar[0] = rho * rstar[-1] + (1-rho) * mu + er[x]
    q[0] = min(qstar[0], cap)
    qq[0] = min(cap, qstar[0])
    qstar[0] = rho * qstar[-1] + (1-rho) * mu + eq[x]
end
@parameters edge_obc begin
    rho = 0.8
    mu = 1.0
    floor_rate = 1.0
    cap = 1.0
end

function impacts(model, mu)
    params = copy(model.parameter_values)
    params[only(findall(==(:mu), model.parameters))] = mu
    policy = get_solution(model; parameters=params, algorithm=:first_order,
                          quadratic_matrix_equation_algorithm=:schur, silent=true, verbose=false)
    impact(variable, shock) = Array(policy)[
        only(findall(==(shock), string.(axiskeys(policy, 1)))),
        only(findall(==(variable), string.(axiskeys(policy, 2))))]
    # Auxiliary slack variables can differ by roundoff even at an exact tie.
    # Remove that roundoff before evaluating Julia's symbolic derivatives.
    opts = MacroModelling.merge_calculation_options(quadratic_matrix_equation_algorithm=:schur)
    ss, _ = MacroModelling.get_NSSS_and_parameters(model, params; opts=opts)
    jac = MacroModelling.calculate_jacobian(params, round.(ss; digits=12), model)
    sol, _, ok = MacroModelling.calculate_first_order_solution(jac; T=model.timings, opts=opts)
    @assert ok
    exact(var, shock) = sol[only(findall(==(var), model.var)),
        model.timings.nPast_not_future_and_mixed + only(findall(==(shock), model.exo))]
    Dict("mu" => mu, "floor" => impact("r", "er₍ₓ₎"), "cap" => impact("q", "eq₍ₓ₎"),
         "reverse_floor" => impact("rr", "er₍ₓ₎"), "reverse_cap" => impact("qq", "eq₍ₓ₎"),
         "exact" => [exact(:r, :er), exact(:q, :eq), exact(:rr, :er), exact(:qq, :eq)])
end

results["impacts"] = [impacts(edge_obc, mu) for mu in (1.0, 0.9, 1.1)]
println(JSON.json(results))
open(only(ARGS), "w") do io
    JSON.print(io, results)
end
