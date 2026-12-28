# Reuse the independent Julia square-root likelihood and Schur solve.
include("export_hlt_prior_reference.jl")
using Random, SHA

const NONLINEAR_CASES = [
    (:RBC_Dynare, [:Output], :rho, 0.75),
    (:RBC_baseline, [:y, :g], :g_y, 0.19),
    (:FS2000, [:log_gy_obs, :log_gp_obs], :alp, 0.34),
]

function nonlinear_reference(model, source, observed, parameter, alternative)
    p = Float64.(model.parameter_values)
    ss, policy, solved = ordinary_solution(model, p)
    solved || error("Calibration failed for $source")
    states = model.timings.past_not_future_and_mixed_idx
    obs = Int.(indexin(observed, model.var))
    rng = MersenneTwister(20261015)
    # One synthetic data set per model, shared across parameter points.
    data = zeros(length(obs), 32)
    x = zeros(length(states))
    for t in axes(data, 2)
        y = policy * vcat(x, randn(rng, model.timings.nExo))
        data[:, t] = ss[obs] + y[obs]
        x = y[states]
    end
    points = []
    for value in (nothing, alternative)
        q = copy(p)
        value === nothing || (q[only(findall(==(parameter), model.parameters))] = value)
        steady, matrix, ok = ordinary_solution(model, q)
        ok || error("Schur solve failed for $source")
        periods = factor_filter(model, q, observed, data)
        gradient = ForwardDiff.gradient(v -> sum(factor_filter(model, v, observed, data)), q)
        all(a -> all(isfinite, a), (steady, matrix, periods, gradient)) || error("Nonfinite reference")
        push!(points, (; parameters=q, steady, policy=collect(eachrow(matrix)), periods, gradient))
    end
    (; source_sha256=bytes2hex(sha256(read(source))), variables=string.(model.var),
       states=string.(model.var[states]), shocks=string.(model.exo), names=string.(model.parameters),
       observables=string.(observed), observations=collect(eachrow(data)), points)
end

function export_nonlinear(directory, destination)
    BLAS.set_num_threads(1)
    cases = Dict{String,Any}()
    for (name, obs, parameter, value) in NONLINEAR_CASES
        source = joinpath(directory, string(name, ".jl"))
        Base.include(Main, abspath(source))
        model = Base.invokelatest(() -> getfield(Main, name))
        cases[string(name)] = Base.invokelatest(nonlinear_reference, model, source, obs, parameter, value)
        println("Verified Julia reference: ", name)
        flush(stdout)
    end
    open(destination, "w") do io
        write(io, JSON.json((; julia=string(VERSION), cases)))
    end
end

export_nonlinear(ARGS...)
