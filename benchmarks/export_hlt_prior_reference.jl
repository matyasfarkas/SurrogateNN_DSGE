# Export name-aligned first-order Schur policies and Kalman scores from Julia.

using AxisKeys, JSON, LinearAlgebra, MacroModelling
import ForwardDiff

# Independent square-root check for ill-conditioned innovations. Keep the
# observed coordinates first. Only the innovation block must be nonsingular.
function factor_filter(model, p, obs, data; solution=ordinary_solution)
    ss, policy, success = solution(model, p)
    success || error("Julia Schur solve failed")
    states = model.timings.past_not_future_and_mixed_idx
    rows = Int.(indexin(obs, model.var))
    ns, ny = length(states), length(rows)
    A = policy[states, 1:ns]
    B = policy[states, ns+1:end]
    H = policy[rows, 1:ns]
    D = policy[rows, ns+1:end]
    power = A
    R = B
    # A change in an orthogonal basis contributes zero to d(R R').
    for i in 1:32
        Z = hcat(R, power * R)
        Q = Matrix(qr(ForwardDiff.value.(Z)').Q)
        R = Z * Q
        power = power * power
        if i >= 20 && norm(ForwardDiff.value.(power), Inf) < 1e-10
            break
        end
    end
    norm(ForwardDiff.value.(power), Inf) < 1e-10 || error("Covariance did not converge")
    u = zeros(eltype(p), ns)
    periods = eltype(p)[]
    for y in eachcol(data)
        V = hcat(H * R, D)
        X = hcat(A * R, B)
        Q = Matrix(qr(ForwardDiff.value.(V)').Q * I(size(V, 2)))
        U = Q[:, 1:ny]
        L = V * U
        v = y - ss[rows] - H * u
        # Differentiate the gain as well as the innovation variance. With a
        # frozen full basis the omitted cross block vanishes only at order 0.
        N = Q[:, ny+1:end]
        gain = (X * U + X * N * ((V * N)' / L')) / L
        w = L \ v
        push!(periods, -first(logabsdet(L)) - (ny * log(2pi) + dot(w, w)) / 2)
        R = (X - gain * V) * N
        u = A * u + gain * v
    end
    periods
end

ordinary_solution(model, p) = get_solution(model, p; algorithm=:first_order,
                                           quadratic_matrix_equation_algorithm=:schur)

function equation_value(expr, env)
    expr isa Number && return BigFloat(expr)
    expr isa Symbol && return env[expr]
    expr isa Expr && expr.head == :call || error("Unsupported HLT expression: $expr")
    op = expr.args[1]
    args = [equation_value(x, env) for x in expr.args[2:end]]
    op == :+ && return +(args...)
    op == :- && return -(args...)
    op == :* && return *(args...)
    op == :/ && return /(args...)
    op == :^ && return ^(args...)
    op == :exp && return exp(only(args))
    op == :log && return log(only(args))
    error("Unsupported HLT operation: $op")
end

function equilibrium_environment(model, p, values)
    env = Dict(zip(model.parameters, p))
    for (name, x) in zip(vcat(model.var, model.calibration_equations_parameters), values)
        env[name] = x
    end
    for eq in model.calibration_equations_no_var
        env[eq.args[1]] = equation_value(eq.args[2], env)
    end
    env
end

function precision_residual(model, p, values)
    env = equilibrium_environment(model, p, values)
    [equation_value(eq, env) for eq in vcat(model.ss_equations, model.calibration_equations)]
end

function precision_jacobian(model, p, ss)
    t = model.timings
    lead, lag = t.future_not_past_and_mixed_idx, t.past_not_future_and_mixed_idx
    env = equilibrium_environment(model, p, ss)
    for (name, value) in zip(model.var, ss)
        env[Symbol(name, "₍ₛₛ₎")] = value
    end
    names = vcat(Symbol.(model.var[lead], "₍₁₎"), Symbol.(model.var, "₍₀₎"),
                 Symbol.(model.var[lag], "₍₋₁₎"), Symbol.(model.exo, "₍ₓ₎"))
    x = vcat(ss[lead], ss[1:t.nVars], ss[lag], zeros(eltype(p), t.nExo))
    ForwardDiff.jacobian(x) do z
        context = Dict{Symbol,eltype(z)}(env)
        for (name, value) in zip(names, z)
            context[name] = value
        end
        [equation_value(eq, context) for eq in model.dyn_equations]
    end
end

function hlt_balanced_growth(model, p; report=nothing)
    pars = Dict(zip(model.parameters, p))
    a, d, fc, wm = pars[:calfa], pars[:ctou], pars[:cfc], pars[:clandaw]
    growth = 1 + pars[:ctrend] / 100
    r = (1 + pars[:constebeta] / 100) * growth^pars[:csigma]
    inflation = 1 + pars[:constepinf] / 100
    rk = r - (1 - d)
    share = 1 - pars[:cg] - a * (growth - 1 + d) / rk
    if report !== nothing
        report["consumption_share"] = Float64(share)
    end
    share > 0 || error("Nonpositive consumption share")
    # Factor demands per hour at marginal cost 1/fc.
    w = (1 - a) * ((a / rk)^a / fc)^(1 / (1 - a))
    k_per_hour = w * a / ((1 - a) * rk)
    y_per_hour = w / (1 - a)
    c_per_hour = (1 - pars[:cg]) * y_per_hour - (growth - 1 + d) * k_per_hour
    isfinite(c_per_hour) || error("Nonfinite consumption per hour")
    c_per_hour > 0 || error("Nonpositive consumption")
    net = c_per_hour * (1 - pars[:chabb] / growth)
    lab = (w / (wm * net))^(1 / (1 + pars[:csigl]))
    k, y, c = lab .* (k_per_hour, y_per_hour, c_per_hour)
    xi = exp((pars[:csigma] - 1) * lab^(1 + pars[:csigl]) / (1 + pars[:csigl])) /
         (lab * net)^pars[:csigma]
    gam = y / (1 - growth * pars[:cprobp] / r)
    gamw3 = lab / (1 - growth * pars[:cprobw] / r)
    gamw1 = gamw3 * w^(wm / (wm - 1) - pars[:curvw])
    ss = Dict{Symbol,eltype(p)}(
        :mc => 1 / fc, :mcflex => 1 / fc, :cpie => inflation, :pinf => inflation,
        :r => r * inflation, :rrflex => r, :dw => w, :wnew => w, :gy => pars[:cg],
        :gam1 => gam, :gam2 => gam / fc, :gam3 => gam, :gamw1 => gamw1,
        :gamw2 => gamw1 * w / wm, :gamw3 => gamw3, :robs => 100 * (r * inflation - 1),
        :labobs => pars[:constelab], :pinfobs => pars[:constepinf])
    for (key, v) in pairs((k=k, kp=growth*k, lab=lab, c=c, inve=(growth-1+d)*k,
                            rk=rk, w=w, y=y, xi=xi, afuncD=rk))
        ss[key] = ss[Symbol(key, "flex")] = v
    end
    for key in (:a, :b, :ms, :qs, :qsaux, :spinf, :sw, :zcap, :zcapflex, :pk, :pkflex,
                :Pratio, :dp, :pdot, :pdotl, :wdot, :wdotl)
        ss[key] = one(eltype(p))
    end
    for key in (:Sfunc, :Sfuncflex, :SfuncD, :SfuncDflex, :afunc, :afuncflex, :epinfma, :ewma, :ygap)
        ss[key] = zero(eltype(p))
    end
    for key in (:dy, :dinve, :dc, :dwobs)
        ss[key] = pars[:ctrend]
    end
    values = [ss[key] for key in vcat(model.var, model.calibration_equations_parameters)]
    if report !== nothing
        if eltype(p) == BigFloat
            residual = precision_residual(model, p, values)
        else
            residual = zero(values)
            model.SS_check_func(residual, p, values)
        end
        err = maximum(abs, residual)
        report["ss_error"] = isfinite(Float64(err)) ? Float64(err) : nothing
        err <= 1e-10 || error("Julia analytical equilibrium residual exceeds tolerance")
    end
    values
end

function check_tail_equilibria(model, design, output)
    # Compare the two residual maps off equilibrium, not just at a root.
    p0 = copy(model.parameter_values)
    v0 = hlt_balanced_growth(model, p0)
    v0 .+= 1e-5 .* sin.(eachindex(v0))
    reference = zero(v0)
    model.SS_check_func(reference, p0, v0)
    actual = precision_residual(model, BigFloat.(p0), BigFloat.(v0))
    println("Off-root evaluator difference: ", Float64(maximum(abs, actual - reference)))
    @assert maximum(abs, actual - reference) < 1e-10
    open(output, "w") do io
        for draw in design["draws"]
            p = copy(model.parameter_values)
            for (key, value) in draw["parameters"]
                p[only(findall(==(Symbol(key)), model.parameters))] = value
            end
            result = Dict{String,Any}("draw" => draw, "variables" => string.(model.var))
            for bits in (53, 1024, 4096)
                report = Dict{String,Any}()
                setprecision(BigFloat, bits) do
                    try
                        ss = hlt_balanced_growth(model, bits == 53 ? p : BigFloat.(p); report=report)
                        levels = ss[1:length(model.var)]
                        rounded = Float64.(levels)
                        report["overflow"] = string.(model.var[.!isfinite.(rounded)])
                        report["underflow"] = string.(model.var[(rounded .== 0) .& (levels .!= 0)])
                        report["log_output"] = Float64(log(levels[only(findall(==(:y), model.var))]))
                        if isempty(report["overflow"]) && isempty(report["underflow"])
                            report["steady"] = rounded
                        end
                        report["status"] = "ok"
                    catch err
                        (err isa InterruptException || err isa StackOverflowError) && rethrow()
                        report["status"] = sprint(showerror, err)
                    end
                end
                result[string(bits)] = report
            end
            println(io, JSON.json(result))
            flush(io)
            println(draw["id"], " ", result["1024"]["status"])
        end
    end
end

# Promote both the primal and the partials before forming the Jacobian.
wide_value(x::Float64) = BigFloat(x)
wide_value(x::ForwardDiff.Dual{Tag,Float64,N}) where {Tag,N} =
    convert(ForwardDiff.Dual{Tag,BigFloat,N}, x)

function normalized_levels(model, p, values, report)
    pars = Dict(zip(model.parameters, p))
    scale = values[only(findall(==(:y), model.var))] / values[only(findall(==(:lab), model.var))]
    report === nothing || (report["log_productivity"] = Float64(log(scale)))
    markup = pars[:clandaw]
    power = markup / (markup - 1) - pars[:curvw]
    goods = (:y, :yflex, :k, :kflex, :kp, :kpflex, :c, :cflex, :inve, :inveflex,
             :w, :wflex, :dw, :wnew, :gam1, :gam2, :gam3)
    function unit(name)
        name in goods && return scale
        name in (:xi, :xiflex) && return scale^(-pars[:csigma])
        name == :gamw1 && return scale^power
        name == :gamw2 && return scale^(power + 1)
        one(scale)
    end
    values ./ unit.(model.var)
end

function scaled_solution(model, p; report=nothing, analytical=false, balanced=false, wide_jac=false,
                         normalized=false)
    opts = MacroModelling.merge_calculation_options(quadratic_matrix_equation_algorithm=:schur)
    if normalized
        wide_jac && balanced || error("Normalized coordinates require the wide Jacobian")
        if report !== nothing
            setprecision(4096) do
                hlt_balanced_growth(model, BigFloat.(p); report=report)
            end
        end
    elseif analytical
        if balanced && report !== nothing
            # Keep the original absolute test on an independently evaluated
            # high-precision equilibrium before working in balanced coordinates.
            precise = setprecision(4096) do
                hlt_balanced_growth(model, BigFloat.(p); report=report)
            end
            converted = Float64.(precise)
            all(isfinite, converted) || error("Equilibrium overflows Float64")
            any((converted .== 0) .& (precise .!= 0)) && error("Equilibrium underflows Float64")
            ss = hlt_balanced_growth(model, p)
            discrepancy = maximum(abs.(ss - converted) ./ max.(abs.(converted), floatmin()))
            report["relative_ss_error"] = discrepancy
            discrepancy < 1e-10 || error("Float64 steady state differs from high precision")
        else
            ss = hlt_balanced_growth(model, p; report=report)
        end
    else
        ss, (residual, _) = MacroModelling.get_NSSS_and_parameters(model, p; opts=opts)
        report === nothing || (report["ss_error"] = isfinite(residual) ? residual : nothing)
        residual <= opts.tol.NSSS_acceptance_tol || error("Julia steady state failed")
    end
    if wide_jac
        params = wide_value.(p)
        ss = hlt_balanced_growth(model, params)
        J = precision_jacobian(model, params, ss)
    else
        J = MacroModelling.calculate_jacobian(p, ss, model)
    end
    T = model.timings
    n, ns, nf = T.nVars, T.nPast_not_future_and_mixed, T.nFuture_not_past_and_mixed
    state, lead = T.past_not_future_and_mixed_idx, T.future_not_past_and_mixed_idx
    values = ss[1:n]
    level_names = (:gamw1, :gamw2, :gamw3, :gam1, :gam2, :gam3, :xi, :xiflex,
                   :lab, :labflex, :w, :wflex, :dw, :wnew, :y, :yflex, :k, :kflex,
                   :kp, :kpflex, :inve, :inveflex, :c, :cflex, :rk, :rkflex, :afuncD,
                   :afuncDflex, :mc, :gy)
    units = [name in level_names ? ForwardDiff.value(values[i]) : 1.
             for (i, name) in enumerate(model.var)]
    inputs = vcat(units[state], ones(T.nExo))
    J = J .* transpose(vcat(units[lead], units, inputs))
    J = J ./ maximum(abs, ForwardDiff.value.(J); dims=2)
    if normalized
        # Only now change reporting units. The relative policy is invariant
        # and the seven measured variables have not been rescaled.
        values = normalized_levels(model, params, values, report)
        units = [name in level_names ? ForwardDiff.value(values[i]) : 1.
                 for (i, name) in enumerate(model.var)]
    end
    if wide_jac
        J = convert.(eltype(p), J)
        values = convert.(eltype(p), values)
        units = Float64.(units)
    end
    if balanced && report !== nothing
        report["units"] = units
        report["wide_jacobian"] = wide_jac
    end
    if report !== nothing
        # Unreduced first-order pencil: [y(t); y_p(t-1)] -> [y(t+1); y_p(t)].
        # This count does not rely on the package's policy extraction.
        Ivar = Matrix{Float64}(I, n, n)
        E = [-J[:, nf+1:nf+n+ns]; Ivar[state, :] zeros(ns, ns)]
        D = [J[:, 1:nf] * Ivar[lead, :] zeros(n, ns); zeros(ns, n) I(ns)]
        qz = schur(E, D)
        report["stable"] = count(abs.(qz.α) .< abs.(qz.β))
        report["expected"] = ns
        report["min_gap"] = minimum(abs.(abs.(qz.α) .- abs.(qz.β)) ./ (abs.(qz.α) .+ abs.(qz.β)))
    end
    policy, _, success = MacroModelling.calculate_first_order_solution(J; T=T, opts=opts)
    balanced && return values, policy, success
    values, (policy .* units) ./ transpose(inputs), success
end

function score(f, p, i)
    # Fourth-order central differences of Julia's Schur likelihood. Scale the
    # step down for small shock standard deviations and near-unit AR roots.
    h = 2e-4 * min(max(abs(p[i]), 0.01), max(abs(1 - p[i]), 0.001), 1.0)
    function at(k)
        q = copy(p)
        q[i] += k * h
        f(q)
    end
    (8 * (at(1) - at(-1)) - (at(2) - at(-2))) / (12 * h)
end

function export_wide(model, design, output, indices, base, obs, matrix, contributions, mode)
    # No finite differences of the ordinary filter here: on the wide prior
    # that filter may already lose precision at the unperturbed point.
    vars = string.(model.var)
    scaled = mode != "--wide"
    normalized = mode == "--normalized"
    wide_jac = mode == "--wide-jacobian" || normalized
    balanced = mode == "--balanced" || wide_jac
    analytical = mode == "--analytical" || balanced
    solution = scaled ? ((m, q) -> scaled_solution(m, q; analytical=analytical, balanced=balanced,
                                                   wide_jac=wide_jac, normalized=normalized)) : ordinary_solution
    scaled && ordinary_solution(model, base)
    inputs = vcat(vars[model.timings.past_not_future_and_mixed_idx] .* "₍₋₁₎",
                  string.(model.exo) .* "₍ₓ₎")
    open(output, "w") do io
        for (i, draw) in enumerate(design["draws"])
            p = copy(base)
            for (key, value) in draw["parameters"]
                p[only(findall(==(Symbol(key)), model.parameters))] = value
            end
            result = Dict{String,Any}("draw" => draw, "names" => design["names"],
                "variables" => vars, "inputs" => inputs)
            stage = "solution"
            try
                ss, policy, ok = scaled ? scaled_solution(model, p; report=result,
                    analytical=analytical, balanced=balanced, wide_jac=wide_jac,
                    normalized=normalized) : solution(model, p)
                ok && all(isfinite, ss) && all(isfinite, policy) || error("Julia solve failed")
                result["steady"] = ss
                result["policy"] = [policy[k, :] for k in axes(policy, 1)]
                stage = "filter"
                periods = factor_filter(model, p, obs, matrix; solution=solution)
                all(isfinite, periods) || error("Nonfinite square-root likelihood")
                result["factor_periods"] = periods
                stage = "gradient"
                grad = ForwardDiff.gradient(p[indices]) do x
                    q = convert(Vector{eltype(x)}, p)
                    q[indices] = x
                    sum(factor_filter(model, q, obs, matrix; solution=solution))
                end
                all(isfinite, grad) || error("Nonfinite score")
                result["factor_gradient"] = grad
                result["status"] = "ok"
            catch err
                (err isa InterruptException || err isa StackOverflowError) && rethrow()
                result["status"] = stage
                result["detail"] = sprint(showerror, err)
            end
            if !scaled && result["status"] == "ok"
                try
                    ll = sum(contributions(p))
                    result["ordinary_total"] = isfinite(ll) ? ll : nothing
                catch err
                    err isa InterruptException && rethrow()
                    result["ordinary_error"] = sprint(showerror, err)
                end
            end
            println(io, JSON.json(result))
            flush(io)
            println("Julia ", i, "/", length(design["draws"]), " ", draw["id"], " ", result["status"])
            flush(stdout)
        end
    end
end

function export_cases(model, case, design, output, mode)
    mode == "--precision" && return check_tail_equilibria(model, design, output)
    obs = Symbol.(case["observables"])
    matrix = reduce(vcat, [reshape(Float64.(row), 1, :) for row in case["observations"]])
    data = KeyedArray(matrix; Variable=obs, Time=collect(axes(matrix, 2)))
    indices = Int.(indexin(Symbol.(design["names"]), model.parameters))
    base = Float64.(model.parameter_values)
    contributions(p) = MacroModelling.get_loglikelihood_per_period(
        model, data, p; algorithm=:first_order, filter=:kalman,
        quadratic_matrix_equation_algorithm=:schur, initial_covariance=:theoretical,
        presample_periods=0, verbose=false)
    mode != "standard" && return export_wide(model, design, output, indices, base, obs, matrix,
                                             contributions, mode)
    open(output, "w") do io
        for draw in design["draws"]
            p = copy(base)
            for (key, value) in draw["parameters"]
                p[only(findall(==(Symbol(key)), model.parameters))] = value
            end
            policy = get_solution(model; parameters=p, algorithm=:first_order,
                quadratic_matrix_equation_algorithm=:schur, silent=true, verbose=false)
            periods = contributions(p)
            length(periods) == size(matrix, 2) || error("Unexpected filter length")
            fd = [score(q -> sum(contributions(q)), p, i) for i in indices]
            gradient = ForwardDiff.gradient(p[indices]) do x
                q = convert(Vector{eltype(x)}, p)
                q[indices] = x
                sum(contributions(q))
            end
            factor_periods = factor_filter(model, p, obs, matrix)
            factor_gradient = ForwardDiff.gradient(p[indices]) do x
                q = convert(Vector{eltype(x)}, p)
                q[indices] = x
                sum(factor_filter(model, q, obs, matrix))
            end
            all(isfinite, policy) && all(isfinite, periods) && all(isfinite, gradient) &&
                all(isfinite, factor_periods) && all(isfinite, factor_gradient) ||
                error("Non-finite reference at $(draw["id"])")
            # Explicit rows avoid relying on JSON's multidimensional array convention.
            raw = Array(policy)
            println(io, JSON.json(Dict(
                "draw" => draw, "names" => design["names"],
                "variables" => string.(axiskeys(policy, 2)),
                "inputs" => string.(axiskeys(policy, 1)[2:end]),
                "steady" => raw[1, :], "policy" => [raw[2:end, i] for i in axes(raw, 2)],
                "factor_periods" => factor_periods, "factor_gradient" => factor_gradient,
                "periods" => vec(periods), "gradient" => gradient, "finite_difference" => fd)))
            flush(io)
            println("Julia ", draw["id"], " loglikelihood=", sum(periods))
            flush(stdout)
        end
    end
end

function main(design_path, output, mode="standard")
    mode in ("standard", "--wide", "--scaled", "--analytical", "--precision", "--balanced",
             "--wide-jacobian", "--normalized") || error("Unknown export mode")
    BLAS.set_num_threads(1)
    payload = JSON.parsefile(joinpath(@__DIR__, "results", "test_payloads.json"))
    case = only(filter(c -> c["name"] == "medium_sw07_hlt", payload["cases"]))
    Base.include(Main, joinpath(@__DIR__, "model_sources", "Smets_Wouters_2007_HLT.jl"))
    model = Base.invokelatest(() -> getfield(Main, Symbol(case["model_symbol"])))
    Base.invokelatest(export_cases, model, case, JSON.parsefile(design_path), output, mode)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
