# Independent covariance recursion using high precision on a fixed Julia policy.
using LinearAlgebra, JSON

function covariance_periods(policy, states, obs, deviations)
    n = length(states)
    A, B = policy[states, 1:n], policy[states, n+1:end]
    H, D = policy[obs, 1:n], policy[obs, n+1:end]
    P = B * B'
    power = A
    for _ in 1:20
        P += power * P * power'
        power *= power
    end
    @assert norm(power, Inf) < 1e-20
    u = zeros(BigFloat, n)
    periods = BigFloat[]
    for y in eachcol(deviations)
        v = y - H * u
        F = H * P * H' + D * D'
        cross = A * P * H' + B * D'
        gain = cross / F
        u = A * u + gain * v
        P = A * P * A' + B * B' - gain * cross'
        P = (P + P') / 2
        push!(periods, -(length(obs) * log(2 * big(pi)) + logdet(F) + dot(v, F \ v)) / 2)
    end
    periods
end

function audit(row, case; scores=false)
    states = [only(findall(==(first(split(x, "₍"))), row["variables"]))
              for x in row["inputs"] if occursin("₋", x)]
    obs = Int.(indexin(case["observables"], row["variables"]))
    data = reduce(vcat, [reshape(BigFloat.(r), 1, :) for r in case["observations"]])
    deviations = data .- BigFloat.(row["steady"][obs])
    policy = reduce(vcat, [reshape(BigFloat.(r), 1, :) for r in row["policy"]])
    periods = covariance_periods(policy, states, obs, deviations)
    println(row["draw"]["id"], " high precision=", Float64(sum(periods)))
    for key in ("periods", "factor_periods")
        err = periods - BigFloat.(row[key])
        println(key, " |total error|=", Float64(abs(sum(err))), " worst period=", Float64(maximum(abs, err)))
    end
    scores || return
    # Each HLT z_e* scales a single structural innovation. Its level does
    # not enter the steady state or the transition on lagged states.
    for (j, input) in enumerate(row["inputs"])
        endswith(input, "₍ₓ₎") || continue
        name = "z_" * first(split(input, "₍"))
        idx = only(findall(==(name), row["names"]))
        scale = BigFloat(row["draw"]["parameters"][name])
        scale > 0 || error("Expected a positive shock scale")
        function at(shift)
            perturbed = copy(policy)
            perturbed[:, j] .*= 1 + shift
            sum(covariance_periods(perturbed, states, obs, deviations))
        end
        h = BigFloat("1e-12")
        score = (at(h) - at(-h)) / (2 * h * scale)
        error_abs = abs(score - row["factor_gradient"][idx])
        println(name, " score=", Float64(score), " |factor error|=", Float64(error_abs))
        flush(stdout)
        error_abs <= 1e-3 + 1e-4 * abs(score) || error("Score mismatch for $name")
    end
end

payload = JSON.parsefile(joinpath(@__DIR__, "results", "test_payloads.json"))
case = only(filter(c -> c["name"] == "medium_sw07_hlt", payload["cases"]))
scores = "--shock-scores" in ARGS
requested = Set(filter(!=("--shock-scores"), ARGS[2:end]))
isempty(requested) && error("Specify at least one reference draw ID")
for line in eachline(first(ARGS))
    row = JSON.parse(line)
    if row["draw"]["id"] in requested
        setprecision(192) do
            audit(row, case; scores=scores)
        end
        delete!(requested, row["draw"]["id"])
    end
end
isempty(requested) || error("Unknown draws: $requested")
