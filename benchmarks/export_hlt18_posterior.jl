# Export the trusted Julia T265 experiment for a private, read-only density replay.
using JSON, SHA, Serialization, Statistics

length(ARGS) == 3 || error("Usage: export_hlt18_posterior.jl JULIA_ROOT RUN_DIR OUTPUT.json")
root, run, dest = abspath.(ARGS)
utils = joinpath(root, "scripts", "hlt_surrogate")
include(joinpath(utils, "hlt_sep_surrogate_nn_utils.jl"))
include(joinpath(utils, "parameter_config.jl"))

digest(path) = open(io -> bytes2hex(sha256(io)), path)
rows(A) = collect(eachrow(A))

function export_replay()
    manifest = read(joinpath(run, "PRODUCTION_MANIFEST.md"), String)
    paths = Dict(m[1] => joinpath(root, m[2]) for m in
                 eachmatch(r"^- (Data|Gate|Surrogate): `([^`]+)`"m, manifest))
    summary = read(joinpath(run, "HEADLINE_18PARAM_CURRENTROM_4CHAIN_SUMMARY.md"), String)
    expected = Dict(m[2] => m[1] for m in eachmatch(r"^([a-f0-9]{64})  (chain_seed.*\.jls)$"m, summary))
    length(expected) == 8 || error("Missing or duplicate Julia chain hashes")
    data, gate, bundle = (deserialize(paths[k]) for k in ("Data", "Gate", "Surrogate"))
    f, meta = bundle["frozen"], bundle["meta"]
    @assert size(data["obs_data"]) == (7, 265)
    @assert all(data[k] == meta[k] for k in ("theta_names", "state_names", "observables"))
    @assert f.d_out == 7 && f.d_in == 69 && length(meta["shock_names"]) == 7
    @assert all(==(1.0), data["shock_sigmas"]) && data["theta_true"] === nothing
    specs = get_phase1_18param_specs()
    @assert [s.name for s in specs] == data["theta_names"]
    prior = [Dict("family"=>s.prior_type, "args"=>collect(values(s.prior_params)),
                  "bounds"=>collect(s.bounds)) for s in specs]
    obs_sigma = max.(data["obs_sigma"], 2 .* bundle["validation_rmse"], 0.1)
    layers = Dict(k => rows(getproperty(f,k)) for k in (:W1,:W2,:W3))
    nn = Dict("weights"=>layers, "biases"=>[f.b1, f.b2, f.b3],
              "activation"=>get_activation(f), "norm"=>[f.norm.μX, f.norm.σX, f.norm.μY, f.norm.σY],
              "rom_mode"=>meta["rom_mode"], "rmse"=>bundle["validation_rmse"])
    gate_info = Dict{String,Any}(k => gate[k] for k in ("use_eps", "use_y", "tau_eps", "tau_y"))
    for k in ("e_stats","f_stats")
        gate_info[k] = vec(gate[k])[1:265]
    end
    sources = Dict(k=>digest(v) for (k,v) in paths)
    model = joinpath(root, "models", "Smets_Wouters_2007_HLT.jl")
    sources["model"] = digest(model)
    sources["model_trimmed"] = bytes2hex(sha256(join(rstrip.(readlines(model)), "\n")))
    sources["prior"] = digest(joinpath(utils, "parameter_config.jl"))
    sources["summary"] = bytes2hex(sha256(summary))
    chains = Any[]
    for branch in ("fullnn", "lineargate"), seed in 20260721:20260724
        name = "chain_seed$seed/hmc_currentrom_18p_$(branch)_500x1000.jls"
        path = joinpath(run, name)
        digest(path) == expected[name] || error("Chain hash mismatch: $name")
        c = deserialize(path)
        @assert c["seed"] == seed && c["T_obs"] == 265
        @assert c["n_adapt"] == 500 && c["n_samples"] == 1000
        @assert c["disable_nn_correction"] == (branch == "lineargate")
        @assert string(c["rom_theta_mode"]) == "current" && c["nn_correction_scale"] == 0.25
        @assert c["max_depth"] == 8 && c["target_accept"] == 0.90
        @assert c["prior_bounds"] == [s.bounds for s in specs] && c["obs_sigma"] == obs_sigma
        @assert all(c[k] == data[k] for k in ("theta_names","observables","state_names"))
        @assert (c["inv_maxit"], c["inv_tol"], c["inv_lambda"]) == (10,1e-6,1e-4)
        @assert (c["refine_maxit"], c["refine_tol"], c["refine_max_step_std"],
                 c["refine_min_alpha"]) == (1,1e-4,2.0,1e-3)
        @assert size(c["chain_full"]) == (1500,18) && c["chain_full"][501:end,:] == c["chain"]
        @assert length(c["stats"]) == length(c["samples_unc"]) == 1500
        stats = c["stats"][501:end]
        @assert all(!s.is_adapt for s in stats)
        @assert count(s->s.numerical_error, stats) == c["n_divergent"]
        @assert getproperty.(stats, :tree_depth) == c["tree_depths"]
        @assert getproperty.(stats, :acceptance_rate) == c["acceptance_rates"]
        @assert vec(mean(c["chain"], dims=1)) ≈ c["theta_post_mean"]
        push!(chains, Dict("branch"=>branch, "seed"=>seed, "sha256"=>expected[name],
            "draws"=>rows(c["chain"]), "logits"=>c["samples_unc"][501:end],
            "density"=>getproperty.(stats, :log_density), "divergences"=>c["n_divergent"],
            "cap"=>count(==(8), c["tree_depths"]), "acceptance"=>mean(c["acceptance_rates"]),
            "mean"=>c["theta_post_mean"], "ll_mean"=>c["ll_post_mean"], "lp_mean"=>c["lp_post_mean"]))
        println("Verified ", name)
    end
    record = Dict("sources"=>sources, "chains"=>chains, "prior"=>prior, "nn"=>nn,
        "observations"=>rows(data["obs_data"]), "s0"=>data["s0"], "sigma"=>obs_sigma,
        "gate"=>gate_info, "shocks"=>meta["shock_names"], "names"=>data["theta_names"],
        "states"=>data["state_names"], "observables"=>data["observables"])
    mkpath(dirname(dest))
    open(dest * ".tmp", "w") do io
        JSON.print(io, record)
    end
    mv(dest * ".tmp", dest; force=true)
    println("Wrote private replay: ", dest)
end

export_replay()
