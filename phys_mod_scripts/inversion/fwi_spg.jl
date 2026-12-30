# /home/kerim/share/app/.julia/conda/3/x86_64/lib/libpython3.12.so.1.0
# /home/kerim/share/app/.julia/conda/3/x86_64/bin/python

# DON'T FORGET TO SET ==========
# export OMP_NUM_THREADS=<NUMER>
# IN ~/.bashrc =================

dir_logs = "/home/$(ENV["USER"])/kerim/logs"
mkpath(dir_logs)
cd(dir_logs)

using Distributed
# using ClusterManagers
using SlurmClusterManager

include("$(@__DIR__)/../utils.jl")

ENV["JULIA_WORKER_TIMEOUT"] = "600" # (sec JULIA_WORKER_TIMEOUT automatically passed to workers)

# addprocs(SlurmManager(2), account="2412-026-001", nodes=2)
# addprocs(SlurmManager(16), account="2412-026-001", nodelist="ds22,ds23")
# addprocs(SlurmManager(4), account="2412-026-001", nodelist="ds22,ds23")
# addprocs(SlurmManager(1), account="2412-026-001", nodes="1", mincpus=12)
# @async addprocs(SlurmManager(32), 
#         account="2412-026-001", 
#         reservation="2412-026",
#         partition="ds",
#         nodes=8,
#         ntasks_per_node=4,
#         cpus_per_task=14,
#         mem_per_cpu="8G",
#         time="30-00",
#         )
@async addprocs(SlurmManager())
#addprocs(4)

@info "STARTED"

hosts = []
pids = []
for i in workers()
	host, pid = fetch(@spawnat i (gethostname(), getpid()))
    @info "host: $host, pid: $pid"
	push!(hosts, host)
	push!(pids, pid)
end

@everywhere using Statistics, Random, LinearAlgebra, Interpolations, DelimitedFiles, Distributed
@everywhere using JUDI, SlimOptim, NLopt, HDF5, SegyIO, Plots, ImageFiltering
@everywhere using SetIntersectionProjection
@everywhere using JUDI.FFTW, Zygote, Flux

############# INITIAL DATA #############
modeling_type = "bulk"    # slowness, bulk
frq = 0.012 # kHz
# nb = 30  # number of attenuation points
nb = 45  # number of attenuation points

# JUDI options
# buffer_size = 640f0    # limit model (meters) even if 0 buffer makes reflections from borders that does't hurt much the FWI result
# buffer_size = 800f0
# buffer_size = 1000f0
# buffer_size = 1300f0
buffer_size = 1500f0
# buffer_size = 2000f0
# buffer_size = 3500f0

seabed = 50  # [m]
# seabed = 100  # [m]
# seabed = 300  # [m]
# seabed = 500  # [m]
# seabed = 1500  # [m]

prestk_dir = "$(@__DIR__)/../data/trim_segy/"
prestk_file = "shot"
# dir_out = "$(@__DIR__)/../data/fwi_spg_$(modeling_type)/$(frq)Hz_nb$(nb)/"
# dir_out = "$(@__DIR__)/../data/fwi_spg_$(modeling_type)/$(frq)Hz_nb$(nb)_no_mute/"
dir_out = "$(@__DIR__)/../data/fwi_spg_$(modeling_type)/$(frq)Hz_nb$(nb)_buffer$(Int(round(buffer_size)))m_seabed$(Int(round(seabed)))m_precon/"
# dir_out = "$(@__DIR__)/../data/fwi_spg_$(modeling_type)/$(frq)Hz_nb$(nb)_illum/"
# dir_out = "$(@__DIR__)/../data/fwi_spg_$(modeling_type)/$(frq)Hz_frq_domain/"

# model_file = "$(@__DIR__)/../data/init_model.h5"
# model_file = "$(@__DIR__)/../data/init_model_30m.h5"
# model_file = "$(@__DIR__)/../data/fwi_spg_bulk/0.005Hz_nb30_buffer1500m_seabed50m_precon/model 6.h5"
# model_file = "$(@__DIR__)/../data/fwi_spg_bulk/0.005Hz_nb30_buffer1500m_seabed50m_precon/model 4.h5"
model_file = "$(@__DIR__)/../data/fwi_spg_bulk/0.008Hz_nb30_buffer1500m_seabed50m_precon/model 8.h5"
# model_file = "$(@__DIR__)/../data/fwi_spg_bulk/0.008Hz_nb30_buffer1500m_seabed1500m_precon/model 15.h5"
# model_file = "$(@__DIR__)/../data/fwi_spg_bulk/0.015Hz_nb40_buffer1300m_seabed1500m_precon/model 12.h5"
# model_file = "$(@__DIR__)/../data/fwi_spg_bulk/0.005Hz_nb30_buffer1500m_seabed50m_precon/model 6.h5"
# model_file = "$(@__DIR__)/../data/fwi_spg_bulk/0.008Hz_nb30_buffer1500m_seabed1500m_precon/model 8.h5"
# model_file = "$(@__DIR__)/../data/fwi_spg_bulk/0.012Hz_nb30_buffer1500m_seabed1500m_precon/model 4.h5"
# model_file = "$(@__DIR__)/../data/fwi_spg_bulk/0.016Hz_nb40_buffer1300m_seabed1500m_precon/model 6.h5"
# model_file = "$(@__DIR__)/../data/fwi_spg_bulk/0.005Hz_nb70_buffer3500m_precon/model 6.h5"
model_file_out = "model"

# use original wavelet file 
wavelet_file = "$(@__DIR__)/../data/source_signal.txt" # dt=1, skip=25, inverse_phase=false
wavelet_skip_start = 0    # 0 [lines] for raw source and 0 for deghosted source
wavelet_dt = 2.5          # 1 [ms] for raw source and 4 [ms] for deghosted source
inverse_phase = false

segy_depth_key_src = "SourceSurfaceElevation"
segy_depth_key_rec = "RecGroupElevation"

############# INITIAL PARAMS #############
# water velocity, km/s
global vwater = 3.6

# water density, g/cm^3
global rhowater = 1.02

# prepare folder for output data
mkpath(dir_out)

# Load data and create data vector
container = segy_scan(prestk_dir, prestk_file, ["SourceX", "SourceY", "GroupX", "GroupY", "RecGroupElevation", "SourceSurfaceElevation", "dt"])
d_obs = judiVector(container; segy_depth_key = segy_depth_key_rec)

srcx = Float32.(get_header(container, "SourceX")[:,1])
grpx = Float32.(get_header(container, "GroupX")[:,1])
min_src_x = minimum(srcx)./1000f0
max_src_x = maximum(srcx)./1000f0
min_grp_x = minimum(grpx)./1000f0
max_grp_x = maximum(grpx)./1000f0
min_x = minimum([min_src_x, min_grp_x])
max_x = maximum([max_src_x, max_grp_x])

# Load starting model (mlog - slowness built with Vs from logs; mvsp - built from VSP)
fid = h5open(model_file, "r")
n, d, o = read(fid, "n", "d", "o")
m0 = Float32.(read(fid, "m"))



# m0 = permutedims(m0, [3, 2, 1])



close(fid)

n = Tuple(Int64(i) for i in n)
d = Tuple(Float32(i) for i in d)
o = Tuple(Float32(i) for i in o)

# ============ MAKE STARTING MODEL DENSER ============
dense_factor = 1.5625                # make model n-times denser to achieve better stability
# dense_factor = 2f0
# dense_factor = 1.6

i_dense = 1f0:1f0/Float32(dense_factor):size(m0)[1]
j_dense = 1f0:1f0/Float32(dense_factor):size(m0)[2]
k_dense = 1f0:1f0/Float32(dense_factor):size(m0)[3]

m0_itp = interpolate(m0, BSpline(Linear()))
m0 = m0_itp(i_dense, j_dense, k_dense)
n = size(m0)
d = Tuple(Float32(i/dense_factor) for i in d)

# ============ MAKE STARTING MODEL DENSER ============
if modeling_type == "slowness"
    model0 = Model(n, d, o, m0, nb=nb)
elseif modeling_type == "bulk"
    rho0 = rho_from_slowness(m0)
    model0 = Model(n, d, o, m0, rho=rho0, nb=nb)
end

@info "size(m0): $(size(m0))"
@info "size(rho0): $(size(rho0))"

# # ============ SMOOTH STARTING MODEL ============
# model0.m.data = imfilter(Float32, model0.m.data, Kernel.gaussian((3,3,3)))
# # ============ SMOOTH STARTING MODEL ============

@info "modeling_type: $modeling_type"
@info "n: $n"
@info "d: $d"
@info "o: $o"

x = (o[1]:d[1]:o[1]+(n[1]-1)*d[1])./1000f0
y = (o[2]:d[2]:o[2]+(n[2]-1)*d[2])./1000f0
z = (o[3]:d[3]:o[3]+(n[3]-1)*d[3])./1000f0

global seabed_ind = Int.(round.(seabed./d[end])) + 1
@info "seabed_ind: $(seabed_ind)"
# if modeling_type == "slowness"
#     model0.m[:,:,1:seabed_ind] .= (1/vwater)^2
# elseif modeling_type == "bulk"
#     model0.m[:,:,1:seabed_ind] .= (1/vwater)^2
#     model0.rho[:,:,1:seabed_ind] .= rhowater
# end

# Set up wavelet and source vector
src_geometry = Geometry(container; key = "source", segy_depth_key = segy_depth_key_src)

# sampling frequency
fs = 1000f0/src_geometry.dt[1]
# Nyquist frequency
f_nyq = fs/2f0

responsetype = Lowpass(frq*1000f0; fs=fs)
designmethod = Butterworth(8)

# setup wavelet
wavelet_raw = readdlm(wavelet_file, skipstart=wavelet_skip_start)
itp = LinearInterpolation(0:wavelet_dt:wavelet_dt*(length(wavelet_raw)-1), wavelet_raw[:,1], extrapolation_bc=0f0)
wavelet = Matrix{Float32}(undef,src_geometry.nt[1],1)
# wavelet[:,1] = itp(0:src_geometry.dt[1]:src_geometry.t[1])
wavelet[:,1] = filt(digitalfilter(responsetype, designmethod), itp(0:src_geometry.dt[1]:src_geometry.t[1]))
if inverse_phase
    wavelet[:,1] = wavelet[:,1] * (-1f0)
end

q = judiVector(src_geometry, wavelet)

# Data muters (t0 somehow can't be 0)
Ml_ref = judiDataMute(q.geometry, d_obs.geometry, vp=3600f0, t0=0.70f0, mode=:reflection, taperwidth=8) # keep reflections
Ml_tur = judiDataMute(q.geometry, d_obs.geometry, vp=3600f0, t0=0.70f0, mode=:turning, taperwidth=8)    # keep turning waves

# Bandpass filter
Ml_freq = judiFilter(d_obs.geometry, 0.001, frq*1000f0)
Mr_freq = judiFilter(q.geometry, 0.001, frq*1000f0)

# Bound constraints
vmin = 3.4  # 1.2
vmax = 7.8 # 5.2
vBoundCoef = 0.8
kr = 10

# Slowness squared [s^2/km^2]
mmin = (1f0 ./ vmax).^2
mmax = (1f0 ./ vmin).^2
mminArr = ones(Float32, size(model0)) .* mmin
mmaxArr = ones(Float32, size(model0)) .* mmax
# mminArr = model0.m.data * (1f0-vBoundCoef)
# mmaxArr = model0.m.data * (1f0+vBoundCoef)
# mminArr = imfilter(model0.m.data * (1f0-vBoundCoef), Kernel.gaussian(kr))
# mmaxArr = imfilter(model0.m.data * (1f0+vBoundCoef), Kernel.gaussian(kr))
# ind = model0.m .< mminArr
# mminArr[ind] .= model0.m[ind]
# ind = model0.m .> mmaxArr
# mmaxArr[ind] .= model0.m[ind]

############# FWI #############
# JUDI options
global jopt = JUDI.Options(
    IC = "fwi",
    limit_m = true,
    buffer_size = buffer_size,
    optimal_checkpointing=false,
    # subsampling_factor=2,
    subsampling_factor=4,
    # frequencies=[[0.005] for i in range(1,d_obs.nsrc)],
    # frequencies=[collect(range(0.002, frq, 10)) for i in range(1,d_obs.nsrc)],
    # frequencies = Array{Any}(undef, d_obs.nsrc),
    free_surface=true,  # free_surface is ON to model multiples as well
    space_order=16)     # increase space order for > 12 Hz source wavelet

# nfreq = 10
# q_dist = generate_distribution(q)
# # jopt.dft_subsampling_factor = 8
# for k=1:d_obs.nsrc
#     jopt.frequencies[k] = select_frequencies(q_dist; fmin=0.002, fmax=frq, nf=nfreq)
# end

# optimization parameters
niterations = 20
count = 0
fhistory = Vector{Float32}(undef, 0)
mute_reflections = false
mute_turning = false

# SETUP CONSTARAINTS
options=PARSDMM_options()
options.FL=Float32
options=default_PARSDMM_options(options,options.FL)
constraint = Vector{SetIntersectionProjection.set_definitions}()

F = judiModeling(model0, q.geometry, d_obs.geometry; options=jopt)
J = judiJacobian(F(model0), q)
# J = judiJacobian(F(model0), Mr_freq*q)
# Il = inv(judiIllumination(model0; mode="uv"))

Dm = judiDepthScaling(model0)
# Tm = judiTopmute(model0.n; wb=seabed_ind,taperwidth=3) # no method matching judiTopmute(::Tuple{Int64, Int64, Int64}; wb::Int64, taperwidth::Int64) 
# judiTopmute(::NTuple{N, Integer}, !Matched::Integer, !Matched::Integer) where N got unsupported keyword arguments "wb", "taperwidth"
Il = inv(judiIllumination(model0))

# m_update = model0.m
# grad = ones(Float32, size(model0))


# Optimization parameters
# batchsize = 20
batchsize = d_obs.nsrc
# batchsize = 1

# NLopt objective function
@everywhere function objective_function(m_update)

    global x, y, z, count, jopt, seabed_ind;
    count += 1

    @info "mute_reflections: $mute_reflections"
    @info "mute_turning: $mute_turning"

    m_update = reshape(m_update, size(model0))

    ind = m_update .< mminArr
    m_update[ind] .= mminArr[ind]
    ind = m_update .> mmaxArr
    m_update[ind] .= mmaxArr[ind]

    # Update model
    model0.m .= Float32.(m_update)
    if modeling_type == "bulk"
        model0.rho .= Float32.(reshape(rho_from_slowness(model0.m), size(model0)))
        # model0.rho[:,:,1:seabed_ind] .= rhowater
    end

    # Select batch and calculate gradient
    # Subsampling the number of sources should in practice never be used for second order methods such as SPG.
    # get_data(d_obs) is a temporal solution as Ml_freq doesn't work yet with SeisCon
    global indsrc = randperm(d_obs.nsrc)[1:batchsize]
    # global indsrc = 500
    if mute_reflections
        d0 = F(model0)[indsrc]*q[indsrc]
        r = Ml_tur[indsrc]*d0 - Ml_tur[indsrc]*d_obs[indsrc]
        # gradient = Il*J'[indsrc] * r
        gradient = J'[indsrc] * r
        fval = .5*norm(r)^2
    elseif mute_turning
        d0 = F(model0)[indsrc]*q[indsrc]
        r = Ml_ref[indsrc]*d0 - Ml_ref[indsrc]*d_obs[indsrc]
        # gradient = Il*J'[indsrc] * r
        gradient = J'[indsrc] * r
        fval = .5*norm(r)^2
    else
        # fval, gradient = fwi_objective(model0, Mr_freq[indsrc]*q[indsrc], Ml_freq[indsrc]*d_obs[indsrc], options=jopt, misfit=myloss)
        # fval, gradient = fwi_objective(model0, Mr_freq[indsrc]*q[indsrc], Ml_freq[indsrc]*d_obs[indsrc], options=jopt)
        # fval, gradient = fwi_objective(model0, q[indsrc], d_obs[indsrc], options=jopt, model_precon=[Il])
        fval, gradient = fwi_objective(model0, q[indsrc], d_obs[indsrc], options=jopt)
        gradient = Dm*Il*gradient
        # d0 = F(model0)[indsrc]*q[indsrc]
        # r = d0 - d_obs[indsrc]
        # # gradient = Il*J'[indsrc] * r
        # gradient = J'[indsrc] * r
        # fval = .5*norm(r)^2
    end
    println("size(model0): $(size(model0))")
    gradient = reshape(gradient, size(model0))
    gradient = .125f0*gradient/maximum(abs.(gradient))  # scale for line search

    # # Filter vertical linear events
    # gradient_filt = permutedims(gradient, (3,1,2))
    # gradient_filt = SeisFKFilter3D(gradient_filt, dt=Float32(d[3]), dx=Float32(d[1]), dy=Float32(d[2]), va=Float32(-0.5), vb=Float32(-0.3), vc=Float32(0.3), vd=Float32(0.5))
    # gradient_filt = permutedims(gradient_filt, (2,3,1))

    gradient[:,:,1:seabed_ind] .= 0f0
    # gradient_filt[:,:,1:seabed_ind] .= 0f0

    push!(fhistory, fval)

    println("iteration: ", count, "\tfval: ", fval, "\tnorm: ", norm(gradient))
    # println("iteration: ", count, "\tfval: ", fval, "\tnorm: ", norm(gradient_filt))
    save_data(x,y,z,reshape(model0.m.data,size(model0)); 
            pltfile=dir_out * "FWI slowness $count",
            title="FWI slowness^2 with SPG $modeling_type: $(frq*1000)Hz, iter $count",
            colormap=cgrad(:Spectral, rev=true),
            h5file=dir_out * model_file_out * " " * string(count) * ".h5",
            h5openflag="w",
            h5varname="m")
    save_data(x,y,z,sqrt.(1f0 ./ reshape(model0.m.data,size(model0))); 
            pltfile=dir_out * "FWI $count",
            title="FWI velocity with SPG $modeling_type: $(frq*1000)Hz, iter $count",
            colormap=cgrad(:Spectral, rev=true),
            h5file=dir_out * model_file_out * " " * string(count) * ".h5",
            h5openflag="r+",
            h5varname="v")
    save_data(x,y,z,reshape(gradient.data,size(model0)); 
            pltfile=dir_out * "Gradient $count",
            title="FWI gradient with SPG $modeling_type: $(frq*1000)Hz, iter $count",
            clim=(-maximum(gradient.data)/5f0, maximum(gradient.data)/5f0),
            colormap=:bluesreds,
            h5file=dir_out * model_file_out * " " * string(count) * ".h5",
            h5openflag="r+",
            h5varname="grad")
    # save_data(x,y,z,reshape(gradient_filt,size(model0)); 
    #         pltfile=dir_out * "Gradient_filt $count",
    #         title="FWI gradient filt with SPG $modeling_type: $(frq*1000)Hz, iter $count",
    #         clim=(-maximum(gradient_filt)/5f0, maximum(gradient_filt)/5f0),
    #         colormap=:bluesreds,
    #         h5file=dir_out * model_file_out * " " * string(count) * ".h5",
    #         h5openflag="r+",
    #         h5varname="grad_filt")
    save_fhistory(fhistory; 
            h5file=dir_out * model_file_out * " " * string(count) * ".h5",
            h5openflag="r+",
            h5varname="fhistory")

    return fval, gradient
    # return fval, gradient_filt
end

println("No.  ", "fval         ", "norm(gradient)")

# Bound projection
proj(x) = reshape(median([vec(mminArr) vec(x) vec(mmaxArr)]; dims=2), size(model0))

@info "STARTED COMPUTATIONS"

# FWI with SPG
options = spg_options(verbose=3, maxIter=niterations, memory=3)
sol = spg(objective_function, model0.m.data, proj, options)

for i in workers()
	rmprocs(i)
end
