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

@async addprocs(SlurmManager())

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
frq = 0.015 # kHz
nb = 45  # number of attenuation points

# JUDI options
# buffer_size = 640f0    # limit model (meters) even if 0 buffer makes reflections from borders that does't hurt much the FWI result
# buffer_size = 800f0
# buffer_size = 1000f0
# buffer_size = 1300f0
buffer_size = 1500f0
# buffer_size = 2000f0
# buffer_size = 3500f0

# seabed = 50  # [m]
# seabed = 100  # [m]
# seabed = 300  # [m]
seabed = 1000  # [m]

prestk_dir = "$(@__DIR__)/../data/trim_segy/"
prestk_file = "shot"
dir_out = "$(@__DIR__)/../data/rtm_$(modeling_type)/$(frq)Hz_nb$(nb)_buffer$(Int(round(buffer_size)))m_seabed$(Int(round(seabed)))m/"

# model_file = "$(@__DIR__)/../data/init_model.h5"
# model_file = "$(@__DIR__)/../data/fwi_spg_bulk_FINAL/0.03Hz_nb40_buffer640m_seabed1500m_precon/model 10.h5"
# model_file = "$(@__DIR__)/../data/fwi_spg_bulk/0.015Hz_nb30_buffer1500m_seabed50m_precon/model 9.h5"
# model_file = "$(@__DIR__)/../data/fwi_spg_bulk_FINAL/0.008Hz_nb30_buffer1500m_seabed1500m_precon/model 10.h5"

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

# # ============ MAKE STARTING MODEL DENSER ============
# # dense_factor = 1.5625                # make model n-times denser to achieve better stability
# # dense_factor = 2f0
# # dense_factor = 1.6
# dense_factor = 2.5

# i_dense = 1f0:1f0/Float32(dense_factor):size(m0)[1]
# j_dense = 1f0:1f0/Float32(dense_factor):size(m0)[2]
# k_dense = 1f0:1f0/Float32(dense_factor):size(m0)[3]

# m0_itp = interpolate(m0, BSpline(Linear()))
# m0 = m0_itp(i_dense, j_dense, k_dense)
# n = size(m0)
# d = Tuple(Float32(i/dense_factor) for i in d)

# # ============ MAKE STARTING MODEL DENSER ============
if modeling_type == "slowness"
    model0 = Model(n, d, o, m0, nb=nb)
elseif modeling_type == "bulk"
    rho0 = rho_from_slowness(m0)
    model0 = Model(n, d, o, m0, rho=rho0, nb=nb)
end

@info "size(m0): $(size(m0))"
@info "size(rho0): $(size(rho0))"

# ============ SMOOTH STARTING MODEL ============
# model0.m.data = imfilter(Float32, model0.m.data, Kernel.gaussian((5,5,5)))
# model0.m.data = imfilter(Float32, model0.m.data, Kernel.gaussian((3,3,3)))
# ============ SMOOTH STARTING MODEL ============

@info "modeling_type: $modeling_type"
@info "n: $n"
@info "d: $d"
@info "o: $o"

x = (o[1]:d[1]:o[1]+(n[1]-1)*d[1])./1000f0
y = (o[2]:d[2]:o[2]+(n[2]-1)*d[2])./1000f0
z = (o[3]:d[3]:o[3]+(n[3]-1)*d[3])./1000f0

global seabed_ind = Int.(round.(seabed./d[end])) + 1
@info "seabed_ind: $(seabed_ind)"
if modeling_type == "slowness"
    # model0.m[:,:,1:seabed_ind] .= (1/vwater)^2
    model0.m[:,:,1:seabed_ind] .= mean(model0.m[:,:,1:seabed_ind])
elseif modeling_type == "bulk"
    # model0.m[:,:,1:seabed_ind] .= (1/vwater)^2
    # model0.rho[:,:,1:seabed_ind] .= rhowater
    model0.m[:,:,1:seabed_ind] .= mean(model0.m[:,:,1:seabed_ind])
    model0.rho[:,:,1:seabed_ind] .= mean(model0.rho[:,:,1:seabed_ind])
end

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

############# FWI #############
# JUDI options
global jopt = JUDI.Options(
    IC = "isic",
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

F = judiModeling(model0, q.geometry, d_obs.geometry; options=jopt)
J = judiJacobian(F(model0), q)
# J = judiJacobian(F(model0), Mr_freq*q)
# Il = inv(judiIllumination(model0; mode="uv"))

Dm = judiDepthScaling(model0)
# Tm = judiTopmute(model0.n; wb=seabed_ind,taperwidth=3) # no method matching judiTopmute(::Tuple{Int64, Int64, Int64}; wb::Int64, taperwidth::Int64) 
# judiTopmute(::NTuple{N, Integer}, !Matched::Integer, !Matched::Integer) where N got unsupported keyword arguments "wb", "taperwidth"
Il = inv(judiIllumination(model0))

# Optimization parameters
# batchsize = 10
batchsize = d_obs.nsrc
# batchsize = 1

indsrc = randperm(d_obs.nsrc)[1:batchsize]

# RTM
# rtm = adjoint(Ml_ref[indsrc])*adjoint(J[indsrc])*d_obs[indsrc]
# rtm = J'[indsrc] * Ml_ref[indsrc]*(F(model0)[indsrc]*q[indsrc] - d_obs[indsrc])
rtm = adjoint(J[indsrc])*d_obs[indsrc]

rtm = reshape(rtm, size(model0))
# rtm[:,:,1:seabed_ind] .= 0f0

data = rtm isa Vector ? rtm : rtm.data

# save RTM as HDF5 and plots
save_data(x,y,z,reshape(data,size(model0)); 
    pltfile=dir_out * "RTM_$(modeling_type)",
    title="RTM $modeling_type: $(frq*1000)Hz",
    clim=(-mean(abs.(data))*15f0, mean(abs.(data))*15f0),
    colormap=:seismic,
    h5file=dir_out * "rtm_$(modeling_type).h5",
    h5openflag="w",
    h5varname="rtm")

# save RTM as SEGY
block_out = SeisBlock(collect(reshape(data, size(model0))'))
set_header!(block_out, "dt", Int16(round(z[2]*1e6)))
set_header!(block_out, "CDP", collect(1:size(data)[1]))
set_header!(block_out, "CDPX", collect(Int32.(round.(x*100f0))))
segy_write(dir_out * "rtm_$(modeling_type).sgy", block_out)

for i in workers()
	rmprocs(i)
end
