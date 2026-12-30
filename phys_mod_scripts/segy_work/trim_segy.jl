using SegyIO, Plots, DSP

cd(@__DIR__)

prestk_dir = "/home/st134004/kerim/work/phys_model_inversion/data/sgy/"
prestk_file = "009_3D_georeshetka_float_fixed_scale.sgy"
dt = 2.5                # ms
ns = 1160               # limit number of samples
src_depth = 10          # edit depth to be able to use free_surface
rec_depth = 10          # edit depth to be able to use free_surface
segy_depth_key_src = "SourceSurfaceElevation"
segy_depth_key_rec = "RecGroupElevation"
frq = 0.015
x_offset_max = 3500
y_offset_max = 3500

dir_out = "$(@__DIR__)/../data/trim_segy/"

container = segy_scan(prestk_dir, prestk_file, ["SourceX", "SourceY", "GroupX", "GroupY", "RecGroupElevation", "SourceSurfaceElevation", "dt"])

# prepare folder for output data
mkpath(dir_out)

# sampling frequency
fs = 1000f0/dt
# Nyquist frequency
f_nyq = fs/2f0

responsetype = Lowpass(frq*1000f0; fs=fs)
designmethod = Butterworth(8)

# "SourceX", "SourceY", "GroupX", "GroupY"

I = length(container)
progress = 0
for i in 1:I
  block = container[i]
  
  offset_x = Float32.(get_header(block, "GroupX")) - Float32.(get_header(block, "SourceX"))
  offset_y = Float32.(get_header(block, "GroupY")) - Float32.(get_header(block, "SourceY"))
  ind_x = abs.(offset_x) .<= x_offset_max
  ind_y = abs.(offset_y) .<= y_offset_max
  ind = ind_x .& ind_y

  block_out = SeisBlock(Float32.(block.data[1:ns,ind]))
  J = size(block_out)[2]
  for j in 1:J
    block_out.data[:,j] = filt(digitalfilter(responsetype, designmethod), block_out.data[:,j])
  end
  # without copying (copy is not supported for fileheader)
  block_out.fileheader = block.fileheader
  block_out.fileheader.bfh.DataSampleFormat = 5
  block_out.traceheaders = block.traceheaders[ind]
  block_out.fileheader.bfh.dt = Int(round(dt*1000f0))
  block_out.fileheader.bfh.ns = ns
  set_header!(block_out, "dt", Int(round(dt*1000f0)))
  set_header!(block_out, "ns", ns)
  # make elevation scalar multiplier to be 1 instead of 0 (0 -> sets all elevations to NAN)
  set_header!(block_out, "ElevationScalar", Int16(1))
  # edit depth to be able to use free_surface
  set_header!(block_out, "SourceSurfaceElevation", Int(src_depth))
  set_header!(block_out, "RecGroupElevation", Int(rec_depth))
  segy_write(dir_out * "shot_$i.sgy", block_out)
  if round(i/I*100f0) > progress
    global progress = round(i/I*100f0)
    @info "progress: ($progress)%"
  end
end
