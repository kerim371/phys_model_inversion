import numpy as np
from matplotlib import pyplot as plt

x_buffer = 2000
y_buffer = 2000
x0 = 4500-x_buffer
x1 = 15500+x_buffer
y0 = 7500-y_buffer
y1 = 18500+y_buffer
z0 = 0
z1 = 3300
dx = 50
dy = 50
dz = 50

x = np.arange(x0, x1, dx)
y = np.arange(y0, y1, dy)
z = np.arange(z0, z1, dz)

nx = x.size
ny = y.size
nz = z.size

print("nx: ", nx)
print("ny: ", ny)
print("nz: ", nz)

z0_w = 0
z1_w = 2800
z0_c = 2800
z1_c = 3300

# v_w = 3.75   # 3.6 is a little bit slow, try 3.7, or even 3.75 is better
v_w = 3.6
v_c = 7.2

V = np.zeros((nz, ny, nx))
V = np.full((nz, ny, nx), v_w, dtype=np.float32)
print("V.shape: ", V.shape)

iz0 = (np.abs(z - z0_c)).argmin()
iz1 = (np.abs(z - z1_c)).argmin()+1
V[iz0:iz1,:,:] = v_c

import h5py
from pathlib import Path

out_dir = "data"
out_file = "init_model.h5"

Path(out_dir).mkdir(parents=True, exist_ok=True)

# V = np.swapaxes(V, 0, 2)

with h5py.File(out_dir + '/' + out_file, 'w') as f:
    v_dset = f.create_dataset("v", dtype='float32', data=V)
    m_dset = f.create_dataset("m", dtype='float32', data=(1/V)**2)
    o_dset = f.create_dataset("o", dtype='float32', data=(x[0], y[0], z[0]))
    d_dset = f.create_dataset("d", dtype='float32', data=(dx, dy, dz))
    n = f.create_dataset("n", dtype='int64', data=(nx, ny, nz))