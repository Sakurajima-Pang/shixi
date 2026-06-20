import xarray as xr
import os

os.chdir(r'D:\my-project\作业\zhongchidu\实习\1')

d01 = xr.open_dataset('wrfout_d01_2025-04-29_12_00_00')
d02 = xr.open_dataset('wrfout_d02_2025-04-29_12_00_00')

print('=== D01 ===')
print('Time steps:', d01.dims['Time'])
print('Grid:', d01.dims['south_north'], 'x', d01.dims['west_east'])
print('Levels:', d01.dims['bottom_top'])
times1 = [t.decode() for t in d01['Times'].values]
print('Times:', times1)

print()
print('=== D02 ===')
print('Time steps:', d02.dims['Time'])
print('Grid:', d02.dims['south_north'], 'x', d02.dims['west_east'])
print('Levels:', d02.dims['bottom_top'])
times2 = [t.decode() for t in d02['Times'].values]
print('Times:', times2)

print()
print('=== D01 key variables ===')
for v in ['PH','PHB','P','PB','U','V','QVAPOR','XLAT','XLONG']:
    if v in d01:
        print('  ', v, ':', d01[v].dims, d01[v].shape)

print()
print('=== D02 key variables ===')
for v in ['RAINC','RAINNC','T2','U10','V10','QVAPOR','P','PB','XLAT','XLONG']:
    if v in d02:
        print('  ', v, ':', d02[v].dims, d02[v].shape)
