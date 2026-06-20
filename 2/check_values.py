"""
报告四 — 用geo_em出地形图 + 检查实际数据值
"""
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LongitudeFormatter, LatitudeFormatter
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
proj = ccrs.PlateCarree()

# ========== 地形图 (geo_em) ==========
print("===== 地形图 =====")
ds1 = xr.open_dataset(r'D:\my-project\作业\zhongchidu\实习\2\geo_em.d01.nc')
ds2 = xr.open_dataset(r'D:\my-project\作业\zhongchidu\实习\2\geo_em.d02.nc')

lat1 = ds1['XLAT_M'].values[0]
lon1 = ds1['XLONG_M'].values[0]
hgt1 = ds1['HGT_M'].values[0]

lat2 = ds2['XLAT_M'].values[0]
lon2 = ds2['XLONG_M'].values[0]
hgt2 = ds2['HGT_M'].values[0]

# D01 地形
fig, ax = plt.subplots(1, 1, figsize=(12, 9), subplot_kw={'projection': proj})
ax.set_extent([100, 125, 14, 32], crs=proj)
cf = ax.pcolormesh(lon1, lat1, hgt1, cmap='terrain', shading='auto', transform=proj)
cf.set_clim(0, 3000)
ax.add_feature(cfeature.COASTLINE, linewidth=1.0)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
cs = ax.contour(lon1, lat1, hgt1, levels=[500, 1000, 1500, 2000, 2500, 3000],
                colors='k', linewidths=0.5, transform=proj)
ax.clabel(cs, inline=True, fontsize=7, fmt='%dm')
# 标注佛山
ax.plot(113.12, 23.02, 'r*', markersize=15, transform=proj, zorder=10)
ax.text(113.5, 23.02, 'Foshan', color='red', fontsize=10, fontweight='bold', transform=proj)
ax.set_title('D01 Simulation Domain Terrain (m)', fontsize=14)
gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3)
gl.top_labels = False; gl.right_labels = False
gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
fig.colorbar(cf, ax=ax, orientation='vertical', shrink=0.7, pad=0.05).set_label('Elevation (m)')
plt.savefig('geo_terrain_d01.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> geo_terrain_d01.png")

# D02 地形
fig, ax = plt.subplots(1, 1, figsize=(10, 8), subplot_kw={'projection': proj})
ax.set_extent([104, 120, 18, 28], crs=proj)
cf = ax.pcolormesh(lon2, lat2, hgt2, cmap='terrain', shading='auto', transform=proj)
cf.set_clim(0, 1600)
ax.add_feature(cfeature.COASTLINE, linewidth=1.0)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
cs = ax.contour(lon2, lat2, hgt2, levels=[200, 500, 800, 1000, 1200, 1500],
                colors='k', linewidths=0.5, transform=proj)
ax.clabel(cs, inline=True, fontsize=7, fmt='%dm')
ax.plot(113.12, 23.02, 'r*', markersize=15, transform=proj, zorder=10)
ax.text(113.5, 23.02, 'Foshan', color='red', fontsize=10, fontweight='bold', transform=proj)
ax.set_title('D02 Simulation Domain Terrain (m)', fontsize=14)
gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3)
gl.top_labels = False; gl.right_labels = False
gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
fig.colorbar(cf, ax=ax, orientation='vertical', shrink=0.7, pad=0.05).set_label('Elevation (m)')
plt.savefig('geo_terrain_d02.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> geo_terrain_d02.png")

# D02 土地利用
fig, ax = plt.subplots(1, 1, figsize=(10, 8), subplot_kw={'projection': proj})
ax.set_extent([104, 120, 18, 28], crs=proj)
lu = ds2['LU_INDEX'].values[0]
cf = ax.pcolormesh(lon2, lat2, lu, cmap='Set3', shading='auto', transform=proj, vmin=0.5, vmax=21.5)
ax.add_feature(cfeature.COASTLINE, linewidth=1.0)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
ax.plot(113.12, 23.02, 'r*', markersize=15, transform=proj, zorder=10)
ax.text(113.5, 23.02, 'Foshan', color='red', fontsize=10, fontweight='bold', transform=proj)
ax.set_title('D02 Land Use Category', fontsize=14)
gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3)
gl.top_labels = False; gl.right_labels = False
gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
cbar = fig.colorbar(cf, ax=ax, orientation='vertical', shrink=0.7, pad=0.05, ticks=range(1,22))
cbar.set_label('Land Use Category')
plt.savefig('geo_landuse_d02.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> geo_landuse_d02.png")

# ========== 检查实际数据值 ==========
print("\n===== 检查实际wrout数据 =====")
d01 = xr.open_dataset(r'D:\my-project\作业\zhongchidu\实习\2\wrfout_d01_2018-09-14_00_00_00')
d02 = xr.open_dataset(r'D:\my-project\作业\zhongchidu\实习\2\wrfout_d02_2018-09-14_00_00_00')
times1 = [t.decode() for t in d01['Times'].values]
times2 = [t.decode() for t in d02['Times'].values]

# D01: 500hPa位势高度范围
def calc_gh(ph, phb):
    g = 9.81
    ph_mid = (ph[:, :-1, :, :] + ph[:, 1:, :, :]) / 2
    phb_mid = (phb[:, :-1, :, :] + phb[:, 1:, :, :]) / 2
    return (ph_mid + phb_mid) / g

def interp_p(data, p_field, p_target):
    nt, sn, we = data.shape
    result = np.full((sn, we), np.nan)
    for i in range(sn):
        for j in range(we):
            p_col = p_field[:, i, j]
            d_col = data[:, i, j]
            for k in range(nt - 1):
                if (p_col[k] >= p_target >= p_col[k+1]) or (p_col[k] <= p_target <= p_col[k+1]):
                    w = (p_target - p_col[k]) / (p_col[k+1] - p_col[k])
                    result[i, j] = d_col[k] + w * (d_col[k+1] - d_col[k])
                    break
    return result

# 选3个时次: 0(9/14), 8(9/15), 16(9/16)
for t_idx, t_label in [(0, '9/14 00:00'), (8, '9/15 00:00'), (16, '9/16 00:00')]:
    gh = calc_gh(d01['PH'].values, d01['PHB'].values)
    P_full = d01['P'].values + d01['PB'].values
    gh_500 = interp_p(gh[t_idx], P_full[t_idx], 50000)
    lat_d01 = d01['XLAT'].values[0]
    lon_d01 = d01['XLONG'].values[0]
    
    # 找台风中心(最低位势高度)
    min_idx = np.unravel_index(np.nanargmin(gh_500), gh_500.shape)
    min_lat = lat_d01[min_idx]
    min_lon = lon_d01[min_idx]
    min_h = np.nanmin(gh_500)
    max_h = np.nanmax(gh_500)
    print(f"D01 {t_label}: 500hPa GH range {min_h:.0f}-{max_h:.0f} gpm")
    print(f"  Min GH at ({min_lat:.1f}N, {min_lon:.1f}E) = {min_h:.0f} gpm")

# D02: 降水、气温、风速
for t_idx, t_label in [(0, '9/14 00:00'), (24, '9/15 00:00'), (48, '9/16 00:00')]:
    rain = d02['RAINC'].values[t_idx] + d02['RAINNC'].values[t_idx]
    t2 = d02['T2'].values[t_idx] - 273.15
    u10 = d02['U10'].values[t_idx]
    v10 = d02['V10'].values[t_idx]
    spd = np.sqrt(u10**2 + v10**2)
    
    print(f"\nD02 {t_label}:")
    print(f"  降水: min={np.nanmin(rain):.1f} max={np.nanmax(rain):.1f} mm")
    print(f"  气温: min={np.nanmin(t2):.1f} max={np.nanmax(t2):.1f} °C")
    print(f"  风速: min={np.nanmin(spd):.1f} max={np.nanmax(spd):.1f} m/s")
    
    # 找佛山附近(113E, 23N)的值
    lat_d02 = d02['XLAT'].values[0]
    lon_d02 = d02['XLONG'].values[0]
    dist = np.sqrt((lon_d02 - 113.12)**2 + (lat_d02 - 23.02)**2)
    fi, fj = np.unravel_index(np.argmin(dist), dist.shape)
    print(f"  佛山附近({lat_d02[fi,fj]:.2f}N,{lon_d02[fi,fj]:.2f}E):")
    print(f"    降水={rain[fi,fj]:.1f}mm, 气温={t2[fi,fj]:.1f}°C, 风速={spd[fi,fj]:.1f}m/s")

print("\n===== Done =====")
