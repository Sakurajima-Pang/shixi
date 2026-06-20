"""
实习报告三 — 任务5&6出图脚本
D01: 500hPa位势高度+风场+水汽 (3个时次)
D02: 降水+2m气温+10m风速 (3个时次)
"""
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LongitudeFormatter, LatitudeFormatter
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ========== 数据加载 ==========
d01_path = 'wrfout_d01_2025-04-29_12_00_00'
d02_path = 'wrfout_d02_2025-04-29_12_00_00'

ds1 = xr.open_dataset(d01_path)
ds2 = xr.open_dataset(d02_path)

times1 = [t.decode('utf-8') for t in ds1['Times'].values]
times2 = [t.decode('utf-8') for t in ds2['Times'].values]

# ========== 辅助函数 ==========
def interp_to_pressure(data, p_field, p_target):
    """线性插值到指定等压面"""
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

def calc_geopotential_height(ph, phb):
    """计算位势高度 (m)"""
    g = 9.81
    ph_mid = (ph[:, :-1, :, :] + ph[:, 1:, :, :]) / 2
    phb_mid = (phb[:, :-1, :, :] + phb[:, 1:, :, :]) / 2
    return (ph_mid + phb_mid) / g

def calc_total_rain(rainc, rainnc):
    return rainc + rainnc

proj = ccrs.PlateCarree()

# ====================================================================
# 任务5: D01 大气环流背景图 (位势高度+风场+水汽)
# ====================================================================
print("===== 任务5: D01 大气环流背景图 =====")

# 3个时次: 12:00, 18:00, 00:00
d01_t_idx = [0, 2, 4]
d01_t_labels = [times1[i] for i in d01_t_idx]

# 计算位势高度
gh = calc_geopotential_height(ds1['PH'].values, ds1['PHB'].values)
P_full = ds1['P'].values + ds1['PB'].values

# 插值U, V到质量点
U_mass = (ds1['U'].values[:, :, :, :-1] + ds1['U'].values[:, :, :, 1:]) / 2
V_mass = (ds1['V'].values[:, :, :-1, :] + ds1['V'].values[:, :, 1:, :]) / 2

# QVAPOR水汽混合比
qv = ds1['QVAPOR'].values

p500 = 50000
lat1 = ds1['XLAT'].values[0]
lon1 = ds1['XLONG'].values[0]

# 插值到500hPa
gh_500 = np.full((len(d01_t_idx), 90, 110), np.nan)
u_500 = np.full((len(d01_t_idx), 90, 110), np.nan)
v_500 = np.full((len(d01_t_idx), 90, 110), np.nan)
qv_500 = np.full((len(d01_t_idx), 90, 110), np.nan)

for i, t in enumerate(d01_t_idx):
    gh_500[i] = interp_to_pressure(gh[t], P_full[t], p500)
    u_500[i] = interp_to_pressure(U_mass[t], P_full[t], p500)
    v_500[i] = interp_to_pressure(V_mass[t], P_full[t], p500)
    qv_500[i] = interp_to_pressure(qv[t], P_full[t], p500)
    print(f"  {d01_t_labels[i]}: 500hPa 位势高度 {np.nanmin(gh_500[i]):.0f}-{np.nanmax(gh_500[i]):.0f} m")

# 绘图: 每个时次2面板 (位势高度+风场 / 水汽)
levels_gh = np.arange(5500, 5950, 20)
skip = 6

for i, (t_idx, t_label) in enumerate(zip(d01_t_idx, d01_t_labels)):
    t_file = t_label[:13].replace("-","").replace(":","")
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), subplot_kw={'projection': proj})

    # --- 左: 500hPa 位势高度 + 风场 ---
    ax = axes[0]
    ax.set_extent([107, 123, 18, 32], crs=proj)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
    ax.add_feature(cfeature.RIVERS, linewidth=0.3, alpha=0.5)

    cf = ax.pcolormesh(lon1, lat1, gh_500[i], cmap='RdYlBu_r', shading='auto', transform=proj)
    cf.set_clim(5480, 5940)
    cs = ax.contour(lon1, lat1, gh_500[i], levels=levels_gh, colors='k', linewidths=0.8, transform=proj)
    ax.clabel(cs, inline=True, fontsize=8, fmt='%d')

    q = ax.quiver(lon1[::skip, ::skip], lat1[::skip, ::skip],
                  u_500[i, ::skip, ::skip], v_500[i, ::skip, ::skip],
                  scale=400, width=0.003, color='#2c3e50', alpha=0.7, transform=proj)

    ax.set_title(f'{t_label}  500hPa 位势高度(gpm) + 风场', fontsize=12)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3)
    gl.top_labels = False; gl.right_labels = False
    gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
    cbar = fig.colorbar(cf, ax=ax, orientation='horizontal', pad=0.08, shrink=0.8)
    cbar.set_label('位势高度 (gpm)')

    # --- 右: 500hPa 水汽混合比 ---
    ax = axes[1]
    ax.set_extent([107, 123, 18, 32], crs=proj)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
    ax.add_feature(cfeature.RIVERS, linewidth=0.3, alpha=0.5)

    qv_show = qv_500[i] * 1000  # 转g/kg
    cf2 = ax.pcolormesh(lon1, lat1, qv_show, cmap='YlGnBu', shading='auto', transform=proj)
    cf2.set_clim(0, 12)

    # 叠加风矢量
    q2 = ax.quiver(lon1[::skip, ::skip], lat1[::skip, ::skip],
                   u_500[i, ::skip, ::skip], v_500[i, ::skip, ::skip],
                   scale=400, width=0.003, color='red', alpha=0.6, transform=proj)

    ax.set_title(f'{t_label}  500hPa 水汽混合比(g/kg) + 风场', fontsize=12)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3)
    gl.top_labels = False; gl.right_labels = False
    gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
    cbar2 = fig.colorbar(cf2, ax=ax, orientation='horizontal', pad=0.08, shrink=0.8)
    cbar2.set_label('水汽混合比 (g/kg)')

    plt.tight_layout()
    fname = f'd01_circulation_{t_file}.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"  -> 已保存 {fname}")
    plt.close()

# ====================================================================
# 任务6: D02 地面气象要素 (3个时次: 12:00, 18:00, 00:00)
# ====================================================================
print("\n===== 任务6: D02 地面气象要素 =====")

# 3个时次: 12:00, 18:00, 00:00
d02_t_idx = [0, 6, 12]
d02_t_labels = [times2[i] for i in d02_t_idx]
print("选取时刻:", d02_t_labels)

lat2 = ds2['XLAT'].values[0]
lon2 = ds2['XLONG'].values[0]

# 总降水
total_rain = calc_total_rain(ds2['RAINC'].values, ds2['RAINNC'].values)

# 2m气温
t2 = ds2['T2'].values

# 10m风
u10 = ds2['U10'].values
v10 = ds2['V10'].values

d02_extent = [109, 118, 23, 28]

for col, t_idx in enumerate(d02_t_idx):
    t_label = d02_t_labels[col]
    t_short = t_label[:10]
    t_file = t_label[:13].replace("-","").replace(":","")

    fig, axes = plt.subplots(3, 1, figsize=(9, 14), subplot_kw={'projection': proj})

    # Row 0: 累计降水
    ax = axes[0]
    rain = total_rain[t_idx]
    cf0 = ax.pcolormesh(lon2, lat2, rain, cmap='Blues', shading='auto', transform=proj)
    cf0.set_clim(0, 115)
    ax.set_extent(d02_extent, crs=proj)
    ax.set_title(f'D02  {t_short}  累计降水 (mm)', fontsize=11)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    plt.colorbar(cf0, ax=ax, orientation='vertical', shrink=0.7, pad=0.05)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.2)
    gl.top_labels = False; gl.right_labels = False
    gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()

    # Row 1: 2m气温
    ax = axes[1]
    tc = t2[t_idx] - 273.15
    cf1 = ax.pcolormesh(lon2, lat2, tc, cmap='RdYlGn_r', shading='auto', transform=proj)
    cf1.set_clim(15, 35)
    ax.set_title(f'D02  {t_short}  2m气温 (°C)', fontsize=11)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    plt.colorbar(cf1, ax=ax, orientation='vertical', shrink=0.7, pad=0.05)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.2)
    gl.top_labels = False; gl.right_labels = False
    gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()

    # Row 2: 10m风速
    ax = axes[2]
    spd = np.sqrt(u10[t_idx]**2 + v10[t_idx]**2)
    cf2 = ax.pcolormesh(lon2, lat2, spd, cmap='viridis', shading='auto', transform=proj)
    cf2.set_clim(0, 15)
    skip2 = 15
    ax.quiver(lon2[::skip2, ::skip2], lat2[::skip2, ::skip2],
              u10[t_idx, ::skip2, ::skip2], v10[t_idx, ::skip2, ::skip2],
              scale=60, width=0.003, color='white', alpha=0.8, transform=proj, regrid_shape=20)
    ax.set_title(f'D02  {t_short}  10m风速(m/s) + 风矢', fontsize=11)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    plt.colorbar(cf2, ax=ax, orientation='vertical', shrink=0.7, pad=0.05)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.2)
    gl.top_labels = False; gl.right_labels = False
    gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()

    plt.tight_layout()
    fname = f'd02_surface_{t_file}.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"  -> 已保存 {fname}")
    plt.close()

print("\n===== 出图完成! =====")
