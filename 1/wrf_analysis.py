"""
WRF输出分析脚本
a. d01: 中层大气环流场（500hPa位势高度+风场）
b. d02: 降水、气温、风场、水汽场演化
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

print("D01 时刻:", times1)
print("D02 时刻:", times2)
print(f"\nD01 范围: 106.4~123.6°E, 18.9~31.0°N (90x110, 15km)")
print(f"D02 范围: 109.7~117.3°E, 23.4~27.8°N (160x250, 3km) — 嵌套域，范围更小")

# ========== 辅助函数 ==========
def interp_to_pressure(data, p_field, p_target):
    """
    线性插值到指定等压面 (沿 bottom_top 维)
    data: (bottom_top, sn, we)
    p_field: (bottom_top, sn, we) 实际气压 (Pa)
    p_target: 目标气压 (Pa)
    """
    nt, sn, we = data.shape
    result = np.full((sn, we), np.nan)
    for i in range(sn):
        for j in range(we):
            p_col = p_field[:, i, j]
            d_col = data[:, i, j]
            # 从下往上找跨越目标气压的层
            for k in range(nt - 1):
                if (p_col[k] >= p_target >= p_col[k+1]) or (p_col[k] <= p_target <= p_col[k+1]):
                    w = (p_target - p_col[k]) / (p_col[k+1] - p_col[k])
                    result[i, j] = d_col[k] + w * (d_col[k+1] - d_col[k])
                    break
    return result

def calc_geopotential_height(ph, phb):
    """计算位势高度 (m)"""
    g = 9.81
    # ph, phb 在 bottom_top_stag 上，取中间层
    ph_mid = (ph[:, :-1, :, :] + ph[:, 1:, :, :]) / 2
    phb_mid = (phb[:, :-1, :, :] + phb[:, 1:, :, :]) / 2
    return (ph_mid + phb_mid) / g

def calc_total_rain(rainc, rainnc):
    return rainc + rainnc

# ====================================================================
# a. D01 中层大气环流场展示 (500hPa)
# ====================================================================
print("\n===== D01: 中层大气环流场 (500hPa) =====")

# 选择3个时刻: 0(12:00), 2(18:00), 4(00:00)
d01_t_idx = [0, 2, 4]
d01_t_labels = [times1[i] for i in d01_t_idx]

# 计算位势高度
gh = calc_geopotential_height(ds1['PH'].values, ds1['PHB'].values)  # (T, 32, sn, we)

# 计算全压
P_full = ds1['P'].values + ds1['PB'].values  # (T, 32, sn, we)

# 插值U, V到质量点 (质量点在 staggered 网格的中间)
U_mass = (ds1['U'].values[:, :, :, :-1] + ds1['U'].values[:, :, :, 1:]) / 2  # (T, 32, sn, we)
V_mass = (ds1['V'].values[:, :, :-1, :] + ds1['V'].values[:, :, 1:, :]) / 2  # (T, 32, sn, we)

# 插值到500hPa
p500 = 50000  # Pa
lat1 = ds1['XLAT'].values[0]
lon1 = ds1['XLONG'].values[0]

gh_500 = np.full((len(d01_t_idx), 90, 110), np.nan)
u_500 = np.full((len(d01_t_idx), 90, 110), np.nan)
v_500 = np.full((len(d01_t_idx), 90, 110), np.nan)

for i, t in enumerate(d01_t_idx):
    gh_500[i] = interp_to_pressure(gh[t], P_full[t], p500)
    u_500[i] = interp_to_pressure(U_mass[t], P_full[t], p500)
    v_500[i] = interp_to_pressure(V_mass[t], P_full[t], p500)
    print(f"  {d01_t_labels[i]}: 500hPa 位势高度范围 {np.nanmin(gh_500[i]):.0f}-{np.nanmax(gh_500[i]):.0f} m")

# ---- 绘图：每个时次单独一张画布 ----
proj = ccrs.PlateCarree()
levels_gh = np.arange(5500, 5950, 20)

for i, (t_idx, t_label) in enumerate(zip(d01_t_idx, d01_t_labels)):
    t_file = t_label[:13].replace("-","").replace(":","")
    fig, ax = plt.subplots(1, 1, figsize=(9, 7), subplot_kw={'projection': proj})
    
    ax.set_extent([107, 123, 18, 32], crs=proj)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
    ax.add_feature(cfeature.RIVERS, linewidth=0.3, alpha=0.5)

    # 位势高度 pcolormesh（显示 WRF 原始网格形状）
    cf = ax.pcolormesh(lon1, lat1, gh_500[i],
                       cmap='RdYlBu_r', shading='auto', transform=proj)
    cf.set_clim(5480, 5940)
    # 等高线叠加
    cs = ax.contour(lon1, lat1, gh_500[i], levels=levels_gh,
                    colors='k', linewidths=0.8, transform=proj)
    ax.clabel(cs, inline=True, fontsize=8, fmt='%d')

    # 风场 (间隔采样)
    skip = 6
    q = ax.quiver(lon1[::skip, ::skip], lat1[::skip, ::skip],
                  u_500[i, ::skip, ::skip], v_500[i, ::skip, ::skip],
                  scale=400, width=0.003, color='#2c3e50', alpha=0.7,
                  transform=proj)

    ax.set_title(f'D01  {t_label}  500hPa 位势高度(gpm) + 风场', fontsize=12)

    # 网格标注
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3)
    gl.top_labels = False
    gl.right_labels = False
    gl.xformatter = LongitudeFormatter()
    gl.yformatter = LatitudeFormatter()
    gl.xlabel_style = {'size': 9}
    gl.ylabel_style = {'size': 9}

    # Colorbar
    cbar = fig.colorbar(cf, ax=ax, orientation='horizontal', pad=0.08, shrink=0.8)
    cbar.set_label('位势高度 (gpm)')

    fname = f'd01_500hpa_{t_file}.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"  -> 已保存 {fname}")
    plt.close()

# ====================================================================
# b. D02 气象要素演化
# ====================================================================
print("\n===== D02: 气象要素演化 =====")

# 选择4个时刻 (12:00, 16:00, 20:00, 00:00)
d02_t_idx = [0, 4, 8, 12]
d02_t_labels = [times2[i] for i in d02_t_idx]
print("选取时刻:", d02_t_labels)

lat2 = ds2['XLAT'].values[0]
lon2 = ds2['XLONG'].values[0]

# 1. 总降水 (累计)
total_rain = calc_total_rain(ds2['RAINC'].values, ds2['RAINNC'].values)  # (T, sn, we)

# 2. 2m气温
t2 = ds2['T2'].values  # (T, sn, we) 单位 K

# 3. 10m风
u10 = ds2['U10'].values
v10 = ds2['V10'].values

# 4. 水汽场 - 整层可降水量 (近似: 用低层水汽代表)
# 使用850hPa附近的Qvapor
P2_full = ds2['P'].values + ds2['PB'].values
qv = ds2['QVAPOR'].values  # (T, 32, sn, we) kg/kg

# 低层925hPa水汽混合比
qv_925 = np.full((len(d02_t_idx), 160, 250), np.nan)
for i, t in enumerate(d02_t_idx):
    qv_925[i] = interp_to_pressure(qv[t], P2_full[t], 92500)

# ---- 绘图：每个时次单独一张画布 (4行×1列) ----
d02_extent = [109, 118, 23, 28]  # D02 实际范围

for col, t_idx in enumerate(d02_t_idx):
    t_label = d02_t_labels[col]
    t_short = t_label[:10]
    t_file = t_label[:13].replace("-","").replace(":","")  # 20250429_12

    fig, axes = plt.subplots(4, 1, figsize=(9, 16),
                             subplot_kw={'projection': proj})

    # Row 0: 降水
    ax = axes[0]
    rain = total_rain[t_idx]
    cf0 = ax.pcolormesh(lon2, lat2, rain,
                        cmap='Blues', shading='auto', transform=proj)
    cf0.set_clim(0, 115)
    ax.set_extent(d02_extent, crs=proj)
    ax.set_title(f'D02  {t_short}  累计降水 (mm)', fontsize=11)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    plt.colorbar(cf0, ax=ax, orientation='vertical', shrink=0.7, pad=0.05)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.2)
    gl.top_labels = False; gl.right_labels = False
    gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
    gl.xlabel_style = {'size': 7}; gl.ylabel_style = {'size': 7}

    # Row 1: 气温
    ax = axes[1]
    tc = t2[t_idx] - 273.15
    cf1 = ax.pcolormesh(lon2, lat2, tc,
                        cmap='RdYlGn_r', shading='auto', transform=proj)
    cf1.set_clim(15, 35)
    ax.set_title(f'D02  {t_short}  2m气温 (°C)', fontsize=11)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    plt.colorbar(cf1, ax=ax, orientation='vertical', shrink=0.7, pad=0.05)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.2)
    gl.top_labels = False; gl.right_labels = False
    gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
    gl.xlabel_style = {'size': 7}; gl.ylabel_style = {'size': 7}

    # Row 2: 风场
    ax = axes[2]
    spd = np.sqrt(u10[t_idx]**2 + v10[t_idx]**2)
    cf2 = ax.pcolormesh(lon2, lat2, spd,
                        cmap='viridis', shading='auto', transform=proj)
    cf2.set_clim(0, 15)
    skip = 15
    q2 = ax.quiver(lon2[::skip, ::skip], lat2[::skip, ::skip],
                   u10[t_idx, ::skip, ::skip], v10[t_idx, ::skip, ::skip],
                   scale=60, width=0.003, color='white', alpha=0.8,
                   transform=proj, regrid_shape=20)
    ax.set_title(f'D02  {t_short}  10m风速(m/s) + 风矢', fontsize=11)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    plt.colorbar(cf2, ax=ax, orientation='vertical', shrink=0.7, pad=0.05)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.2)
    gl.top_labels = False; gl.right_labels = False
    gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
    gl.xlabel_style = {'size': 7}; gl.ylabel_style = {'size': 7}

    # Row 3: 水汽
    ax = axes[3]
    qv_show = qv_925[col] * 1000
    cf3 = ax.pcolormesh(lon2, lat2, qv_show,
                        cmap='gist_ncar', shading='auto', transform=proj)
    cf3.set_clim(0, 19)
    ax.set_title(f'D02  {t_short}  925hPa水汽混合比 (g/kg)', fontsize=11)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    plt.colorbar(cf3, ax=ax, orientation='vertical', shrink=0.7, pad=0.05)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.2)
    gl.top_labels = False; gl.right_labels = False
    gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
    gl.xlabel_style = {'size': 7}; gl.ylabel_style = {'size': 7}

    plt.tight_layout()
    fname = f'd02_meteo_{t_file}.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"  -> 已保存 {fname}")
    plt.close()

print("\n===== 图片生成完成! =====")