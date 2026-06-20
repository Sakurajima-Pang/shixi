"""
实习报告四 — 全部出图脚本
试验1 (2/): PBL=MYJ, Surface=MM5
试验2 (2.1/): PBL=YSU, Surface=Revised MM5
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

# ========== 辅助函数 ==========
def interp_to_pressure(data, p_field, p_target):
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
    g = 9.81
    ph_mid = (ph[:, :-1, :, :] + ph[:, 1:, :, :]) / 2
    phb_mid = (phb[:, :-1, :, :] + phb[:, 1:, :, :]) / 2
    return (ph_mid + phb_mid) / g

def decode_times(ds):
    return [t.decode('utf-8') for t in ds['Times'].values]

# ========== 数据加载 ==========
print("Loading data...")
path1 = r'D:\my-project\作业\zhongchidu\实习\2'
path2 = r'D:\my-project\作业\zhongchidu\实习\2.1'

ds1_exp1 = xr.open_dataset(f'{path1}/wrfout_d01_2018-09-14_00_00_00')
ds2_exp1 = xr.open_dataset(f'{path1}/wrfout_d02_2018-09-14_00_00_00')
ds1_exp2 = xr.open_dataset(f'{path2}/wrfout_d01_2018-09-14_00_00_00')
ds2_exp2 = xr.open_dataset(f'{path2}/wrfout_d02_2018-09-14_00_00_00')

times1 = decode_times(ds1_exp1)
times2 = decode_times(ds2_exp1)
print(f"D01: {len(times1)} steps, D02: {len(times2)} steps")

# 时间索引选择
# D01: 3h间隔, 选 9/14 00:00, 9/15 00:00, 9/16 00:00 => idx 0, 8, 16
# D02: 1h间隔, 选 9/14 00:00, 9/15 00:00, 9/16 00:00 => idx 0, 24, 48
d01_t = [0, 8, 16]
d02_t = [0, 24, 48]

# ====================================================================
# 1. 地形图 (D02)
# ====================================================================
print("\n===== 1. D02 地形图 =====")
lat2 = ds2_exp1['XLAT'].values[0]
lon2 = ds2_exp1['XLONG'].values[0]
hgt = ds2_exp1['HGT'].values[0]  # 取第0时刻(不随时间变化)

fig, ax = plt.subplots(1, 1, figsize=(10, 8), subplot_kw={'projection': proj})
ax.set_extent([104, 120, 18, 28], crs=proj)
cf = ax.pcolormesh(lon2, lat2, hgt, cmap='terrain', shading='auto', transform=proj)
cf.set_clim(0, 2000)
ax.add_feature(cfeature.COASTLINE, linewidth=1.0)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
cs = ax.contour(lon2, lat2, hgt, levels=[200, 500, 1000, 1500, 2000],
                colors='k', linewidths=0.5, transform=proj)
ax.clabel(cs, inline=True, fontsize=7, fmt='%dm')
ax.set_title('D02 模拟区域地形 (m)', fontsize=14)
gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3)
gl.top_labels = False; gl.right_labels = False
gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
cbar = fig.colorbar(cf, ax=ax, orientation='vertical', shrink=0.7, pad=0.05)
cbar.set_label('海拔高度 (m)')
plt.savefig('terrain_d02.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> terrain_d02.png")

# ====================================================================
# 辅助：准备两个试验的500hPa数据
# ====================================================================
def prepare_500hpa(ds, t_indices):
    """返回 gh_500, u_500, v_500, qv_500 数组"""
    gh = calc_geopotential_height(ds['PH'].values, ds['PHB'].values)
    P_full = ds['P'].values + ds['PB'].values
    U_mass = (ds['U'].values[:, :, :, :-1] + ds['U'].values[:, :, :, 1:]) / 2
    V_mass = (ds['V'].values[:, :, :-1, :] + ds['V'].values[:, :, 1:, :]) / 2
    qv = ds['QVAPOR'].values
    lat = ds['XLAT'].values[0]
    lon = ds['XLONG'].values[0]
    sn, we = lat.shape
    n = len(t_indices)
    gh500 = np.full((n, sn, we), np.nan)
    u500 = np.full((n, sn, we), np.nan)
    v500 = np.full((n, sn, we), np.nan)
    qv500 = np.full((n, sn, we), np.nan)
    for i, t in enumerate(t_indices):
        gh500[i] = interp_to_pressure(gh[t], P_full[t], 50000)
        u500[i] = interp_to_pressure(U_mass[t], P_full[t], 50000)
        v500[i] = interp_to_pressure(V_mass[t], P_full[t], 50000)
        qv500[i] = interp_to_pressure(qv[t], P_full[t], 50000)
    return gh500, u500, v500, qv500, lat, lon

def plot_d01_circulation(gh500, u500, v500, qv500, lat, lon, t_labels, t_files, exp_name, prefix):
    """绘制D01环流图 (位势高度+风场+水汽)"""
    levels_gh = np.arange(5500, 5950, 20)
    skip = 6
    for i, (t_label, t_file) in enumerate(zip(t_labels, t_files)):
        fig, axes = plt.subplots(1, 2, figsize=(18, 7), subplot_kw={'projection': proj})
        # 左: 位势高度+风场
        ax = axes[0]
        ax.set_extent([100, 125, 15, 35], crs=proj)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
        cf = ax.pcolormesh(lon, lat, gh500[i], cmap='RdYlBu_r', shading='auto', transform=proj)
        cf.set_clim(5480, 5940)
        cs = ax.contour(lon, lat, gh500[i], levels=levels_gh, colors='k', linewidths=0.8, transform=proj)
        ax.clabel(cs, inline=True, fontsize=8, fmt='%d')
        ax.quiver(lon[::skip, ::skip], lat[::skip, ::skip],
                  u500[i, ::skip, ::skip], v500[i, ::skip, ::skip],
                  scale=400, width=0.003, color='#2c3e50', alpha=0.7, transform=proj)
        ax.set_title(f'{t_label}  500hPa 位势高度(gpm)+风场', fontsize=12)
        gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3)
        gl.top_labels = False; gl.right_labels = False
        gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
        fig.colorbar(cf, ax=ax, orientation='horizontal', pad=0.08, shrink=0.8).set_label('位势高度 (gpm)')
        # 右: 水汽
        ax = axes[1]
        ax.set_extent([100, 125, 15, 35], crs=proj)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
        qv_show = qv500[i] * 1000
        cf2 = ax.pcolormesh(lon, lat, qv_show, cmap='YlGnBu', shading='auto', transform=proj)
        cf2.set_clim(0, 12)
        ax.quiver(lon[::skip, ::skip], lat[::skip, ::skip],
                  u500[i, ::skip, ::skip], v500[i, ::skip, ::skip],
                  scale=400, width=0.003, color='red', alpha=0.6, transform=proj)
        ax.set_title(f'{t_label}  500hPa 水汽混合比(g/kg)+风场', fontsize=12)
        gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3)
        gl.top_labels = False; gl.right_labels = False
        gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
        fig.colorbar(cf2, ax=ax, orientation='horizontal', pad=0.08, shrink=0.8).set_label('水汽混合比 (g/kg)')
        plt.tight_layout()
        fname = f'{prefix}_{t_file}.png'
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  -> {fname}")

def plot_d02_surface(ds, t_indices, t_labels, t_files, prefix):
    """绘制D02地面要素图"""
    lat = ds['XLAT'].values[0]
    lon = ds['XLONG'].values[0]
    total_rain = ds['RAINC'].values + ds['RAINNC'].values
    t2 = ds['T2'].values
    u10 = ds['U10'].values
    v10 = ds['V10'].values
    P_full = ds['P'].values + ds['PB'].values
    qv = ds['QVAPOR'].values
    sn, we = lat.shape
    d02_extent = [104, 120, 18, 28]
    for col, t_idx in enumerate(t_indices):
        t_label = t_labels[col]
        t_file = t_files[col]
        qv_925 = interp_to_pressure(qv[t_idx], P_full[t_idx], 92500)
        fig, axes = plt.subplots(4, 1, figsize=(9, 16), subplot_kw={'projection': proj})
        # Row 0: 降水
        ax = axes[0]
        cf0 = ax.pcolormesh(lon, lat, total_rain[t_idx], cmap='Blues', shading='auto', transform=proj)
        cf0.set_clim(0, 200)
        ax.set_extent(d02_extent, crs=proj)
        ax.set_title(f'{t_label}  累计降水 (mm)', fontsize=11)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        plt.colorbar(cf0, ax=ax, orientation='vertical', shrink=0.7, pad=0.05)
        gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.2)
        gl.top_labels = False; gl.right_labels = False
        gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
        # Row 1: 气温
        ax = axes[1]
        tc = t2[t_idx] - 273.15
        cf1 = ax.pcolormesh(lon, lat, tc, cmap='RdYlGn_r', shading='auto', transform=proj)
        cf1.set_clim(15, 38)
        ax.set_title(f'{t_label}  2m气温 (°C)', fontsize=11)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        plt.colorbar(cf1, ax=ax, orientation='vertical', shrink=0.7, pad=0.05)
        gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.2)
        gl.top_labels = False; gl.right_labels = False
        gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
        # Row 2: 风速
        ax = axes[2]
        spd = np.sqrt(u10[t_idx]**2 + v10[t_idx]**2)
        cf2 = ax.pcolormesh(lon, lat, spd, cmap='viridis', shading='auto', transform=proj)
        cf2.set_clim(0, 20)
        skip2 = 15
        ax.quiver(lon[::skip2, ::skip2], lat[::skip2, ::skip2],
                  u10[t_idx, ::skip2, ::skip2], v10[t_idx, ::skip2, ::skip2],
                  scale=80, width=0.003, color='white', alpha=0.8, transform=proj, regrid_shape=20)
        ax.set_title(f'{t_label}  10m风速(m/s)+风矢', fontsize=11)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        plt.colorbar(cf2, ax=ax, orientation='vertical', shrink=0.7, pad=0.05)
        gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.2)
        gl.top_labels = False; gl.right_labels = False
        gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
        # Row 3: 水汽
        ax = axes[3]
        qv_show = qv_925 * 1000
        cf3 = ax.pcolormesh(lon, lat, qv_show, cmap='gist_ncar', shading='auto', transform=proj)
        cf3.set_clim(0, 22)
        ax.set_title(f'{t_label}  925hPa水汽混合比 (g/kg)', fontsize=11)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        plt.colorbar(cf3, ax=ax, orientation='vertical', shrink=0.7, pad=0.05)
        gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.2)
        gl.top_labels = False; gl.right_labels = False
        gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
        plt.tight_layout()
        fname = f'{prefix}_{t_file}.png'
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  -> {fname}")

# ====================================================================
# 2. 试验1 D01 环流
# ====================================================================
print("\n===== 2. 试验1(MYJ) D01 环流 =====")
t_labels_3h = [times1[i][:16] for i in d01_t]
t_files_3h = [times1[i][:13].replace("-","").replace(":","") for i in d01_t]
gh500_1, u500_1, v500_1, qv500_1, lat1, lon1 = prepare_500hpa(ds1_exp1, d01_t)
plot_d01_circulation(gh500_1, u500_1, v500_1, qv500_1, lat1, lon1, t_labels_3h, t_files_3h, "MYJ", "exp1_d01")

# ====================================================================
# 3. 试验1 D02 地面
# ====================================================================
print("\n===== 3. 试验1(MYJ) D02 地面 =====")
t_labels_1h = [times2[i][:16] for i in d02_t]
t_files_1h = [times2[i][:13].replace("-","").replace(":","") for i in d02_t]
plot_d02_surface(ds2_exp1, d02_t, t_labels_1h, t_files_1h, "exp1_d02")

# ====================================================================
# 4. 试验2 D01 环流
# ====================================================================
print("\n===== 4. 试验2(YSU) D01 环流 =====")
gh500_2, u500_2, v500_2, qv500_2, _, _ = prepare_500hpa(ds1_exp2, d01_t)
plot_d01_circulation(gh500_2, u500_2, v500_2, qv500_2, lat1, lon1, t_labels_3h, t_files_3h, "YSU", "exp2_d01")

# ====================================================================
# 5. 试验2 D02 地面
# ====================================================================
print("\n===== 5. 试验2(YSU) D02 地面 =====")
plot_d02_surface(ds2_exp2, d02_t, t_labels_1h, t_files_1h, "exp2_d02")

# ====================================================================
# 6. 对比图 (9/15 00:00, idx=8 for D01, idx=24 for D02)
# ====================================================================
print("\n===== 6. 对比图 =====")
cmp_d01 = 8   # 9/15 00:00
cmp_d02 = 24  # 9/15 00:00
cmp_label = "2018-09-15_00:00"

# 6a. D01环流对比
levels_gh = np.arange(5500, 5950, 20)
skip = 6
fig, axes = plt.subplots(1, 2, figsize=(18, 7), subplot_kw={'projection': proj})
for ax_idx, (gh5, u5, v5, exp_name) in enumerate([
    (gh500_1[1], u500_1[1], v500_1[1], "MYJ"),
    (gh500_2[1], u500_2[1], v500_2[1], "YSU")
]):
    ax = axes[ax_idx]
    ax.set_extent([100, 125, 15, 35], crs=proj)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
    cf = ax.pcolormesh(lon1, lat1, gh5, cmap='RdYlBu_r', shading='auto', transform=proj)
    cf.set_clim(5480, 5940)
    cs = ax.contour(lon1, lat1, gh5, levels=levels_gh, colors='k', linewidths=0.8, transform=proj)
    ax.clabel(cs, inline=True, fontsize=8, fmt='%d')
    ax.quiver(lon1[::skip, ::skip], lat1[::skip, ::skip],
              u5[::skip, ::skip], v5[::skip, ::skip],
              scale=400, width=0.003, color='#2c3e50', alpha=0.7, transform=proj)
    ax.set_title(f'{cmp_label}  500hPa ({exp_name})', fontsize=12)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3)
    gl.top_labels = False; gl.right_labels = False
    gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
fig.colorbar(cf, ax=axes, orientation='horizontal', pad=0.08, shrink=0.8).set_label('位势高度 (gpm)')
plt.tight_layout()
plt.savefig('compare_d01_500hpa.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> compare_d01_500hpa.png")

# 6b. D02地面气温对比
fig, axes = plt.subplots(1, 2, figsize=(16, 7), subplot_kw={'projection': proj})
for ax_idx, (ds, exp_name) in enumerate([
    (ds2_exp1, "MYJ"), (ds2_exp2, "YSU")
]):
    ax = axes[ax_idx]
    tc = ds['T2'].values[cmp_d02] - 273.15
    lon2 = ds['XLONG'].values[0]
    lat2 = ds['XLAT'].values[0]
    ax.set_extent([104, 120, 18, 28], crs=proj)
    cf = ax.pcolormesh(lon2, lat2, tc, cmap='RdYlGn_r', shading='auto', transform=proj)
    cf.set_clim(15, 38)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.set_title(f'{cmp_label}  2m气温 ({exp_name})', fontsize=12)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3)
    gl.top_labels = False; gl.right_labels = False
    gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
fig.colorbar(cf, ax=axes, orientation='horizontal', pad=0.08, shrink=0.8).set_label('气温 (°C)')
plt.tight_layout()
plt.savefig('compare_d02_t2.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> compare_d02_t2.png")

# 6c. D02降水对比
fig, axes = plt.subplots(1, 2, figsize=(16, 7), subplot_kw={'projection': proj})
for ax_idx, (ds, exp_name) in enumerate([
    (ds2_exp1, "MYJ"), (ds2_exp2, "YSU")
]):
    ax = axes[ax_idx]
    rain = ds['RAINC'].values[cmp_d02] + ds['RAINNC'].values[cmp_d02]
    lon2 = ds['XLONG'].values[0]
    lat2 = ds['XLAT'].values[0]
    ax.set_extent([104, 120, 18, 28], crs=proj)
    cf = ax.pcolormesh(lon2, lat2, rain, cmap='Blues', shading='auto', transform=proj)
    cf.set_clim(0, 200)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.set_title(f'{cmp_label}  累计降水 ({exp_name})', fontsize=12)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3)
    gl.top_labels = False; gl.right_labels = False
    gl.xformatter = LongitudeFormatter(); gl.yformatter = LatitudeFormatter()
fig.colorbar(cf, ax=axes, orientation='horizontal', pad=0.08, shrink=0.8).set_label('降水量 (mm)')
plt.tight_layout()
plt.savefig('compare_d02_rain.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> compare_d02_rain.png")

print("\n===== 全部出图完成! =====")
