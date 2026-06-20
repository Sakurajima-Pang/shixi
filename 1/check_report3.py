"""
报告三 — 检查实际数据值
"""
import xarray as xr
import numpy as np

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

def calc_gh(ph, phb):
    g = 9.81
    ph_mid = (ph[:, :-1, :, :] + ph[:, 1:, :, :]) / 2
    phb_mid = (phb[:, :-1, :, :] + phb[:, 1:, :, :]) / 2
    return (ph_mid + phb_mid) / g

# ========== 数据加载 ==========
d01 = xr.open_dataset(r'D:\my-project\作业\zhongchidu\实习\1\wrfout_d01_2025-04-29_12_00_00')
d02 = xr.open_dataset(r'D:\my-project\作业\zhongchidu\实习\1\wrfout_d02_2025-04-29_12_00_00')

times1 = [t.decode() for t in d01['Times'].values]
times2 = [t.decode() for t in d02['Times'].values]
print("D01 times:", times1)
print("D02 times:", times2)

lat1 = d01['XLAT'].values[0]
lon1 = d01['XLONG'].values[0]
lat2 = d02['XLAT'].values[0]
lon2 = d02['XLONG'].values[0]

print(f"\nD01 range: {lon1.min():.1f}-{lon1.max():.1f}E, {lat1.min():.1f}-{lat1.max():.1f}N")
print(f"D02 range: {lon2.min():.1f}-{lon2.max():.1f}E, {lat2.min():.1f}-{lat2.max():.1f}N")

# ========== D01: 500hPa 位势高度、风场、水汽 ==========
print("\n===== D01 500hPa =====")
gh = calc_gh(d01['PH'].values, d01['PHB'].values)
P_full = d01['P'].values + d01['PB'].values
U_mass = (d01['U'].values[:, :, :, :-1] + d01['U'].values[:, :, :, 1:]) / 2
V_mass = (d01['V'].values[:, :, :-1, :] + d01['V'].values[:, :, 1:, :]) / 2
qv = d01['QVAPOR'].values

# 3个时次: 0(12:00), 2(18:00), 4(00:00)
for t_idx, t_label in [(0, '12:00'), (2, '18:00'), (4, '00:00')]:
    gh_500 = interp_to_pressure(gh[t_idx], P_full[t_idx], 50000)
    u_500 = interp_to_pressure(U_mass[t_idx], P_full[t_idx], 50000)
    v_500 = interp_to_pressure(V_mass[t_idx], P_full[t_idx], 50000)
    qv_500 = interp_to_pressure(qv[t_idx], P_full[t_idx], 50000)
    spd_500 = np.sqrt(u_500**2 + v_500**2)
    
    print(f"\n{t_label} ({times1[t_idx]}):")
    print(f"  500hPa GH: {np.nanmin(gh_500):.0f}-{np.nanmax(gh_500):.0f} gpm")
    print(f"  500hPa wind speed: {np.nanmin(spd_500):.1f}-{np.nanmax(spd_500):.1f} m/s")
    print(f"  500hPa QVAPOR: {np.nanmin(qv_500)*1000:.2f}-{np.nanmax(qv_500)*1000:.2f} g/kg")
    
    # 找最大风速位置
    max_idx = np.unravel_index(np.nanargmax(spd_500), spd_500.shape)
    print(f"  Max wind at ({lat1[max_idx]:.1f}N, {lon1[max_idx]:.1f}E) = {np.nanmax(spd_500):.1f} m/s")

# ========== D02: 降水、气温、风场、水汽 ==========
print("\n===== D02 地面要素 =====")
total_rain = d02['RAINC'].values + d02['RAINNC'].values
t2 = d02['T2'].values
u10 = d02['U10'].values
v10 = d02['V10'].values
P2_full = d02['P'].values + d02['PB'].values
qv2 = d02['QVAPOR'].values

# 3个时次: 0(12:00), 6(18:00), 12(00:00)
for t_idx, t_label in [(0, '12:00'), (6, '18:00'), (12, '00:00')]:
    rain = total_rain[t_idx]
    tc = t2[t_idx] - 273.15
    spd10 = np.sqrt(u10[t_idx]**2 + v10[t_idx]**2)
    qv_925 = interp_to_pressure(qv2[t_idx], P2_full[t_idx], 92500)
    
    print(f"\n{t_label} ({times2[t_idx]}):")
    print(f"  降水: {np.nanmin(rain):.1f}-{np.nanmax(rain):.1f} mm")
    print(f"  2m气温: {np.nanmin(tc):.1f}-{np.nanmax(tc):.1f} °C")
    print(f"  10m风速: {np.nanmin(spd10):.1f}-{np.nanmax(spd10):.1f} m/s")
    print(f"  925hPa QVAPOR: {np.nanmin(qv_925)*1000:.2f}-{np.nanmax(qv_925)*1000:.2f} g/kg")
    
    # 找最大降水位置
    max_idx = np.unravel_index(np.nanargmax(rain), rain.shape)
    print(f"  Max rain at ({lat2[max_idx]:.1f}N, {lon2[max_idx]:.1f}E) = {np.nanmax(rain):.1f} mm")
    
    # 找最大风速位置
    max_idx2 = np.unravel_index(np.nanargmax(spd10), spd10.shape)
    print(f"  Max wind at ({lat2[max_idx2]:.1f}N, {lon2[max_idx2]:.1f}E) = {np.nanmax(spd10):.1f} m/s")

print("\n===== Done =====")
