import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from JULES_Microbe_func_single_mg import JULES_Microbe_mg

### ------------------------------------------------------------------ Read Soil T, CH4 emission --------------------------------------------------------------------------- ###
Lompo_soilT_CH4 = pd.read_csv('/Users/janiceliu/Documents/TropMethane/JULES_CODE/JULES_microbe_python/Data/Lompo_met_CH4_GPP_2006-2010.csv',\
                              header = 0, index_col = None, usecols = [0, 17, 19, 34])

Lompo_soilT_CH4.columns.values[0] = 'TIMESTAMP_END'
Lompo_soilT_CH4.columns.values[1] = 'soilT_7cm'
Lompo_soilT_CH4.columns.values[2] = 'soilT_30cm'
Lompo_soilT_CH4.columns.values[3] = 'CH4_flux'

col = Lompo_soilT_CH4['TIMESTAMP_END'].astype(str)

# Add time only if missing
col = col.apply(lambda x: x if ':' in x else x + ' 00:00')

# Now parse
Lompo_soilT_CH4['TIMESTAMP_END'] = pd.to_datetime(col, format='%d.%m.%Y %H:%M')

Lompo_soilT_CH4 = Lompo_soilT_CH4.set_index('TIMESTAMP_END')

Lompo_soilT_CH4 = Lompo_soilT_CH4.asfreq('30T')

# Lompo_soilT_CH4['CH4_flux'] = Lompo_soilT_CH4['CH4_flux'].mask(Lompo_soilT_CH4['CH4_flux'] < 0)

# Lompo_soilT_CH4_3h_avg = Lompo_soilT_CH4.rolling(window = 6, min_periods = 2, center = True).mean() # Smooth noisy observations for both Soil T and CH4 emission (rolling window (3h) average)

Lompo_soilT_CH4_1D_avg = Lompo_soilT_CH4.resample('1D').mean()       # 'DatetimeIndexResampler' object, len: 1826

# NaN_count = Lompo_soilT_CH4_1D_avg.count()        # there are 454 days with ch4 measurements less than 5 data in a day

# Get the non-NaN positional index in column 'CH4_flux_mgCH4_m-2_s-1'
row_numbers_non_NaN = Lompo_soilT_CH4_1D_avg.index[~Lompo_soilT_CH4_1D_avg['CH4_flux'].isna()]

row_index_non_NaN = Lompo_soilT_CH4_1D_avg.index.get_indexer_for(row_numbers_non_NaN)

# Soil T observations
soilT = Lompo_soilT_CH4_1D_avg.iloc[:, :2].to_numpy()

# CH4 observations 
CH4_obs = Lompo_soilT_CH4_1D_avg['CH4_flux'].to_numpy() * 12/16 * 60 * 60         # Unit: mgC/m^2/h

### ------------------------------------------------------------------ C Observations --------------------------------------------------------------------------- ###
# Soil Temperature Layers (2 Layers)
z = np.array([0.07, 0.3])
dzsoil = np.array([0.14, 0.32]) # in total: 0.42m

SL_tops = np.cumsum(dzsoil)
SL_bots = np.concatenate(([0], SL_tops[:-1]))

lys = len(z)

# Soil C observations
C_obs = np.array([24, 30, 51])           # Unit: kgC/m^3, Layers (0-0.1m, 0.1-0.3m, >0.3m)

C_in_SLs = np.array([24 * 0.1 + 30 * (0.14 - 0.1), 30 * (0.3 - 0.14) + 51 * (0.46 - 0.3)])                # Unit: kg C/m^2


C_in_SLs = C_in_SLs * 1e6                                      # Unit: mg C/m^2

### ------------------------------------------------------------ Create a climatoligical year ------------------------------------------------------------------- ###
# -------------- Create a Climatological Year (Average Soil T over 6 Years)
# Get 6 intergral year's data
Lompo_soilT_CH4_1D_avg_intyr = Lompo_soilT_CH4_1D_avg.iloc[:365 * 4 * 1, :]

# Split into chunks according to years (each chunk is a DataFrame of shape (17520*6))
Lompo_chunks = [Lompo_soilT_CH4_1D_avg_intyr.iloc[i * 365*1 : (i+1) * 365*1] for i in range(4)]

# Stack chunks (convert to numpy array first), and take average over time
Lompo_3d = np.stack([chunk.to_numpy() for chunk in Lompo_chunks], axis=0)       # shape (4(number of years), 365, 3)

Climato_Mean_Lompo_soilT_CH4 = np.mean(Lompo_3d, axis = 0)

# Climatological Year Soil T Drive
Climato_soilT = Climato_Mean_Lompo_soilT_CH4[:, :2]           # shape(17520, 5)                                                      

Climato_CH4 = Climato_Mean_Lompo_soilT_CH4[:, -1] * 12/16 * 60 * 60            # Unit: mgC/m^2/h

# plot of Climatological year
plt.figure(0)
plt.plot(np.arange(365), Climato_soilT[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(365), Climato_soilT[:, 1], 'o-', markersize = 2, label = 'Layer 2')
plt.legend()
plt.title('Temperature Change in a Climatological Year (01/01 - 31/12)')
plt.show()

plt.figure(1)
plt.plot(np.arange(365), Climato_CH4, 'o-', markersize = 2)
plt.title('CH4_flux in a Climatological Year (01/01 - 31/12)')
plt.show()

### ---------------------------------------------------- Constants & Model Parameters (to be calibrated) -------------------------------------------------------- ###
# Constant
T0 = 273.15                                                                                                 # (K)

# Model parameters to fit later
k1 = 0.5             # Hydrolysis kinetics in soil when temperature at 273.15 K                  (kg^(1/3) * h^-1 * m^-1)
Q1 = 3              #                                                                                   (Unitless)
k2 = 0.005             # Maximum respiration rate                                                             (h^-1)
Q2 = 2               # 
f = 0.1               # Carbon use effciency                                                               (fraction)
kd = 0.0001          # Mortality rate                                                                       (h^-1)
alpha = 0.01          # Maintainence respiration as a fraction of maximum respiration                      (fraction)
rho = 5        # Substrate limitation scalar         
mu = 0.0006         # threshold growth rate for dormancy                                                    (h^-1)
tau = 6.5              # Decay of emissions with depth                                                         (m^-1)

### ----------------------------------------------------------- Model Spin-up (Climatological Year) ---------------------------------------------------------------------------- ###
# Timesteps
timesteps_spin = 1 * 365
dt = 24
nspin = 100

# Initial values
a_mean0 = np.array([1.4, 1.4])
S0 = np.ones(2) * 20000
B0 = np.ones(2) * 3000
m_act0 = np.ones(2) * 0.5

S_spin_end = [S0]
B_spin_end = [B0]
m_act_spin_end = [m_act0]
a_mean_spin_end = [a_mean0]

for s in range(nspin):
    sp_CH4, sp_S, sp_B, sp_m_act, sp_a_mean = JULES_Microbe_mg(timesteps_spin, dt, \
                  z, dzsoil, C_in_SLs, Climato_soilT, T0, \
                  S_spin_end[-1], B_spin_end[-1], m_act_spin_end[-1], a_mean_spin_end[-1], \
                  k1, Q1, k2, Q2, f, kd, alpha, rho, mu, tau)

    S_spin_end.append(sp_S[-1, :])
    B_spin_end.append(sp_B[-1, :])
    m_act_spin_end.append(sp_m_act[-1, :])
    a_mean_spin_end.append(sp_a_mean[-1, :])

S_spin_end = np.stack(S_spin_end, axis = 0)                                                           # shape(nspin, 5)
B_spin_end = np.stack(B_spin_end, axis = 0)                                                           # shape(nspin, 5)
m_act_spin_end = np.stack(m_act_spin_end, axis = 0)                                                   # shape(nspin, 5)
a_mean_spin_end = np.stack(a_mean_spin_end, axis = 0) 

# Plot over 100 spins
plt.figure(2)
plt.plot(np.arange(nspin + 1), S_spin_end[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(nspin + 1), S_spin_end[:, 1], 'o-', markersize = 2, label = 'Layer 2')
plt.legend()
plt.xlabel('number of spins')
plt.ylabel('S (mg C/m^3)')
plt.title('S at the end of a climatological year (over 100 spins)')
plt.show()

plt.figure(3)
plt.plot(np.arange(nspin + 1), B_spin_end[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(nspin + 1), B_spin_end[:, 1], 'o-', markersize = 2, label = 'Layer 2')
plt.legend()
plt.xlabel('number of spins')
plt.ylabel('B (mg C/m^3)')
plt.title('B at the end of a climatological year (over 100 spins)')
plt.show()

plt.figure(4)
plt.plot(np.arange(nspin + 1), m_act_spin_end[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(nspin + 1), m_act_spin_end[:, 1], 'o-', markersize = 2, label = 'Layer 2')
plt.legend()
plt.xlabel('number of spins')
plt.ylabel('m_act')
plt.title('m_act at the end of a climatological year (over 100 spins)')
plt.show()

plt.figure(5)
plt.plot(np.arange(nspin + 1), a_mean_spin_end[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(nspin + 1), a_mean_spin_end[:, 1], 'o-', markersize = 2, label = 'Layer 2')
plt.legend()
plt.xlabel('number of spins')
plt.ylabel('a_mean')
plt.title('a_mean at the end of a climatological year (over 100 spins)')
plt.show()

plt.figure(6)
plt.scatter(np.arange(timesteps_spin), Climato_CH4, s = 0.5, c = 'b', label = 'Observed CH4 Flux')
plt.scatter(np.arange(timesteps_spin), sp_CH4, s = 0.5, c = 'g', label = 'Simulated CH4 Flux')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('CH4 Flux (mg C/m^2/h)')
plt.title('Observed vs Simulated CH4 Flux (mg C/m^2/h)')
plt.show()

# State Variable changes within the climatological year
plt.figure(7)
plt.plot(np.arange(timesteps_spin), sp_S[:-1, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('S (mg C/m^3)')
plt.title('S change within a climatological year')
plt.show()  

# # ------------------------- B change within a climatological year (after stabilised) -------------------------- ###
plt.figure(8)
plt.plot(np.arange(timesteps_spin), sp_B[:-1, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('B (mg C/m^3)')
plt.title('B change within a climatological year')
plt.show()

# # ------------------------- m_act change within a climatological year (after stabilised) -------------------------- ###
plt.figure(9)
plt.plot(np.arange(timesteps_spin), sp_m_act[:-1, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('m_act (fraction)')
plt.title('m_act change within a climatological year')
plt.show()

# # ------------------------- a_mean change within a climatological year (after stabilised) -------------------------- ###
plt.figure(10)
plt.plot(np.arange(timesteps_spin), sp_a_mean[:-1, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('a_mean (Unitless)')
plt.title('a_mean change within a climatological year')
plt.show()

A2 = Q2 ** (0.1 * ((Climato_soilT + 273.15)  - T0) * T0 / (Climato_soilT + 273.15)) 
Phi = np.tanh((rho * np.exp(-3270/(Climato_soilT + 273.15)) * sp_S[:-1, :] / A2) ** 0.8) 
growth_rate = f * k2 * sp_a_mean[:-1] * A2 * Phi
Eff_C_in_SLs = (C_in_SLs[np.newaxis, :]/dzsoil[np.newaxis, :]) ** (2/3)  
sub_prod = k1 * Eff_C_in_SLs * Q1 ** (0.1 * ((Climato_soilT + 273.15)  - T0) * T0 / (Climato_soilT + 273.15)) 
sub_consump = k2 * sp_a_mean[:-1, 0] * sp_m_act[:-1, 0] * A2[:, 0] * sp_B[:-1, 0] * Phi[:, 0] 

plt.figure(11)
plt.plot(np.arange(timesteps_spin), growth_rate[:, 0], 'o-', markersize = 2, label = 'Layer 1 growth rate')
plt.plot([0, 365], [mu, mu], 'o-', markersize = 2, label = 'mu')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('growth rate vs mu')
plt.title('growth rate vs mu change within a climatological year')
plt.show()

plt.figure(12)
plt.plot(np.arange(timesteps_spin), sub_consump, 'o-', markersize = 2, label = 'Layer 1 sub_consump')
plt.plot(np.arange(timesteps_spin), sub_prod[:, 0], 'o-', markersize = 2, label = 'Layer 1 sub_prod')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('sub_consump vs sub_prod')
plt.title('sub_consump vs sub_prod change within a climatological year')
plt.show()

plt.figure(13)
plt.plot(np.arange(timesteps_spin), Phi[:, 0], 'o-', markersize = 2, label = 'Layer 1 Phi')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('Phi')
plt.title('Phi change within a climatological year')
plt.show()





plt.figure(0)
plt.plot(Lompo_soilT_CH4_1D_avg.index[:30], Lompo_soilT_CH4_1D_avg['soilT_7cm'][:30], 'o-', markersize = 2, label = 'Layer 1')
plt.legend()
plt.show()

timesteps_real = soilT.shape[0]

CH4_sim = JULES_Microbe_mg(timesteps_real, dt, \
                  z, dzsoil, C_in_SLs, soilT, T0, \
                  S_spin_end[-1], B_spin_end[-1], m_act_spin_end[-1], a_mean_spin_end[-1], \
                  k1, Q1, k2, Q2, f, kd, alpha, rho, mu, tau)[0]

l2_distance = np.linalg.norm(CH4_obs[row_index_non_NaN] - CH4_sim[row_index_non_NaN])
