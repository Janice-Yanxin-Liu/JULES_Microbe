import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from JULES_Microbe_func_single_mg import JULES_Microbe_mg

### ------------------------------------------- Abbreviation ----------------------------------------------- ###
# n: number of grids 
#                                                                
# lys: number of soil layers                                                         
# dzsoil: soil layer thickness                                                                         (m)                   
# z: center depths of different soil layers                                                            (m)                     
# SL_tops: soil layers top bounds
# SL_bots: soil layers bottom bounds  
#
# C_obs: Soil carbon observations in different layers                                               (kg C/m^3)    
# C_z: center depths of soil carbon                                                                    (m) 
# CL_tops: soil C observation layers top bounds   
# CL_bots: soil C observation layers bottom bounds     
# 
# C: soil organic carbon (undissolved substrate)                                                                              
#
# S: concentration of dissolved organic substrate at time t                                         (kg C/m^3)  
# B: concentration of methanogen at time t                                                          (kg C/m^3)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              (mg C/m^3)                              
# dSdt:                                                                                            (kg C/m^3/h)
# dBdt:                                                                                            (kg C/m^3/h)
#
# m_act: Microabial activity at time t                                                              (fraction)
# a_mean: Acclimation of k2 and kd to multiannual temperature                                       (Unitless)
#
# sub_prod: dissolved substrate production by hydrolysis                                           (mg C/m^3/h)
# sub_consump: dissolved substrate consumption by microorganism                                    (mg C/m^3/h)
# growth, mainten, death: growth, maintenance and death of methanogen                              (mg C/m^3/h)
#
# ch4_ijt: CH4 emission with time, at each soil point, each soil layer                             (mg C/m^3/h)
# CH4_Emission: CH4 emission with time, at each soil point (sum overe layers)                      (mg C/m^2/h)


### -------------------------------------------- Input files: Read Soil T, CH4 emission, Soil C observations --------------------------------------------------- ###
# Soil Layers
z = np.array([0.015, 0.045, 0.08, 0.16, 0.32])
dzsoil = np.array([0.03, 0.03, 0.04, 0.12, 0.2]) # in total: 0.42m

SL_tops = np.cumsum(dzsoil)
SL_bots = np.concatenate(([0], SL_tops[:-1]))

lys = len(z)

# Soil T in different layers (Real observations, from 13/07/2012 - 26/11/2018, every 0.5h one datum)
Twitchell_CH4_soilT = pd.read_csv('/Users/janiceliu/Documents/TropMethane/JULES_CODE/JULES_microbe_python/Data/AMF_US-Tw1.csv', \
    header = 2, index_col = None, usecols = ['TIMESTAMP_END', 'TS_PI_1', 'TS_PI_2', 'TS_PI_3', 'TS_PI_4', 'TS_PI_5', 'FCH4_PI_F'], \
        dtype = {'TIMESTAMP_END': int})

Twitchell_CH4_soilT['TIMESTAMP_END'] = Twitchell_CH4_soilT['TIMESTAMP_END'].astype(str)

Twitchell_CH4_soilT['TIMESTAMP_END'] = pd.to_datetime(Twitchell_CH4_soilT['TIMESTAMP_END'], format = '%Y%m%d%H%M')

Twitchell_CH4_soilT = Twitchell_CH4_soilT[26832:]

Twitchell_CH4_soilT = Twitchell_CH4_soilT.set_index('TIMESTAMP_END')

Twitchell_CH4_soilT = Twitchell_CH4_soilT.asfreq('30T')

Twitchell_CH4_soilT = Twitchell_CH4_soilT.mask(Twitchell_CH4_soilT < 0, np.nan) # Replace negative T observations with NaN

Twitchell_CH4_soilT_3h_avg = Twitchell_CH4_soilT.rolling(window = 6, min_periods = 2, center = True).mean() # Smooth noisy observations for both Soil T and CH4 emission (rolling window (3h) average)

Twitchell_CH4_soilT_2d_avg = Twitchell_CH4_soilT.rolling(window = 96, center = True).mean() # 2d rolling window average data as a trendline

Twitchell_CH4_soilT_2d_avg = Twitchell_CH4_soilT_2d_avg.interpolate(method = 'polynomial', order = 3) # Fill NaN in '2d rolling window average' with Polynomial, to get a smooth trendline

Twitchell_CH4_soilT_3h_avg_filled = Twitchell_CH4_soilT_3h_avg.fillna(Twitchell_CH4_soilT_2d_avg) # Fill NaN in '3h rolling window average' with '2d rolling window average' smooth trendline

Twitchell_CH4_soilT_1D_avg = Twitchell_CH4_soilT_3h_avg_filled.resample('1D').mean()

soilT = Twitchell_CH4_soilT_1D_avg.iloc[:, :5].to_numpy() 

# CH4 emission observation
CH4_obs = Twitchell_CH4_soilT_1D_avg['FCH4_PI_F'].to_numpy() * 4.32 * 1e-2                          # mg C/m^2/h

# Soil C observations
C_z = np.array([0.075, 0.2, 0.4])
C_obs = np.array([30.5, 66.4, 81.2])                                                                # C_obs Unit: kg C/m^3

CL_tops = np.array([C_z[i] + 0.5 * (C_z[i+1] - C_z[i]) for i in range(len(C_z) - 1)])

CL_tops = np.concatenate((CL_tops, np.array([C_z[-1] + (C_z[-1] - CL_tops[-1])])))
CL_bots = np.concatenate(([0], CL_tops[:-1]))

C_in_L = C_obs * (CL_tops - CL_bots)                                                                # C_in_L Unit: kg C/m^2

def interp_C(SL_bot, SL_top):       # Interpolate Soil C onto same level as Soil T

    C_in_SL = 0

    for i in range(len(C_in_L)):
        if CL_bots[i] <= SL_top and CL_tops[i] >= SL_bot:
            C_in_SL += C_in_L[i]
            if CL_bots[i] < SL_bot:
                C_in_SL -= (SL_bot - CL_bots[i])/(CL_tops[i] - CL_bots[i]) * C_in_L[i]
            if CL_tops[i] > SL_top:
                C_in_SL -= (CL_tops[i] - SL_top)/(CL_tops[i] - CL_bots[i]) * C_in_L[i]

    return C_in_SL

C_in_SLs = np.array([interp_C(SL_bot, SL_top) for SL_bot, SL_top in zip(SL_bots, SL_tops)])       # C_in_SLs Unit: kg C/m^2, shape(5,)  

C_in_SLs = C_in_SLs * 1e6                                                                         # C_in_SLs Unit: mg C/m^2, shape(5,) 

### ------------------------------------------ Model Spin-up for initial values derivation (Over a Climatological Year) ---------------------------------------- ###
# -------------- Create a Climatological Year (Average Soil T over 6 Years)
# Get 6 intergral year's data
Twitchell_CH4_soilT_1D_avg_intyr = Twitchell_CH4_soilT_1D_avg.iloc[:365*6*1, :]

# Split into chunks according to years (each chunk is a DataFrame of shape (17520*6))
Twitchell_chunks = [Twitchell_CH4_soilT_1D_avg_intyr.iloc[i * 365*1 : (i+1) * 365*1] for i in range(6)]

# Stack chunks (convert to numpy array first), and take average over time
Twitchell_3d = np.stack([chunk.to_numpy() for chunk in Twitchell_chunks], axis=0)       # shape (6(number of years), 17520, 6)

Climato_Mean_Twitchell_CH4_soilT = np.mean(Twitchell_3d, axis = 0)

# Climatological Year Soil T Drive
Climato_soilT = Climato_Mean_Twitchell_CH4_soilT[:, :5]                                           # shape(17520, 5)                                                      
 
Climato_CH4 = Climato_Mean_Twitchell_CH4_soilT[:, -1] * 4.32 * 1e-2                                # mg C/m^2/h

### ------------------------------- Constants & Model Parameters (to be calibrated) ----------------------------------- ###
# Constant
T0 = 273.15                                                                                                 # (K)

# # Model parameters to fit later (Parameters in Sarah's paper)
# k1 = 0.925             # Hydrolysis kinetics in soil when temperature at 273.15 K                  (mg^(1/3) * h^-1 * m^-1)
# Q1 = 2.8              #                                                                                   (Unitless)
# k2 = 0.01             # Maximum respiration rate                                                             (h^-1)
# Q2 = 4.3               # 
# f = 0.03               # Carbon use effciency                                                               (fraction)
# kd = 0.0003          # Mortality rate                                                                       (h^-1)
# alpha = 0.001          # Maintainence respiration as a fraction of maximum respiration                      (fraction)
# rho = 47        # Substrate limitation scalar         
# mu = 0.00042         # threshold growth rate for dormancy                                                    (h^-1)
# tau = 6.5              # Decay of emissions with depth                                                         (m^-1)

k1 = 1.67e-4             # Hydrolysis kinetics in soil when temperature at 273.15 K                  (mg^(1/3) * h^-1 * m^-1)
Q1 = 3              #                                                                                   (Unitless)
k2 = 0.005             # Maximum respiration rate                                                             (h^-1)
Q2 = 2.2               # 
f = 0.15               # Carbon use effciency                                                               (fraction)
kd = 7.38e-5          # Mortality rate                                                                       (h^-1)
alpha = 0.033          # Maintainence respiration as a fraction of maximum respiration                      (fraction)
rho = 0.2        # Substrate limitation scalar         
mu = 0.001         # threshold growth rate for dormancy                                                    (h^-1)
tau = 5.76              # Decay of emissions with depth   

# Timesteps
timesteps_spin = 1 * 365
dt = 24
nspin = 100

# ------------ 'a_mean0' for each soil layer 
# # Calculate mean soil T in each layer over years (multiples of 365 days)
# mean_soilT = np.mean(Climato_soilT, axis = 0)
# a_mean0 = 1/np.exp(-0.08 * mean_soilT) 
a_mean0 = np.array([1.84, 1.84, 1.84, 1.84, 1.84])

# # ------------ 'S0', 'B0', 'm_act0' for each soil layer
S0 = np.ones(5) * 40000
B0 = np.ones(5) * 6000
# B0 = np.array([9.0, 8.0, 6.0, 6.0, 6.0])
m_act0 = np.ones(5) * 0.5

## ----------------------------------- Only record the end, plot all the loops ------------------------------------- ##
# ------------ Call 'JULES_Microbe' 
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

    # S_stable = np.allclose(S_spin_end[-1], S_spin_end[-2], rtol = 1e-3, atol = 1e-4)
    # B_stable = np.allclose(B_spin_end[-1], B_spin_end[-2], rtol = 1e-2, atol = 1e-03)
    # m_act_stable = np.allclose(m_act_spin_end[-1], m_act_spin_end[-1], rtol = 1e-2, atol = 1e-03)

    # if S_stable & B_stable & m_act_stable == True:
    #     break

S_spin_end = np.stack(S_spin_end, axis = 0)                                                           # shape(nspin, 5)
B_spin_end = np.stack(B_spin_end, axis = 0)                                                           # shape(nspin, 5)
m_act_spin_end = np.stack(m_act_spin_end, axis = 0)                                                   # shape(nspin, 5)
a_mean_spin_end = np.stack(a_mean_spin_end, axis = 0) 

plt.figure(0)
plt.plot(np.arange(nspin + 1), S_spin_end[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(nspin + 1), S_spin_end[:, 1], 'o-', markersize = 2, label = 'Layer 2')
plt.plot(np.arange(nspin + 1), S_spin_end[:, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(np.arange(nspin + 1), S_spin_end[:, 3], 'o-', markersize = 2, label = 'Layer 4')
plt.plot(np.arange(nspin + 1), S_spin_end[:, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.legend()
plt.xlabel('number of spins')
plt.ylabel('S (kg C/m^3)')
plt.title('S at the end of a climatological year (over 500 spins)')
plt.show()

plt.figure(1)
plt.plot(np.arange(nspin + 1), B_spin_end[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(nspin + 1), B_spin_end[:, 1], 'o-', markersize = 2, label = 'Layer 2')
plt.plot(np.arange(nspin + 1), B_spin_end[:, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(np.arange(nspin + 1), B_spin_end[:, 3], 'o-', markersize = 2, label = 'Layer 4')
plt.plot(np.arange(nspin + 1), B_spin_end[:, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.legend()
plt.xlabel('number of spins')
plt.ylabel('B (kg C/m^3)')
plt.title('B at the end of a climatological year (over 500 spins)')
plt.show()

plt.figure(2)
plt.plot(np.arange(nspin + 1), m_act_spin_end[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(nspin + 1), m_act_spin_end[:, 1], 'o-', markersize = 2, label = 'Layer 2')
plt.plot(np.arange(nspin + 1), m_act_spin_end[:, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(np.arange(nspin + 1), m_act_spin_end[:, 3], 'o-', markersize = 2, label = 'Layer 4')
plt.plot(np.arange(nspin + 1), m_act_spin_end[:, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.legend()
plt.xlabel('number of spins')
plt.ylabel('m_act')
plt.title('m_act at the end of a climatological year (over 500 spins)')
plt.show()

plt.figure(3)
plt.plot(np.arange(nspin + 1), a_mean_spin_end[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(nspin + 1), a_mean_spin_end[:, 1], 'o-', markersize = 2, label = 'Layer 2')
plt.plot(np.arange(nspin + 1), a_mean_spin_end[:, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(np.arange(nspin + 1), a_mean_spin_end[:, 3], 'o-', markersize = 2, label = 'Layer 4')
plt.plot(np.arange(nspin + 1), a_mean_spin_end[:, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.legend()
plt.xlabel('number of spins')
plt.ylabel('a_mean')
plt.title('a_mean at the end of a climatological year (over 500 spins)')
plt.show()

plt.figure(4)
plt.scatter(np.arange(timesteps_spin), Climato_CH4, s = 0.5, c = 'b', label = 'Observed CH4 Flux')
plt.scatter(np.arange(timesteps_spin), sp_CH4, s = 0.5, c = 'g', label = 'Simulated CH4 Flux')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('CH4 Flux (mg C/m^2/h)')
plt.title('Observed vs Simulated CH4 Flux (mg C/m^2/h)')
plt.show()

## ------------------------- Record the whole output, only compare the most recent two loops -------------------------- ##
# for s in range(nspin):
        
#     sp_CH4, sp_S, sp_B, sp_m_act, sp_a_mean = JULES_Microbe(timesteps_spin, dt, \
#                                                             z, dzsoil, C_in_SLs, Climato_soilT, T0, \
#                                                             S0, B0, m_act0, a_mean0, \
#                                                             k1, Q1, k2, Q2, f, kd, alpha, rho, mu, tau)    
#     if s > 0:
#         S_stable = np.allclose(sp_S, sp_S_temp,  rtol=1e-05, atol=1e-08)
#         B_stable = np.allclose(sp_B, sp_B_temp,  rtol=1e-05, atol=1e-08)
#         m_act_stable = np.allclose(sp_m_act, sp_m_act_temp,  rtol=1e-05, atol=1e-08)
#         a_mean_stable = np.allclose(sp_a_mean, sp_a_mean_temp,  rtol=1e-05, atol=1e-08)

#         if S_stable & B_stable & m_act_stable & a_mean_stable == True:
#             break

#     sp_S_temp = sp_S
#     sp_B_temp = sp_B
#     sp_m_act_temp = sp_m_act
#     sp_a_mean_temp = sp_a_mean

#     S0 = sp_S_temp[-1]
#     B0 = sp_B_temp[-1]
#     m_act0 = sp_m_act_temp[-1]
#     a_mean0 = sp_a_mean_temp[-1]
                                                
# # ------------------------- S change within a climatological year (after stabilised) -------------------------- ###
plt.figure(0)
plt.plot(np.arange(timesteps_spin), sp_S[:-1, 0], 'o-', markersize = 2, label = 'Layer 1')
# plt.plot(np.arange(timesteps_spin), sp_S[:-1, 1], 'o-', markersize = 2, label = 'Layer 2')
# plt.plot(np.arange(timesteps_spin), sp_S[:-1, 2], 'o-', markersize = 2, label = 'Layer 3')
# plt.plot(np.arange(timesteps_spin), sp_S[:-1, 3], 'o-', markersize = 2, label = 'Layer 4')
# plt.plot(np.arange(timesteps_spin), sp_S[:-1, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('S (kg C/m^3)')
plt.title('S change within a climatological year')
plt.show()  

# # ------------------------- B change within a climatological year (after stabilised) -------------------------- ###
plt.figure(1)
plt.plot(np.arange(timesteps_spin), sp_B[:-1, 0], 'o-', markersize = 2, label = 'Layer 1')
# plt.plot(np.arange(timesteps_spin), sp_B[:-1, 1], 'o-', markersize = 2, label = 'Layer 2')
# plt.plot(np.arange(timesteps_spin), sp_B[:-1, 2], 'o-', markersize = 2, label = 'Layer 3')
# plt.plot(np.arange(timesteps_spin), sp_B[:-1, 3], 'o-', markersize = 2, label = 'Layer 4')
# plt.plot(np.arange(timesteps_spin), sp_B[:-1, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('B (kg C/m^3)')
plt.title('B change within a climatological year')
plt.show()

# # ------------------------- m_act change within a climatological year (after stabilised) -------------------------- ###
plt.figure(2)
plt.plot(np.arange(timesteps_spin), sp_m_act[:-1, 0], 'o-', markersize = 2, label = 'Layer 1')
# plt.plot(np.arange(timesteps_spin), sp_m_act[:-1, 1], 'o-', markersize = 2, label = 'Layer 2')
# plt.plot(np.arange(timesteps_spin), sp_m_act[:-1, 2], 'o-', markersize = 2, label = 'Layer 3')
# plt.plot(np.arange(timesteps_spin), sp_m_act[:-1, 3], 'o-', markersize = 2, label = 'Layer 4')
# plt.plot(np.arange(timesteps_spin), sp_m_act[:-1, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('m_act (fraction)')
plt.title('m_act change within a climatological year')
plt.show()

# # ------------------------- a_mean change within a climatological year (after stabilised) -------------------------- ###
plt.figure(3)
plt.plot(np.arange(timesteps_spin), sp_a_mean[:-1, 0], 'o-', markersize = 2, label = 'Layer 1')
# plt.plot(np.arange(timesteps_spin), sp_a_mean[:-1, 1], 'o-', markersize = 2, label = 'Layer 2')
# plt.plot(np.arange(timesteps_spin), sp_a_mean[:-1, 2], 'o-', markersize = 2, label = 'Layer 3')
# plt.plot(np.arange(timesteps_spin), sp_a_mean[:-1, 3], 'o-', markersize = 2, label = 'Layer 4')
# plt.plot(np.arange(timesteps_spin), sp_a_mean[:-1, 4], 'o-', markersize = 2, label = 'Layer 5')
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
growth = f * sp_m_act[:-1, :] * Phi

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

plt.figure(14)
plt.plot(np.arange(timesteps_spin), growth[:, 0], 'o-', markersize = 2, label = 'Layer 1 growth')
plt.plot([0, 365], [alpha, alpha], 'o-', markersize = 2, label = 'Layer 1 maintenance')
plt.legend()
plt.xlabel('timesteps')
plt.title('Growth vs Maintenance')
plt.show()

timesteps_real = soilT.shape[0]

CH4_sim = JULES_Microbe_mg(timesteps_real, dt, \
                  z, dzsoil, C_in_SLs, soilT, T0, \
                  S_spin_end[-1], B_spin_end[-1], m_act_spin_end[-1], a_mean_spin_end[-1], \
                  k1, Q1, k2, Q2, f, kd, alpha, rho, mu, tau)[0]

l2_distance = np.linalg.norm(CH4_obs - CH4_sim)