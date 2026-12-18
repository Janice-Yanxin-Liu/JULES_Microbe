import sys
sys.path.append('/Users/y.liu13/Library/CloudStorage/OneDrive-UniversityofExeter/TropMethane/MICROBE_CODE/Process_Based_JULES_Microbe')

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from JULES_Microbe_WTD_V3 import JULES_Microbe_WTD_Model

SoilT = pd.read_csv('/Users/y.liu13/Library/CloudStorage/OneDrive-UniversityofExeter/TropMethane/Data/Nottingham_data/tomst/Palm/Palm_avg_soilT_1H.csv', \
                    header = 0, index_col = 0, parse_dates = True)

WTD = pd.read_csv('/Users/y.liu13/Library/CloudStorage/OneDrive-UniversityofExeter/TropMethane/Data/Nottingham_data/WTD/Palm/Palm_avg_WTD_1H.csv', \
                  header = 0, index_col = 0, parse_dates = True)

## ------------------------------------------------- SOC ------------------------------------------------ ##
SOC = pd.read_csv('/Users/y.liu13/Library/CloudStorage/OneDrive-UniversityofExeter/TropMethane/Data/Nottingham_data/SOC/Palm_cs.csv', header = 0)

C_z = SOC.iloc[:, 0].values                                                              # Unit: m
C_obs = SOC.iloc[:, 1].values                                                            # Unit: kg C/m^3

## ------------------------------------------ Soil Layers, C_in_SLs ------------------------------------------ ##
# Soil Layers
z = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.65])
dzsoil = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.1])

# C_in_SLs
C_in_SLs = []

for i in range(8):
    C_in_SLs_i = C_obs[2*i] * 0.1 + C_obs[2*i+1] * 0.1
    C_in_SLs.append(C_in_SLs_i)

C_in_SLs.append(C_obs[-1] * 0.1)                                                         # Unit: kg C/m^2

C_in_SLs = np.array(C_in_SLs) * 1e6                                                      # Unit: mg C/m^2

## ----------------------------------------------------------------- ##
##                         Model Spin-up                             ##
## ----------------------------------------------------------------- ##
# Climatological Year Soil T
Climato_SoilT = SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].to_numpy()
Climato_WTD = WTD['2023-10-27 00:00:00': '2024-10-26 23:00:00'].to_numpy()

T0 = 273.15

timesteps_spin = len(Climato_WTD)
dt = 1

S0 = np.ones(9) * 40000
B0 = np.ones(9) * 6000
m_act0 = np.ones(9) * 0.5
a_mean0 = np.ones(9) * 2.88
D0 = np.ones(9) * 0.5

params = np.array([0.000116962,	2.387462121, 0.001989724, 2.421136364, 16.3145,	4.091287879, 0.346204545, 0.062231061, 0.277502424,	0.041520282, 7.270636364])

k1 = params[0]             # Hydrolysis kinetics in soil when temperature at 273.15 K                  (mg^(1/3) * h^-1 * m^-1)
Q1 = params[1]           #                                                                                   (Unitless)
k2 = params[2]           # Maximum respiration rate                                                             (h^-1)
Q2 = params[3]               # 

tau_d = params[4]
tau_r = params[5]
D_opt = params[6]
theta = params[7]
D_thresh = params[8]
epsilon = params[9]
tau_oxid = params[10]

f = 0.14989517             # Carbon use effciency                                                               (fraction)
kd = 7.38232529e-05        # Mortality rate                                                                       (h^-1)
alpha = 0.03292654          # Maintainence respiration as a fraction of maximum respiration                      (fraction)
rho = 4.92234        # Substrate limitation scalar         
mu = 0.00019885        # threshold growth rate for dormancy                                                    (h^-1)
tau = 5.75864854              # Decay of emissions with depth   

# Model spin-up
nspin = 50

S_spin_end = [S0]
B_spin_end = [B0]
m_act_spin_end = [m_act0]
a_mean_spin_end = [a_mean0]
D_spin_end = [D0]

for s in range(nspin):

    sp_CH4, sp_S, sp_B, sp_m_act, sp_a_mean, sp_D = JULES_Microbe_WTD_Model(timesteps_spin, dt, \
                  z, dzsoil, C_in_SLs, Climato_SoilT, Climato_WTD, T0, \
                  S_spin_end[-1], B_spin_end[-1], m_act_spin_end[-1], a_mean_spin_end[-1], D_spin_end[-1],\
                  k1, Q1, k2, Q2, f, kd, alpha, rho, mu, tau, \
                  tau_d, tau_r, D_opt, theta, D_thresh, epsilon, tau_oxid)
    
    S_spin_end.append(sp_S[-1])
    B_spin_end.append(sp_B[-1])
    m_act_spin_end.append(sp_m_act[-1])
    a_mean_spin_end.append(sp_a_mean[-1])
    D_spin_end.append(sp_D[-1])

S_spin_end = np.stack(S_spin_end, axis = 0)                                                           # shape(nspin, 5)
B_spin_end = np.stack(B_spin_end, axis = 0)                                                           # shape(nspin, 5)
m_act_spin_end = np.stack(m_act_spin_end, axis = 0)                                                   # shape(nspin, 5)
a_mean_spin_end = np.stack(a_mean_spin_end, axis = 0) 
D_spin_end = np.stack(D_spin_end, axis = 0)                                                           # shape(nspin, 5)

## ---------------------------------------- Plot ------------------------------------------ ##
# Check if the state variables are steady after spin-up
plt.figure(0)
plt.plot(np.arange(nspin + 1), S_spin_end[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(nspin + 1), S_spin_end[:, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(np.arange(nspin + 1), S_spin_end[:, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.plot(np.arange(nspin + 1), S_spin_end[:, 6], 'o-', markersize = 2, label = 'Layer 7')
plt.plot(np.arange(nspin + 1), S_spin_end[:, 8], 'o-', markersize = 2, label = 'Layer 9')
plt.legend()
plt.xlabel('number of spins')
plt.ylabel('S (mg C/m^3)')
plt.title('S at the end of a climatological year (over 50 spins)')
plt.show()

plt.figure(1)
plt.plot(np.arange(nspin + 1), B_spin_end[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(nspin + 1), B_spin_end[:, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(np.arange(nspin + 1), B_spin_end[:, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.plot(np.arange(nspin + 1), B_spin_end[:, 6], 'o-', markersize = 2, label = 'Layer 7')
plt.plot(np.arange(nspin + 1), B_spin_end[:, 8], 'o-', markersize = 2, label = 'Layer 9')
plt.legend()
plt.xlabel('number of spins')
plt.ylabel('B (mg C/m^3)')
plt.title('B at the end of a climatological year (over 100 spins)')
plt.show()

plt.figure(2)
plt.plot(np.arange(nspin + 1), m_act_spin_end[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(nspin + 1), m_act_spin_end[:, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(np.arange(nspin + 1), m_act_spin_end[:, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.plot(np.arange(nspin + 1), m_act_spin_end[:, 6], 'o-', markersize = 2, label = 'Layer 7')
plt.plot(np.arange(nspin + 1), m_act_spin_end[:, 8], 'o-', markersize = 2, label = 'Layer 9')
plt.legend()
plt.xlabel('number of spins')
plt.ylabel('m_act')
plt.title('m_act at the end of a climatological year (over 100 spins)')
plt.show()

plt.figure(3)
plt.plot(np.arange(nspin + 1), a_mean_spin_end[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(nspin + 1), a_mean_spin_end[:, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(np.arange(nspin + 1), a_mean_spin_end[:, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.plot(np.arange(nspin + 1), a_mean_spin_end[:, 6], 'o-', markersize = 2, label = 'Layer 7')
plt.plot(np.arange(nspin + 1), a_mean_spin_end[:, 8], 'o-', markersize = 2, label = 'Layer 9')
plt.legend()
plt.xlabel('number of spins')
plt.ylabel('a_mean')
plt.title('a_mean at the end of a climatological year (over 100 spins)')
plt.show()

plt.figure(4)
plt.plot(np.arange(nspin + 1), D_spin_end[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(np.arange(nspin + 1), D_spin_end[:, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(np.arange(nspin + 1), D_spin_end[:, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.plot(np.arange(nspin + 1), D_spin_end[:, 6], 'o-', markersize = 2, label = 'Layer 7')
plt.plot(np.arange(nspin + 1), D_spin_end[:, 8], 'o-', markersize = 2, label = 'Layer 9')
plt.legend()
plt.xlabel('number of spins')
plt.ylabel('D')
plt.title('D at the end of a climatological year (over 100 spins)')
plt.show()


# Plot of the state variable changes within a Climatological year
plt.figure(5)
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_S[:-1, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_S[:-1, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_S[:-1, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_S[:-1, 6], 'o-', markersize = 2, label = 'Layer 7')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_S[:-1, 8], 'o-', markersize = 2, label = 'Layer 9')
plt.legend()
plt.xlabel('time')
plt.ylabel('S (mg C/m^3)')
plt.title('S change within a climatological year')
plt.show()  

plt.figure(6)
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_B[:-1, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_B[:-1, 2], 'o-', markersize = 2, label = 'Layer 3')
# plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_B[:-1, 4], 'o-', markersize = 2, label = 'Layer 5')
# plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_B[:-1, 6], 'o-', markersize = 2, label = 'Layer 7')
# plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_B[:-1, 8], 'o-', markersize = 2, label = 'Layer 9')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('B (mg C/m^3)')
plt.title('B change within a climatological year')
plt.show()  

plt.figure(7)
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_m_act[:-1, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_m_act[:-1, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_m_act[:-1, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_m_act[:-1, 6], 'o-', markersize = 2, label = 'Layer 7')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_m_act[:-1, 8], 'o-', markersize = 2, label = 'Layer 9')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('m_act (fraction)')
plt.title('m_act change within a climatological year')
plt.show()

plt.figure(8)
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_a_mean[:-1, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_a_mean[:-1, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_a_mean[:-1, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_a_mean[:-1, 6], 'o-', markersize = 2, label = 'Layer 7')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_a_mean[:-1, 8], 'o-', markersize = 2, label = 'Layer 9')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('a_mean (Unitless)')
plt.title('a_mean change within a climatological year')
plt.show()

plt.figure(9)
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_D[:-1, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_D[:-1, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_D[:-1, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_D[:-1, 6], 'o-', markersize = 2, label = 'Layer 7')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_D[:-1, 8], 'o-', markersize = 2, label = 'Layer 9')
plt.plot([SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy()[0], SoilT.loc['2023-10-27 00:00:00': '2024-10-26 18:00:00'].index.to_numpy()[-1]],\
          [0.2775, 0.2775], '--', markersize = 2, label = 'D_thresh')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('D (Unitless)')
plt.title('D change within a climatological year')
plt.show()

A2 = Q2 ** (0.1 * ((Climato_SoilT + 273.15) - T0) * T0 / (Climato_SoilT + 273.15))
Phi = np.tanh((rho * np.exp(-3270/(Climato_SoilT + 273.15)) * sp_S[:-1, :]/ A2) ** 0.8) 

plt.figure(10)
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), Phi[:, 0], 'o-', markersize = 2, label = 'Layer 1')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), Phi[:, 2], 'o-', markersize = 2, label = 'Layer 3')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), Phi[:, 4], 'o-', markersize = 2, label = 'Layer 5')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), Phi[:, 6], 'o-', markersize = 2, label = 'Layer 7')
plt.plot(SoilT.loc['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), Phi[:, 8], 'o-', markersize = 2, label = 'Layer 9')
plt.legend()
plt.xlabel('timesteps')
plt.ylabel('Phi (Unitless)')
plt.title('Phi change within a climatological year')
plt.show()

# Plot simulated CH4
CH4_observed = pd.read_csv('/Users/y.liu13/Library/CloudStorage/OneDrive-UniversityofExeter/TropMethane/Data/Nottingham_data/Fluxes/Palm//Palm_Soil_CH4_outliers_removed.csv', header = 0, parse_dates = [0], index_col = 0, dayfirst = True)

Climato_CH4 = CH4_observed.loc['2023-10-15':'2024-09-15','CH4']

plt.figure(14)
plt.plot(WTD['2023-10-27 00:00:00': '2024-10-26 23:00:00'].index.to_numpy(), sp_CH4, '-o', markersize = 2, c = 'g', label = 'Simulated CH4 Flux')
plt.scatter(Climato_CH4.index.to_numpy(), Climato_CH4.values, label = 'Observations')
plt.legend()
plt.xlabel('time')
plt.ylabel('CH4 Flux (mg C/m^2/h)')
plt.title('Simulated CH4 Flux (mg C/m^2/h) vs Observations')
plt.show()
