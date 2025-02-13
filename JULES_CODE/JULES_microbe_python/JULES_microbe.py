import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt

### ------------- Abbreviation ------------- ###
# n: number of grids                                                                
# lys: number of soil layers                                                         
# dzsoil: soil layer thickness                                                          (m)                   
# z: center depths of different soil layers                                             (m)                     
# S: concentration of dissolved organic substrate at time t                         (mg C/m^3)                 
# B: concentration of methanogen at time t                                          (mg C/m^3)
# C: soil organic carbon (undissolved substrate),                                   (mg C/m^3)                              
# dSdt:                                                                            (mg C/m^3/h)
# dBdt:                                                                            (mg C/m^3/h)
# m_act: Microabial activity at time t                                              (fraction)
# a_mean: Acclimation of k2 and kd to multiannual temperature                       (Unitless)
# sub_prod: dissolved substrate production by hydrolysis                           (mg C/m^3/h)
# sub_consump: dissolved substrate consumption by microorganism                    (mg C/m^3/h)
# growth, mainten, death: growth, maintenance and death of methanogen              (mg C/m^3/h)
# ch4_ijt: CH4 emission with time, at each soil point, each soil layer             (mg C/m^3/h)
# CH4_Emission: CH4 emission with at, at each soil points (sum overe layers)       (mg C/m^2/h)

### ----------------------------------------------------------- ###
###                     JULES_Microbe code                      ###
### ----------------------------------------------------------- ###
# Constant
T0 = 273.15   # unit: K

# Model parameters to fit later
k1 = 0.925             # Hydrolysis kinetics                                                (h^-1)
Q1 = 2.8               #                                                                   (Unitless)
k2 = 0.01              # Maximum respiration rate                                           (h^-1)
Q2 = 4.3               # 
f = 0.03               # Carbon use effciency                                              (fraction)
kd = 0.0003            # Mortality rate                                                      (h^-1)
alpha = 0.001          # Maintainence respiration as a fraction of maximum respiration     (fraction)
rho = 47               # Substrate limitation scalar         
mu = 0.00042           # threshold growth rate for dormancy                                  (h^-1)
tau = 6.5              # Decay of emissions with depth                                       (m^-1)
        
# -------------------------------- Input files --------------------------------- #
# ----- Scalar
n = 
lys =  
t =                    # in days

# ----- 1D array, shape(lys,)
z = np.array([ , , ,])
dzsoil = np.array([ , , ])

# ----- 2D array, shape(n, lys), soil C, T, unfrozen soil moisture, Brooks & Corey exponent, and initial values of State Variables
C = pd.read_csv()        
# decomp_sC = pd.read_csv()
T = pd.read_csv()        # unit: K
sthu = pd.read_csv()     # unfrozen soil moisture of each layer as a fraction of saturation, shape(n, lys)   
bexp = pd.read_csv()     # Brooks & Corey exponent, shape (n, lys)

S0 = pd.read_csv()        
B0 = pd.read_csv()
m_act0 = pd.read_csv()
a_mean = pd.read_csv()

# Time span for simulation
t_h = t * 24    # in hours  
dt = 0.5          # in h
timesteps = t_h/dt

# ---- adjusting k1 when soil is frozen (Seems not useful for tropical wetland) ---- #
freezing = sthu < 0.02 * bexp:
    
k1_adj = np.where(freezing, k1 * 0.5, k1)  # k1_adjust is an array with k1 value at each soil points

### -------------------- Interate through time ------------------------ ###
ch4_ijt = np.zeros(n, lys, timesteps)

for i in range(n):             # iterate through grids
    for j in range(lys):       # iterate through soil layers
        
        S_j = [S0.iloc[i, j]]
        B_j = [B0.iloc[i, j]]
        m_act_j = [m_act0.iloc[i, j]]
        a_mean = [a_mean0.iloc[i, j]]

        k2_j = [k2]
        kd_j = [kd]

        ch4_j = []

        A1 = Q1 ** (0.1 * (T[i, j] - T0) * T0/T[i, j])                   
        A2 = Q2 ** (0.1 * (T[i, j] - T0) * T0/T[i, j]) 

        a_instant_j = 1 / (0.55 * Q2) ** (0.1 * (T[i, j] - T0) * T0/T[i, j])

        for ti in range(len(timesteps)):

            # ---- ODEs componets for dSdt, dBdt and dm_act_dt ---- #
            # Substrate limitation factor
            Phi = np.tanh((rho * np.exp(-3270/(T[i, j] + 273.15)) * S_j[-1] / A2) ** 0.8) 
            
            # ODE components for S

            sub_prod = k1_adj[i,j] * A1 * C[i, j]**2/3

            sub_consump = k2_j[-1] * A2 * B_j[-1] * m_act_j[-1] * Phi

            # CH4 emission at time step ti

            ch4_ti = sub_consump * (1 - f) * 0.5
            
            ch4_ijt[i, j, ti] = ch4_ti

            # ODE components for B 

            growth = f * sub_consump

            mainten = alpha * k2_j[-1] * A2 * B_j[-1]

            if growth > mainten: # mortality only happens when growth > maintenance

                death = kd_j[-1] * A2 * B_j[-1] * m_act_j[-1]

            else:

                death = 0

            # ODE components for m_act    

            if f * k2_j[-1] * A2 * Phi < mu: # when  growth rate < mu 
                
                growth = 0
            
                dm_act_dt = - f * k2_j[-1] * A2 * m_act_j[-1]

            elif f * k2_j[-1] * A2 * Phi > mu:
                
                dm_act_dt = f * k2_j[-1] * A2 * m_act_j[-1]

            else:

                dm_act_dt = 0

            # ------------ update S, B, m_act ------------- #

            S_j_ti1 = S_j[-1] + dt * (sub_prod - sub_consump + (mainten + death))
            B_j_ti1 = B_j[-1] + dt * (growth - mainten - death)
            m_act_j_ti1 = m_act_j[-1] + dt * dm_act_dt

            S_j_ti1 = np.clip(S_j_ti1, 1e-6, 1e7)
            B_j_ti1 = np.clip(B_j_ti1, 1e-6, 1e7)
            m_act_j_ti1 = np.clip(m_act_j_ti1, alpha/f, 1)

            # ------ updating k2 and kd (acclimation to multiannual temperature change) ------ #
            # ODE for a_mean

            da_mean_dt = (a_instant_j - a_mean_j[-1]) / (5 * 365 * 24)
            a_mean_j_ti1 = a_mean_j[-1] + dt * da_mean_dt

            k2_ti1 = k2_j[-1] * a_mean_j_ti1
            kd_ti1 = kd_j[-1] * a_mean_j_ti1

            k2_j.append(k2_ti1)
            kd_j.append(kd_ti1)

            # Append new S, B, m_act, a_mean to the list
            a_mean_j.append(a_mean_j_ti1)
            
            S_j.append(S_j_ti1)
            B_j.append(B_j_ti1)
            m_act_j.append(m_act_j_ti1)

            # Every layer there are lists for a_mean_j, S_j, B_j, m_act_j respectively (length: len(timesteps + 1)),
            # and a list of ch4_j (length: len(timestep))

### ------- CH4 Emission from each soil points along time (sum over soil layers and considered oxidation) ------- ### 
z_epd = z[:, np.newaxis]
dzsoil_epd = dzsoil[:, np.newaxis]

ch4_after_ox = ch4_ijt * np.exp(-tau * z_epd) * dzsoil_epd     # shape(n, timesteps), Unit: mg C/m^2/h

CH4_Emission = np.sum(ch4_after_ox, axis = 1)                  # shape(n, timesteps), Unit: mg C/m^2/h

    