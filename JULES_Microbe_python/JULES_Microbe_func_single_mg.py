import numpy as np

# ----------------------- Global Variables read/calculated from 'CH4_Modelling.py' ---------------------------- #
# C_in_SLs: Soil C concentration in each soil layer                                                                      Unit: kg C/m^2, shape(5,)
# dzsoil: Soil layer thickness                                                                                           Unit: m, shape(5,)
# soilT: Observed soil temperature change with time in each soil layer at Twitchell site                                 Unit: Celcius, shape(timesteps, 5)
# S0, B0, m_act0, a_mean0
# T0

### --------------------------------------------------------------------------------------------------------- ###
###                                    JULES_Microbe code (Main Body)                                         ###
### --------------------------------------------------------------------------------------------------------- ###

def JULES_Microbe(timesteps, dt, \
                  z, dzsoil, C_in_SLs, soilT, T0, \
                  S0, B0, m_act0, a_mean0, \
                  k1, Q1, k2, Q2, f, kd, alpha, rho, mu, tau):               

    ### --------------------------- Calculate Production of Soluble Substrate ------------------------------- ###
    # Constant Term (Production of Soluble Substrate)
    Eff_C_in_SLs = (C_in_SLs[np.newaxis, :]/dzsoil[np.newaxis, :]) ** (2/3)                                                  # Unit: (mg/m^3)^(2/3), shape(1,5)

    sub_prod = k1 * Eff_C_in_SLs * Q1 ** (0.1 * ((soilT + 273.15)  - T0) * T0 / (soilT + 273.15))                            # Unit: mg/m^3/h, shape(soilT[0], 5)

    # sthu = pd.read_csv()     # unfrozen soil moisture of each layer as a fraction of saturation, shape(n, lys)   
    # bexp = pd.read_csv()     # Brooks & Corey exponent, shape (n, lys)

    # ### ------------- adjusting k1 when soil is frozen (Seems not useful for tropical wetland) ------------ ###
    # freezing = sthu < 0.02 * bexp 
    # k1_adj = np.where(freezing, k1 * 0.5, k1)  # k1_adjust is an array with k1 value at each soil points

    ### ------------------------------- Influence of T on reactions with time -------------------------------- ###
    A2 = Q2 ** (0.1 * ((soilT + 273.15)  - T0) * T0 / (soilT + 273.15))                                                    # Unitless, shape(soilT[0], 5)
    # A2 = Q2 ** (0.1 * ((Climato_soilT + 273.15)  - T0) * T0 / (Climato_soilT + 273.15)) 

    a_instant = (0.55 * Q2) ** (0.1 * ((soilT + 273.15)  - T0) * T0 / (soilT + 273.15))                                   # Unitless, shape(soilT[0], 5)

    ### --------------------------------------- Interate through time ---------------------------------------- ###
    ch4 = []      
    
    S = []
    B = []
    m_act = []
    a_mean = []                                                                                  

    for j in range(5):       # iterate through soil layers
        
        S_j = [S0[j]]
        B_j = [B0[j]]
        m_act_j = [m_act0[j]]
        a_mean_j = [a_mean0[j]]

        ch4_j = []

        for ti in range(timesteps):

            # Substrate limitation factor
            Phi = np.tanh((rho * np.exp(-3270/(soilT[ti, j] + 273.15)) * S_j[-1] / A2[ti, j]) ** 0.8) 
            # Phi = np.tanh((rho * np.exp(-3270/(Climato_soilT[:, 0] + 273.15)) * sp_S[:-1, 0] / A2[:, 0]) ** 0.8) 

            # ------------------------------- ODEs for S, B, m_act -------------------------------- #
            # ------- ODE components for S

            sub_consump = k2 * a_mean_j[-1] * m_act_j[-1] * A2[ti, j] * B_j[-1]  * Phi 
               
            # CH4 emission at time step ti

            ch4_ti = (1 - f) * sub_consump * 0.5
            
            ch4_j.append(ch4_ti)

            # -------- ODE components for B 

            growth = f * sub_consump

            mainten = alpha * k2 * a_mean_j[-1] * A2[ti, j] * B_j[-1]

            if growth < mainten: # mortality only happens when growth < maintenance          
                                                                                                                                                    
                death = kd * a_mean_j[-1] * m_act_j[-1] * A2[ti, j] * B_j[-1] 

            else:

                death = 0

            # death = tt.switch(growth < mainten, kd * a_mean_j[-1] * m_act_j[-1] * A2[ti, j] * B_j[-1], 0)

            # -------- ODE components for m_act    

            if f * k2 * a_mean_j[-1] * A2[ti, j] * Phi < mu: # when  growth rate < mu 
                
                growth = 0

                # death = 0 (when dormant, should reduce back to baseline death, which is represented by 'mainten')
            
                dm_act_dt = - f * k2 * a_mean_j[-1] * m_act_j[-1] * A2[ti, j] 

            elif f * k2 * a_mean_j[-1] * A2[ti, j] * Phi > mu:
                
                dm_act_dt = f * k2 * a_mean_j[-1] * m_act_j[-1] * A2[ti, j] 

            else:

                dm_act_dt = 0
                
            # ------------------------------- update S, B, m_act ---------------------------------- #

            S_j_ti1 = S_j[-1] + dt * (sub_prod[ti, j] - sub_consump + death)                  
            B_j_ti1 = B_j[-1] + dt * (growth - mainten - death)
            m_act_j_ti1 = m_act_j[-1] + dt * dm_act_dt

            S_j_ti1 = np.clip(S_j_ti1, 1e-6, 1e6)
            B_j_ti1 = np.clip(B_j_ti1, 1e-6, 1e6)
            m_act_j_ti1 = np.clip(m_act_j_ti1, alpha/f, 1)

            # ---------------------------------- update a_mean ------------------------------------ #
            # -------- ODE for a_mean

            da_mean_dt = (a_instant[ti, j] - a_mean_j[-1]) / (5 * 365 * 24)
            a_mean_j_ti1 = a_mean_j[-1] + dt * da_mean_dt

            # -------------------- Append new S, B, m_act, a_mean to the list -------------------- #
            S_j.append(S_j_ti1)                # list, with (timesteps + 1) elements
            B_j.append(B_j_ti1)
            m_act_j.append(m_act_j_ti1)

            a_mean_j.append(a_mean_j_ti1)
        
        S.append(np.array(S_j))              # list with  5 elements, each element is an numpy array of shape (timesteps + 1),)
        B.append(np.array(B_j))
        m_act.append(np.array(m_act_j))
        a_mean.append(np.array(a_mean_j))

        ch4.append(np.array(ch4_j))          # list with  5 elements, each element is an numpy array of shape (timesteps,))

    ### ----- CH4 Emission from each soil points along time (sum over soil layers and considered oxidation) ----- ###                                                                                                                        
    S = np.stack(S, axis = 1)                                                                                                # Unit: mg/m^3, shape(timesteps+1, 5)
    B = np.stack(B, axis = 1)                                                                                                # Unit: mg/m^3, shape(timesteps+1, 5)
    m_act = np.stack(m_act, axis = 1)
    a_mean = np.stack(a_mean, axis = 1)  

    ch4 = np.stack(ch4, axis = 1)                                                                                            # Unit: mg/m^3/h, shape(timesteps, 5)

    CH4_after_ox = ch4 * np.exp(-tau * z) * dzsoil                                                                         # Unit: mg/m^2/h, shape(timesteps, 5)

    CH4_flux = np.sum(CH4_after_ox, axis = 1)                                                                        # Unit: mg/m^2/h, shape(timesteps,)               

    return CH4_flux, S, B, m_act, a_mean                                                                             
