import numpy as np

# ----------------------- Global Variables read/calculated from 'CH4_Modelling.py' ---------------------------- #
# C_in_SLs: Soil C concentration in each soil layer                                                                      Unit: mg C/m^2, shape(5,)
# dzsoil: Soil layer thickness                                                                                           Unit: m, shape(5,)
# soilT: Observed soil temperature change with time in each soil layer at Twitchell site                                 Unit: Celcius, shape(timesteps, 5)
# S0, B0, m_act0, a_mean0
# T0

### --------------------------------------------------------------------------------------------------------- ###
###                                    JULES_Microbe code (Main Body)                                         ###
### --------------------------------------------------------------------------------------------------------- ###

def JULES_Microbe_WT(timesteps, dt, \
                  z, dzsoil, C_in_SLs, soilT, WT, T0, \
                  S0, B0, m_act0, a_mean0, D0,\
                  k1, Q1_anaerob, Q1_aerob, k2, Q2, f, kd, alpha, rho, mu, tau, tau_oxid, \
                  tau_r, tau_d, D_opt, D_thresh):    

# def JULES_Microbe_WT(timesteps, dt, \
#                   z, dzsoil, C_in_SLs, soilT, WT, T0, \
#                   S0, B0, m_act0, a_mean0, D0,\
#                   k1, Q1, k2, Q2, f, kd, alpha, rho, mu, tau, tau_oxid, \
#                   tau_r, tau_d, D_opt, D_thresh):       

    ### --------------------------- Calculate Production of Soluble Substrate ------------------------------- ###
    # Constant Term (Production of Soluble Substrate)
    Eff_C_in_SLs = (C_in_SLs/dzsoil) ** (2/3)                                                  # Unit: (mg/m^3)^(2/3), shape(1,5)

    A1_anaerob = Q1_anaerob ** (0.1 * ((soilT + 273.15) - T0) * T0 / (soilT + 273.15))
    A1_aerob = Q1_aerob ** (0.1 * ((soilT + 273.15) - T0) * T0 / (soilT + 273.15))
    # A1 = Q1 ** (0.1 * ((soilT + 273.15) - T0) * T0 / (soilT + 273.15))

    A2 = Q2 ** (0.1 * ((soilT + 273.15) - T0) * T0 / (soilT + 273.15))

    a_instant = (0.55 * Q2) ** (0.1 * ((soilT + 273.15)  - T0) * T0 / (soilT + 273.15)) 
         
    S = [S0]
    B = [B0]
    m_act = [m_act0]
    a_mean = [a_mean0]
    D = [D0]                        # A dryness variable, between (0,1)

    CH4 = []

    for ti in range(timesteps):

        S_ti1 = []
        B_ti1 = []
        m_act_ti1 = []
        a_mean_ti1 = []
        D_ti1 = []              # A list with 5 elements

        CH4_ti = []

        for zi in range(len(z)):
 
            # ------------------------------------------ D -------------------------------------------- #
            if z[zi] < WT[ti]:    # Drying layer, D increases towards 1

                dD_dt = D[-1][zi]**0.1/(1 - D[-1][zi])**0.8/(tau_d * 24)

            else:    # Wet layer, D reduces towards 0

                dD_dt = - (1 - D[-1][zi])**0.1/D[-1][zi]**0.8/(tau_r * 24)

            # ------------------------------------- Terms for 'S' ------------------------------------- #
         
            fh_D = 1.0 + 0.2 * np.exp(-((D[-1][zi] - D_opt)**2) / (2 * 0.06**2))
            
            if D[-1][zi] < D_thresh: 

                sub_prod = k1 * A1_anaerob[ti, zi] * Eff_C_in_SLs[zi]
            
            elif D[-1][zi] < 0.7:

                sub_prod = k1 * np.sqrt(fh_D) * A1_aerob[ti, zi] * Eff_C_in_SLs[zi] 

            else:

                sub_prod = 0

            # sub_prod = k1 * np.sqrt(fh_D) * A1[ti, zi] * Eff_C_in_SLs[zi] if D[-1][zi] <= 0.7 else 0
            
            Phi = np.tanh((rho * np.exp(-3270/(soilT[ti, zi] + 273.15)) * S[-1][zi]/ A2[ti, zi]) ** 0.8) 

            sub_consump = k2 * A2[ti, zi] * a_mean[-1][zi] * m_act[-1][zi] * B[-1][zi] * Phi

            # ------------------------------------ Terms for 'B' ------------------------------------ #

            growth = f * sub_consump

            mainten = alpha * k2 * a_mean[-1][zi] * A2[ti, zi] * B[-1][zi]

            if growth < mainten: # mortality only happens when growth < maintenance          
                                                                                                                                                    
                death = kd * a_mean[-1][zi] * m_act[-1][zi] * A2[ti, zi] * B[-1][zi] 

            else:

                death = 0

            # ---------------------------------- Terms for 'm_act' ------------------------------------ #  

            growth_rate = f * k2 * a_mean[-1][zi] * A2[ti, zi] * Phi

            if growth_rate > mu and D[-1][zi] < D_thresh:

                dm_act_dt = f * k2 * a_mean[-1][zi] * m_act[-1][zi] * A2[ti, zi]

            else:
                
                growth = 0
            
                dm_act_dt = - f * k2 * a_mean[-1][zi] * m_act[-1][zi] * A2[ti, zi] 

            # ---------------------------------- Terms for 'a_mean' ------------------------------------ #   

            da_mean_dt = (a_instant[ti, zi] - a_mean[-1][zi]) / (5 * 365 * 24)

            # -------------------------------- Update State Variables ---------------------------------- # 
            S_ti1_zi = S[-1][zi] + dt * (sub_prod - sub_consump + death)                  
            B_ti1_zi = B[-1][zi] + dt * (growth - mainten - death)
            m_act_ti1_zi = m_act[-1][zi] + dt * dm_act_dt
            a_mean_ti1_zi = a_mean[-1][zi] + dt * da_mean_dt
            D_ti1_zi = D[-1][zi] + dt * dD_dt

            S_ti1_zi = np.clip(S_ti1_zi, 1e-6, 1e6)
            B_ti1_zi = np.clip(B_ti1_zi, 1e-6, 1e6)
            m_act_ti1_zi = np.clip(m_act_ti1_zi, alpha/f, 1) 
            D_ti1_zi = min(1.0 - 1e-12, max(1e-12, D_ti1_zi))  

            S_ti1.append(S_ti1_zi)
            B_ti1.append(B_ti1_zi)
            m_act_ti1.append(m_act_ti1_zi)
            a_mean_ti1.append(a_mean_ti1_zi)
            D_ti1.append(D_ti1_zi)

            CH4_ti_zi = (1 - f) * 0.5 * sub_consump if D[-1][zi] < D_thresh else 0
            CH4_ti.append(CH4_ti_zi)
            
        S.append(np.array(S_ti1))  
        B.append(np.array(B_ti1))  
        m_act.append(np.array(m_act_ti1))  
        a_mean.append(np.array(a_mean_ti1))  
        D.append(np.array(D_ti1))                                                                           
        
        # Calculate CH4 flux over soil layers
        if WT[ti] <= 0:
            CH4_ti_after_ox = np.sum(np.array(CH4_ti) * np.exp(- tau * z) * dzsoil)
        else:
            CH4_ti_after_ox = np.sum(np.array(CH4_ti) * np.exp(- tau_oxid * z) * dzsoil)   

        CH4.append(CH4_ti_after_ox)

    # Convert list to numpy array of the shape (timesteps, 5)
    S = np.stack(S, axis = 0)                              # shape (timesteps + 1, 5)
    B = np.stack(B, axis = 0)           
    m_act = np.stack(m_act, axis = 0)
    a_mean = np.stack(a_mean, axis = 0)
    D = np.stack(D, axis = 0)

    return CH4, S, B, m_act, a_mean, D 

