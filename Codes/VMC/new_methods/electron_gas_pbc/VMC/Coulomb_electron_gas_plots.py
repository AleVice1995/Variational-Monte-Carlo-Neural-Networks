# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 11:37:22 2026

@author: Ale
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from VMC.new_methods.class_and_functions.Neural_Networks_models import  Neural_Network_VMC_He_0K
from VMC.new_methods.class_and_functions.utils import autocorrelation_length, compute_der_for_plots
from VMC.new_methods.class_and_functions.sampler import Sampler
from VMC.new_methods.class_and_functions.Energy import compute_energy_local


torch.set_default_dtype(torch.float64)
device=torch.device("cpu")


# file_name="VMC/new_methods/electron_gas_pbc/VMC/checkpoint_Coul_gas_run2.pth"
# file_name="VMC/new_methods/electron_gas_pbc/VMC/checkpoint_Coul_gas.pth"
# file_name="VMC/new_methods/electron_gas_pbc/VMC/checkpoint_Coul_gas_run_Slater_Jastrow.pth"
# file_name="VMC/new_methods/electron_gas_pbc/VMC/checkpoint_Coul_gas_run_only_Jastrow.pth"
file_name="VMC/new_methods/electron_gas_pbc/VMC/checkpoint_Coul_gas_run_Slater_Jastrow_14_particles.pth"
# file_name="VMC/new_methods/electron_gas_pbc/VMC/checkpoint_Coul_gas_run_only_Slater_14_particles.pth"
checkpoint = torch.load(file_name, map_location=device, weights_only=False)
input_data=checkpoint["input_data"]
output_data=checkpoint["output_data"]


(n_particles, rs_values)=input_data
(energy_per_rs, energy_std_per_rs, V_per_rs, T_per_rs, A_param_per_rs)=output_data

# rs_values=np.linspace(0.1, 100,101)
# n_particles=2
plt.close("all")
# plt.figure(num=1, dpi=120)
# plt.plot(A, energy_values)
# plt.xlabel("Parameter A")
# plt.ylabel("Energy [Ha]")
# plt.grid(True)
# plt.show()

energy_per_rs=np.array(energy_per_rs)
energy_std_per_rs=np.array(energy_std_per_rs)
V_per_rs=np.array(V_per_rs)
T_per_rs=np.array(T_per_rs)
density_values=1/(4*np.pi*(rs_values**3)/3)
L=(n_particles/(density_values))**(1/3)
plt.figure(num=2, dpi=120)
plt.plot(rs_values, energy_per_rs/n_particles, marker='.', linestyle='None', label="E VMC")
# plt.errorbar(rs_values, energy_per_rs/n_particles, yerr=energy_std_per_rs/n_particles, fmt='o', capsize=2, markersize=2, label="Energia VMC")
plt.plot(rs_values, V_per_rs/n_particles, marker='.', linestyle='None', label="V VMC")
plt.plot(rs_values, T_per_rs/n_particles, marker='.', linestyle='None', label="T VMC")
# plt.plot(rs_values, 6*((2*torch.pi/L)**2)/n_particles, marker='+', linestyle='--', label='model T Slater only')
plt.plot(rs_values, 1/(n_particles*rs_values**2), marker='None', linestyle='-', label="kinetic part")
plt.plot(rs_values, -2/(n_particles*rs_values), marker='None', linestyle='-', label="potential part")
plt.xlabel(r"$R_s$")
plt.ylabel("Energy [Ha]")
ymin, ymax =plt.ylim([-1.5,1.5])
plt.legend()
plt.grid(True)

ax2 = plt.twinx()
ax2.set_ylabel('Energy [Ry]')
# ymin, ymax = plt.ylim([-0.5,0.5])
ax2.set_ylim(ymin * 2, ymax * 2)
plt.show()

# plt.ylim([-5,5])

#%%


plt.figure(num=3, dpi=120)
plt.plot(rs_values, A_param_per_rs, linestyle='None', marker='.')
plt.plot(rs_values, (rs_values**(3)/3)**(1/2), marker='None', linestyle='-', label='A behaviour')
plt.xlabel(r"$R_s$")
plt.ylabel("Parameter A")
plt.grid(True)
plt.show()
#%%
density_values=1/(4*np.pi*(rs_values**3)/3)
plt.figure(num=4, dpi=120)
# plt.plot(density_values, energy_per_rs)
plt.errorbar(density_values[1:], energy_per_rs[1:]*rs_values[1:], yerr=energy_std_per_rs[1:], fmt='o', capsize=4, markersize=5, label="Energia VMC")
plt.xlabel(r"$\rho$ [1/$R_s^3]$")
plt.ylabel("Energy [Ha]")
plt.grid(True)
plt.show()




plt.figure(num=5, dpi=120)
plt.plot(density_values, A_param_per_rs)
plt.xlabel(r"$\rho$ [1/$R_s^3]$")
plt.ylabel("Parameter A")
plt.grid(True)
plt.show()