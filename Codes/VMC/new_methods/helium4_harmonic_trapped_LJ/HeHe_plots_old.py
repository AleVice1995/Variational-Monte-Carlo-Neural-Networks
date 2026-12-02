# -*- coding: utf-8 -*-
"""
Created on Mon Nov  9 22:25:55 2026

@author: Ale
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from VMC.new_methods.class_and_functions.Neural_Networks_models import  Neural_Network_VMC_HeHe
from VMC.new_methods.class_and_functions.utils import autocorrelation_length
from VMC.new_methods.class_and_functions.sampler import Sampler
from VMC.new_methods.class_and_functions.Energy import compute_energy_local
from VMC.new_methods.class_and_functions.plot_functions import energy_from_training_plot

torch.set_default_dtype(torch.float64)
device=torch.device("cpu")

checkpoint = torch.load("VMC/new_methods/helium4_harmonic_trapped_LJ/checkpoint_HeHe.pth", map_location=device, weights_only=False)
input_data=checkpoint["input_data"]
output_data=checkpoint["output_data"]

plt.close('all')
n_particles=input_data["n_particles"]
dimension=input_data["dimension"]
title_name=r"System of 2 Lennard-Jones interacting $^4He$ particles harmonically trapped"
energy_from_training_plot(input_data,output_data, 2, title_name, 0.5775, r"$E_{He-He}\simeq$0.5775", r"K")
#%%
(n_particles, dimension, starting_config, energy_info,\
 layers, activations, epochs, samples, batch, sweep_per_save,\
     diag_shift, reg_param, exp_function, time_control)=input_data
    
coordinates=n_particles*dimension
[kinetic_factor, potentials]=energy_info
[layers_pos, layers_dist]=layers
[activations_pos, activations_dist]=activations
model_HeHe=Neural_Network_VMC_HeHe(layers_pos=layers_pos, activations_pos=activations_pos,
                                   layers_dist=layers_dist, activations_dist=activations_dist,
                                   dimension=dimension)
model_HeHe.load_state_dict(checkpoint["model_state_dict"])

local_energies_last_epoch, energy_mean_list, energy_std_dev_list, energy_stoch_err_list,\
        T_mean_list, V_mean_list, delta_list, acceptance_ratio_list,\
            current_config, grad_list, lr_list,\
                fraction_nonfinite_values_list, fraction_clipped_values_list, control_list,\
                    T_mean_grad_list, energy_mean_grad_list,\
                        T_mean_JF_list, energy_mean_JF_list=output_data
                        
                        
                        
                        
                        

fig_num=0
conf_part=starting_config.reshape(1,-1,3)
plt.close('all')
fig=plt.figure(num=(fig_num:=fig_num+1), dpi=120)
ax = fig.add_subplot(111, projection='3d')
ax.scatter(conf_part[0,:,0],conf_part[0,:,1],conf_part[0,:,2], label='model_He')
# ax.scatter(data_x1_x2[::chosen_points,0], data_x1_x2[::chosen_points,1], y_guess_final[::chosen_points], label='trained NN')
# ax.scatter(data_x1_x2[::chosen_points,0], data_x1_x2[::chosen_points,1], y_guess_initial[::chosen_points], label='initial NN')
# ax.set_xlim((-Length_box/2.0, Length_box/2.0))
# ax.set_ylim((-Length_box/2.0, Length_box/2.0))
# ax.set_zlim((-Length_box/2.0, Length_box/2.0))
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
# plt.legend()
plt.show()


r_12=torch.linspace(0.1,20,10000)
r_12=r_12.unsqueeze(1)
a0=5.0
model_HeHe.eval()
with torch.no_grad():
    f_12=model_HeHe.dist(r_12)
    # f_12=f_12-torch.max(f_12)
    f_12=f_12-model_HeHe.dist(torch.tensor([a0]))
    f_12=torch.exp(f_12)
    f_12_der=torch.gradient(f_12.squeeze(), spacing=(r_12.squeeze(),))[0]

plt.figure(num=(fig_num:=fig_num+1), dpi=120)
plt.plot(r_12, f_12, marker='None', linestyle='-', label='NN')
plt.plot(r_12, f_12_der, marker='None', linestyle='-', label="NN derivative")
plt.axvline(a0, color='red', linestyle='--', label=r"$a_0$")
plt.xlabel(r"$r_{12}$")
plt.ylabel(r"Jastrow NN")
plt.grid(True)
plt.legend()
plt.show()



iterations=np.arange(1, epochs+1)
potential_energies=np.array(V_mean_list)/n_particles
energies=np.array(energy_mean_list)/n_particles
en_std_devs=np.array(energy_std_dev_list)/n_particles
en_errors=np.array(energy_stoch_err_list)/n_particles
kinetic_energies=np.array(T_mean_list)/n_particles
kinetic_grad_energies=np.array(T_mean_grad_list)/n_particles
energies_grad=np.array(energy_mean_grad_list)/n_particles
kinetic_JF_energies=np.array(T_mean_JF_list)/n_particles
energies_JF=np.array(energy_mean_JF_list)/n_particles
plt.figure(num=(fig_num:=fig_num+1), dpi=120)
plt.plot(iterations, potential_energies, marker='None', linestyle='-', zorder=3, label="NN V")
plt.plot(iterations, kinetic_energies, marker='None', linestyle='-', zorder=3, label="NN T")
plt.plot(iterations, energies, marker='None', linestyle='-', zorder=3, label="NN E")
plt.plot(iterations, kinetic_grad_energies, marker='None', linestyle='-', label=r"NN $T_{\nabla}$")
plt.plot(iterations, energies_grad, marker='None', linestyle='-', label=r"NN $E_{\nabla}$")
plt.plot(iterations, kinetic_JF_energies, marker='None', linestyle='-', label=r"NN $T_{JF}$")
plt.plot(iterations, energies_JF, marker='None', linestyle='-', label=r"NN $E_{JF}$")
# plt.errorbar(iterations, energies, yerr=en_errors, fmt='o-', capsize=4, markersize=5, label="Energia VMC")
plt.axhline(y=1.17/2, color='red', linestyle='--', label=r"HeHe with LJ$\approx$ 0.585 K")
plt.xlabel("Epoch")
plt.ylabel("Energy")
plt.ylim([-2,5])
plt.grid(True)
plt.legend()
plt.show()

# plt.figure(num=10, dpi=120)
# plt.plot(iterations, en_errors, marker='.', linestyle='-')
# plt.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
# plt.xlabel("Epoch")
# plt.ylabel("Standard deviation")
# plt.grid(True)
# plt.show()

plt.figure(num=(fig_num:=fig_num+1), dpi=120)
plt.plot(iterations, lr_list, marker='.', linestyle='None')
plt.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
plt.xlabel("Epoch")
plt.ylabel("Learning rate")
plt.grid(True)
plt.show()

plt.figure(num=(fig_num:=fig_num+1), dpi=120)
plt.plot(iterations, acceptance_ratio_list, marker='.', linestyle='-')
plt.xlabel("Epoch")
plt.ylabel("Acceptance ratio [%]")
plt.grid(True)
plt.show()

plt.figure(num=(fig_num:=fig_num+1), dpi=120)
plt.plot(iterations, delta_list, marker='.', linestyle='-')
plt.xlabel("Epoch")
plt.ylabel("Delta")
plt.grid(True)
plt.show()

plt.figure(num=(fig_num:=fig_num+1), dpi=120)
plt.plot(iterations, grad_list, marker='.', linestyle='-')
plt.xlabel("Epoch")
plt.ylabel(r"||$\nabla$||")
plt.grid(True)
plt.show()

plt.figure(num=(fig_num:=fig_num+1), dpi=120)
plt.plot(iterations, fraction_nonfinite_values_list, marker='.', linestyle='-', label="non-finite values")
plt.plot(iterations, fraction_clipped_values_list, marker='.', linestyle='-', label="clipped values")
plt.xlabel("Epoch")
plt.ylabel(r"Percentage [%]")
plt.grid(True)
plt.legend()
plt.show()

plt.figure(num=(fig_num:=fig_num+1), dpi=120)
plt.plot(iterations, control_list, marker='.', linestyle='-')
plt.xlabel("Epoch")
plt.ylabel(r"Control function value")
plt.grid(True)
plt.legend()
plt.show()
#%%
sampler=Sampler(n_particles=n_particles, dimension=dimension, 
                exp_function=exp_function)
MC_samples=5000
batch_autocorr=1
current_config_autocorr, acceptance_ratio_autocorr=sampler.metropolis_sampling_parallel_walkers_batch(model_HeHe, current_config, delta_list[-1], 
                        MC_samples, sweep_per_save=10, batch=batch_autocorr, burned_sweep=3, save_data=True)

data_autocorr=compute_energy_local(model_HeHe, current_config_autocorr, kinetic_factor, potentials,
                          exp_function, n_particles)
local_energies_autocorr=data_autocorr[0]
local_energies_autocorr=local_energies_autocorr.reshape(-1,batch_autocorr,1)

#%%
saved_samples_per_walker=local_energies_autocorr.shape[0]
autocorr_terms=25
C_tau_terms_per_walker=[]
if autocorr_terms<saved_samples_per_walker:
    for i in range(batch_autocorr):

        C_tau_terms_tens=autocorrelation_length(local_energies_autocorr[:,i], autocorr_terms=autocorr_terms)
        # C_tau_terms=C_tau_terms_tens.detach().cpu().numpy()
        C_tau_terms_per_walker.append(C_tau_terms_tens)
        
    C_tau_terms_per_walker=torch.stack(C_tau_terms_per_walker)
    C_tau_terms_mean=torch.mean(C_tau_terms_per_walker, dim=0)
    C_tau_terms_mean=C_tau_terms_mean.detach().cpu().numpy()
    C_tot=0.5+np.sum(C_tau_terms_mean[1:])
    # C_tot=np.sum(C_tau_terms_mean)
    print(f"C_tot: {C_tot: .04f}")
    tau=np.arange(autocorr_terms)
    
    x_data_exp_model_HO=np.linspace(0,autocorr_terms-1, 1000)
    y_data_exp_model_HO=np.exp(-x_data_exp_model_HO/(C_tot))
    
    plt.close(fig=fig_num)
    plt.figure(num=(fig_num:=fig_num+1), dpi=120)
    plt.plot(tau, C_tau_terms_mean, marker='.', linestyle='-', label='data')
    plt.plot(x_data_exp_model_HO, y_data_exp_model_HO, marker='None', linestyle='-', label='model')
    plt.ylabel(r"$c(E)_{\tau}$")
    plt.xlabel(r"$\tau$")
    plt.grid(True)
    plt.legend()
    plt.show()


# with torch.no_grad():
#     model_HeHe.eval()
#     data_2part=5*(torch.rand([2000,6])-0.5)
#     f_12=model_HeHe(data_2part)
#     f_12=f_12-torch.max(f_12)
#     f_12=torch.exp(f_12).squeeze(1).numpy()
#     data_2part=data_2part.reshape(data_2part.shape[0], -1,3)
#     r1=torch.sqrt(torch.sum(data_2part[:,0,:]**2, dim=-1)).numpy()
#     r2=torch.sqrt(torch.sum(data_2part[:,1,:]**2, dim=-1)).numpy()
#     R1, R2=np.meshgrid(r1, r2)
# fig=plt.figure(num=6, dpi=120)
# ax = fig.add_subplot(111, projection='3d')
# ax.scatter(r1, r2, f_12, label='NN')
# # ax.plot_surface(X1, X2, Z)
# # ax.scatter(data_x1_x2[::chosen_points,0], data_x1_x2[::chosen_points,1], y_guess_final[::chosen_points], label='trained NN')
# # ax.scatter(data_x1_x2[::chosen_points,0], data_x1_x2[::chosen_points,1], y_guess_initial[::chosen_points], label='initial NN')
# ax.set_xlabel("x1")
# ax.set_ylabel("x2")
# ax.set_zlabel("f(x1, x2)")
# # plt.legend()
# plt.show()




# loss=model_HeHe.loss_list
# plt.figure(num=2, dpi=120)
# plt.plot(iterations, loss, marker='.', linestyle='-')
# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# plt.grid(True)
# plt.show()
#%%
energy_minSR=model_HeHe.energy_list



