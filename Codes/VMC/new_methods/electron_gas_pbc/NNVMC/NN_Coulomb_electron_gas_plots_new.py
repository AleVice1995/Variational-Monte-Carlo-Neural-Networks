# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 21:34:47 2026

@author: Ale
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from VMC.new_methods.class_and_functions.Neural_Networks_models import  Neural_Network_Coulomb_electron_gas
from VMC.new_methods.class_and_functions.utils import autocorrelation_length
from VMC.new_methods.class_and_functions.sampler import Sampler
from VMC.new_methods.class_and_functions.Energy import compute_energy_local
from VMC.new_methods.class_and_functions.plot_functions import energy_from_training_plot, model_from_training_plot, std_from_training_plot,\
    lr_from_training_plot, delta_from_training_plot, acceptance_ratio_from_training_plot, grad_from_training_plot,\
        non_finite_and_clipped_values_from_training_plot, control_from_training_plot, autocorrelation_from_training_plot, distr_parameter_NN

torch.set_default_dtype(torch.float64)

device=torch.device("cpu")
checkpoint_name="VMC/new_methods/helium4_LJ_pbc/checkpoint_He_pbc_run1_switch_power_2.pth"
# checkpoint_name='VMC/new_methods/harmonic_oscillators/checkpoint_HO.pth'
checkpoint = torch.load(checkpoint_name, map_location=device, weights_only=False)
input_data=checkpoint["input_data"]
output_data=checkpoint["output_data"]


plt.close('all')
n_particles=input_data["n_particles"]
n_particles_up=input_data["n_particles_up"]
dimension=input_data["dimension"]
layers=input_data["layers"]
activations=input_data["activations"]
exp_function=input_data["exp_function"]
Length_box=input_data["Length_box"]
switch_power=input_data["switch_power"]

current_config=output_data["current_config"]
delta_list=output_data["delta_list"]
[kinetic_factor, potentials]=input_data["energy_info"]
title_name=r"Paramagnetic coulomb electron gas of 14 particles"
exact_energy=0.5*dimension
energy_unit=r"$Ha$"
energy_unit_second_label=r"$Ry$"
conversion_factor=2
distance_unit=r"$r_0$"
label_exact_value=fr"$E_{{\mathrm{{e^- gas}}}}={exact_energy}$ {energy_unit}"
num_fig=1
padding_increment=0.2

# energy_from_training_plot(input_data,output_data, 4, title_name, 0.5, r"$E_{HO}$=0.5", r"$\hbar$ $\omega$")
model_NN_Coul_gas=Neural_Network_Coulomb_electron_gas(n_particles, n_particles_up, dimension, Length_box, switch_power,
                                                      layers_parallel=layers[0], activations_parallel=activations[0],
                                                      layers_antiparallel=layers[1], activations_antiparallel=activations[1])
model_NN_Coul_gas.load_state_dict(checkpoint["model_state_dict"])
r_s=input_data["rs"]
density=input_data["density"]
A_param=1/np.sqrt(4*np.pi*density)
F_parallel=np.sqrt(A_param/2)
F_antiparallel=np.sqrt(A_param)
model_theo_parallel=lambda x: -A_param*(1-np.exp(-x/F_parallel))/x
model_theo_antiparallel=lambda x: -A_param*(1-np.exp(-x/F_antiparallel))/x

num_fig=model_from_training_plot(input_data, output_data, model_NN=lambda x: model_NN_Coul_gas.jastrow(x, parallel=True), features=1, x_start=0.1, x_end=10, x_samples=1000,
                            norm_const=5.0, num_fig=num_fig, title_name=title_name, x_label=distance_unit,
                            model_theo=model_theo_parallel, show_der=True, pbc=True)


num_fig=energy_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, exact_value=exact_energy, label_exact_value=label_exact_value, energy_unit=energy_unit,
                                  padding_increment=padding_increment, energy_unit_second_label=energy_unit_second_label, conversion_factor=conversion_factor)

num_fig=std_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, energy_unit=energy_unit, log_x=False, log_y=True)
num_fig=lr_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=True)
num_fig=delta_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, delta_unit=distance_unit, log_x=False, log_y=False)
num_fig=acceptance_ratio_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=False)
num_fig=grad_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=True)
num_fig=non_finite_and_clipped_values_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=False)
num_fig=control_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=False)
num_fig=autocorrelation_from_training_plot(input_data, output_data, model_NN_Coul_gas, samples=5000, batch=1, num_fig=num_fig, title_name=title_name, autocorr_terms=25,
                                           log_x=False, log_y=False)

num_fig=distr_parameter_NN(model_NN_Coul_gas.layers_parallel[0], bins=25, num_fig=num_fig, log_x=False, log_y=False)

