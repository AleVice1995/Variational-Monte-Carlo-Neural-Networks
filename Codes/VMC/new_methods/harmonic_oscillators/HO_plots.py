# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 18:58:55 2026

@author: Ale
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from VMC.new_methods.class_and_functions.Neural_Networks_models import  Neural_Network_VMC_HO2
from VMC.new_methods.class_and_functions.utils import autocorrelation_length
from VMC.new_methods.class_and_functions.sampler import Sampler
from VMC.new_methods.class_and_functions.Energy import compute_energy_local
from VMC.new_methods.class_and_functions.plot_functions import energy_from_training_plot, model_from_training_plot, std_from_training_plot,\
    lr_from_training_plot, delta_from_training_plot, acceptance_ratio_from_training_plot, grad_from_training_plot,\
        non_finite_and_clipped_values_from_training_plot, control_from_training_plot, autocorrelation_from_training_plot, distr_parameter_NN

torch.set_default_dtype(torch.float64)

device=torch.device("cpu")
checkpoint_name='VMC/new_methods/helium4_LJ_pbc/checkpoint_HO1_particle_2_dimensions.pth'
# checkpoint_name='VMC/new_methods/harmonic_oscillators/checkpoint_HO.pth'
checkpoint = torch.load(checkpoint_name, map_location=device, weights_only=False)
input_data=checkpoint["input_data"]
output_data=checkpoint["output_data"]


plt.close('all')
n_particles=input_data["n_particles"]
dimension=input_data["dimension"]
layers=input_data["layers"]
activations=input_data["activations"]
exp_function=input_data["exp_function"]

current_config=output_data["current_config"]
delta_list=output_data["delta_list"]
[kinetic_factor, potentials]=input_data["energy_info"]
title_name=f"Harmonic oscillator system of {n_particles} particles in {dimension} dimensions"
exact_energy=0.5*dimension
energy_unit=r"$\hbar\omega$"
distance_unit=r"$a_0$"
label_exact_value=fr"$E_{{\mathrm{{HO}}}}={exact_energy}$ {energy_unit}"
num_fig=1
padding_increment=0.2

model_HO=Neural_Network_VMC_HO2(layers, activations, dimension)
model_HO.load_state_dict(checkpoint["model_state_dict"])

model_theo=lambda x: -(x**2)/2

num_fig=model_from_training_plot(input_data, output_data, model_HO.pos, features=dimension, x_start=-4, x_end=4, x_samples=200,
                            norm_const=0.0, num_fig=num_fig, title_name=title_name, x_label=distance_unit,
                            model_theo=model_theo, show_conf_sampled=True, show_der=True, pbc=False)


num_fig=energy_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, exact_value=exact_energy, label_exact_value=label_exact_value, energy_unit=energy_unit,
                                  padding_increment=padding_increment)
num_fig=std_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, energy_unit=energy_unit, log_x=False, log_y=True)
num_fig=lr_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=True)
num_fig=delta_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, delta_unit=distance_unit, log_x=False, log_y=False)
num_fig=acceptance_ratio_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=False)
num_fig=grad_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=True)
num_fig=non_finite_and_clipped_values_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=False)
num_fig=control_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=False)
# num_fig=autocorrelation_from_training_plot(input_data, output_data, model_HO, samples=5000, batch=1, num_fig=num_fig, title_name=title_name, autocorr_terms=25,
#                                            log_x=False, log_y=False)

# num_fig=distr_parameter_NN(model_HO.layers[0], bins=25, num_fig=num_fig, log_x=False, log_y=False)

