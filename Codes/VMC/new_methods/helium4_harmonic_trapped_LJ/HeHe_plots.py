# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 20:31:47 2026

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
from VMC.new_methods.class_and_functions.plot_functions import energy_from_training_plot, model_from_training_plot, std_from_training_plot,\
    lr_from_training_plot, delta_from_training_plot, acceptance_ratio_from_training_plot, grad_from_training_plot,\
        non_finite_and_clipped_values_from_training_plot, control_from_training_plot, autocorrelation_from_training_plot, distr_parameter_NN

torch.set_default_dtype(torch.float64)

device=torch.device("cpu")
checkpoint_name="VMC/new_methods/helium4_harmonic_trapped_LJ/checkpoint_HeHe.pth"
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
title_name=r"System of 2 Lennard-Jones interacting $^4He$ atoms harmonically trapped"
exact_energy=0.585
energy_unit=r"$K$"
distance_unit=r"$\AA$"
label_exact_value=fr"$E_{{\mathrm{{He-He}}}}\simeq{exact_energy}$ {energy_unit}"
num_fig=1
padding_increment=0.7
# energy_from_training_plot(input_data,output_data, 4, title_name, 0.5, r"$E_{HO}$=0.5", r"$\hbar$ $\omega$")
model_HeHe=Neural_Network_VMC_HeHe(layers_pos=layers[0], activations_pos=activations[0],
                                   layers_dist=layers[1], activations_dist=activations[1],
                                   dimension=dimension)
model_HeHe.load_state_dict(checkpoint["model_state_dict"])

model_theo=lambda x: -(2.95/x)**5
a_0=5.0
num_fig=model_from_training_plot(input_data, output_data, model_HeHe.dist, features=1, x_start=0.5, x_end=20, x_samples=1000,
                            norm_const=a_0, num_fig=num_fig, title_name=title_name, x_label=distance_unit,
                            model_theo=model_theo, show_der=True)


num_fig=energy_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, exact_value=exact_energy, label_exact_value=label_exact_value, energy_unit=energy_unit,
                                  padding_increment=padding_increment)
num_fig=std_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, energy_unit=energy_unit, log_x=False, log_y=True)
num_fig=lr_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=True)
num_fig=delta_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, delta_unit=distance_unit, log_x=False, log_y=False)
num_fig=acceptance_ratio_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=False)
num_fig=grad_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=True)
num_fig=non_finite_and_clipped_values_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=False)
num_fig=control_from_training_plot(input_data, output_data, num_fig=num_fig, title_name=title_name, log_x=False, log_y=False)
num_fig=autocorrelation_from_training_plot(input_data, output_data, model_HeHe, samples=5000, batch=1, num_fig=num_fig, title_name=title_name, autocorr_terms=25,
                                           log_x=False, log_y=False)

num_fig=distr_parameter_NN(model_HeHe.layers_pos[0], bins=25, num_fig=num_fig, log_x=False, log_y=False)
