# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 22:12:51 2026

@author: Ale
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from VMC.new_methods.class_and_functions.sampler import Sampler
from VMC.new_methods.class_and_functions.Energy import compute_energy_local
from VMC.new_methods.class_and_functions.utils import autocorrelation_length
def energy_from_training_plot(training_input_data, training_output_data, num_fig, title_name, exact_value, label_exact_value, energy_unit, padding_increment=0.1, plot_errorbar=None, energy_unit_second_label=False, conversion_factor=None):
    
    training_input_data={k: np.array(v) if isinstance(v, torch.Tensor) else v for k, v in training_input_data.items()}
    training_output_data={k: np.array(v) for k, v in training_output_data.items()}
    
    epochs=training_input_data["epochs"]
    n_particles=training_input_data["n_particles"]
    
    iterations=np.arange(1, epochs+1)
    V=training_output_data["V_mean_list"]
    V=V/n_particles
    T=training_output_data["T_mean_list"]
    T=T/n_particles
    E=training_output_data["energy_mean_list"]
    E=E/n_particles
    E_std=training_output_data["energy_std_dev_list"]
    E_std=E_std/n_particles
    E_err=training_output_data["energy_stoch_err_list"]
    E_err=E_err/n_particles
    T_grad=training_output_data["T_mean_grad_list"]
    T_grad=T_grad/n_particles
    E_grad=training_output_data["energy_mean_grad_list"]
    E_grad=E_grad/n_particles
    T_JF=training_output_data["T_mean_JF_list"]
    T_JF=T_JF/n_particles
    E_JF=training_output_data["energy_mean_JF_list"]
    E_JF=E_JF/n_particles
    
    all_energies=([np.median(V), np.median(T), np.median(E), np.median(T_grad), np.median(E_grad), np.median(T_JF), np.median(E_JF)])
    y_min_lim=min(all_energies)
    y_min_lim=min(y_min_lim, exact_value)
    y_max_lim=max(all_energies)
    y_max_lim=max(y_max_lim, exact_value)
    padding=padding_increment*(y_max_lim-y_min_lim)
    y_min_lim=y_min_lim-padding
    y_max_lim=y_max_lim+padding
    
    plt.rcParams['mathtext.fontset'] = 'cm'
    plt.rcParams['font.size'] = 18
    
    fig, ax=plt.subplots(num=num_fig, figsize=(16,9), dpi=120, layout="constrained")
    ax.plot(iterations, V, marker='None', linestyle='-', zorder=3, label=r"$V_{\mathrm{NN}}$")
    ax.plot(iterations, T, marker='None', linestyle='-', zorder=3, label=r"$T_{\mathrm{NN}}$")
    if plot_errorbar==0:
        ax.errorbar(iterations, E, yerr=E_std, fmt='o', capsize=3, markersize=3, zorder=3, label=r"$E_{\mathrm{NN}}$ with std")
    elif plot_errorbar==1:
        ax.errorbar(iterations, E, yerr=E_err, fmt='o', capsize=3, markersize=3, zorder=3, label=r"$E_{\mathrm{NN}}$ with err")
    else:
        ax.plot(iterations, E, marker='None', linestyle='-', zorder=3, label=r"$E_{\mathrm{NN}}$")
    ax.plot(iterations, T_grad, marker='None', linestyle='-', zorder=2, label=r"$T_{\mathrm{NN}, \nabla}$")
    ax.plot(iterations, E_grad, marker='None', linestyle='-', zorder=2, label=r"$E_{\mathrm{NN}, \nabla}$")
    ax.plot(iterations, T_JF, marker='None', linestyle='-', zorder=2, label=r"$T_{\mathrm{NN}, \mathrm{JF}}$")
    ax.plot(iterations, E_JF, marker='None', linestyle='-', zorder=2, label=r"$E_{\mathrm{NN}, \mathrm{JF}}$")
    ax.axhline(y=exact_value, color='red', linestyle='--', label=f"{label_exact_value}")
    ax.set_title(f"Energies of {title_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"Energy per particle [{energy_unit}]")
    ax.set_ylim([y_min_lim,y_max_lim])
    ax.grid(True, which='major', linestyle='--', alpha=0.75)
    ax.grid(True, which='minor', linestyle=':', alpha=0.75)
    ax.legend(frameon=True, framealpha=0.7)
    
    if energy_unit_second_label:
        if conversion_factor is None:
            raise ValueError("A positive conversion_factor is required.")
        ax2=ax.secondary_yaxis(location="right", functions=(lambda x: x*conversion_factor, lambda x: x/conversion_factor))
        ax2.set_ylabel(rf"Energy per particle [{energy_unit_second_label}]")
    # fig.tight_layout()
    plt.show()
    
    num_fig+=1
    
    grad_list=np.array(training_output_data["grad_list"])
    index_min_en=np.argmin(E)
    print("Minimum Energy:")
    print(f"Epoch: {index_min_en: d}")
    print(f"T_mean: {T[index_min_en]: .04f}")
    print(f"V_mean: {V[index_min_en]: .04f}")
    print(f"Energy mean: {E[index_min_en]: .04f}")
    print(f"Energy std_dev: {E_std[index_min_en]: .04f}")
    print(f"Energy stoch_err: {E_err[index_min_en]: .04f}")
    print(f"Gradient norm before clip: {grad_list[index_min_en]:.6f}\n")
    #minimum energy std dev
    index_min_en_std_dev=np.argmin(E_std)
    print("Minimum Energy std dev:")
    print(f"Epoch: {index_min_en_std_dev: d}")
    print(f"T_mean: {T[index_min_en_std_dev]: .04f}")
    print(f"V_mean: {V[index_min_en_std_dev]: .04f}")
    print(f"Energy mean: {E[index_min_en_std_dev]: .04f}")
    print(f"Energy std_dev: {E_std[index_min_en_std_dev]: .04f}")
    print(f"Energy stoch_err: {E_err[index_min_en_std_dev]: .04f}")
    print(f"Gradient norm before clip: {grad_list[index_min_en_std_dev]:.6f}\n")
    #minimum grad
    index_min_grad=np.argmin(grad_list)
    print("Minimum Grad:")
    print(f"Epoch: {index_min_grad: d}")
    print(f"T_mean: {T[index_min_grad]: .04f}")
    print(f"V_mean: {V[index_min_grad]: .04f}")
    print(f"Energy mean: {E[index_min_grad]: .04f}")
    print(f"Energy std_dev: {E_std[index_min_grad]: .04f}")
    print(f"Energy stoch_err: {E_err[index_min_grad]: .04f}")
    print(f"Gradient norm before clip: {grad_list[index_min_grad]:.6f}\n")
    
    
    return num_fig



def model_from_training_plot(training_input_data, training_output_data, model_NN, features, x_start, x_end, x_samples,
                            norm_const, num_fig, title_name, x_label, model_theo=None, show_conf_sampled=False, show_der=False, pbc=False):
    
    plt.rcParams['mathtext.fontset'] = 'cm'
    plt.rcParams['font.size'] = 18
    # dimension=training_input_data["dimension"]
    if not isinstance(norm_const, torch.Tensor):
        norm_const=torch.tensor([norm_const,])
    elif norm_const.shape==torch.Size([]):
        norm_const=norm_const.unsqueeze(0)
    last_config_sampled=training_output_data["current_config"]
    if pbc:
        L=training_input_data["Length_box"].detach().numpy()
    
    if features==1:
        if show_conf_sampled:
            x_sampled=last_config_sampled
            f_sampled=(model_NN(x_sampled)-model_NN(norm_const)).detach().numpy()
            psi_sampled=np.exp(f_sampled)
            psi2_sampled=psi_sampled**2
        
        x_data=torch.linspace(x_start, x_end, x_samples).unsqueeze(1)
        x_data=x_data.requires_grad_(True)
        f_NN=model_NN(x_data)-model_NN(norm_const)
        psi_NN=torch.exp(f_NN)
        if show_der:
            psi_NN_der=torch.autograd.grad(outputs=psi_NN.sum(), inputs=x_data, create_graph=True)[0]
            psi_NN_sec_der=torch.autograd.grad(outputs=psi_NN_der.sum(), inputs=x_data, create_graph=False)[0]
        x_data=x_data.requires_grad_(False).detach().numpy()
        f_NN=f_NN.detach().numpy()
        psi_NN=psi_NN.detach().numpy()
        psi2_NN=psi_NN**2
        if show_der:
            psi_NN_der=psi_NN_der.detach().numpy()
            psi_NN_sec_der=psi_NN_sec_der.detach().numpy()
        
        
        
        if model_theo is not None:
            model_theo=model_theo(x_data)
            psi_theo=np.exp(model_theo)
            psi2_theo=psi_theo**2
        
        
        
        #f
        # color_NN='#264653'
        # color_sampled='#E9C46A'
        # color_theo='#2A9D8F'
        
        # color_NN='#5E60CE'
        # color_sampled='#F72585'
        # color_theo='#4CC9A0'
        
        
        # color_NN='#606C38'
        # color_sampled='#BC6C25'
        # color_theo='#283618'
        
        # NN: #3A506B · Sampled: #D1495B · Theo: #00798C
        
        # color_NN='#3A506B'
        # color_sampled='#D1495B'
        # color_theo='#00798C'
        
        color_NN = '#3568A8'
        color_sampled = '#E69F00'
        color_theo = '#CC4C65'
        padding_increment=0.2
        if model_theo is not None:
            all_f_values=np.concatenate([f_NN, model_theo])
        else:
            all_f_values=f_NN
        y_min_lim=min(all_f_values)
        y_max_lim=max(all_f_values)
        padding=padding_increment*(y_max_lim-y_min_lim)
        y_min_lim=y_min_lim-padding
        y_max_lim=y_max_lim+padding
        
        fig, ax=plt.subplots(num=num_fig, figsize=(16, 9), dpi=120, layout="constrained")
        ax.plot(x_data, f_NN, marker='.', linestyle='None', color=color_NN, zorder=2, label=r"$f_{\mathrm{NN}}$")
        if show_conf_sampled:
            ax.plot(x_sampled, f_sampled, marker='.', linestyle='None', color=color_sampled, zorder=3, label=r"$f_{\mathrm{NN}}$")
        if model_theo is not None:
            ax.plot(x_data, model_theo, marker='None', linestyle='-', color=color_theo, zorder=3, label=r"$f_{\mathrm{theo}}$")
        ax.set_title(rf"Logarithmic function $f_{{\mathrm{{NN}}}}=\ln\Psi$ of {title_name}")
        ax.set_xlabel(f"x [{x_label}]")
        ax.set_ylabel(r"$f_{\mathrm{NN}}$")
        ax.set_ylim([y_min_lim,y_max_lim])
        ax.grid(True, which='major', linestyle='--', alpha=0.75)
        ax.grid(True, which='minor', linestyle=':', alpha=0.75)
        ax.legend(frameon=True, framealpha=0.7)
        
        num_fig+=1
        
        
        
        
        
        
        if show_der and (model_theo is not None):
            all_f_values=np.concatenate([psi_NN, psi_NN_der, psi_NN_sec_der, psi_theo])
        elif show_der and model_theo is None:
            all_f_values=np.concatenate([psi_NN, psi_NN_der, psi_NN_sec_der])
        elif not show_der and (model_theo is not None):
            all_f_values=np.concatenate([psi_NN, psi_theo])
        else:
            all_f_values=psi_NN
        y_min_lim=min(all_f_values)
        y_max_lim=max(all_f_values)
        padding=padding_increment*(y_max_lim-y_min_lim)
        y_min_lim=y_min_lim-padding
        y_max_lim=y_max_lim+padding
        
        #psi
        fig, ax=plt.subplots(num=num_fig, figsize=(16, 9), dpi=120, layout="constrained")
        ax.plot(x_data, psi_NN, marker='.', linestyle='None', color=color_NN, zorder=3, label=r"$\Psi_{\mathrm{NN}}$")
        if show_der:
            ax.plot(x_data, psi_NN_der, marker='None', linestyle='-.', color=color_NN, zorder=2, label=r"$\Psi_{\mathrm{NN}}'$")
            ax.plot(x_data, psi_NN_sec_der, marker='None', linestyle=':', color=color_NN, zorder=2, label=r"$\Psi_{\mathrm{NN}}''$")
        if show_conf_sampled:
            ax.plot(x_sampled, psi_sampled, marker='.', linestyle='None', color=color_sampled, zorder=4, label=r"$\Psi_{\mathrm{sampled}}$")
        if pbc:
            ax.axvline(L/2, color='red', linestyle='--', label=r"$\dfrac{L}{2}$")
            ax.axvline(L, color='purple', linestyle='--', label=r"L")
            ax.axvline(np.sqrt(3)*L/2, color='blue', linestyle='--', label=r"$\dfrac{\sqrt{3}}{2}L$")
        if model_theo is not None:
            ax.plot(x_data, psi_theo, marker='None', linestyle='-', color=color_theo, zorder=4, label=r"$\Psi_{\mathrm{theo}}$")
        ax.set_title(rf"Wavefunction $\Psi_{{\mathrm{{NN}}}}$ of {title_name}")
        ax.set_xlabel(f"x [{x_label}]")
        ax.set_ylabel(r"$\Psi_{\mathrm{NN}}$")
        ax.set_ylim([y_min_lim,y_max_lim])
        ax.grid(True, which='major', linestyle='--', alpha=0.75)
        ax.grid(True, which='minor', linestyle=':', alpha=0.75)
        ax.legend(frameon=True, framealpha=0.7)
        
        num_fig+=1
        
        
        if model_theo is not None:
            all_f_values=np.concatenate([psi2_NN, psi2_theo])
        else:
            all_f_values=psi2_NN
        y_min_lim=min(all_f_values)
        y_max_lim=max(all_f_values)
        padding=padding_increment*(y_max_lim-y_min_lim)
        y_min_lim=y_min_lim-padding
        y_max_lim=y_max_lim+padding
        
        
        #psi2
        fig, ax=plt.subplots(num=num_fig, figsize=(16, 9), dpi=120, layout="constrained")
        ax.plot(x_data, psi2_NN, marker='.', linestyle='None', color=color_NN, zorder=3, label=r"$\Psi^2_{\mathrm{NN}}$")
        if show_conf_sampled:
            ax.plot(x_sampled, psi2_sampled, marker='.', linestyle='None', color=color_sampled, zorder=4, label=r"$\Psi^2_{\mathrm{NN}}$")
        if model_theo is not None:
            ax.plot(x_data, psi2_theo, marker='None', linestyle='-', color=color_theo, zorder=4, label=r"$\Psi^2_{\mathrm{theo}}$")
        ax.set_title(rf"Density probability $\Psi^2_{{\mathrm{{NN}}}}$ of {title_name}")
        ax.set_xlabel(f"x [{x_label}]")
        ax.set_ylabel(r"$\Psi^2_{\mathrm{NN}}$")
        ax.set_ylim([y_min_lim,y_max_lim])
        ax.grid(True, which='major', linestyle='--', alpha=0.75)
        ax.grid(True, which='minor', linestyle=':', alpha=0.75)
        ax.legend(frameon=True, framealpha=0.7)
        
        num_fig+=1
    elif features==2:
        norm_const=torch.tensor([norm_const, norm_const])
            
        x_data=np.linspace(x_start, x_end, x_samples)
        y_data=np.linspace(x_start, x_end, x_samples)
        X, Y = np.meshgrid(x_data, y_data)
        
        xy_data=np.stack([X.ravel(), Y.ravel()], axis=1)
        with torch.no_grad():
            xy_data=torch.tensor(xy_data)
            f_NN=model_NN(xy_data)-model_NN(norm_const)
            f_NN=f_NN.detach().numpy().reshape(X.shape)
        psi_NN=np.exp(f_NN)
        psi2_NN=psi_NN**2
    
        
        cmap='coolwarm'
        num_lines=10
        fig, ax=plt.subplots(nrows=1, ncols=2, num=num_fig, figsize=(12, 6), dpi=120, layout="constrained", gridspec_kw={'width_ratios': [1, 0.8]})
        ax[0].remove()
        ax[0]=fig.add_subplot(1,2,1, projection='3d')
        ax[0].xaxis.pane.set_visible(False)
        ax[0].plot_surface(X, Y, f_NN, cmap=cmap, edgecolor='none', zorder=1, alpha=0.85)
        contour_lines=ax[0].contour(X, Y, f_NN, levels=num_lines, colors='black', zorder=2, linewidths=2)
        ax[0].set_title(rf"3D Surface Plot")
        ax[0].set_xlabel(f"x [{x_label}]", labelpad=15)
        ax[0].set_ylabel(f"y [{x_label}]", labelpad=15)
        ax[0].set_zlabel(r"$f_{\mathrm{NN}}$", labelpad=15)
        ax[0].view_init(elev=30, azim=-70)
        
        contour = ax[1].contourf(X, Y, f_NN, levels=40, cmap=cmap)
        contour_lines=ax[1].contour(X, Y, f_NN, levels=num_lines, colors='white', linewidths=0.5, alpha=0.85)
        fig.colorbar(contour, ax=ax[1], fraction=0.15, pad=0.04, shrink=0.73, label=r'$f_{\mathrm{NN}}$')
        ax[1].clabel(contour_lines, inline=True, inline_spacing=0.01, fontsize=10, fmt='%.3f')
        ax[1].set_title(rf"Filled Contour Plot")
        ax[1].set_xlabel(f"x [{x_label}]")
        ax[1].set_ylabel(f"y [{x_label}]")
        ax[1].set_aspect('equal', adjustable='box')
        ax[1].set_anchor('C')
        fig.suptitle(rf"Wavefunction $f_{{\mathrm{{NN}}}}$ of {title_name}")
        plt.show()
        num_fig+=1
        
        
        fig, ax=plt.subplots(nrows=1, ncols=2, num=num_fig, figsize=(12, 6), dpi=120, layout="constrained", gridspec_kw={'width_ratios': [1, 0.8]})
        ax[0].remove()
        ax[0]=fig.add_subplot(1,2,1, projection='3d')
        ax[0].xaxis.pane.set_visible(False)
        ax[0].plot_surface(X, Y, psi_NN, cmap=cmap, edgecolor='none', zorder=1, alpha=0.85)
        contour_lines=ax[0].contour(X, Y, psi_NN, levels=num_lines, colors='black', zorder=2, linewidths=2)
        ax[0].set_title(rf"3D Surface Plot")
        ax[0].set_xlabel(f"x [{x_label}]", labelpad=15)
        ax[0].set_ylabel(f"y [{x_label}]", labelpad=15)
        ax[0].set_zlabel(r"$\Psi_{\mathrm{NN}}$", labelpad=15)
        ax[0].view_init(elev=30, azim=-70)
        
        contour = ax[1].contourf(X, Y, psi_NN, levels=40, cmap=cmap)
        contour_lines=ax[1].contour(X, Y, psi_NN, levels=num_lines, colors='white', linewidths=0.5, alpha=0.85)
        fig.colorbar(contour, ax=ax[1], fraction=0.15, pad=0.04, shrink=0.73, label=r'$\Psi_{\mathrm{NN}}$')
        ax[1].clabel(contour_lines, inline=True, inline_spacing=0.01, fontsize=10, fmt='%.3f')
        ax[1].set_title(rf"Filled Contour Plot")
        ax[1].set_xlabel(f"x [{x_label}]")
        ax[1].set_ylabel(f"y [{x_label}]")
        ax[1].set_aspect('equal', adjustable='box')
        ax[1].set_anchor('C')
        fig.suptitle(rf"Wavefunction $\Psi_{{\mathrm{{NN}}}}$ of {title_name}")
        plt.show()
        num_fig+=1
        
        fig, ax=plt.subplots(nrows=1, ncols=2, num=num_fig, figsize=(12, 6), dpi=120, layout="constrained", gridspec_kw={'width_ratios': [1, 0.8]})
        ax[0].remove()
        ax[0]=fig.add_subplot(1,2,1, projection='3d')
        ax[0].xaxis.pane.set_visible(False)
        ax[0].plot_surface(X, Y, psi2_NN, cmap=cmap, edgecolor='none', zorder=1, alpha=0.85)
        contour_lines=ax[0].contour(X, Y, psi2_NN, levels=num_lines, colors='black', zorder=2, linewidths=2)
        ax[0].set_title(rf"3D Surface Plot")
        ax[0].set_xlabel(f"x [{x_label}]", labelpad=15)
        ax[0].set_ylabel(f"y [{x_label}]", labelpad=15)
        ax[0].set_zlabel(r"$\Psi^2_{\mathrm{NN}}$", labelpad=15)
        ax[0].view_init(elev=30, azim=-70)
        
        contour = ax[1].contourf(X, Y, psi2_NN, levels=40, cmap=cmap)
        contour_lines=ax[1].contour(X, Y, psi2_NN, levels=num_lines, colors='white', linewidths=0.5, alpha=0.85)
        fig.colorbar(contour, ax=ax[1], fraction=0.15, pad=0.04, shrink=0.73, label=r'$\Psi^2_{\mathrm{NN}}$')
        ax[1].clabel(contour_lines, inline=True, inline_spacing=0.01, fontsize=10, fmt='%.3f')
        ax[1].set_title(rf"Filled Contour Plot")
        ax[1].set_xlabel(f"x [{x_label}]")
        ax[1].set_ylabel(f"y [{x_label}]")
        ax[1].set_aspect('equal', adjustable='box')
        ax[1].set_anchor('C')
        fig.suptitle(rf"Wavefunction $\Psi^2_{{\mathrm{{NN}}}}$ of {title_name}")
        plt.show()
        
        num_fig+=1
        
    return num_fig
    
def std_from_training_plot(training_input_data, training_output_data, num_fig, title_name, energy_unit, log_x=False, log_y=False):
    
    n_particles=training_input_data["n_particles"]
    epochs=training_input_data["epochs"]
    iterations=np.arange(1, epochs+1)
    
    en_std_devs=np.array(training_output_data["energy_std_dev_list"])/n_particles
    fig, ax=plt.subplots(num=num_fig, dpi=120, figsize=(12,6), layout="constrained")
    ax.plot(iterations, en_std_devs, marker='None', linestyle='-')
    ax.set_title(f"Standard deviation per particle of" +f"\n{title_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(rf"$\sigma_{{\mathrm{{part}}}}$ [{energy_unit}]")
    if log_x:
        ax.set_xscale('log', base=10)
    if log_y:
        ax.set_yscale('log', base=10)
    ax.grid(True, which='major', linestyle='--', alpha=0.75)
    ax.grid(True, which='minor', linestyle=':', alpha=0.75)
    plt.show()
    num_fig+=1
    
    max_en_std=np.max(en_std_devs)
    min_en_std=np.min(en_std_devs)
    print("Maximum Energy std:")
    print(f"Energy std_dev: {max_en_std: .04g}")
    print("Minimum Energy std:")
    print(f"Energy std_dev: {min_en_std: .04g}\n")
    
    
    return num_fig


def lr_from_training_plot(training_input_data, training_output_data, num_fig, title_name, log_x=False, log_y=False):
    
    
    epochs=training_input_data["epochs"]
    iterations=np.arange(1, epochs+1)
    
    lr_list=np.array(training_output_data["lr_list"])
    fig, ax=plt.subplots(num=num_fig, dpi=120, figsize=(12,6), layout="constrained")
    ax.step(iterations, lr_list, where='post',color='royalblue', linewidth=1.8)
    # ax.step(iterations, lr_list, where='pre',color='red', linewidth=1.8)
    ax.set_title(f"Learning rate applied to NN for" +f"\n{title_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(rf"Learning rate")
    if log_x:
        ax.set_xscale('log', base=10)
    if log_y:
        ax.set_yscale('log', base=10)
    ax.grid(True, which='major', linestyle='--', alpha=0.75)
    ax.grid(True, which='minor', linestyle=':', alpha=0.75)
    plt.show()
    num_fig+=1
    
    max_lr=np.max(lr_list)
    min_lr=np.min(lr_list)
    print("Maximum Learning rate:")
    print(f"lr: {max_lr: .04g}")
    print("Minimum Learning rate:")
    print(f"lr: {min_lr: .04g}\n")
    
    return num_fig


def delta_from_training_plot(training_input_data, training_output_data, num_fig, title_name, delta_unit, log_x=False, log_y=False):
    
    
    epochs=training_input_data["epochs"]
    iterations=np.arange(1, epochs+1)
    
    delta_list=np.array(training_output_data["delta_list"])
    fig, ax=plt.subplots(num=num_fig, dpi=120, figsize=(12,6), layout="constrained")
    ax.plot(iterations, delta_list,marker='.', markersize=1.25,  linestyle='None', linewidth=0.5, color='purple')
    # ax.step(iterations, lr_list, where='pre',color='red', linewidth=1.8)
    ax.set_title(f"Delta value for Metropolis sampling of "+ f"\n{title_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(rf"$\Delta$ [{delta_unit}]")
    if log_x:
        ax.set_xscale('log', base=10)
    if log_y:
        ax.set_yscale('log', base=10)
    ax.grid(True, which='major', linestyle='--', alpha=0.75)
    ax.grid(True, which='minor', linestyle=':', alpha=0.75)
    plt.show()
    num_fig+=1
    
    max_delta=np.max(delta_list)
    min_delta=np.min(delta_list)
    print("Maximum Delta:")
    print(f"lr: {max_delta: .04g}")
    print("Minimum Delta:")
    print(f"lr: {min_delta: .04g}\n")
    
    return num_fig


def acceptance_ratio_from_training_plot(training_input_data, training_output_data, num_fig, title_name, log_x=False, log_y=False):
    
    
    epochs=training_input_data["epochs"]
    iterations=np.arange(1, epochs+1)
    
    acceptance_ratio_list=np.array(training_output_data["acceptance_ratio_list"])
    fig, ax=plt.subplots(num=num_fig, dpi=120, figsize=(12,6), layout="constrained")
    ax.plot(iterations, acceptance_ratio_list,marker='None', linestyle='-', color='red')
    # ax.step(iterations, lr_list, where='pre',color='red', linewidth=1.8)
    ax.set_title(f"Acceptance ratio of sampling of" +f"\n{title_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(rf"Acceptance ratio [$\%$]")
    if log_x:
        ax.set_xscale('log', base=10)
    if log_y:
        ax.set_yscale('log', base=10)
    ax.grid(True, which='major', linestyle='--', alpha=0.75)
    ax.grid(True, which='minor', linestyle=':', alpha=0.75)
    plt.show()
    num_fig+=1
    
    return num_fig

def grad_from_training_plot(training_input_data, training_output_data, num_fig, title_name, log_x=False, log_y=False):
    
    
    epochs=training_input_data["epochs"]
    iterations=np.arange(1, epochs+1)
    
    grad_list=np.array(training_output_data["grad_list"])
    fig, ax=plt.subplots(num=num_fig, dpi=120, figsize=(12,6), layout="constrained")
    ax.plot(iterations, grad_list ,marker='None', linestyle='-', color='#454545')
    # ax.step(iterations, lr_list, where='pre',color='red', linewidth=1.8)
    ax.set_title(rf"Norm of gradient of loss function with respect to parameters $\theta_{{\mathrm{{NN}}}}$ of" +f"\n{title_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"||$\delta \theta_{NN}$||")
    if log_x:
        ax.set_xscale('log', base=10)
    if log_y:
        ax.set_yscale('log', base=10)
    ax.grid(True, which='major', linestyle='--', alpha=0.75)
    ax.grid(True, which='minor', linestyle=':', alpha=0.75)
    plt.show()
    num_fig+=1
    
    max_grad=np.max(grad_list)
    min_grad=np.min(grad_list)
    print("Maximum loss gradient norm:")
    print(f"lr: {max_grad: .04g}")
    print("Minimum loss gradient norm:")
    print(f"lr: {min_grad: .04g}\n")
    
    
    return num_fig

def non_finite_and_clipped_values_from_training_plot(training_input_data, training_output_data, num_fig, title_name, log_x=False, log_y=False):
    
    
    epochs=training_input_data["epochs"]
    iterations=np.arange(1, epochs+1)
    
    fraction_nonfinite_values_list=np.array(training_output_data["fraction_nonfinite_values_list"])
    fraction_clipped_values_list=np.array(training_output_data["fraction_clipped_values_list"])
    fig, ax=plt.subplots(num=num_fig, dpi=120, figsize=(12,6), layout="constrained")
    ax.plot(iterations, fraction_nonfinite_values_list ,marker='None', linestyle='-', color='#008C95', label='non-finite values')
    ax.plot(iterations, fraction_clipped_values_list ,marker='None', linestyle='-', color='#8064A2', label='clipped values')
    # ax.step(iterations, lr_list, where='pre',color='red', linewidth=1.8)
    ax.set_title(f"Non-finite and clipped values of energies for" +f"\n{title_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"Percentage [$\%$]")
    if log_x:
        ax.set_xscale('log', base=10)
    if log_y:
        ax.set_yscale('log', base=10)
    ax.grid(True, which='major', linestyle='--', alpha=0.75)
    ax.grid(True, which='minor', linestyle=':', alpha=0.75)
    ax.legend(frameon=True, framealpha=0.7)
    plt.show()
    num_fig+=1
    
    return num_fig

def control_from_training_plot(training_input_data, training_output_data, num_fig, title_name, log_x=False, log_y=False):
    
    
    epochs=training_input_data["epochs"]
    iterations=np.arange(1, epochs+1)
    
    control_list=np.array(training_output_data["control_list"])
    fig, ax=plt.subplots(num=num_fig, dpi=120, figsize=(12,6), layout="constrained")
    ax.plot(iterations, control_list ,marker='None', linestyle='-', color='#008C95')
    # ax.step(iterations, lr_list, where='pre',color='red', linewidth=1.8)
    ax.set_title(f"Control function values to set clipping of energies for" +f"\n{title_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"Control function value")
    if log_x:
        ax.set_xscale('log', base=10)
    if log_y:
        ax.set_yscale('log', base=10)
    ax.grid(True, which='major', linestyle='--', alpha=0.75)
    ax.grid(True, which='minor', linestyle=':', alpha=0.75)
    plt.show()
    num_fig+=1
    
    return num_fig

def autocorrelation_from_training_plot(training_input_data, training_output_data, model, samples, batch, title_name, num_fig, autocorr_terms=25, log_x=False, log_y=False):
    
    n_particles=training_input_data["n_particles"]
    dimension=training_input_data["dimension"]
    exp_function=training_input_data["exp_function"]
    [kinetic_factor, potentials]=training_input_data["energy_info"]
    
    current_config=training_output_data["current_config"]
    delta_list=training_output_data["delta_list"]
    
    sampler=Sampler(n_particles=n_particles, dimension=dimension, 
                    exp_function=exp_function)
    # MC_samples=5000
    # batch_autocorr=1
    current_config_autocorr, acceptance_ratio_autocorr=sampler.metropolis_sampling_parallel_walkers_batch(model, current_config, delta_list[-1], 
                            samples, sweep_per_save=4, batch=batch, burned_sweep=3, save_data=True)

    data_autocorr=compute_energy_local(model, current_config_autocorr, kinetic_factor, potentials,
                              exp_function, n_particles)
    local_energies_autocorr=data_autocorr[0]
    local_energies_autocorr=local_energies_autocorr.reshape(-1,batch,1)


    saved_samples_per_walker=local_energies_autocorr.shape[0]
    
    C_tau_terms_per_walker=[]
    if autocorr_terms<saved_samples_per_walker:
        for i in range(batch):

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
        
        # plt.close(fig=num_fig)
        fig, ax=plt.subplots(num=num_fig, figsize=(12,6), dpi=120, layout="constrained")
        ax.plot(tau, C_tau_terms_mean, marker='.', linestyle='-', label='data')
        ax.plot(x_data_exp_model_HO, y_data_exp_model_HO, marker='None', linestyle='-', label='model')
        ax.set_title(f"{title_name}")
        ax.set_ylabel(r"$c(E)_{\tau}$")
        ax.set_xlabel(r"$\tau$")
        if log_x:
            ax.set_xscale('log', base=10)
        if log_y:
            ax.set_yscale('log', base=10)
        ax.grid(True, which='major', linestyle='--', alpha=0.75)
        ax.grid(True, which='minor', linestyle=':', alpha=0.75)
        ax.legend(frameon=True, framealpha=0.7)
        plt.show()
        
        num_fig+=1
        
        return num_fig
    
    
def distr_parameter_NN(layer_model, num_fig, bins=10, log_x=False, log_y=False):
    weights=layer_model.weight.detach().numpy().flatten()
    biases=layer_model.bias.detach().numpy().flatten()
    # weights = model_HO.layers[0].weight.detach().numpy().flatten()
    fig, ax=plt.subplots(num=num_fig, figsize=(12,6), dpi=120, layout="constrained")
    ax.hist(weights, bins=bins, density=True, edgecolor="black", label="weights")
    ax.hist(biases, bins=bins, density=True, edgecolor="black", label="biases")
    ax.set_title(f"Distribution of parameters on NN")
    ax.set_xlabel("Parameter value")
    ax.set_ylabel("Probability density")
    if log_x:
        ax.set_xscale('log', base=10)
    if log_y:
        ax.set_yscale('log', base=10)
    ax.grid(True, which='major', linestyle='--', alpha=0.75)
    ax.grid(True, which='minor', linestyle=':', alpha=0.75)
    ax.legend(frameon=True, framealpha=0.7)
    plt.show()
    
    num_fig+=1
    
    return num_fig
    
    
    