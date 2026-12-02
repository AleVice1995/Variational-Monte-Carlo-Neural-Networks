# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 09:58:32 2026

@author: Ale
"""

import torch
import torch.nn as nn
import numpy as np
from torch.func import vmap, jacrev, functional_call, hessian, jvp
# from torch.utils.data import DataLoader
# from torch.utils.data import TensorDataset

class Sampler():
    def __init__(self, n_particles, dimension,
                 pbc_cond=False, length_box_pbc=0.0,
                 exp_function=True, single_particle_move=False,
                 min_accep_ratio=0.40, max_accep_ratio=0.60):
        
        self.n_particles=n_particles
        self.dimension=dimension
        self.pbc_cond=pbc_cond
        self.length_box_pbc=length_box_pbc
        self.single_particle_move=single_particle_move
        self.exp_function=exp_function
        self.min_accep_ratio=min_accep_ratio
        self.max_accep_ratio=max_accep_ratio
        
        
    # def 
    
    
    
    def metropolis_sampling(self, model, current_config, delta, 
                            new_samples, burn_samples, save_data):
        
        total_samples=new_samples+burn_samples
        
        new_config_list=[]
        accepted_new_samples=0
        # cont_burn=0
        
        # current_config=current_config.reshape(-1, self.dimension)
        if self.pbc_cond:
            L=self.length_box_pbc
        
        with torch.no_grad():
            i=0
            while i<total_samples:
                # cont
                new_config=current_config.clone()
                if self.single_particle_move:
                    particle=i%self.n_particles
                    
                    
                    idx_start = self.dimension * particle
                    idx_end = idx_start + self.dimension
                    
                    displacement=delta*(torch.rand(self.dimension)-0.5)
                    
                    new_config[idx_start:idx_end]+=displacement
                else:
                    displacement=delta*(torch.rand_like(current_config)-0.5)
                    new_config+=displacement
                    
                if self.pbc_cond:
                    new_config=new_config-L*torch.round((new_config/L))
                
                y_new=model(new_config)
                if i==0:
                    y_current=model(current_config)
                    
                if self.exp_function:
                    log_ratio=torch.clamp(2*(y_new-y_current), max=0.0)
                    p=torch.exp(log_ratio)
                else:
                    p=(y_new/y_current).square()
                    p=torch.clamp(p, max=1.0)
                    
                if torch.rand((), device=p.device)<=p:
                    current_config=new_config
                    y_current=y_new
                    if i>=burn_samples:
                        accepted_new_samples+=1
                if save_data and i>=burn_samples:
                    new_config_list.append(current_config.clone())
                
                i+=1
            acceptance_ratio=accepted_new_samples/new_samples
            
            if save_data:
                print(f"delta: {delta:.04f}")
                print(f"Acceptance ratio: {acceptance_ratio:.04f}\n")
                return torch.stack(new_config_list), acceptance_ratio
            return acceptance_ratio    
        
        
    def metropolis_sampling_parallel_walkers_batch(self, model, current_config, delta, 
                            new_samples, batch,sweep_per_save, burned_sweep, save_data, file=None):
        
        
        new_config_list=[]
        accepted_new_samples=0        
        single=(current_config.ndim==1)
        if single:
            current_config=current_config.unsqueeze(0)
            
        current_config=current_config.reshape(current_config.shape[0],-1,self.dimension)
        # burned_sweep=10
        # batch=300
        
        num_save=int(new_samples/batch)
        # sweep_per_save=1
        # num_save=60
        tot_sweep=burned_sweep+(sweep_per_save*num_save)
        burned_loops=int(self.n_particles*burned_sweep)
        loops_during_save=int(self.n_particles*(sweep_per_save*num_save))
        total_proposals=loops_during_save+burned_loops
        
        # current_config=current_config.reshape(-1, self.dimension)
        if self.pbc_cond:
            L=self.length_box_pbc
        
        with torch.no_grad():
            i=0
            cont_after_burn=0
            while i<total_proposals:
                # cont
                if i==0:
                    if current_config.shape[0]==1:
                        current_config=current_config.expand(batch,self.n_particles, self.dimension)
                    else:
                        current_config=current_config[-batch:,:, :]
                new_config=current_config.clone()
                particle=i%self.n_particles
                
                displacement=delta*(torch.rand(batch,  self.dimension)-0.5)
                
                new_config[:,particle,:]+=displacement
                    
                if self.pbc_cond:
                    new_config=new_config-L*torch.round((new_config/L))
                
                y_new=model(new_config.reshape(new_config.shape[0],-1))
                if i==0:
                    y_current=model(current_config.reshape(new_config.shape[0],-1))
                    
                if self.exp_function:
                    log_ratio=torch.clamp(2*(y_new-y_current), max=0.0)
                    p=torch.exp(log_ratio)
                else:
                    p=(y_new/y_current).square()
                    p=torch.clamp(p, max=1.0)
                
                cond=(torch.rand((batch,1), device=p.device)<=p)
                current_config=torch.where(cond.unsqueeze(-1), new_config, current_config)
                y_current=torch.where(cond, y_new, y_current)
                if i>=burned_loops:
                    accepted_new_samples+=torch.sum(cond)
                    if particle==(self.n_particles-1):
                        cont_after_burn+=1
                        if save_data and cont_after_burn%sweep_per_save==0:
                            new_config_to_save=current_config.reshape(current_config.shape[0],-1)
                            new_config_list.append(new_config_to_save)
                    
                        
                    
                
                
                
                i+=1
            
            acceptance_ratio=accepted_new_samples/(batch*loops_during_save)
            
            if save_data:
                print(f"delta: {delta:.04f}")
                print(f"Acceptance ratio: {acceptance_ratio:.04f}\n")
                if file is not None:
                    file.write(f"delta: {delta:.04f}\n")
                    file.write(f"Acceptance ratio: {acceptance_ratio:.04f}\n")
                new_config_list=torch.cat(new_config_list, dim=0)
                return new_config_list, acceptance_ratio
            return acceptance_ratio    
        
        
    def delta_finder(self, model, current_config, delta, burned_sweep, file=None):
        print("Finding new best delta parameter...")
        if file is not None:
            file.write("Finding new best delta parameter...\n")
        samples=2000
        batch=200
        sweep_per_save=1
        delta_list=[]
        func_temp=0
        func_temp_list=[]
        min_acc_ratio=self.min_accep_ratio
        max_acc_ratio=self.max_accep_ratio
        
        
        for i in range(2):
            delta=self.modify_delta(delta, func_temp)
            
            acceptance_ratio=self.metropolis_sampling_parallel_walkers_batch(model, current_config, delta, 
                                    samples, batch, sweep_per_save, burned_sweep=burned_sweep, save_data=False, file=file)
            
            if acceptance_ratio>min_acc_ratio and acceptance_ratio<max_acc_ratio:
                break
            
            delta_list.append(delta)
            func_temp=acceptance_ratio-0.5
            func_temp_list.append(func_temp)
        
        i=0
        num_of_evaluation=20
        while (acceptance_ratio<min_acc_ratio or acceptance_ratio>max_acc_ratio) and i<num_of_evaluation:
            if (np.sign(func_temp_list[0])==-np.sign(func_temp_list[1])):
                delta=(delta_list[0]+delta_list[1])/2
                print(f"Testing delta: {delta:.04f}...")
                if file is not None:
                    file.write(f"Testing delta: {delta:.04f}...\n")
                acceptance_ratio=self.metropolis_sampling_parallel_walkers_batch(model, current_config, delta, 
                                        samples, batch, sweep_per_save, burned_sweep=burned_sweep, save_data=False, file=file)
                print(f"Acceptance ratio: {acceptance_ratio: .04f}")
                if file is not None:
                    file.write(f"Acceptance ratio: {acceptance_ratio: .04f}\n")
                func_temp=acceptance_ratio-0.5
                if (np.sign(func_temp)==np.sign(func_temp_list[0])):
                    delta_list[0]=delta
                    func_temp_list[0]=func_temp
                else:
                    delta_list[1]=delta
                    func_temp_list[1]=func_temp
            else:
                # m=(delta_value_list[1]-delta_value_list[0])/(f_temp_list[1]-f_temp_list[0])
                # Delta=delta_value_list[1]-m*f_temp_list[1]
                delta=self.modify_delta(delta_list[-1], func_temp)
                if delta==self.length_box_pbc:
                    break
                print(f"Testing Delta: {delta:.04f}...")
                if file is not None:
                    file.write(f"Testing Delta: {delta:.04f}...\n")
                acceptance_ratio=self.metropolis_sampling_parallel_walkers_batch(model, current_config, delta, 
                                        samples, batch, sweep_per_save, burned_sweep=burned_sweep, save_data=False, file=file)
                print(f"Acceptance ratio: {acceptance_ratio: .04f}")
                if file is not None:
                    file.write(f"Acceptance ratio: {acceptance_ratio: .04f}\n")
                func_temp=acceptance_ratio-0.5
                delta_list[0]=delta_list[1]
                delta_list[1]=delta
                func_temp_list[0]=func_temp_list[1]
                func_temp_list[1]=func_temp
            i+=1
        
        print("Search complete\n")
        if file is not None:
            file.write("Search complete\n")
        # acceptance_ratio=self.new_config(curr_config, Delta, 10000, exp_function, save_data=False)
        # print(f"Delta: {Delta:.04f}")
        # print(f"Acceptance ratio: {acceptance_ratio:.04f}\n")
        return delta
    
    def modify_delta(self, Delta, f):
        if f>0:
            increment=1.5
        else:
            increment=1.9
        
        Delta=Delta*(1+f*increment)
        if self.pbc_cond:
            Delta=min(Delta, self.length_box_pbc)
        return Delta