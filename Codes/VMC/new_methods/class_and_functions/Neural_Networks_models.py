# -*- coding: utf-8 -*-
"""
Created on Sun Oct 25 08:55:08 2026

@author: Ale
"""

# import numpy as np
import torch
import torch.nn as nn
import numpy as np
from torch.func import vmap, jacrev, functional_call, hessian
from torch.func import jvp
from itertools import product
# from torch.utils.data import DataLoader
# from torch.utils.data import TensorDataset


class Neural_Network_VMC_HO(nn.Module):
    
    def __init__(self, layers, activations):
        super().__init__()
        self.num_of_layers=len(layers)
        self.layers=nn.ModuleList()
        self.activations=nn.ModuleList(activations)
        
        for i in range(self.num_of_layers-1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))
            nn.init.xavier_uniform_(self.layers[i].weight)
            # nn.init.zeros_(self.layers[i].bias)
            
    
        nn.init.normal_(self.layers[-1].weight, mean=0.0, std=1e-3)
        # nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        
    def forward(self, x):
        
        for i in range(self.num_of_layers-1):
            z=self.layers[i](x)
            x=self.activations[i](z)
            
        return x
    
    
    
    
    
class Neural_Network_VMC_HO2(nn.Module):
    def __init__(self, layers, activations, dimension):
        super().__init__()
        self.num_of_layers=len(layers)
        self.layers=nn.ModuleList()
        self.activations=nn.ModuleList(activations)
        self.dimension=dimension
        
        for i in range(self.num_of_layers-1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))
            nn.init.xavier_uniform_(self.layers[i].weight)
            # nn.init.zeros_(self.layers[i].bias)
            
    
        nn.init.normal_(self.layers[-1].weight, mean=0.0, std=1e-3)
        # nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        
    # def forward(self, x):
    #     for i in range(self.num_of_layers-1):
    #         z=self.layers[i](x)
    #         x=self.activations[i](z)
            
    #     return x
    
    def forward(self, x):
        
        single=(x.ndim==1)
        
        if single:
            x=x.unsqueeze(0)
        
        x=x.reshape(x.shape[0],-1,self.dimension)
        n_particles=x.shape[1]
        out=self.pos(x).sum(1)
        return out.squeeze(0) if single else out
     
    def pos(self, x):
        for i in range(self.num_of_layers-1):
            z=self.layers[i](x)
            x=self.activations[i](z)
            
        return x
    
    
     
        
        
class Neural_Network_VMC_HeHe(nn.Module):
    
    def __init__(self, layers_pos, activations_pos, layers_dist, activations_dist, dimension):
        super().__init__()
        
        #initializing POS subnet
        self.num_of_layers_pos=len(layers_pos)
        self.layers_pos=nn.ModuleList()
        self.activations_pos=nn.ModuleList(activations_pos)
        self.dimension=dimension
        
        for i in range(self.num_of_layers_pos-1):
            self.layers_pos.append(nn.Linear(layers_pos[i], layers_pos[i+1]))
            nn.init.xavier_uniform_(self.layers_pos[i].weight)
            # nn.init.zeros_(self.layers_pos[i].bias)
        
        nn.init.normal_(self.layers_pos[-1].weight, mean=0.0, std=1e-3)
        # nn.init.zeros_(self.layers_pos[-1].weight)
        nn.init.zeros_(self.layers_pos[-1].bias)
        
        #initializing DIST subnet
        self.num_of_layers_dist=len(layers_dist)
        self.layers_dist=nn.ModuleList()
        self.activations_dist=nn.ModuleList(activations_dist)
        
        for i in range(self.num_of_layers_dist-1):
            self.layers_dist.append(nn.Linear(layers_dist[i], layers_dist[i+1]))
            nn.init.xavier_uniform_(self.layers_dist[i].weight)
            # nn.init.zeros_(self.layers_dist[i].bias)
            
        nn.init.normal_(self.layers_dist[-1].weight, mean=0.0, std=1e-3)
        # nn.init.zeros_(self.layers_dist[-1].weight)
        nn.init.zeros_(self.layers_dist[-1].bias)
        
    def forward(self, x):
        single=(x.ndim==1)
        
        if single:
            x=x.unsqueeze(0)
        
        x=x.reshape(x.shape[0],-1,self.dimension)
        n_particles=x.shape[1]
        
        ij=torch.triu_indices(n_particles,
                              n_particles,
                              offset=1,
                              device=x.device)
        i, j=ij[0], ij[1]
        
        dr=x[:, i, :]- x[:, j,:]
        
        r2=torch.sum(dr**2, dim=-1, keepdim=True)
        r=(r2.sqrt()).clamp_min(1e-12)
        pos_out=self.pos(x).sum(1)
        dist_out=self.dist(r).sum(1)
        # feat=torch.cat([pos_out, dist_out], dim=-1)
        # out=self.rho(feat)
        out=pos_out+dist_out
        return out.squeeze(0) if single else out
    
    def pos(self, x):
        for i in range(self.num_of_layers_pos-1):
            z=self.layers_pos[i](x)
            x=self.activations_pos[i](z)
            
        return x
    
    def dist(self, x):
        for i in range(self.num_of_layers_dist-1):
            z=self.layers_dist[i](x)
            x=self.activations_dist[i](z)
            
        return x
    

'introdurre il length box in qualche maniera'
class Neural_Network_VMC_He_0K(nn.Module):
    
    def __init__(self, layers, activations, length_box_pbc, dimension, switch_power):
        super().__init__()
        self.num_of_layers=len(layers)
        self.layers=nn.ModuleList()
        self.activations=nn.ModuleList(activations)
        self.length_box_pbc=length_box_pbc
        self.dimension=dimension
        self.switch_power=switch_power
        
        for i in range(self.num_of_layers-1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))
            nn.init.xavier_uniform_(self.layers[i].weight)
            # nn.init.zeros_(self.layers[i].bias)
            
    
        nn.init.normal_(self.layers[-1].weight, mean=0.0, std=1e-3)
        # nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
    
    def forward(self, x):
        
        single=(x.ndim==1)
        
        if single:
            x=x.unsqueeze(0)
        
        x=x.reshape(x.shape[0],-1,self.dimension)
        n_particles=x.shape[1]
        
        ij=torch.triu_indices(n_particles,
                              n_particles,
                              offset=1,
                              device=x.device)
        i, j=ij[0], ij[1]
        
        dr=x[:, i, :]- x[:, j,:] #dim: [M_conf, N*(N-1)/2,3]
        dr=dr-self.length_box_pbc*torch.round(dr/self.length_box_pbc)
        
        r2=torch.sum(dr**2, dim=-1, keepdim=True)  #dim: [M_conf, N*(N-1)/2,1]
        x=(r2.sqrt()).clamp_min(1e-12)             #dim: [M_conf, N*(N-1)/2,1]
        # one_over_r=1.0/r
        # x=1.0/r
        
        # mask=x<(self.length_box_pbc/2)
        # switch=torch.where(mask, (1-(x/self.length_box_pbc/2)**2)**3, torch.zeros_like(x))
        # out=torch.sum(switch*self.phi(x), dim=1)   #dim: [M_conf,1]
        
        # out=torch.sum(torch.where(x<(self.length_box_pbc/2), self.phi(x), torch.zeros_like(x)), dim=1)
        out=torch.sum(self.phi(x), dim=1)   #dim: [M_conf,1]
        
        return out.squeeze(0) if single else out #[M,1] or if single [1]
    
    
    def phi(self, x):
        rc=self.length_box_pbc/2
        n=self.switch_power
        switch=(1-(x/rc)**n).clamp_min(0)**3
        
        for i in range(self.num_of_layers-1):
            z=self.layers[i](x)
            x=self.activations[i](z)
        
        return x*switch
    
    
    
class Analytical_WaveFunction_Coulomb_gas(nn.Module):
    
    def __init__(self, dimension, length_box_pbc, parameter_A, parameter_F):
        super().__init__()
        self.dimension=dimension
        self.length_box_pbc=length_box_pbc
        self.A=parameter_A
        self.F=parameter_F
        
        
    
    def forward(self, x):
        single=(x.ndim==1)
        
        if single:
            x=x.unsqueeze(0)
        
        x=x.reshape(x.shape[0],-1,self.dimension)
        n_particles=x.shape[1]
        
        ij=torch.triu_indices(n_particles,
                              n_particles,
                              offset=1,
                              device=x.device)
        i, j=ij[0], ij[1]
        
        dr=x[:, i, :]- x[:, j,:] #dim: [M_conf, N*(N-1)/2,3]
        dr=dr-self.length_box_pbc*torch.round(dr/self.length_box_pbc)
        
        r2=torch.sum(dr**2, dim=-1, keepdim=True)  #dim: [M_conf, N*(N-1)/2,1]
        r=r2.sqrt().clamp_min(1e-12)             #dim: [M_conf, N*(N-1)/2,1]
        
        out=torch.sum(self.jastrow_factor(r), dim=1)  #dim: [M_conf,1]
        return out.squeeze(0) if single else out
    
    def jastrow_factor(self, r):
        rc=self.length_box_pbc/2
        # n=self.switch_power
        n=2
        switch=(1-(r/rc)**n).clamp_min(0)**3
        
        
        pair_ij=-self.A*(1-torch.exp(-r/self.F))/r
        
        return pair_ij*switch#*0#pair_ij#*switch#
        
        
class Slater_Jastrow_WaveFunction_Coulomb_gas(nn.Module):
    
    def __init__(self, n_particles, n_particles_up, dimension, length_box_pbc, parameter_A):
        super().__init__()
        self.n_particles=n_particles
        self.n_particles_up=n_particles_up
        self.n_particles_down=n_particles-n_particles_up
        self.dimension=dimension
        self.length_box_pbc=length_box_pbc
        self.A=parameter_A
        self.recipr_vect=self.construct_k_vector()
        
    
    def construct_k_vector(self):
        
        n_part_up=self.n_particles_up
        n_part_down=self.n_particles_down
        n_part_spin=max(n_part_up, n_part_down)
        n_reciprocal_max=int(np.ceil((n_part_spin**(1/3)-1)/2))
            
        recipr_vect=[torch.tensor(v, dtype=torch.float64) for v in product(range(-n_reciprocal_max, n_reciprocal_max+1), repeat=3)]
        recipr_vect=torch.stack(recipr_vect)
        
        mask=((recipr_vect[:,0]>0) |
              ((recipr_vect[:,0]==0) & (recipr_vect[:,1]>0)) |
              ((recipr_vect[:,0]==0) & (recipr_vect[:,1]==0) & (recipr_vect[:,2]>0)) |
              ((recipr_vect[:,0]==0) & (recipr_vect[:,1]==0) & (recipr_vect[:,2]==0)))
        
        recipr_vect=recipr_vect[mask]
        recipr_vect_norm_squared=torch.norm(recipr_vect, dim=1)**2
        sorted_indices=torch.argsort(recipr_vect_norm_squared)
        recipr_vect=recipr_vect[sorted_indices]
        
        end_indices=int(np.ceil((n_part_spin-1)/2))
        recipr_vect=recipr_vect[:end_indices+1]
            
        
        return recipr_vect
    
    
    def forward(self, x):
        single=(x.ndim==1)
        
        if single:
            x=x.unsqueeze(0)
        
        x=x.reshape(x.shape[0],-1,self.dimension)
        n_particles=self.n_particles
        
        slater_log_det_up, slater_log_det_down=self.construct_det(x)
        # jastrow_up_up, jastrow_down_down, jastrow_up_down=self.construct_jastrow(x)
        
        # out=slater_log_det_up+slater_log_det_down+jastrow_up_up+jastrow_down_down+jastrow_up_down
        out=slater_log_det_up+slater_log_det_down
        return out.squeeze(0) if single else out
        
    

    def construct_det(self, x):
        n_part_up =self.n_particles_up
        k_vect=self.recipr_vect
        L=self.length_box_pbc
        k0=2*torch.pi/L
        
        abs_log_det_up=[]
        abs_log_det_down=[]
        batch=10
        batch=min(x.shape[0], batch)
        tot_loops=int(np.ceil(x.shape[0]/batch))
        for k in range(tot_loops):
            start = k*batch
            end = min((k+1)*batch, x.shape[0])
            
            if n_part_up!=0:
                abs_log_det_up_batch=self.construct_log_det_batch(x, start, end, k0, k_vect, n_part_up, up=True)
                abs_log_det_up.append(abs_log_det_up_batch)
            if n_part_up!=self.n_particles:
                abs_log_det_down_batch=self.construct_log_det_batch(x, start, end, k0, k_vect, n_part_up, up=False)
                abs_log_det_down.append(abs_log_det_down_batch)
        
        if n_part_up==0:
            abs_log_det_up=torch.zeros(size=([x.shape[0],1]))
        elif n_part_up==self.n_particles:
            abs_log_det_down=torch.zeros(size=([x.shape[0],1]))
        else:
            abs_log_det_up=torch.cat(abs_log_det_up, dim=0)
            abs_log_det_down=torch.cat(abs_log_det_down, dim=0)
            
        
        return torch.nan_to_num(abs_log_det_up), torch.nan_to_num(abs_log_det_down)
        
    def construct_log_det_batch(self, x, start_batch, end_batch, k0, k_vect, n_part_up, up):
        
        if up:
            pos=x[start_batch:end_batch, :n_part_up, :]
        else:
            pos=x[start_batch:end_batch, n_part_up:, :]
        
        fact=k0*(pos@(k_vect.T))
        col_cos=torch.cos(fact)
        col_sin=torch.sin(fact)
        mat=torch.cat([col_cos, col_sin[:,:,1:]], dim=-1)
        if up:
            mat=mat[:, :, :n_part_up]
        else:
            n_part_down=self.n_particles-n_part_up
            mat=mat[:, :, :n_part_down]
        abs_log_det_batch=torch.slogdet(mat, )[1].unsqueeze(-1)
        
        return abs_log_det_batch
        
    
    def construct_jastrow(self, x):
        n_particles=self.n_particles
        n_part_up=self.n_particles_up
        n_part_down=self.n_particles_down
        
                
        ij=torch.triu_indices(n_particles,
                              n_particles,
                              offset=1,
                              device=x.device)
        i, j=ij[0], ij[1]
        
        if n_part_up>1:
            mask_up_up=((i<n_part_up) & (j<n_part_up))
            i_up_up=i[mask_up_up]
            j_up_up=j[mask_up_up]
            jastrow_up_up=self.apply_jastrow_parallel_antiparallel(x, i_up_up, j_up_up, parallel=True)
        else:
            jastrow_up_up=torch.zeros(size=([x.shape[0],1]))
        
        if n_part_down>1:
            mask_down_down=((i>=n_part_up) & (j>=n_part_up))
            i_down_down=i[mask_down_down]
            j_down_down=j[mask_down_down]
            jastrow_down_down=self.apply_jastrow_parallel_antiparallel(x, i_down_down, j_down_down, parallel=True)
        else:
            jastrow_down_down=torch.zeros(size=([x.shape[0],1]))
        
        if n_part_up>=1 and n_part_down>=1:
            mask_up_down=(((i<n_part_up) & (j>=n_part_up)) | ((i>=n_part_up) & (j<n_part_up)))
            i_up_down=i[mask_up_down]
            j_up_down=j[mask_up_down]
            jastrow_up_down=self.apply_jastrow_parallel_antiparallel(x, i_up_down, j_up_down, parallel=False)
        else:
            jastrow_up_down=torch.zeros(size=([x.shape[0],1]))
        
        
        return jastrow_up_up, jastrow_down_down, jastrow_up_down
        
        
        
    
    def apply_jastrow_parallel_antiparallel(self, x, row_indices, col_indices, parallel):
        dr=x[:, row_indices, :]- x[:, col_indices,:] #dim: [M_conf, N*(N-1)/2,3]
        dr=dr-self.length_box_pbc*torch.round(dr/self.length_box_pbc)
        r2=torch.sum(dr**2, dim=-1, keepdim=True)  #dim: [M_conf, N*(N-1)/2,1]
        r=r2.sqrt().clamp_min(1e-12)             #dim: [M_conf, N*(N-1)/2,1]
        jastrow_factor=torch.sum(self.jastrow(r, parallel=parallel), dim=1)
        
        return jastrow_factor
        
        
        
        
    def jastrow(self, r, parallel):
        rc=self.length_box_pbc/2
        if parallel:
            F=np.sqrt(self.A/2)
        else:
            F=np.sqrt(self.A)
        
        n=2
        switch=(1-(r/rc)**n).clamp_min(0)**3
        pair_ij=-self.A*(1-torch.exp(-r/F))/r
        
        return pair_ij*switch#*0#pair_ij#*switch#
    
        

        
class Neural_Network_Coulomb_electron_gas(nn.Module):
    
    def __init__(self, n_particles, n_particles_up, dimension, length_box_pbc, switch_power,
                 layers_parallel, activations_parallel, layers_antiparallel, activations_antiparallel):
        super().__init__()
        self.n_particles=n_particles
        self.n_particles_up=n_particles_up
        self.n_particles_down=n_particles-n_particles_up
        self.dimension=dimension
        self.length_box_pbc=length_box_pbc
        
        self.switch_power=switch_power
        
        self.initializing_parallel_subnet(layers_parallel, activations_parallel)
        
        self.initializing_antiparallel_subnet(layers_antiparallel, activations_antiparallel)
        
        
        self.recipr_vect=self.construct_k_vector()
        
    def initializing_parallel_subnet(self, layers, activations):
        self.num_of_layers_parallel=len(layers)
        self.layers_parallel=nn.ModuleList()
        self.activations_parallel=nn.ModuleList(activations)
        
        for i in range(self.num_of_layers_parallel-1):
            self.layers_parallel.append(nn.Linear(layers[i], layers[i+1]))
            nn.init.xavier_uniform_(self.layers_parallel[i].weight)
        
        nn.init.normal_(self.layers_parallel[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.layers_parallel[-1].bias)
        
    def initializing_antiparallel_subnet(self, layers, activations):
        self.num_of_layers_antiparallel=len(layers)
        self.layers_antiparallel=nn.ModuleList()
        self.activations_antiparallel=nn.ModuleList(activations)
        
        for i in range(self.num_of_layers_parallel-1):
            self.layers_antiparallel.append(nn.Linear(layers[i], layers[i+1]))
            nn.init.xavier_uniform_(self.layers_antiparallel[i].weight)
        
        nn.init.normal_(self.layers_antiparallel[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.layers_antiparallel[-1].bias)
        
    
        
        
        
    def construct_k_vector(self):
        
        n_part_up=self.n_particles_up
        n_part_down=self.n_particles_down
        n_part_spin=max(n_part_up, n_part_down)
        n_reciprocal_max=int(np.ceil((n_part_spin**(1/3)-1)/2))
            
        recipr_vect=[torch.tensor(v, dtype=torch.float64) for v in product(range(-n_reciprocal_max, n_reciprocal_max+1), repeat=3)]
        recipr_vect=torch.stack(recipr_vect)
        
        mask=((recipr_vect[:,0]>0) |
              ((recipr_vect[:,0]==0) & (recipr_vect[:,1]>0)) |
              ((recipr_vect[:,0]==0) & (recipr_vect[:,1]==0) & (recipr_vect[:,2]>0)) |
              ((recipr_vect[:,0]==0) & (recipr_vect[:,1]==0) & (recipr_vect[:,2]==0)))
        
        recipr_vect=recipr_vect[mask]
        recipr_vect_norm_squared=torch.norm(recipr_vect, dim=1)**2
        sorted_indices=torch.argsort(recipr_vect_norm_squared)
        recipr_vect=recipr_vect[sorted_indices]
        
        end_indices=int(np.ceil((n_part_spin-1)/2))
        recipr_vect=recipr_vect[:end_indices+1]
            
        
        return recipr_vect
    
    
    def forward(self, x):
        single=(x.ndim==1)
        
        if single:
            x=x.unsqueeze(0)
        
        x=x.reshape(x.shape[0],-1,self.dimension)
        # n_particles=self.n_particles
        
        slater_log_det_up, slater_log_det_down=self.construct_det(x)
        jastrow_up_up, jastrow_down_down, jastrow_up_down=self.construct_jastrow(x)
        
        out=slater_log_det_up+slater_log_det_down+jastrow_up_up+jastrow_down_down+jastrow_up_down
        # out=slater_log_det_up+slater_log_det_down
        return out.squeeze(0) if single else out
        
    

    def construct_det(self, x):
        n_part_up =self.n_particles_up
        k_vect=self.recipr_vect
        L=self.length_box_pbc
        k0=2*torch.pi/L
        
        abs_log_det_up=[]
        abs_log_det_down=[]
        batch=10
        batch=min(x.shape[0], batch)
        tot_loops=int(np.ceil(x.shape[0]/batch))
        for k in range(tot_loops):
            start = k*batch
            end = min((k+1)*batch, x.shape[0])
            
            if n_part_up!=0:
                abs_log_det_up_batch=self.construct_log_det_batch(x, start, end, k0, k_vect, n_part_up, up=True)
                abs_log_det_up.append(abs_log_det_up_batch)
            if n_part_up!=self.n_particles:
                abs_log_det_down_batch=self.construct_log_det_batch(x, start, end, k0, k_vect, n_part_up, up=False)
                abs_log_det_down.append(abs_log_det_down_batch)
        
        if n_part_up==0:
            abs_log_det_up=torch.zeros(size=([x.shape[0],1]))
        elif n_part_up==self.n_particles:
            abs_log_det_down=torch.zeros(size=([x.shape[0],1]))
        else:
            abs_log_det_up=torch.cat(abs_log_det_up, dim=0)
            abs_log_det_down=torch.cat(abs_log_det_down, dim=0)
            
        
        return torch.nan_to_num(abs_log_det_up), torch.nan_to_num(abs_log_det_down)
        
    def construct_log_det_batch(self, x, start_batch, end_batch, k0, k_vect, n_part_up, up):
        
        if up:
            pos=x[start_batch:end_batch, :n_part_up, :]
        else:
            pos=x[start_batch:end_batch, n_part_up:, :]
        
        fact=k0*(pos@(k_vect.T))
        col_cos=torch.cos(fact)
        col_sin=torch.sin(fact)
        mat=torch.cat([col_cos, col_sin[:,:,1:]], dim=-1)
        if up:
            mat=mat[:, :, :n_part_up]
        else:
            n_part_down=self.n_particles-n_part_up
            mat=mat[:, :, :n_part_down]
        abs_log_det_batch=torch.slogdet(mat, )[1].unsqueeze(-1)
        
        return abs_log_det_batch
        
    def construct_jastrow(self, x):
        n_particles=self.n_particles
        n_part_up=self.n_particles_up
        n_part_down=self.n_particles_down
        
                
        ij=torch.triu_indices(n_particles,
                              n_particles,
                              offset=1,
                              device=x.device)
        i, j=ij[0], ij[1]
        
        if n_part_up>1:
            mask_up_up=((i<n_part_up) & (j<n_part_up))
            i_up_up=i[mask_up_up]
            j_up_up=j[mask_up_up]
            jastrow_up_up=self.apply_jastrow_parallel_antiparallel(x, i_up_up, j_up_up, parallel=True)
        else:
            jastrow_up_up=torch.zeros(size=([x.shape[0],1]))
        
        if n_part_down>1:
            mask_down_down=((i>=n_part_up) & (j>=n_part_up))
            i_down_down=i[mask_down_down]
            j_down_down=j[mask_down_down]
            jastrow_down_down=self.apply_jastrow_parallel_antiparallel(x, i_down_down, j_down_down, parallel=True)
        else:
            jastrow_down_down=torch.zeros(size=([x.shape[0],1]))
        
        if n_part_up>=1 and n_part_down>=1:
            mask_up_down=(((i<n_part_up) & (j>=n_part_up)) | ((i>=n_part_up) & (j<n_part_up)))
            i_up_down=i[mask_up_down]
            j_up_down=j[mask_up_down]
            jastrow_up_down=self.apply_jastrow_parallel_antiparallel(x, i_up_down, j_up_down, parallel=False)
        else:
            jastrow_up_down=torch.zeros(size=([x.shape[0],1]))
        
        
        return jastrow_up_up, jastrow_down_down, jastrow_up_down
    
    
    def apply_jastrow_parallel_antiparallel(self, x, row_indices, col_indices, parallel):
        dr=x[:, row_indices, :]- x[:, col_indices,:] #dim: [M_conf, N*(N-1)/2,3]
        dr=dr-self.length_box_pbc*torch.round(dr/self.length_box_pbc)
        r2=torch.sum(dr**2, dim=-1, keepdim=True)  #dim: [M_conf, N*(N-1)/2,1]
        r=r2.sqrt().clamp_min(1e-12)             #dim: [M_conf, N*(N-1)/2,1]
        jastrow_factor=torch.sum(self.jastrow(r, parallel=parallel), dim=1)
        
        return jastrow_factor
    
    def jastrow(self, r, parallel):
        n=self.switch_power
        rc=self.length_box_pbc/2
        switch=(1-(r/rc)**n).clamp_min(0)**3
        
        
        if parallel:
            for i in range(self.num_of_layers_parallel-1):
               z=self.layers_parallel[i](r)
               r=self.activations_parallel[i](z) 
        else:
            for i in range(self.num_of_layers_antiparallel-1):
               z=self.layers_antiparallel[i](r)
               r=self.activations_antiparallel[i](z) 
        
        return r*switch#*0#pair_ij#*switch#
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
    
    
    