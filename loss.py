# -*- coding: utf-8 -*-
"""
Created on Wed Oct  1 11:15:48 2025

@author: sayak
"""
import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions.utils import probs_to_logits
from torch.distributions import Normal, Bernoulli, Independent, OneHotCategoricalStraightThrough, kl_divergence, OneHotCategorical
import networks as N
import numpy as np
import os
import matplotlib.pyplot as plt


def img_recon_loss(images,dec_mean,dec_std):
    #decoder out is a image out, where each pixel is a mean value for a normal dist. assume var=1
    decoder_distrib=Independent(Normal(dec_mean,dec_std),3) #treats an image [C,H,W] as one event.
    recon_loss= - decoder_distrib.log_prob(images).sum(-1)# exepcted loss of batch
    return recon_loss.mean()

def vec_recon_loss(vectors,mlp_out):
    symlog_target=N.symlog(vectors)
    recon_loss=0.5*(mlp_out-symlog_target).pow(2).mean()
    return recon_loss

def continue_loss(target,cont_logits):
    cont_distrib=Independent(Bernoulli(logits=cont_logits),1)
    cont_loss=-cont_distrib.log_prob(target) #.sum(-1)
    return cont_loss.mean()

def twohot(k,B_size=255):
    """
    Convert continuous values k into two-hot categorical distribution
    over B_size bins.
    k: tensor of shape [B, T] (batch, time)
    returns: tensor of shape [B, T, B_size]
    """
    device, dtype = k.device, k.dtype

    if k.shape[-1]==1:
        k=k.squeeze(-1)
    k=k.float()
    bins=N.get_bins(B_size,device)  #symetrically spaced bins (cached)

    mask= bins<=k.unsqueeze(-1) #boolean mask to find lower idx. 
    idx1=mask.sum(dim=-1)-1    # count how many bins are smaller than k and use as idx. subtract 1 since 0 idx
    idx1=idx1.clamp(min=0,max=B_size-2)  
    idx2=idx1+1 
    
    bin_low = bins[idx1]  #use gather to index and get bins
    bin_high= bins[idx2]
    
    denom=bin_high-bin_low +1e-6

    w_high=(k-bin_low)/denom
    w_low=1.0-w_high
    
    
    two_hot_vec = torch.zeros((*k.shape, B_size), device=k.device,dtype=k.dtype)
    two_hot_vec.scatter_(-1, idx1.unsqueeze(-1), w_low.unsqueeze(-1))
    two_hot_vec.scatter_(-1, idx2.unsqueeze(-1), w_high.unsqueeze(-1))
    
    return two_hot_vec

def twohot_loss(two_hot,logits):
    # logits has shape [Batch size,Bin_size]
    # two_hot has shape [Batch size,Bin_size] 
    
    log_soft=torch.log_softmax(logits,dim=-1)
    loss=-(two_hot*log_soft).sum(-1)   #dot product
    #loss=loss.sum(-1)  #sum over time
    return loss.mean()
    
def prior_posterior_loss(prior_probs,posterior_probs,B_dyn=1,B_rep=0.1):  
    B,T,l,D=prior_probs.shape
    prior=Independent(OneHotCategorical(probs=prior_probs),1)
    prior_sg=Independent(OneHotCategorical(probs=prior_probs.detach()),1)

    post=Independent(OneHotCategorical(probs=posterior_probs),1)
    post_sg=Independent(OneHotCategorical(probs=posterior_probs.detach()),1)
    
    dyn=torch.clamp(kl_divergence(post_sg,prior),min=1.0)  #[B*T,l] 
    dyn=dyn.reshape(B,T)
    dyn=dyn.sum(dim=-1)
    

    rep=torch.clamp(kl_divergence(post,prior_sg),min=1.0)
    rep=rep.reshape(B,T)
    rep=rep.sum(dim=-1)


    dyn_loss=B_dyn*dyn.mean()
    rep_loss=B_rep*rep.mean()
    
    return dyn_loss+rep_loss


def twohot_nll(two_hot,logits):
    # per-element two-hot cross entropy (no reduction), shape logits.shape[:-1]
    return -(two_hot*torch.log_softmax(logits,dim=-1)).sum(-1)

def lambda_return_jax(rew,boot,live,cont_lam):
    """JAX DreamerV3 lambda_return. Inputs [B,T,1] indexed by state t=0..T-1; returns [B,T-1,1]:
        R_t = rew_{t+1} + live_{t+1} * ((1-c_{t+1}) * boot_{t+1} + c_{t+1} * R_{t+1}),   R_{T-1} = boot_{T-1}
    live = discount*(1-terminal), c = lambda*(1-last)."""
    live,cont_lam=live[:,1:],cont_lam[:,1:]
    interm=rew[:,1:]+(1-cont_lam)*live*boot[:,1:]
    rets=[boot[:,-1]]
    for t in reversed(range(live.shape[1])):
        rets.append(interm[:,t]+live[:,t]*cont_lam[:,t]*rets[-1])
    return torch.stack(list(reversed(rets))[:-1],dim=1)

def lamda_return(reward,value,cont,gamma=0.997,lamda=0.95):
    """
    reward: [B,T,1]
    value:[B,T,1]
    cont:[B,T,1]

    returns: [B,T,1]  
    """
    B, T, _=reward.shape
    ret=torch.zeros_like(value,device=value.device)
    next_return=value[:,-1]## R_lamda_T=V_T
    for t in reversed(range(T-1)):
        ret[:,t]=reward[:,t] +gamma*cont[:,t]*((1-lamda)*value[:,t] + lamda*next_return)
        next_return=ret[:,t]
    ret[:,-1]=value[:,-1]
    return ret

def lamda_return_2(reward,value,cont,gamma=0.997,lamda=0.95):
    B,T,_=reward.shape
    r=reward.transpose(0,1)
    v=value.transpose(0,1)
    c=cont.transpose(0,1)
    ret=torch.zeros_like(v,device=value.device)
    next_return=v[-1]## R_lamda_T=V_T

    for t in reversed(range(T-1)):
        ret[t]=r[t] +gamma*c[t]*((1-lamda)*v[t] + lamda*next_return)
        next_return=ret[t]
    ret[-1]=v[-1]
    ret=ret.transpose(0,1)
    return ret


class percentileNormalizer(torch.nn.Module):
    """
    Tracks 5th and 95th percentile of input values using exponeneital moving averages
    """

    def __init__(self,rate=0.01,perc_lo=5, perc_hi=95,lim=1,debias=True):
        super().__init__()
        self.register_buffer("rate",torch.tensor(rate),persistent=False)  # on the same device as lo/hi
        self.perc_lo=perc_lo
        self.perc_hi=perc_hi
        self.lim=lim
        self.debias=debias

        #initalize
        self.register_buffer("lo",torch.zeros(1,dtype=torch.float32))
        self.register_buffer("hi",torch.zeros(1,dtype=torch.float32))
        self.register_buffer("corr",torch.zeros(1,dtype=torch.float32)) 


    @torch.no_grad()
    def update(self,x):
        #update statistics with new batch 
        x=x.flatten().float()

        q=torch.tensor([self.perc_lo/100.0,self.perc_hi/100.0],device=x.device)
        lo_new,hi_new=torch.quantile(x,q)  # one sort instead of two

        #print(f"lo {lo_new},  hi{hi_new}")
        #EMA update
        self.lo = self.lo * (1 - self.rate) + self.rate * lo_new
        self.hi=self.hi*(1-self.rate)+ self.rate*hi_new

        if self.debias:
            self.corr=self.corr*(1-self.rate)+ (self.rate*1)

    def forward(self,x=None, update=False):

        # returns (offset, and scale)

        if update and x is not None:
            self.update(x.detach())
        
        corr=1.0
        if self.debias:
            corr = corr/(torch.maximum(self.rate,self.corr))
    
        lo=self.lo*corr
        hi=self.hi*corr
        
        scale=torch.clamp(hi-lo,min=self.lim)
        

        return lo.detach(),scale.detach()
    

@torch.no_grad()
def adaptive_clip_grad(parameters, clip_factor=0.3, eps=1e-6):
    """
    Implements Adaptive Gradient Clipping (AGC).
    parameters: iterable of model parameters
    clip_factor: threshold, DreamerV3 uses 0.3
    eps: numerical stability
    """

    for p in parameters:
        if p.grad is None:
            continue

        # Don't apply AGC to LN or bias parameters
        if p.ndim <= 1:
            continue

        grad = p.grad
        param_norm = torch.norm(p)
        grad_norm = torch.norm(grad)

        # Only clip if gradient norm is too large
        if grad_norm > clip_factor * (param_norm + eps):
            clipped_grad = grad * (clip_factor * (param_norm + eps)) / (grad_norm + eps)
            p.grad.copy_(clipped_grad)
    

def print_model_weights(model, title="MODEL WEIGHTS"):
    print(f"\n\n======= {title} =======\n")

    for name, param in model.named_parameters():
        data = param.data
        print(
            f"{name:50s} "
            f"shape={tuple(data.shape)}  "
            f"mean={data.mean():+0.5f}  "
            f"std={data.std():+0.5f}  "
            f"min={data.min():+0.5f}  "
            f"max={data.max():+0.5f}"
        )
def plot_training_metrics(storage,save_dir="plots",World=True):
        os.makedirs(save_dir, exist_ok=True)
        steps = storage["Grad steps"]

        plt.figure(figsize=(12, 8))
        for key, values in storage.items():
            if key == "Grad steps":
                continue
            plt.plot(steps, values, label=key)

        plt.xlabel("Gradient steps")
        plt.ylabel("Loss value")
        plt.title("Training Metrics")
        plt.legend()
        plt.grid()

        if World:
            plt.savefig(os.path.join(save_dir, "training_metrics_world.png"))
        else:
            plt.savefig(os.path.join(save_dir, "training_metrics_behav.png"))
        plt.close()

def plot_evaluate_metrics(storage,save_dir="plots"):
        os.makedirs(save_dir, exist_ok=True)
        steps = storage["Env Steps"]
        plt.figure(figsize=(12, 8))
        for key, values in storage.items():
            if key == "Env Steps":
                continue
            plt.plot(steps, values, label=key)
        plt.xlabel("Env steps")
        plt.ylabel("Return")
        plt.title("Training Metrics")
        plt.legend()
        plt.grid()
        
        plt.savefig(os.path.join(save_dir, "Eval_metrics.png"))
        plt.close()