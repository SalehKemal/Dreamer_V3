# -*- coding: utf-8 -*-
"""
Created on Tue Sep 23 07:27:36 2025

@author: sayak
"""

import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions.utils import probs_to_logits
from torch.distributions import Normal, Bernoulli, Independent, OneHotCategoricalStraightThrough, Categorical, OneHotCategorical,TransformedDistribution,TanhTransform
import loss as loss 
from box import Box
import yaml

# torch.distributions validates its arguments by default (e.g. `scale>0`, `probs on simplex`),
# and every check is a GPU->CPU sync. The networks below produce valid parameters by construction.
torch.distributions.Distribution.set_default_validate_args(False)


def symlog(x):
    sgn=torch.sign(x)
    value=sgn*torch.log(x*sgn+1)
    return value

def symexp(x):
    sgn=torch.sign(x)
    value=sgn*((torch.exp(x*sgn)-1))
    return value

_BINS_CACHE={}
def get_bins(bins,device):
    # symexp(linspace(-20,20,bins)) in float32 (as in the JAX code), built once per device instead of every call
    key=(bins,str(device))
    if key not in _BINS_CACHE:
        _BINS_CACHE[key]=symexp(torch.linspace(-20,20,bins,dtype=torch.float64)).float().to(device)
    return _BINS_CACHE[key]

def bin_sum(x,bins):
    #assumes bins are odd(symmetric around 0)
    B=get_bins(bins,x.device)
    mid=(bins-1)//2
    p1,p2,p3=x[..., :mid], x[...,mid:mid+1], x[...,mid+1:]
    b1,b2,b3=B[:mid], B[mid:mid+1], B[mid+1:]
   
    
    # pair each negative bin with its mirrored positive bin before summing (as in the JAX TwoHot.pred),
    # so a symmetric distribution gives exactly 0 in float32
    wavg=p2*b2 +((p1*b1).flip(-1)+p3*b3).sum(-1,keepdim=True)
    wavg=wavg.to(x.dtype)
    return wavg


def mlp(input_size,hiddenSizes,output_size=None,activation=nn.Tanh(),finish_act=False):
    layers=[]
    curr_inp_size=input_size
    
    for sizes in hiddenSizes:
        layers.append(nn.Linear(curr_inp_size,sizes).apply(weight_init))
        layers.append(RMSNorm(sizes))
        layers.append(activation)
        curr_inp_size=sizes
    
    
    layers.append(nn.Linear(curr_inp_size,output_size).apply(weight_init))
    if finish_act:
        layers.append(RMSNorm(output_size))
        layers.append(activation)

    return nn.Sequential(*layers)

activ_map={
    "SiLU":nn.SiLU(),
    "ReLU":nn.ReLU(),
    "GELU":nn.GELU()
}

class RMSNorm(nn.Module):
    # JAX DreamerV3 Norm(impl='rms'): x * rsqrt(mean(x^2) + 1e-4) * scale, computed in float32
    def __init__(self, dim, eps=1e-4):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))  # learnable weight

    def forward(self, x):
        y = F.rms_norm(x.float(), (x.shape[-1],), self.scale, self.eps)
        return y.to(x.dtype)
    


class CNNEncoder(nn.Module):
    def __init__(self,num_chanl,cfg):
        super().__init__()
        
        c,h,w=(num_chanl,*cfg.image_shape)
        
        base_chanl=int(cfg.units//16)  # as denoted in dreamer model paper for various model sizes
        channels=[i*base_chanl for i in cfg.cnn.chanl_mult]
        cnn_layers=[]
        in_chnl=c
        for out_chnl in channels:
            cnn_layers+=[(nn.Conv2d(in_chnl,out_chnl,kernel_size=cfg.cnn.kernel,stride=cfg.cnn.stride,padding=cfg.cnn.padding)).apply(weight_init),
                          ChannelLayerNorm(out_chnl),
                          activ_map[cfg.cnn.activation]]
            in_chnl=out_chnl
        self.model=nn.Sequential(*cnn_layers)
    
        #get dimension of embedded vector by passing on a dummy zero vector
        with torch.no_grad():
            dummy=torch.zeros(1,num_chanl,*cfg.image_shape)
            out=self.model(dummy)
            flat_dim = out.view(1, -1).shape[-1]
        self.encoder_last_shape=out.shape[1:]
        self.output_dim=flat_dim
    def forward (self,x):
        
        x = x.float() / 255.0 - 0.5   # [0,255] -> [-0.5,0.5] as in JAX DreamerV3
        e = self.model(x)            # [B, C', H', W']
        e = e.flatten(start_dim=1)   # [B, D]
        return e
    
class CNNDecoder(nn.Module):
    """
    Dreamer-style CNN decoder.
    Reconstructs images from latent + recurrent features.
    """

    def __init__(self, num_chanl, encoder_last_shape, cfg):
        super().__init__()

        c, h, w = (num_chanl,*cfg.image_shape)
        C0, H0, W0 = encoder_last_shape
        
        self.ouput_shape=(c,h,w)
        self.input_shape = (C0, H0, W0)
        self.encoder_out_dim = C0 * H0 * W0
        self.input_size=cfg.latents*(cfg.units//16) + cfg.units*cfg.gru.blocks
        self.proj_states=nn.Sequential(nn.Linear(self.input_size, self.encoder_out_dim).apply(weight_init),RMSNorm(self.encoder_out_dim),activ_map[cfg.cnn.activation])

        base_chanl=cfg.units//16

        # --- CNN decoder (reverse of encoder) ---
        channels=[i*base_chanl for i in reversed(cfg.cnn.chanl_mult)]
        layers = []
        in_ch = channels[0] # this equals C0
        for out_ch in channels[1:]:
            layers += [
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=cfg.cnn.kernel, stride=cfg.cnn.stride, padding=cfg.cnn.padding).apply(weight_init),
                ChannelLayerNorm(out_ch),
                activ_map[cfg.cnn.activation]
            ]
            in_ch = out_ch
        # final conv to get image channels
        layers.append(nn.ConvTranspose2d(in_ch, c,kernel_size=cfg.cnn.kernel, stride=cfg.cnn.stride, padding=cfg.cnn.padding).apply(weight_init))
        self.deconv = nn.Sequential(*layers)

    def forward(self, full_state):
        #full state is in [B,T,D]
        state_proj=self.proj_states(full_state)  #[B*T,C0*H0*W0]
        state_proj=state_proj.reshape(-1,*self.input_shape)# decode spatially
        x=self.deconv(state_proj)
        x=torch.sigmoid(x.float())
        return x
    
class MLPEncoder(nn.Module):
    
   """encoder for vectors"""
   def __init__(self,input_dim,cfg):
       super().__init__()
       self.model=mlp(input_dim,[cfg.units]*(cfg.mlp.layers),cfg.units,activ_map[cfg.mlp.activation])
    
   def forward(self,x):
       x_symlog=symlog(x)
       emb_v=self.model(x_symlog)
       return emb_v
   
class MLPDecoder(nn.Module):
    "reconstruct vector from model state"
    def __init__(self,output_dim,cfg):
        super().__init__()

        model_state_size=cfg.latents*(cfg.units//16) + cfg.units*cfg.gru.blocks
        self.model=mlp(model_state_size,[cfg.units]*(cfg.mlp.layers),output_dim,activ_map[cfg.mlp.activation])

    def forward(self,x):
        out=self.model(x)
        return out


def unimix_logits(logits,latents,classes,uniform_mix):
    # softmax -> mix with uniform -> back to (normalized) logits. Same as probs_to_logits((1-a)*softmax + a/K).
    prob=logits.float().view(-1,latents,classes).softmax(-1)
    prob=(1-uniform_mix)*prob + uniform_mix/classes
    eps=torch.finfo(prob.dtype).eps
    return torch.log(prob.clamp(min=eps,max=1-eps))

def onehot_st_sample(logits_unif):
    # Exact equivalent of Independent(OneHotCategoricalStraightThrough(logits),1).rsample():
    # multinomial sample -> one-hot, plus straight-through gradient (probs - sg(probs)).
    probs=logits_unif.softmax(-1)
    C=probs.shape[-1]
    idx=torch.multinomial(probs.reshape(-1,C),1,True)
    onehot=F.one_hot(idx.view(probs.shape[:-1]),C).to(probs.dtype)
    return onehot+(probs-probs.detach())

class Prior_nn(nn.Module):
    " Given det state, determine the stochiastic state zt"

      
    def __init__(self,cfg):
        super().__init__()
        det_size=cfg.gru.blocks*cfg.units
        self.latents=cfg.latents
        self.latent_classes=cfg.units//16
        self.latent_size=cfg.latents*(cfg.units//16)
        self.predictor_1=nn.Sequential(nn.Linear(det_size,cfg.units).apply(weight_init),RMSNorm(cfg.units),activ_map[cfg.prior.activation])
        self.predictor_2=nn.Sequential(nn.Linear(cfg.units,cfg.units).apply(weight_init),RMSNorm(cfg.units),activ_map[cfg.prior.activation])
        self.predictor=nn.Sequential(self.predictor_1,self.predictor_2)
        self.representation=nn.Linear(cfg.units,self.latents*self.latent_classes).apply(weight_init)
        self.uniform_mix=cfg.prior.uniform_mix
        
    def forward(self,x):
        pred=self.predictor(x)
        logits=self.representation(pred) # ouput of mlp

        logits_unif=unimix_logits(logits,self.latents,self.latent_classes,self.uniform_mix)
        sample=onehot_st_sample(logits_unif)

        latent=sample.reshape(-1,self.latent_size)
        return latent, logits_unif  #flatten latent and return stoc,logits
              
          
class Posterior_nn(nn.Module):
    "NN for generating stoc state from det state ht_ and  embedded observation et_. Identical to posterior, except it also intakes e_t"
      
    def __init__(self,embedded_size,cfg):
        super().__init__()
        det_size=cfg.gru.blocks*cfg.units
        self.latents=cfg.latents
        self.latent_classes=cfg.units//16
        self.latent_size=cfg.latents*(cfg.units//16)  
        input_size=det_size+embedded_size
        self.predictor=nn.Sequential(nn.Linear(input_size,cfg.units).apply(weight_init),RMSNorm(cfg.units),activ_map[cfg.prior.activation])
        self.representation=nn.Linear(cfg.units,self.latents*self.latent_classes).apply(weight_init)
        self.uniform_mix=cfg.posterior.uniform_mix
        
    
    def forward(self,x):
        pred=self.predictor(x)
        logits=self.representation(pred) 

        logits_unif=unimix_logits(logits,self.latents,self.latent_classes,self.uniform_mix)
        sample=onehot_st_sample(logits_unif)

        latent=sample.reshape(-1,self.latent_size)
        return latent, logits_unif  #flatten latent and return (latent,logits)
    
    def greedy(self,x):
        pred=self.predictor(x)
        logits=self.representation(pred)

        logits_unif=unimix_logits(logits,self.latents,self.latent_classes,self.uniform_mix)
        latent=F.one_hot(logits_unif.argmax(-1),self.latent_classes).float()  # mode
        latent=latent.reshape(-1,self.latent_size)
        return latent
    def inital_state(self,B):
        return torch.zeros(B,self.latent_size,device=self.representation.weight.device)

class BlockLinear(nn.Module):
    """g independent dense layers applied to g equal input groups (JAX nn.BlockLinear)."""
    def __init__(self,in_features,out_features,groups):
        super().__init__()
        assert in_features%groups==0 and out_features%groups==0
        self.groups=groups
        i,o=in_features//groups,out_features//groups
        w=torch.empty(groups,i,o)
        nn.init.trunc_normal_(w,mean=0.0,std=1.0,a=-2.0,b=2.0)
        self.weight=nn.Parameter(w*(1.1368*np.sqrt(1.0/i)))  # same fan-in init as weight_init
        self.bias=nn.Parameter(torch.zeros(out_features))

    def forward(self,x):  # x: [B, in] -> [B, out]
        B=x.shape[0]
        y=torch.einsum("bgi,gio->bgo",x.reshape(B,self.groups,-1),self.weight)
        return y.reshape(B,-1)+self.bias


class rnn(nn.Module):
    """Block GRU of JAX DreamerV3 (RSSM._core, dynlayers=1):
    deter, stoch and (normalized) action are each embedded by Linear+RMSNorm+act to `hidden` units,
    the embedding is appended to every deter block, then one BlockLinear hidden layer and a BlockLinear
    producing the reset/candidate/update gates per block (no norm on the gates)."""
    def __init__(self,action_shape,cfg):
        super().__init__()  
        if isinstance(action_shape,tuple):
            self.action_shape=action_shape[0]
        elif isinstance(action_shape,int):
            self.action_shape=action_shape

        self.blocks=cfg.gru.blocks
        hidden=cfg.units
        self.recurr_units=cfg.gru.blocks*cfg.units   # deter size
        self.init_recurr=nn.Parameter(torch.zeros(1,self.recurr_units))
        self.latent_shape=cfg.latents*(cfg.units//16)
        act=activ_map[cfg.gru.activation]

        def embed(n_in):
            return nn.Sequential(nn.Linear(n_in,hidden).apply(weight_init),RMSNorm(hidden),act)
        self.in_deter=embed(self.recurr_units)
        self.in_stoch=embed(self.latent_shape)
        self.in_action=embed(self.action_shape)

        g=self.blocks
        block_in=self.recurr_units+g*3*hidden
        self.hid=BlockLinear(block_in,self.recurr_units,g)
        self.hid_norm=RMSNorm(self.recurr_units)
        self.hid_act=act
        self.gru=BlockLinear(self.recurr_units,3*self.recurr_units,g)

    def forward(self,det_state,stoc_state,action):
        B,g=det_state.shape[0],self.blocks
        action=action/torch.clamp(action.abs(),min=1.0).detach()   # a / sg(max(1,|a|))
        x=torch.cat((self.in_deter(det_state),self.in_stoch(stoc_state),self.in_action(action)),dim=-1)  # [B,3h]
        x=torch.cat((det_state.to(x.dtype).reshape(B,g,-1),x.unsqueeze(1).expand(B,g,x.shape[-1])),dim=-1).reshape(B,-1)
        x=self.hid_act(self.hid_norm(self.hid(x)))
        gates=self.gru(x).float().reshape(B,g,-1)        # per block: [reset | cand | update]
        r,c,u=[t.reshape(B,-1) for t in gates.chunk(3,dim=-1)]
        r=torch.sigmoid(r)
        c=torch.tanh(r*c)
        u=torch.sigmoid(u-1) 
        h_new=u*c + (1-u)*det_state

        return h_new
    
    def inital_state(self,batch_size):
        h=self.init_recurr.repeat(batch_size,1)
        return torch.tanh(h)

        
class Reward_mlp(nn.Module):
    " Predicts reward from det state and stoch state"
    def __init__(self,cfg):
        super().__init__()
        self.bins=cfg.reward.bins
        units=cfg.units
        input_size=cfg.latents*(cfg.units//16) + cfg.units*cfg.gru.blocks
        self.head=nn.Linear(units,self.bins)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.model=nn.Sequential(nn.Linear(input_size,units).apply(weight_init),RMSNorm(units),activ_map[cfg.reward.activation],self.head)
    def forward(self,full_state):
        x_logits=self.model(full_state).float()
        x=torch.softmax(x_logits,dim=-1)
        r=bin_sum(x,self.bins)
        return r , x_logits
    
        
class Continue_mlp(nn.Module):
    " Predicts continue signal from latent state and recurrent state"
    def __init__(self,cfg):
        super().__init__()
        input_size=cfg.latents*(cfg.units//16) + cfg.units*cfg.gru.blocks
        units=cfg.units
        self.model=nn.Sequential(nn.Linear(input_size,units).apply(weight_init),RMSNorm(units),activ_map[cfg.Continue.activation],nn.Linear(units,1).apply(weight_init))
    def forward(self,full_state):
        cont_logit=self.model(full_state).float()
        cont=torch.sigmoid(cont_logit)
        return cont,cont_logit    
       
    def imagination(self,full_state):
        cont_logit=self.model(full_state).float()
        cont=torch.sigmoid(cont_logit)
        mask=(cont>0.5).float()
        return mask

class actor(nn.Module):
    def __init__(self,action_shape, act_min,act_max, is_continous, cfg, discrete_space= None):
        #assumes single action for discrete. 
        super().__init__()

        if isinstance(action_shape,tuple):
            self.action_shape=action_shape[0]
        elif isinstance(action_shape,int):
            self.action_shape=action_shape
        self.continuous=is_continous
        self.discrete_space=discrete_space
        self.unif_mix=cfg.actor.uniform_mix
        self.min_std=cfg.actor.min_std
        self.max_std=cfg.actor.max_std

        self.register_buffer("act_min", torch.as_tensor(act_min, dtype=torch.float32))
        self.register_buffer("act_max", torch.as_tensor(act_max, dtype=torch.float32))

        self.register_buffer("gap", (self.act_max - self.act_min) / 2)
        self.register_buffer("shift", (self.act_max + self.act_min) / 2)


        input_size=(cfg.units*cfg.gru.blocks) + (cfg.latents * (cfg.units)//16) #input size is recurr + stoc

        self.model=mlp(input_size,[cfg.units]*(cfg.actor.layers-1),cfg.units,activ_map[cfg.actor.activation],finish_act=True)

        if self.continuous:
            self.out=nn.Linear(cfg.units,2*self.action_shape).apply(weight_init)
        
        else:
            self.out=nn.Linear(cfg.units,discrete_space).apply(weight_init) 

    def dist(self, stoc, deter):
        x=torch.cat((stoc,deter),dim=-1)
        out=self.out(self.model(x)).float()
        if self.continuous:
            mean,rawstd=out.chunk(2,dim=-1)
            std=self.min_std+(self.max_std-self.min_std)*torch.sigmoid(rawstd+2.0)
            return Normal(torch.tanh(mean),std), mean
        prob=torch.softmax(out,dim=-1)
        prob_unif_mix=(1-self.unif_mix)*prob + self.unif_mix/self.discrete_space
        return Categorical(probs=prob_unif_mix), prob_unif_mix

    def log_prob_entropy(self, stoc, deter, actions):
        # log pi(a|s) and entropy, with the same shapes as forward(mode="train") returns
        dist,_=self.dist(stoc,deter)
        if self.continuous:
            return dist.log_prob(actions), dist.entropy()
        return dist.log_prob(actions).unsqueeze(-1), dist.entropy().unsqueeze(-1)

    def forward(self, stoc, deter,mode="env",greedy=False):
        x=torch.cat((stoc,deter),dim=-1)
        pre=self.model(x)
        out=self.out(pre).float()
        if self.continuous:
            mean,rawstd=out.chunk(2,dim=-1)
            std=self.min_std+(self.max_std-self.min_std)*torch.sigmoid(rawstd+2.0)
            # to bound mean from ouput layer 
            dist=Normal(torch.tanh(mean),std)

            if not greedy:
                actions_sampled=dist.rsample()
            else:
                actions_sampled=torch.tanh(mean)
            
            if mode!="train":
                return  actions_sampled      
            
            lprobs=dist.log_prob(actions_sampled.detach())
            entropy=dist.entropy()
            return actions_sampled,lprobs,entropy   

        else:
            prob=torch.softmax(out,dim=-1)
            uniform_dist=torch.ones_like(prob)/self.discrete_space  
            prob_unif_mix=(1-self.unif_mix)*prob + self.unif_mix*uniform_dist
            dist=Categorical(probs=prob_unif_mix)
            
            if not greedy:
                actions=dist.sample()
            else:
                actions=prob_unif_mix.argmax(dim=-1)
            
            if mode!="train":
                return actions
            
            else:
                lg_prob=dist.log_prob(actions)
                entropy=dist.entropy()
                return actions,lg_prob.unsqueeze(-1),entropy.unsqueeze(-1)

class critic(nn.Module):
    " Predicts reward from det state and stoch state"
    def __init__(self,cfg):
        super().__init__()
        self.bins=cfg.critic.bins
        units=cfg.units
        input_size=cfg.latents*(cfg.units//16) + cfg.units*cfg.gru.blocks
        self.model_0=mlp(input_size,[units]*(cfg.critic.layers-1),units,activ_map[cfg.critic.activation])
        self.head=nn.Linear(units,self.bins)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.model=nn.Sequential(self.model_0,self.head)

    def forward(self,x):
        x_logits=self.model(x).float()
        x=torch.softmax(x_logits,dim=-1)
        r=bin_sum(x,self.bins)
        return r , x_logits
            
    

def weight_init(m):
    if isinstance(m, nn.Linear):
        in_num = m.in_features
        out_num = m.out_features 
        scale= np.sqrt(1.0 / in_num)*1.1368
        nn.init.trunc_normal_(
            m.weight.data, mean=0.0, std=1.0, a=-2.0, b=2.0
        )
        m.weight.data.mul_(scale)
        if hasattr(m.bias, "data"):
            m.bias.data.fill_(0.0)
    elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        space = m.kernel_size[0] * m.kernel_size[1]
        in_num = space * m.in_channels
        scale = 1.1368* np.sqrt(1.0/in_num)
        nn.init.trunc_normal_(
            m.weight.data, mean=0.0, std=1.0, a=-2.0, b=2.0
        )
        m.weight.data.mul_(scale)
        if hasattr(m.bias, "data"):
            m.bias.data.fill_(0.0)
    elif isinstance(m, nn.Conv1d):
        space = m.kernel_size[0]
        in_num = m.in_channels * space
        scale = 1.1368 * np.sqrt(1.0 / in_num)
        nn.init.trunc_normal_(
            m.weight.data, mean=0.0, std=1.0, a=-2.0, b=2.0
        )
        m.weight.data.mul_(scale)

        if hasattr(m.bias, "data"):
            m.bias.data.fill_(0.0)

class ChannelLayerNorm(nn.Module):
    # JAX DreamerV3 conv norm: Norm(impl='rms') over the channel axis, separately at every pixel
    def __init__(self, num_channels, eps=1e-4):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.eps = eps

    def forward(self, x):  # x: [B, C, H, W]
        y = x.float()
        ms = y.square().mean(dim=1, keepdim=True)
        return (y * torch.rsqrt(ms + self.eps) * self.weight).to(x.dtype)