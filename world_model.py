import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import networks as N
import numpy as np
from torch.distributions.utils import probs_to_logits
from torch.distributions import Normal, Bernoulli, Independent, OneHotCategoricalStraightThrough, kl_divergence, OneHotCategorical
import loss as L

class World_model(nn.Module):
    #dreamer world model
    def __init__(self,**kwargs):
        super().__init__()
        self.obs_type=kwargs.get('obs_type',1)  # 0=vector only, 1=image only, 2 =both
        self.obs_vec_shape=kwargs.get('obs_vec_shape',None)
        self.img_chanls=kwargs.get('img_chanls',3)
        self.action_shape=kwargs.get('action_shape',None)
        self.cfg=kwargs.get('config',None)
        self.batch_size=self.cfg.batch_size
        self.batch_length=self.cfg.batch_length
        self.num_envs=self.cfg.num_envs
        self.net_device=torch.device("cuda")
        self.use_bf16=self.cfg.get("precision","bf16")=="bf16"  # JAX DreamerV3 computes in bfloat16 by default


        #define networks
        if self.obs_type !=0:
            self.CNNencoder=N.CNNEncoder(self.img_chanls,self.cfg)
            self.CNNdecoder=N.CNNDecoder(self.img_chanls,self.CNNencoder.encoder_last_shape,self.cfg)

        if self.obs_type !=1:
            self.MLPencoder=N.MLPEncoder(self.obs_vec_shape,self.cfg)
            self.MLPdecoder=N.MLPDecoder(self.obs_vec_shape,self.cfg)

        self.embedded_size={
            0:self.cfg.units,
            1:self.CNNencoder.output_dim ,
            2:self.cfg.units + self.CNNencoder.output_dim
        }  #embedded vector size

        self.prior_nn=N.Prior_nn(self.cfg)
        self.posterior_nn=N.Posterior_nn(self.embedded_size[self.obs_type],self.cfg)

        self.rnn=N.rnn(self.action_shape,self.cfg)
        self.reward_nn=N.Reward_mlp(self.cfg)
        self.Continue_nn=N.Continue_mlp(self.cfg)


    
    def forward_step(self,obs,prev_latent,prev_recurr,prev_action,is_start):
        #performs one step using the world model, if evaluate use mode for latent sampling
        #shape [B,D]
        
        embedded=self.encode_obs(obs)
        n=prev_action.shape[0]  # may be a subset of envs (terminal step of finished envs)
        init_recurr=self.rnn.inital_state(n)
        inital_latent=self.posterior_nn.inital_state(n)
        zero_action=torch.zeros_like(prev_action)

        prev_recurr=(1-is_start)*prev_recurr+is_start*init_recurr
        prev_latent=(1-is_start)*prev_latent+is_start*inital_latent
        prev_action=(1-is_start)*prev_action+is_start*zero_action

        recurr=self.rnn(prev_recurr,prev_latent,prev_action)
        latent,_=self.posterior_nn(torch.cat((recurr,embedded),dim=-1))

        return latent, recurr
    
    def forward_greedy(self,obs,prev_latent,prev_recurr,prev_action,is_start):
        embedded=self.encode_obs(obs)
        n=prev_action.shape[0]  # may be a subset of envs (terminal step of finished envs)
        init_recurr=self.rnn.inital_state(n)
        inital_latent=self.posterior_nn.inital_state(n)
        zero_action=torch.zeros_like(prev_action)

        prev_recurr=(1-is_start)*prev_recurr+is_start*init_recurr
        prev_latent=(1-is_start)*prev_latent+is_start*inital_latent
        prev_action=(1-is_start)*prev_action+is_start*zero_action

        recurr=self.rnn(prev_recurr,prev_latent,prev_action)
        latent=self.posterior_nn.greedy(torch.cat((recurr,embedded),dim=-1))
        return latent, recurr
    
    def train_rollout(self, batch):
        recurr,latents,actions,rewards,conts,is_start=batch['recurrent'],batch['latents'],batch['actions'],batch['rewards'],batch['continues'],batch['is_start']
        embedded=self.encode_batch(batch)

        # Lists to collect per-step outputs
        full_state_list = []
        fresh_latents_list = []
        fresh_recurrs_list = []
        prior_logits_list = []
        posterior_logits_list = []

        #make tensores time first 
        embedded=embedded.transpose(0,1)
        recurr=recurr.transpose(0,1)
        latents=latents.transpose(0,1)
        actions=actions.transpose(0,1)
        rewards=rewards.transpose(0,1)
        conts=conts.transpose(0,1)
        is_start=is_start.transpose(0,1)


        

        
        
        prev_rec=recurr[0] 
        post_inital,post_probs_inital=self.posterior_nn(torch.cat((prev_rec,embedded[0]),dim=-1))   #compute for t=0 since we are using recurr from buffer. we need logits for training
        _,prior_probs_inital=self.prior_nn(prev_rec)

        prev_latent=post_inital
        fresh_latents_list.append(post_inital)
        posterior_logits_list.append(post_probs_inital)
        prior_logits_list.append(prior_probs_inital)
        fresh_recurrs_list.append(prev_rec)
        full_state_list.append(torch.cat((prev_rec,prev_latent),dim=-1))


        init_recurr=self.rnn.inital_state(self.batch_size)  # inital states for boundaries (same every step)
        inital_latent=self.posterior_nn.inital_state(self.batch_size)

        for t in range(1,self.batch_length):


            prev_recurr=(1-is_start[t])*prev_rec+is_start[t]*init_recurr
            prev_latent=(1-is_start[t])*prev_latent+is_start[t]*inital_latent

            rec=self.rnn(prev_recurr,prev_latent,actions[t-1])
            latent, post_logit = self.posterior_nn(torch.cat((rec, embedded[t]), dim=-1))
            _, prior_logit = self.prior_nn(rec)
            
            # store
            full_state_list.append(torch.cat((rec, latent), dim=-1))
            fresh_latents_list.append(latent)
            fresh_recurrs_list.append(rec)
            prior_logits_list.append(prior_logit)
            posterior_logits_list.append(post_logit)

            prev_latent = latent
            prev_rec = rec

        # Stack into tensors: [B, T, …]
        full_states      = torch.stack(full_state_list, dim=1)
        fresh_latents    = torch.stack(fresh_latents_list, dim=1)
        fresh_recurrs    = torch.stack(fresh_recurrs_list, dim=1)
        prior_logits     = torch.stack(prior_logits_list, dim=1)
        posterior_logits = torch.stack(posterior_logits_list, dim=1)

        return full_states, fresh_latents, fresh_recurrs, prior_logits, posterior_logits

    @torch.compile
    def compute_loss(self,batch):
        """Rollout + all world-model losses in one compiled graph (encoder, 64-step RSSM, decoder, heads)."""
        B,T=self.batch_size,self.batch_length
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.use_bf16):
            full_states, fresh_latents, fresh_recurrs, prior_logits, posterior_logits=self.train_rollout(batch)
            full_states_BT=full_states.reshape(B*T,-1)
            CNN_decoder_loss=self.CNN_decoder_loss(batch['images'],full_states_BT)
            MLP_decoder_loss=self.MLP_decoder_loss(batch['vectors'],full_states_BT)
            recon_loss=CNN_decoder_loss+MLP_decoder_loss
            dyn_loss,rep_loss=self.kl_loss(prior_logits,posterior_logits)
            reward_loss=self.reward_loss(batch['rewards'],full_states)
            continue_loss=self.continue_loss(batch['continues'],full_states_BT)
        world_loss=dyn_loss + 0.1*rep_loss + recon_loss + reward_loss +continue_loss
        losses=torch.stack([recon_loss,reward_loss,continue_loss,dyn_loss,rep_loss]).detach()
        return world_loss, losses, fresh_latents.detach(), fresh_recurrs.detach(), full_states

    def CNN_decoder_loss(self,images,full_states): #full tate is B*T flattened 
        if images is None:
            return torch.tensor(0.0,device=full_states.device)
        B,T,C,H,W=images.shape
        images_f32=(images.float()/255.0) #Normalize
        images_f32=images_f32.view(-1,C,H,W)
        dec_out=self.CNNdecoder(full_states)
        recon_loss= (images_f32.detach()-dec_out).pow(2).sum(dim=(1,2,3))

        return recon_loss.mean()
       
    def kl_loss(self,prior_logits,posterior_logits):
        B,T,l,D=prior_logits.shape
        # KL(post||prior) summed over the l latents, written out directly. Identical to
        # kl_divergence(Independent(OneHotCategorical(post),1), Independent(OneHotCategorical(prior),1))
        # but without the boolean-mask indexing torch.distributions uses (a GPU->CPU sync).
        logp_prior=torch.log_softmax(prior_logits.reshape(B*T,l,D).float(),-1)
        logp_post=torch.log_softmax(posterior_logits.reshape(B*T,l,D).float(),-1)
        p_post=logp_post.exp()
        dyn=(p_post.detach()*(logp_post.detach()-logp_prior)).sum((-2,-1))           # sg(post) || prior
        rep=(p_post*(logp_post-logp_prior.detach())).sum((-2,-1))                    # post || sg(prior)
        dyn=torch.clamp(dyn,min=1.0)  #[B*T]
        rep=torch.clamp(rep,min=1.0)


        return dyn.mean(),rep.mean()
    
    def MLP_decoder_loss(self,vectors,full_states):
        if vectors is None:
            return torch.tensor(0.0,device=full_states.device)
        B,T,D=vectors.shape
        mlp_out=self.MLPdecoder(full_states)
        v=vectors.reshape(B*T,-1)
        symlog_target=N.symlog(v)
        recon_loss=0.5*(mlp_out-symlog_target).pow(2).mean()
        return recon_loss
    
    def reward_loss(self,rewards,full_states):
        B,T,D=rewards.shape
        rew,r_logits=self.reward_nn(full_states)
        rew_target=L.twohot(rewards)
        rew_loss=L.twohot_loss(rew_target,r_logits)
        
        return rew_loss
    
    
    def continue_loss(self,conts,full_states):
        B,T,D=conts.shape
        target=conts.reshape(B*T,-1)
        c,cont_logits=self.Continue_nn(full_states)
        # == -Independent(Bernoulli(logits),1).log_prob(target)
        cont_loss=F.binary_cross_entropy_with_logits(cont_logits,target,reduction="none").sum(-1)

        return cont_loss.mean()
    
        
    def encode_obs(self,obs):
        # send uint8 frames (4x fewer bytes); the encoder converts to float on the GPU
        images=torch.from_numpy(np.stack([o['images'] for o in obs])).to(self.net_device,non_blocking=True) if obs[0]['images'] is not None else None
        vectors=torch.as_tensor(np.stack([o['vectors'] for o in obs]), dtype=torch.float32, device=self.net_device) if obs[0]['vectors'] is not None else None

        embedded=[]

        if images is not None:
            embed_img=self.CNNencoder(images)  #(B,Z)
            embedded.append(embed_img)
        
        if vectors is not None:
            embed_vec=self.MLPencoder(vectors)
            embedded.append(embed_vec)
        
        if len(embedded)==1:
            return embedded[0]
        
        return torch.cat(embedded,dim=-1)
    
    def encode_batch(self,batch):
        images=batch.get("images",None)
        vectors=batch.get("vectors",None)
        embedded=[]

        if images is not None:
            B,T,C,H,W=images.shape
            x=images.reshape(B*T,C,H,W)
            embed_img=self.CNNencoder(x)  #(B*T,Z)
            embed_img=embed_img.reshape(B,T,-1)
            embedded.append(embed_img)

        if vectors is not None:
            B,T,D=vectors.shape
            v=vectors.reshape(B*T,D)
            embed_vec=self.MLPencoder(v)
            embed_vec=embed_vec.reshape(B,T,-1)
            embedded.append(embed_vec)

        if len(embedded)==1:
            return embedded[0]
        
        return torch.cat(embedded,dim=-1)