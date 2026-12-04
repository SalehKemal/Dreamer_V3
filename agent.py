import torch
import matplotlib.pyplot as plt
import networks as N
import loss as L
import utils as U
import numpy as np
import optimizer as O
import copy 
import os
import torch.nn as nn
import world_model as wm
import pickle


class agent_dreamer:
    def __init__(self,**kwargs):
        super().__init__()
        self.cfg=kwargs.get('config',None)
        self.obs_type=kwargs.get('obs_type',1)  # 0=vector only, 1=image only, 2 =both
        self.obs_vec_shape=kwargs.get('obs_vec_shape',None)
        self.img_chanls=kwargs.get('img_chanls',3)
        self.image_shape=(self.img_chanls,*self.cfg.image_shape)

        self.action_shape=kwargs.get('action_shape',None)
        self.action_min=kwargs.get('action_min',None)
        self.action_max=kwargs.get('action_max',None)

        
        self.continous=kwargs.get('is_continous',1) #1 if actions are continous 0 for discrete
        self.discrete_space=kwargs.get('discrete_space',None) # range of actions space if discrete

        self.net_device=torch.device("cuda")
        self.batch_size=self.cfg.batch_size
        self.batch_length=self.cfg.batch_length
        self.num_envs=self.cfg.num_envs
        self.eval_envs=self.cfg.eval_envs

        self.world_model=wm.World_model(obs_type=self.obs_type,obs_vec_shape=self.obs_vec_shape,img_chanls=self.img_chanls,
                                        action_shape=self.action_shape,config=self.cfg).to(self.net_device)
        
    
        
        self.world_optimizer=O.LaProp(params=self.world_model.parameters())
        #self.world_optimizer=torch.optim.Adam(params=self.world_model.named_parameters(),lr=1e-4,eps=1e-8)

        self.actor=N.actor(self.action_shape,self.action_min,self.action_max,self.continous,self.cfg,self.discrete_space).to(self.net_device)
        self.actor_optimizer=O.LaProp(params=self.actor.parameters())
        #self.actor_optimizer=torch.optim.Adam(params=self.actor.named_parameters(),lr=3e-5,eps=1e-5)

        self.env_actor=self.act_env
        self.greedy_actor=self.act_greedy
        self.learn_actor=self.act_learner

        self.critic=N.critic(self.cfg).to(self.net_device)
        self.critic_optimizer=O.LaProp(params=self.critic.parameters())
        #self.critic_optimizer=torch.optim.Adam(params=self.critic.named_parameters(),lr=3e-5,eps=1e-5)

        self.target_critic=copy.deepcopy(self.critic)
        self.target_critic.eval()
        self.Perc_Normalizer=L.percentileNormalizer().to(self.net_device)

        #initalize parameters
        self.buffer_capacity=self.cfg.buffer_capacity
        self.latent_shape=self.cfg.latents*(self.cfg.units//16)
        self.recurrent_shape=self.cfg.units*self.cfg.gru.blocks
        self.buffers=[U.ReplayBuffer(self.buffer_capacity//self.num_envs,self.image_shape,self.obs_vec_shape,
                                   self.action_shape,self.latent_shape,self.recurrent_shape,self.obs_type) for _ in range(self.num_envs)]
        
        self.total_envsteps=0
        self.total_gradients=0

        self.use_bf16=self.cfg.get("precision","bf16")=="bf16"
        self.horizon=333   # JAX `horizon`: discount 1-1/333 ~= 0.997
        self.log_every=max(int(self.cfg.get("log_every",1)),1)
        self._pending_metrics=[]   # per-step loss tensors kept on GPU, moved to CPU every log_every steps
        self._staging=None         # pinned host buffers for batch sampling
        self._staging_event=None
        self.eval_metrics={
            "Env Steps":[],
            "Mean Return":[],
            "Std Return":[]
        }

        self.world_metrics={
            "Grad steps":[],
            "Recon loss":[],
            "Rew loss": [],
            "Cont loss": [],
            "Dyn loss":[],
            "Rep loss":[],
        }

        self.behaviour_metrics={
            "Grad steps":[],
            "Critic loss": [],
            "Actor loss":[],
            "log_prob_loss":[],
            "entropy_loss":[],
            "Advantage_mean":[],
            "Repval loss":[],
        }
    
    @torch.inference_mode()
    def env_steps(self,envs,steps_to_take,random=False): #steps to take should be divisible by num_envs*act_repeat for exact stop 
        steps_taken=0

        while steps_taken<steps_to_take:

            ### check and reset terminal envs
            done_indices=[i for i, d in enumerate(self.dones) if d]
            if done_indices:# first compute latent and recurr for terminal state and store in buffer. then reset done envs 
                recurr_temp = self.prev_recurr[done_indices]
                latent_temp = self.prev_latent[done_indices]
                action_temp = self.prev_action[done_indices]
                obs_temp=[self.obs[i] for i in done_indices]
                is_start_temp=torch.zeros((len(done_indices),1),device=self.net_device) 

                latent,recurr=self.world_model.forward_step(obs=obs_temp,prev_latent=latent_temp,prev_recurr=recurr_temp,prev_action=action_temp,is_start=is_start_temp)   
                action=self.actor(latent,recurr)

                #add to buffer
                for i,k in enumerate(done_indices):
                    self.buffers[k].add(self.obs[k],self.rews[k],self.conts[k], action[i],latent[i],recurr[i],is_start_temp[i])

                print(f"total_steps:{self.total_envsteps}")
                print(f"Episode Returns: {self.epsiode_returns}, Episode steps: {self.step_counts}")

                res_obs,res_rews,res_conts,res_dones,res_step_count=envs.reset(done_indices)  #reset done enivroments
                for i in done_indices:
                    self.obs[i],self.rews[i],self.conts[i],self.dones[i],self.is_start[i]= res_obs[i],res_rews[i],res_conts[i],res_dones[i],1.0
                    self.epsiode_returns[i]=0.0
                    self.step_counts[i]=0
        
            latent,recurr=self.world_model.forward_step(obs=self.obs,prev_latent=self.prev_latent,prev_recurr=self.prev_recurr,
                                                        prev_action=self.prev_action,is_start=self.is_start)
            
            action=self.act_env(latent,recurr,random)
            action_cpu=action.cpu()
            action_np=list(action_cpu)

            next_obs,next_rews,next_conts,next_dones,steps=envs.step(action_np)    
            for buf, o, r, con, acts,lats,recs,start in zip(self.buffers,self.obs,self.rews,self.conts,action,latent,recurr,self.is_start):
                buf.add(o,r,con,acts,lats,recs,start)

            self.obs,self.rews,self.conts,self.dones=next_obs,next_rews,next_conts,next_dones
            self.prev_latent,self.prev_recurr,self.prev_action=latent,recurr,action
            self.is_start=torch.zeros((self.num_envs,1),device=self.net_device)  

            self.step_counts+=np.array(steps)
            self.epsiode_returns+=np.array(self.rews)

            steps_taken+=sum(steps)
            self.total_envsteps+=sum(steps)

    @torch.inference_mode()
    def evaluate(self,envs):
        self.flush_metrics()
        frames=[] #comment out frames if not saving videos
        epsiode_return=np.zeros(self.eval_envs,dtype=np.float32)
        steps_eval=np.zeros(self.eval_envs,dtype=np.float32)
        obs,rews,conts,dones,step_counts=envs.reset()

        is_start=torch.ones((self.eval_envs,1),device=self.net_device)
        prev_recurr=torch.zeros((self.eval_envs,self.recurrent_shape),dtype=torch.float32, device=self.net_device)
        prev_latent=torch.zeros((self.eval_envs,self.latent_shape),dtype=torch.float32, device=self.net_device)
        prev_action=torch.zeros((self.eval_envs,*self.action_shape),dtype=torch.float32, device=self.net_device)

        while True:

            frame=obs[0]["images"]
            frames.append(frame.copy())

            if all(dones):
                break

            latent,recurr=self.world_model.forward_greedy(obs=obs,prev_latent=prev_latent,prev_recurr=prev_recurr,
                                                        prev_action=prev_action,is_start=is_start)
            
            action=self.act_greedy(latent,recurr)
            action_cpu=action.cpu()
            action_np=list(action_cpu)

            obs,rews,conts,dones,steps=envs.step(action_np) 
            prev_latent,prev_recurr,prev_action=latent,recurr,action

            epsiode_return+=np.array(rews)
            steps_eval+=np.array(steps)
            is_start=torch.zeros((self.eval_envs,1),device=self.net_device)
            
        self.eval_metrics["Env Steps"].append(self.total_envsteps)
        self.eval_metrics["Mean Return"].append(epsiode_return.mean())
        self.eval_metrics["Std Return"].append(epsiode_return.std())

        print(f"Steps Eval:{steps_eval}")
        print(f"Episode_return: {epsiode_return.mean()}, Episode_std: {epsiode_return.std()}, total env_steps: {self.total_envsteps}")

        frames=np.stack(frames).transpose(0, 2, 3, 1)
        frames=list(frames)
        return frames
    
    def world_rollout(self,batch,idxs):
        # Losses only; all parameters are updated together in behaviour_training (one joint step, as in JAX).
        world_loss,losses,fresh_latents,fresh_recurrs,full_states=self.world_model.compute_loss(batch)
        self._world_loss=world_loss
        self._rep_feat=full_states   # posterior features, WITH gradient (replay value loss trains the world model too)

        fresh_batch={'recurrent':fresh_recurrs,
                     'latents': fresh_latents,
                     'actions': batch['actions'],
                     'rewards': batch['rewards'],
                     'continues': batch['continues'],
                     'is_start': batch['is_start']
                     } 
        self._world_losses=losses  # [recon, rew, cont, dyn, rep], logged together with the behaviour losses

        

        

        self.write_back_states(fresh_recurrs,fresh_latents,idxs)

        return fresh_batch

    def log_step_metrics(self,behav_losses):
        # One small GPU tensor per step; no .item() (= GPU sync) in the hot loop.
        self._pending_metrics.append((self.total_gradients,torch.cat([self._world_losses,behav_losses])))
        if len(self._pending_metrics)>=self.log_every:
            self.flush_metrics()

    def flush_metrics(self):
        # Move buffered metrics to the python lists used for plotting/checkpoints (one sync for all of them).
        if not self._pending_metrics:
            return
        steps=[s for s,_ in self._pending_metrics]
        vals=torch.stack([v for _,v in self._pending_metrics]).float().cpu().tolist()
        self._pending_metrics=[]
        wm,bm=self.world_metrics,self.behaviour_metrics
        for step,v in zip(steps,vals):
            wm["Grad steps"].append(step)
            wm['Recon loss'].append(v[0]/100)  #divided by a 100
            wm['Rew loss'].append(v[1])
            wm['Cont loss'].append(v[2])
            wm['Dyn loss'].append(v[3])
            wm['Rep loss'].append(v[4])
            bm["Grad steps"].append(step)
            bm['Critic loss'].append(v[5])
            bm['Actor loss'].append(v[6])
            bm["log_prob_loss"].append(v[7])
            bm["entropy_loss"].append(v[8])
            bm["Advantage_mean"].append(v[9])
            bm["Repval loss"].append(v[10])

    @torch.compile
    def imagine_traj(self,latents,recurrs,H):
        # The imagined states are detached in the losses, so the world model and the action
        # sampling only need to run forward: do the rollout under no_grad (no autograd graph for
        # 15 steps of the 2048-unit GRU), then score all H+1 states with the actor in ONE batched
        # call with gradients. Same samples (same RNG calls in the same order) and the same
        # gradients as computing log-prob/entropy inside the loop.
        full_state_list=[torch.cat((recurrs,latents),dim=-1)]
        lat_list,rec_list,act_list=[],[],[]
        prev_latent = latents
        prev_recurr = recurrs
        with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.use_bf16):
            for t in range(H+1):
                act_env,_,_=self.act_learner(prev_latent,prev_recurr)
                lat_list.append(prev_latent); rec_list.append(prev_recurr); act_list.append(act_env)
                if t==H:
                    break  # action for last step (only its log-prob/entropy are used)
                rec=self.world_model.rnn(prev_recurr,prev_latent,act_env)
                latent,_=self.world_model.prior_nn(rec)
                prev_latent,prev_recurr=latent,rec
                full_state_list.append(torch.cat((rec,latent),dim=-1))

        N=latents.shape[0]
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.use_bf16):
            lprob,entropy=self.actor.log_prob_entropy(torch.cat(lat_list,0),torch.cat(rec_list,0),torch.cat(act_list,0))
        # [ (H+1)*N, A ] -> [N, H+1, 1]
        act_lprob=lprob.reshape(H+1,N,-1).transpose(0,1).sum(-1,keepdim=True)
        act_entropy=entropy.reshape(H+1,N,-1).transpose(0,1).sum(-1,keepdim=True)
        full_states= torch.stack(full_state_list, dim=1)

        return full_states, act_lprob, act_entropy
    
    def behaviour_training(self,batch):
        H=self.cfg.imag_length
        B=self.cfg.batch_size
        T=self.cfg.batch_length
        recurr,latents=batch['recurrent'],batch['latents']
       
        recurr_flat=recurr.reshape(B*T,-1)
        latents_flat=latents.reshape(B*T,-1)


        full_state,act_lprob,act_entropy=self.imagine_traj(latents_flat,recurr_flat,H)   # states t=0..H
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.use_bf16):
            imag_val,imag_val_logits=self.critic(full_state)

        # JAX DreamerV3 imag_loss (slowtar=False, contdisc=True, horizon=333, lam=0.95, actent=3e-4, slowreg=1)
        with torch.no_grad():
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.use_bf16):
                imag_rew,_=self.world_model.reward_nn(full_state)
                _,con_logit=self.world_model.Continue_nn(full_state)
                slow_val,_=self.target_critic(full_state)
            con=torch.sigmoid(con_logit)*(1-1/self.horizon)        # continuation prob, discount folded in
            val=imag_val.detach()
            ret=L.lambda_return_jax(imag_rew,val,con,0.95*torch.ones_like(con))   # [N,H,1], R_t for t=0..H-1
            weight=torch.cumprod(con,dim=1)[:,:-1]                   # sg(cumprod(con))[:, :-1]
            offset,scale=self.Perc_Normalizer(ret.squeeze(-1),update=True)
            raw_adv=(ret-val[:,:-1])/scale                          # baseline: critic, not slow critic
            th_ret,th_slow=L.twohot(ret),L.twohot(slow_val[:,:-1])
        self._imag_ret=ret

        entropy_term=3e-4*act_entropy[:,:-1]
        lprob_term=raw_adv*act_lprob[:,:-1]
        actor_loss=(weight*-(lprob_term+entropy_term)).mean()

        logits=imag_val_logits[:,:-1]
        critic_loss=(weight.squeeze(-1)*(L.twohot_nll(th_ret,logits)+L.twohot_nll(th_slow,logits))).mean()

        repval_loss=self.replay_value_loss(batch,ret)

        # One backward over the summed losses, then every optimizer steps (JAX: single loss, single update).
        # Each loss only reaches its own modules: actor (actor), critic (critic), world+repval (world model, critic).
        total=self._world_loss+actor_loss+critic_loss+0.3*repval_loss
        for opt in (self.world_optimizer,self.actor_optimizer,self.critic_optimizer):
            opt.zero_grad()
        total.backward()
        for opt in (self.world_optimizer,self.actor_optimizer,self.critic_optimizer):
            opt.step()
        self._world_loss=self._rep_feat=None

        self.soft_update()

        self.log_step_metrics(torch.stack([critic_loss,actor_loss,act_lprob[:,:-1].mean(),act_entropy[:,:-1].mean(),raw_adv.mean(),repval_loss]).detach().float())


        self.total_gradients+=1


        #self.debug_world_model_grad(self.world_model)

    def replay_value_loss(self,batch,imag_ret):
        """JAX repl_loss (repval_grad=True, scale 0.3): critic trained on the replayed (posterior) states with
        lambda-returns over the real rewards/terminals, bootstrapped from the imagined return of each state."""
        B,T=self.batch_size,self.batch_length
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.use_bf16):
            _,rep_logits=self.critic(self._rep_feat)                       # [B,T,bins], grads -> critic + world model
        with torch.no_grad():
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.use_bf16):
                rep_slow,_=self.target_critic(self._rep_feat.detach())
            rew,cont,is_start=batch['rewards'],batch['continues'],batch['is_start']
            # last_t: step t ends its episode = step t+1 starts a new one (unknown for the final step -> 0)
            last=torch.cat((is_start[:,1:],torch.zeros_like(is_start[:,:1])),dim=1)
            boot=imag_ret[:,0].reshape(B,T,1)
            live=cont*(1-1/self.horizon)
            ret=L.lambda_return_jax(rew,boot,live,0.95*(1-last))         # [B,T-1,1]
            w=(1-last)[:,:-1].squeeze(-1)
            th_ret,th_slow=L.twohot(ret),L.twohot(rep_slow[:,:-1])
        logits=rep_logits[:,:-1]
        return (w*(L.twohot_nll(th_ret,logits)+L.twohot_nll(th_slow,logits))).mean()

    @torch.no_grad()
    def soft_update(self, tau=0.02):
        # p_t = tau*p + (1-tau)*p_t for all tensors in two fused kernels
        p_t,p=list(self.target_critic.parameters()),list(self.critic.parameters())
        torch._foreach_mul_(p_t,1-tau)
        torch._foreach_add_(p_t,p,alpha=tau)

    def _checkpoint_modules(self):
        wm = self.world_model
        modules = {
            "world.prior_nn": wm.prior_nn,
            "world.posterior_nn": wm.posterior_nn,
            "world.rnn": wm.rnn,
            "world.reward_nn": wm.reward_nn,
            "world.continue_nn": wm.Continue_nn,
            "actor": self.actor,
            "critic": self.critic,
            "target_critic": self.target_critic,
            "perc_normalizer": self.Perc_Normalizer,
        }
        for name in ("CNNencoder", "CNNdecoder", "MLPencoder", "MLPdecoder"):
            if hasattr(wm, name):
                modules[f"world.{name}"] = getattr(wm, name)
        return modules
    
    def save_checkpoint(self, path=None, include_optimizers=True, extra_info=None):
        self.flush_metrics()
        if path is None:
            folder = os.getcwd()
            filename = f"checkpoint_step_{self.total_envsteps}.pt"
            path = os.path.join(folder, filename)
        
        checkpoint = {
            "models": {name: module.state_dict() for name, module in self._checkpoint_modules().items()},
            "counters": {
                "total_envsteps": torch.tensor(self.total_envsteps, dtype=torch.int32),
                "total_gradients": torch.tensor(self.total_gradients, dtype=torch.int32),
            },
            "metrics": {
                "eval": copy.deepcopy(self.eval_metrics),
                "world": copy.deepcopy(self.world_metrics),
                "behaviour": copy.deepcopy(self.behaviour_metrics),
            },
        }
        if include_optimizers:
            checkpoint["optimizers"] = {
                "worldmodel": self.world_optimizer.state_dict(),
                "actor": self.actor_optimizer.state_dict(),
                "critic": self.critic_optimizer.state_dict(),
            }
        if extra_info is not None:
            checkpoint["extra"] = extra_info
        torch.save(checkpoint, path)

        metrics_path = path.replace(".pt", "_metrics.pkl")

        external_metrics = {
            "eval": copy.deepcopy(self.eval_metrics),
            "world": copy.deepcopy(self.world_metrics),
            "behaviour": copy.deepcopy(self.behaviour_metrics),
        }

        with open(metrics_path, "wb") as f:
            pickle.dump(external_metrics, f)


    def load_checkpoint(self, path, load_optimizers=True, map_location=None, strict=True):
        checkpoint = torch.load(path, map_location=map_location or self.net_device)
        modules = self._checkpoint_modules()
        for name, state in checkpoint.get("models", {}).items():
            if name in modules:
                modules[name].load_state_dict(state, strict=strict)
        if load_optimizers and "optimizers" in checkpoint:
            self.world_optimizer.load_state_dict(checkpoint["optimizers"]["worldmodel"])
            self.actor_optimizer.load_state_dict(checkpoint["optimizers"]["actor"])
            self.critic_optimizer.load_state_dict(checkpoint["optimizers"]["critic"])
        counters = checkpoint.get("counters", {})
        self.total_envsteps = int(counters.get("total_envsteps", self.total_envsteps))
        self.total_gradients = int(counters.get("total_gradients", self.total_gradients))
        metrics = checkpoint.get("metrics")
        if metrics is not None:
            self.eval_metrics = metrics.get("eval", self.eval_metrics)
            self.world_metrics = metrics.get("world", self.world_metrics)
            self.behaviour_metrics = metrics.get("behaviour", self.behaviour_metrics)
        print("Loaded from checkpoint")

    def initalize_env(self,envs):
        #initalize parameters for enviroment sampling
        self.obs,self.rews,self.conts,self.dones,self.step_counts=envs.reset()
        self.prev_recurr=torch.zeros((self.num_envs,self.recurrent_shape),dtype=torch.float32, device=self.net_device)
        self.prev_latent=torch.zeros((self.num_envs,self.latent_shape),dtype=torch.float32, device=self.net_device)
        self.prev_action=torch.zeros((self.num_envs,*self.action_shape),dtype=torch.float32, device=self.net_device)
        self.step_counts,self.epsiode_returns=np.zeros(self.num_envs,dtype=np.float32),np.zeros(self.num_envs,dtype=np.float32)
        self.is_start=torch.ones((self.num_envs,1),device=self.net_device)



    def act_env(self,stoc,deter,random):
        return self.actor(stoc,deter,mode="env",greedy=False)
        
    def act_greedy(self,stoc,deter):
        return self.actor(stoc,deter,mode="env",greedy=True)
    
    def act_learner(self,stoc,deter):
        action_env,act_sampled,distrib=self.actor(stoc,deter,mode="train",greedy=False)
        return action_env,act_sampled,distrib    

    def sample_buffers(self):   
        # Same indices as ReplayBuffer.sample_OQ, but each field is gathered straight into a pinned
        # host buffer and copied to the GPU in one async transfer per field. Images stay uint8
        # (4x less PCIe traffic); the encoder/decoder loss convert them to float on the GPU.
        B_total=self.batch_size
        B=B_total//self.num_envs   
        T=self.batch_length
        idxs=[buffer.sample_OQ_idxs(B,T) for buffer in self.buffers]
        fields=self.buffers[0].fields()
        if self._staging is None:
            self._staging={k:torch.empty((B_total,T,*t.shape[1:]),dtype=t.dtype,pin_memory=True) for k,t in fields.items()}
            self._staging_event=torch.cuda.Event()
        else:
            self._staging_event.synchronize()  # previous copy out of the staging buffers has finished
        for n,(buffer,idx) in enumerate(zip(self.buffers,idxs)):
            flat=idx.reshape(-1)
            for k,t in buffer.fields().items():
                torch.index_select(t,0,flat,out=self._staging[k][n*B:(n+1)*B].view(B*T,*t.shape[1:]))
        batch={"images":None,"vectors":None}
        for k,t in self._staging.items():
            batch[k]=t.to(self.net_device,non_blocking=True)
        self._staging_event.record()
        return batch, idxs
    
    def write_back_states(self,fresh_recurr,fresh_latents,idxs):
        B=self.cfg.batch_size//self.num_envs
        fresh_recurr=fresh_recurr.cpu()  # one device->host copy each (this also syncs, which is required here)
        fresh_latents=fresh_latents.cpu()
        n=0
        for buffers,idx in zip(self.buffers,idxs):
            flat=idx.reshape(-1)
            buffers.latents.index_copy_(0,flat,fresh_latents[n:n+B].reshape(-1,fresh_latents.shape[-1]))
            buffers.recurr.index_copy_(0,flat,fresh_recurr[n:n+B].reshape(-1,fresh_recurr.shape[-1]))
            n+=B
    def debug_world_model_grad(self,world_model):
        leaking = []
        for name, p in world_model.named_parameters():
            if p.grad is not None and p.grad.abs().sum() > 0:
                leaking.append(name)
        if leaking:
            print("\n GRADIENT LEAK INTO WORLD MODEL!")
            for n in leaking:
                print("  -", n)
        else:
            print("\nNo world model gradients. Detach is correct.")