# -*- coding: utf-8 -*-
"""
Created on Thu Oct  9 09:52:21 2025

@author: sayak
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions.utils import probs_to_logits
from torch.distributions import Normal, Bernoulli, Independent, OneHotCategoricalStraightThrough
import gymnasium as gym 
import cv2
import matplotlib.pyplot as plt
from matplotlib import animation
import gymnasium.spaces as spaces
import networks as networks
from dm_control import suite
from box import Box as AttrDict
import yaml
import imageio.v2 as imageio

def set_seed(seed: int=24, deterministic: bool=True):
    os.environ['PYTHONHASHSEED']=str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # deterministic=True forces slow cuDNN conv algorithms; benchmark=True lets cuDNN pick
        # the fastest ones for our fixed shapes (results then differ in the last bits run to run).
        torch.backends.cudnn.deterministic=deterministic
        torch.backends.cudnn.benchmark=not deterministic
        
def load_cfg(config_path="config.yaml"):
    with open(config_path,"r") as f:
        config=yaml.safe_load(f)
    return AttrDict(config)

def save_video(frames, out_file,fps=30):
    writer=imageio.get_writer(out_file,fps=fps)
    for frame in frames:
        writer.append_data(frame)
    writer.close()
    print(f"Saved video as {out_file}")

class Logger:
    def __init__(self):
        self.steps=[]
        self.returns=[]
        self.episodes=[]
    def log(self,env_steps,episode_return,num_episodes):
        self.steps.append(env_steps)
        self.returns.append(episode_return)
        self.episodes.append(num_episodes)
    def get(self):
        return {"steps":self.steps,"returns":self.returns, "episodes":self.episodes}
class gymWrapper(gym.Wrapper):
    def __init__(self, env, image_shape,capture_image=False):
        super().__init__(env)
        self.capture = capture_image
        self.image_shape=image_shape
        
        if isinstance(env.action_space, spaces.Discrete):
            self.action_shape = (1,)
        else:
            self.action_shape = env.action_space.shape
        
        self.reward_shape = (1,)
        self.cont_shape = (1,)

    def process_obs(self, obs):
        vectors_list, image_list = [], []
        img, vec = None, None

        if isinstance(obs, dict):
            for key, value in obs.items():
                arr = np.asarray(value)

                # Detect image keys
                if any(word in key.lower() for word in ["image", "pixels", "camera"]):
                    # Handle grayscale (H,W)
                    if arr.ndim == 2:
                        arr = arr[:, :, None]
                    # Handle channel-first (C,H,W), we want chaneel last for resize
                    elif arr.ndim == 3 and arr.shape[0] in [1, 3, 4]:
                        arr = np.transpose(arr, (1, 2, 0))

                    image_list.append(arr)
                
                else:
                    arr = arr.flatten()
                    vectors_list.append(arr)

            # Merge and preprocess image data
            if image_list:
                img = np.concatenate(image_list, axis=-1)
                img = cv2.resize(img, self.image_shape, interpolation=cv2.INTER_AREA)
                img = np.transpose(img, (2, 0, 1))  # (H,W,C) → (C,H,W)
                img = np.asarray(img, dtype=np.uint8)

            # Merge vector data
            if vectors_list:
                vec = np.concatenate(vectors_list, axis=-1)

        elif isinstance(obs, np.ndarray):
            if obs.ndim == 1:
                vec = obs.flatten()
            elif obs.ndim == 3:
                arr = np.asarray(obs)
                if arr.shape[0] in [1, 3, 4]:
                    arr = np.transpose(arr, (1, 2, 0))
                img = cv2.resize(arr, self.image_shape, interpolation=cv2.INTER_AREA)
                img = np.transpose(img, (2, 0, 1))
                img = np.asarray(img, dtype=np.uint8)

        # Optional render() capture
        if img is None and self.capture:
            frame = self.render()
            if frame is None:
                raise ValueError("render() returned None — cannot capture image.")
            img = np.asarray(frame)
            if img.ndim == 2: #in case of grayscale add dim
                img = img[:, :, None]
            img = cv2.resize(img, self.image_shape, interpolation=cv2.INTER_AREA)
            img = np.transpose(img, (2, 0, 1))
            img = np.asarray(img, dtype=np.uint8)
        
        if not hasattr(self,"img_shape"):
            self.img_shape=img.shape if img is not None else None
        if not hasattr(self,"vec_shape"):
            self.vec_shape=vec.shape if vec is not None else None

        return {"images": img, "vectors": vec}

    
    def reset(self, **kwargs):
         obs,info=self.env.reset(**kwargs)
         obs=self.process_obs(obs)
         return obs
     
    def step(self,action):
        next_obs,reward,terminated,truncated,info=self.env.step(action)
        next_obs=self.process_obs(next_obs)
    
        cont=int(not(terminated))
        cont=np.array([cont])
        reward=np.array([reward])
        if np.isscalar(action):
            action=np.array([action])
        else:
            action=np.array(action)
            
        return next_obs,reward,cont,action

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()  

class DMControlWrapper:
    def __init__(self, env, action_repeat=4, max_steps=1000, image_size=(64, 64),pixel=0, camera_id=0,seed_to_use=None):
        #max steps is limit per episode 

        self.env = env
        self.action_spec = self.env.action_spec()
        self.action_min= torch.as_tensor(self.action_spec.minimum.copy(),dtype=torch.float32)
        self.action_max=torch.as_tensor(self.action_spec.maximum.copy(),dtype=torch.float32)
        self.action_shape=self.action_spec.shape
        self.obs_spec = self.env.observation_spec()
        self.pixel=pixel #pixel 0= vector only, 1=image only, 2=both images and vectors
        self.action_repeat=action_repeat  # num of times to repeat a given action
        self.image_size = image_size
        self.camera_id = camera_id
        self.max_steps=max_steps
        self.seed=seed_to_use
        self.gap=(self.action_max-self.action_min)/2
    
        
        

        # Flatten vector observations
        self.obs_keys = list(self.obs_spec.keys())
        self.obs_sizes = [np.prod(self.obs_spec[k].shape) for k in self.obs_keys]
        self.obs_size = int(sum(self.obs_sizes))
    

    def _flatten_obs(self, obs_dict):
        return np.concatenate([obs_dict[k].ravel() for k in self.obs_keys], axis=0)
    
    def _get_obs(self,time_step):
        #returns a dictionary obs
        obs={}
        if self.pixel==0: #vector only
            obs["images"]=None
            obs["vectors"]=self._flatten_obs(time_step.observation)
        elif self.pixel==1: #image only
            obs["images"]=self.render()
            obs["vectors"]=None
        elif self.pixel==2: #both
            obs["images"]=self.render()
            obs["vectors"]=self._flatten_obs(time_step.observation)
        return obs
    
    def reset(self):
        self.episode_steps=0
        step_count=0
        self.done=False
        if self.seed is not None:
            self.env.task._random = np.random.RandomState(self.seed)   #reset to same inital set during training
        time_step = self.env.reset()
        obs = self._get_obs(time_step)
        rew=0.0
        cont=1.0
        return obs, rew, cont, self.done, step_count

    def step(self,action): 
        action=torch.clamp(action,-1,1) 
        action=(action+1) *self.gap+ self.action_min
        action=action.numpy()
        curr_reward=0
        step_count=0
        if self.done:
            return self.obs,0.0,0.0,self.done,self.episode_steps

        for _ in range(self.action_repeat):
            time_step = self.env.step(action)
            curr_reward+=float(time_step.reward or 0.0)
            step_count+=1
            self.episode_steps+=1

            if time_step.last() or self.episode_steps >= self.max_steps:
                self.done=True
                #print(f"Episode Steps: {self.episode_steps}. Done!!")
                break

        obs = self._get_obs(time_step)  #s_t+1
        reward = np.float32(curr_reward)  #r_t+1
        cont= np.float32(0.0 if (self.done and self.episode_steps < self.max_steps) else 1.0) # c_t+1

        self.obs=obs
        
        return obs, reward, cont, self.done, step_count     

    def sample_action(self):
        return np.random.uniform(
            self.action_spec.minimum,
            self.action_spec.maximum,
            self.action_spec.shape
        )

    def render(self):
        """Return an RGB array of the current environment view."""
        frame=self.env.physics.render(
            height=self.image_size[0],
            width=self.image_size[1],
            camera_id=self.camera_id)  
        frame=np.transpose(frame,(2,0,1)) # make channel first
        return frame
    
    def close(self):
        self.env.close()
    
    @property
    def image_chanls(self):
        if not hasattr(self, "_image_shape"):
            frame = self.env.physics.render(
                height=self.image_size[0],
                width=self.image_size[1],
                camera_id=self.camera_id
            )
            self._image_shape = frame.shape[2]
        return self._image_shape
        
class ReplayBuffer:
    def __init__(self,capacity,image_shape,vector_shape,action_shape,latent_shape,recurr_shape,obs_type=1):
        #obs_type 0 vector only, 1 image only, 2 both 
        self.capacity=capacity
        self.image_shape=image_shape 
        self.vector_shape=vector_shape 
        self.action_shape=action_shape
        self.latent_shape=latent_shape
        self.recurr_shape=recurr_shape
        self.idx=0
        self.obs_type=obs_type
        self.full=False
        
        if self.obs_type!=0:
            self.images=torch.zeros((capacity,*self.image_shape), dtype=torch.uint8,pin_memory=True)
        if self.obs_type!=1:
            self.vectors=torch.zeros((capacity,*self.vector_shape), dtype=torch.float32,pin_memory=True)

        self.actions=torch.zeros((capacity,*action_shape),dtype=torch.float32,pin_memory=True)
        self.rewards=torch.zeros((capacity,1),dtype=torch.float32,pin_memory=True)
        self.continues=torch.zeros((capacity,1),dtype=torch.float32,pin_memory=True)
        self.latents=torch.zeros((capacity,latent_shape), dtype=torch.float32,pin_memory=True)
        self.recurr=torch.zeros((capacity,recurr_shape), dtype=torch.float32,pin_memory=True)
        self.is_start=torch.zeros((capacity,1),dtype=torch.float32,pin_memory=True)
        self.is_last=torch.zeros((capacity,1),dtype=torch.float32,pin_memory=True)  # 1 = last step of its episode (JAX is_last)


    def add(self,obs,reward,cont,action,latent,recurr,is_start,is_last=0.0):
        img=obs["images"]
        vec=obs["vectors"]
        
        if img is not None:
            self.images[self.idx]=torch.as_tensor(img,dtype=self.images.dtype)
        if vec is not None:
            self.vectors[self.idx]=torch.as_tensor(vec,dtype=self.vectors.dtype)

        self.actions[self.idx]=torch.as_tensor(action,dtype=self.actions.dtype)
        self.rewards[self.idx]=torch.as_tensor(reward,dtype=self.rewards.dtype)
        self.continues[self.idx]=torch.as_tensor(cont,dtype=self.continues.dtype)
        self.is_start[self.idx]=torch.as_tensor(is_start,dtype=self.is_start.dtype)
        self.is_last[self.idx]=is_last
        self.latents[self.idx]=latent.clone()
        self.recurr[self.idx]=recurr.clone()
        self.idx=(self.idx + 1)% self.capacity
        
        if self.idx==0:
            self.full=True
    
    def sample(self, batch_size, batch_length,device="cuda"):
        self.max_idx=self.capacity if self.full else self.idx
        valid_max=self.max_idx-batch_length+1
        start_idxs=torch.randint(0,valid_max,(batch_size,1)) #[B,1]
        time_idx=torch.arange(batch_length).unsqueeze(0)  # time index is tensor([0,1,2,....T]), shape:  [1,T]
        idxs=(start_idxs+time_idx)%self.capacity # shape: [B,T]. torch broadcast columns of start T time and rows of time B times to add

        samp_imgs=None
        samp_vecs=None

        if self.obs_type!=0:
            samp_imgs=self.images[idxs].to(device,dtype=torch.float32,non_blocking=True)
    
        if self.obs_type!=1:
            samp_vecs=self.vectors[idxs].to(device,dtype=torch.float32,non_blocking=True)

        samp_acts=self.actions[idxs].to(device,dtype=torch.float32,non_blocking=True)
        samp_rews=self.rewards[idxs].to(device,dtype=torch.float32,non_blocking=True)
        samp_conts=self.continues[idxs].to(device,dtype=torch.float32,non_blocking=True)
        samp_latents=self.latents[idxs].to(device,dtype=torch.float32,non_blocking=True)
        samp_recurr=self.recurr[idxs].to(device,dtype=torch.float32,non_blocking=True)    
        samp_is_start=self.is_start[idxs].to(device,dtype=torch.float32,non_blocking=True)
        samp_is_last=self.is_last[idxs].to(device,dtype=torch.float32,non_blocking=True)
        samples={"images":samp_imgs,"vectors":samp_vecs,
                 "actions":samp_acts,"rewards":samp_rews,
                 "continues":samp_conts, "latents":samp_latents,"recurrent": samp_recurr,"is_start": samp_is_start,"is_last": samp_is_last}
        
        return samples, idxs
    
    def fields(self):
        # name -> storage tensor, using the batch dictionary key names
        f={}
        if self.obs_type!=0:
            f["images"]=self.images
        if self.obs_type!=1:
            f["vectors"]=self.vectors
        f.update(actions=self.actions,rewards=self.rewards,continues=self.continues,
                 latents=self.latents,recurrent=self.recurr,is_start=self.is_start,is_last=self.is_last)
        return f

    def sample_OQ_idxs(self, batch_size, batch_length):
        # indices only ([B,T]); data is gathered by the agent into pinned staging buffers
        self.max_idx=self.capacity if self.full else self.idx
        valid_max=self.max_idx-batch_length+1

        N=max(batch_size//5,1)
        #Online Que samples
        OQ_idx=self.online_queue(batch_length,N)
        #uniform samples from buffer
        start_idxs=torch.randint(0,valid_max,(batch_size-len(OQ_idx),1)) #[B,1]
        start_idxs=torch.cat((start_idxs,OQ_idx),dim=0)
        time_idx=torch.arange(batch_length).unsqueeze(0)  # time index is tensor([0,1,2,....T]), shape:  [1,T]
        idxs=(start_idxs+time_idx)%self.capacity # shape: [B,T]. torch broadcast columns of start T time and rows of time B times to add
        return idxs

    def sample_OQ(self, batch_size, batch_length,device="cuda"):
        idxs=self.sample_OQ_idxs(batch_size,batch_length)

        #print("idxs",start_idxs.reshape(1,-1))
        samp_imgs=None
        samp_vecs=None

        if self.obs_type!=0:
            samp_imgs=self.images[idxs].to(device,dtype=torch.float32,non_blocking=True)
    
        if self.obs_type!=1:
            samp_vecs=self.vectors[idxs].to(device,dtype=torch.float32,non_blocking=True)

        samp_acts=self.actions[idxs].to(device,dtype=torch.float32,non_blocking=True)
        samp_rews=self.rewards[idxs].to(device,dtype=torch.float32,non_blocking=True)
        samp_conts=self.continues[idxs].to(device,dtype=torch.float32,non_blocking=True)
        samp_latents=self.latents[idxs].to(device,dtype=torch.float32,non_blocking=True)
        samp_recurr=self.recurr[idxs].to(device,dtype=torch.float32,non_blocking=True)    
        samp_is_start=self.is_start[idxs].to(device,dtype=torch.float32,non_blocking=True)
        samp_is_last=self.is_last[idxs].to(device,dtype=torch.float32,non_blocking=True)
        samples={"images":samp_imgs,"vectors":samp_vecs,
                 "actions":samp_acts,"rewards":samp_rews,
                 "continues":samp_conts, "latents":samp_latents,"recurrent": samp_recurr,"is_start": samp_is_start,"is_last": samp_is_last}
        
        return samples, idxs

    
    def online_queue(self,T,N):
        """
        Returns N random indicies for the most recent K non-overlapping trajectories
        """
        K=N*20   #last 20 trajectories is considered online queue

        max_idx=self.capacity if self.full else self.idx
        if max_idx<K*T:
            return torch.empty(0,1,dtype=torch.long)
        #latest traj start
        latest_traj_start=(self.idx-T)%self.capacity

        n_blocks=K if self.full else min(K, self.idx//T)

        #generate K offsets
        offsets=torch.arange(n_blocks)*T    #[0, T, 2T, ...]

        #subtracts offsets from latest_start
        starts=(latest_traj_start-offsets)%self.capacity

        perm_idx=torch.randperm(len(starts))
        chosen_idx=perm_idx[:N]  #select first four indicies

        return starts[chosen_idx].unsqueeze(1)