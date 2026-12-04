import numpy as np 
import torch
import torch.multiprocessing as mp 
from dm_control import suite
import utils as U

class make_env:
    #returns a functions that create a wrapped DMControl enviroment when called
    def __init__(self,domain,task,wrapper,seed=None,**kwargs):
        self.domain=domain
        self.task=task
        self.wrapper=wrapper
        self.kwargs=kwargs
        self.seed=seed

    def __call__(self):
        if self.seed==None:
            base_env=suite.load(domain_name=self.domain,task_name=self.task)  #for evaluation
        else:
            base_env=suite.load(domain_name=self.domain,task_name=self.task,task_kwargs={'random': self.seed})
        
        env=self.wrapper(base_env,**self.kwargs)
        return env

def worker(remote,master_remote,env_fn): 

    master_remote.close()  # so worker only uses his own remote
    env=env_fn()
    try:
        while True:
            cmd, data=remote.recv()

            if cmd =="step":
                action=data
                obs, reward, cont, done, step_count=env.step(action)
                remote.send((obs, reward, cont, done, step_count))

            elif cmd =="reset":
                obs, reward, cont, done, step_count=env.reset()
                remote.send((obs, reward, cont, done, step_count))
                
            elif cmd == "close":
                env.close()
                remote.close()
                break
            else:
                raise NotImplementedError(f"Unkown command {cmd}")
            
    except KeyboardInterrupt:
        print("worker interrupted")

    finally:
        env.close()

class VecEnv:
    def __init__(self,envs_list):
        
        self.num_env=len(envs_list) #N

        # spawn (not fork): the parent already holds CUDA and a MuJoCo GL context,
        # neither of which survives fork().
        ctx=mp.get_context("spawn")
        # N pipes for (master, worker) communication, 
        self.master_remotes, self.worker_remotes=zip(*[ctx.Pipe() for _ in range(self.num_env)])

        #spawn N workers
        self.processes=[]
        for worker_remote,master_remote, envs in zip(self.worker_remotes,self.master_remotes, envs_list):
            p=ctx.Process(target=worker, args=(worker_remote,master_remote,envs))
            p.daemon=True
            p.start()
            worker_remote.close() # close worker remote from master side 
            self.processes.append(p)
    
    def reset(self,indices=None):
        #reset enviroments in indices list
        if indices is None:
            indices=range(self.num_env)

        for i in indices:
            self.master_remotes[i].send(("reset",None))

        #group gathered results 
        results=[self.master_remotes[i].recv() for i in indices]
        obs_N, reward_N, cont_N, done_N, step_count_N=zip(*results)

        #fill others for consisitency
        obs_list,rew_list,cont_list,done_list,step_list=[None]*self.num_env, [0.0]*self.num_env,[1.0]*self.num_env,[False]*self.num_env,[0]*self.num_env
        
        for idx, (obs,r,c,d,sc) in zip(indices,results):
            obs_list[idx],rew_list[idx],cont_list[idx],done_list[idx],step_list[idx]= obs,r,c,d,sc

        return obs_list,rew_list,cont_list,done_list,step_list
    
    def step(self,actions):
        for remote,act in zip(self.master_remotes, actions):
            remote.send(("step",act))

        results=[remote.recv() for remote in self.master_remotes]
        obs_N, reward_N, cont_N, done_N, step_count_N=zip(*results)
        return list(obs_N), list(reward_N), list(cont_N),list(done_N),list(step_count_N)
    
    def close(self):

        for remote in self.master_remotes:
            try:
                remote.send(("close",None))
            except(BrokenPipeError, EOFError):
                pass
        for p in self.processes:
            p.join(timeout=1)
            if p.is_alive():
                #print(f"Warning worker {p.pid} still alive. Forcing Termination")
                p.terminate()



def build_envs(agent,num_envs,seed=True):
    envs = [
        make_env(
            domain="cartpole",
            task="swingup",
            seed=k * 2 if seed else None,  # seeding to replicate training. random seed (seed=None) for evaluate. save seed for reset.
            wrapper=U.DMControlWrapper,
            image_size=agent.cfg.image_shape,
            action_repeat=agent.cfg.action_repeat,
            max_steps=1000,
            pixel=1,
            camera_id=0,
            seed_to_use=k*2 if seed else None
        )
        for k in range(num_envs)
    ]
    return VecEnv(envs)