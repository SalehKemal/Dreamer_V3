
import os
os.environ.setdefault("MUJOCO_GL", "egl")  # headless + safe to fork workers; run.sh also sets egl
os.environ.pop("PYOPENGL_PLATFORM", None)
os.environ.pop("MJLIB_GL", None)
os.environ.pop("TORCH_LOGS", None)
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ.pop("CUDA_LAUNCH_BLOCKING", None)

import numpy as np
import torch
from torch.serialization import add_safe_globals
torch.serialization.add_safe_globals([np.core.multiarray.scalar, np.dtypes.Float32DType,np.dtype ])
torch.set_float32_matmul_precision("high")
import matplotlib.pyplot as plt
import time

import loss as L
import utils as U
import networks as N
import enviroments as E
import agent as A
from dm_control import suite

def timed(fn):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = fn()
    end.record()
    torch.cuda.synchronize()
    return result, start.elapsed_time(end) / 1000

def train_agent(agent):  #performs one gradient update
    batch,idxs=agent.sample_buffers()
    batch_behav=agent.world_rollout(batch,idxs)
    agent.behaviour_training(batch_behav)


def sample_enviroment(agent,envs,steps_to_take):
    agent.env_steps(envs,steps_to_take)

def evaluate(agent,save_vid=False):
    eval_envs=E.build_envs(agent,cfg.eval_envs,seed=True)
    try:
        frames=agent.evaluate(eval_envs)
        L.plot_training_metrics(agent.world_metrics)
        L.plot_training_metrics(agent.behaviour_metrics,World=False)
        L.plot_evaluate_metrics(agent.eval_metrics)
        print("plots updated")
        if save_vid:
            outfile_name=str(agent.total_envsteps)+"_eval.mp4"
            U.save_video(frames,outfile_name)
            print("video saved")
    except KeyboardInterrupt:
        eval_envs.close()
    finally:
        eval_envs.close()
    

def create_agent(cfg):
    temp_base = suite.load(domain_name="cartpole", task_name="swingup")
    temp_env = U.DMControlWrapper(temp_base, pixel=1)
    agent = A.agent_dreamer(
        obs_type=1,
        obs_vec_shape=None,
        img_chanls=temp_env.image_chanls,
        action_shape=temp_env.action_shape,
        action_min=temp_env.action_min,
        action_max=temp_env.action_max,
        config=cfg,
    )
    temp_env.close()
    return agent 

def main(config,agent,vec_env,steps_size, steps_to_train, train_split, eval_interval,checkpoint_path=None,load_checkpoint=False):
    """
    :param config_path: config file for agent
    :param steps_size: steps to take during each env sampling. Note this must be a multiple of Num_envs*action_repeat
    :param steps_to_train: Total steps to train. Note this must be a multiple of steps_size
    :param train_split: used for splitting training in train_split portions. after each portion we save check point and optionally save video
    :param eval_interval: shares how often to evaluate
    :param checkpoint_path: string for checkpoint path if to load checkpoint
    :param load_checkpoint: shares if we need to load from check point
    :type load_checkpoint: bool
    """

    cfg = config
    B,T=cfg.batch_size,cfg.batch_length
    batch_size=B*T
    a_repeat=cfg.action_repeat

    print("Started!")
    agent.initalize_env(vec_env)   #initalize parameter for env steps

    if load_checkpoint:
        agent.load_checkpoint(checkpoint_path)

    start_steps,start_gradients=agent.total_envsteps,agent.total_gradients
    last_eval=agent.total_gradients
    warmup_steps= start_steps + batch_size*a_repeat
    replay_ratio=cfg.Replay_Ratio  #steps trained on divided by steps collected. 

    while agent.total_envsteps<warmup_steps:
        
        agent.env_steps(vec_env,steps_size)

    num_step_calls=steps_to_train//steps_size  #total env_steps calls
    chuncks=num_step_calls//train_split

    step_milestones=[start_steps + (i+1)*chuncks*steps_size for i in range(train_split)]

    step_milestones[-1] = start_steps + steps_to_train  # force exact end
    
    samples_trained_on,samples_collected=0,0

    for target in step_milestones:

        while agent.total_envsteps< target:
            sample_enviroment(agent,vec_env,steps_to_take=steps_size)
            samples_collected=((agent.total_envsteps-start_steps)-warmup_steps)//a_repeat   # remove warmup stapes to prevent over training

            while samples_trained_on<samples_collected*replay_ratio:

                train_agent(agent)
                samples_trained_on=((agent.total_gradients-start_gradients))*batch_size
                
               

                if agent.total_gradients-last_eval==eval_interval:
                    evaluate(agent)
                    last_eval=agent.total_gradients

        evaluate(agent,save_vid=True)
        agent.save_checkpoint()
    vec_env.close() #close enviroments

if __name__=="__main__":
    config_path="config.yaml"
    cfg = U.load_cfg(config_path)
    U.set_seed(deterministic=cfg.get("deterministic",False))
    agent=create_agent(cfg)
    vec_env=E.build_envs(agent,cfg.num_envs,seed=False)

    try:

        print("Starting Training:")
        _,seconds=timed(lambda: main(cfg,agent,vec_env,steps_size=8,steps_to_train=1000000,train_split=10,eval_interval=2000))
        print(f"train_agent took {seconds:.3f}s")

    except KeyboardInterrupt:
                    vec_env.close()
                    print("Ctrl+C detected, shutting down...")

"""
_,seconds=timed(lambda: train_agent(agent))
                print(f"train_agent took {seconds:.3f}s")
"""