# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from ast import arg
import numpy as np
import random

from utils.config import set_np_formatting, set_seed, get_args, parse_sim_params, load_cfg
from utils.parse_task import parse_task
from utils.process_sarl import *
import os

from rl_games.common import env_configurations, experiment, vecenv
from rl_games.common.algo_observer import AlgoObserver
from rl_games.torch_runner import Runner
from rl_games.algos_torch import model_builder

import yaml
import gym
# from utils.rl_games_custom import
from rl_games.common.algo_observer import IsaacAlgoObserver

os.environ['CUDA_LAUNCH_BLOCKING'] = "1"


if __name__ == '__main__':
    set_np_formatting()
    args = get_args(use_rlg_config=True)
    if args.checkpoint == "Base":
        args.checkpoint = ""

    config_name = "cfg/arctic/arctic.yaml"

    args.task_type = "RLgames"
    print('Loading config: ', config_name)

    args.cfg_train = config_name
    cfg, cfg_train, logdir = load_cfg(args, use_rlg_config=True)
    sim_params = parse_sim_params(args, cfg, cfg_train)
    if args.fast_viz:
        sim_params.substeps = 1
        sim_params.physx.num_position_iterations = 4
        print("fast_viz: physics reduced to substeps=1, num_position_iterations=4")
    cfg_train["seed"] = args.seed
    cfg["env"]["numEnvs"] = args.num_envs
    cfg["env"]["test"] = args.play
    if args.disable_early_reset:
        cfg["env"]["disableEarlyReset"] = True
    # Recording-quality knob (opt-in): OBJDEX_REST_OFFSET=<meters> moves the
    # hand shapes' contact equilibrium outside the collision surface so
    # fingertips stop at the visual surface instead of ~1 cm inside it.
    # Measured on notebook 08_03 (2026-08-24): checkpoints trained on stock
    # physics DEPEND on that soft-contact sink to grip the 3 mm cover — with
    # >=2 mm offset (or 16 solver iterations) play fails at step ~42. Only
    # useful for finetuning toward penetration-free contact and then playing
    # with the same value; hence default off.
    cfg["env"]["play_rest_offset"] = float(os.environ.get("OBJDEX_REST_OFFSET", "0"))
    if args.object:
        cfg["env"]["used_training_objects"] = [args.object]
    if args.hand:
        cfg["env"]["used_hand_type"] = args.hand
        
    if args.enable_camera:
        cfg["env"]["enableCameraSensors"] = True

    if args.traj_index:
        cfg["env"]["traj_index"] = args.traj_index

    if args.object_scale != 1.0:
        cfg["env"]["object_scale"] = args.object_scale

    if args.wrist_pred_path:
        cfg["env"]["wrist_pred_path"] = args.wrist_pred_path

    if getattr(args, "fix_object_base", False):
        cfg["env"]["fix_object_base"] = True

    if getattr(args, "hide_right_hand", False):
        cfg["env"]["hide_right_hand"] = True

    if args.hand_base_setback is not None:
        cfg["env"]["hand_base_setback"] = args.hand_base_setback

    if args.hand_base_spread is not None:
        cfg["env"]["hand_base_spread"] = args.hand_base_spread

    if args.no_contact_target:
        cfg["env"]["use_contact_target"] = False

    if args.use_fingertip_reward:
        cfg["env"]["use_fingertip_reward"] = args.use_fingertip_reward
        
    if args.use_hierarchy:
        cfg["env"]["use_hierarchy"] = args.use_hierarchy

    if args.print_reset_metrics:
        cfg["env"]["print_reset_metrics"] = True

    cfg["record_video"] = False
            
    set_seed(cfg_train.get("seed", -1), cfg_train.get("torch_deterministic", False))

    cfg["experiment_name"] = args.task
    if cfg["env"]["used_training_objects"]:
        for i in cfg["env"]["used_training_objects"]:
            cfg["experiment_name"] += "_{}".format(i)
            cfg["experiment_name"] += "_{}".format(args.hand)
            cfg["experiment_name"] += "_{}".format(args.traj_index)
            if args.object_scale != 1.0:
                cfg["experiment_name"] += "_x{:03d}".format(round(args.object_scale * 100))
            if args.use_fingertip_reward:
                cfg["experiment_name"] += "_use_fingertip_reward"
            if args.use_hierarchy:
                cfg["experiment_name"] += "_use_hierarchy"
            if args.no_contact_target:
                cfg["experiment_name"] += "_nocontact"
                
    agent_index = None
    task, env = parse_task(args, cfg, cfg_train, sim_params, agent_index)

    # override
    with open(config_name, 'r') as stream:
        rlgames_cfg = yaml.safe_load(stream)
        rlgames_cfg['params']['config']['name'] = cfg["experiment_name"]
        rlgames_cfg['params']['config']['num_actors'] = env.num_environments
        rlgames_cfg['params']['seed'] = cfg_train["seed"]
        rlgames_cfg['params']['config']['env_config']['seed'] = cfg_train["seed"]
        rlgames_cfg['params']['config']['vec_env'] = env
        rlgames_cfg['params']['config']['env_info'] = env.get_env_info()
        rlgames_cfg['params']['config']['device'] = args.rl_device
    
    
    vargs = vars(args)
    algo_observer = IsaacAlgoObserver()

    runner = Runner(algo_observer)

    runner.load(rlgames_cfg)
    runner.reset()
    
    runner.run(vargs)
