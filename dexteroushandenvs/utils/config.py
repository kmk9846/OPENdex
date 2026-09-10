# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import os
import sys
import yaml

from isaacgym import gymapi
from isaacgym import gymutil

import numpy as np
import random
import torch
import argparse

def set_np_formatting():
    np.set_printoptions(
        edgeitems=30,
        infstr='inf',
        linewidth=4000,
        nanstr='nan',
        precision=2,
        suppress=False,
        threshold=10000,
        formatter=None,
    )


def warn_task_name():
    raise Exception("Unrecognized task!")


def warn_algorithm_name():
    raise Exception(
        "Unrecognized algorithm!\nAlgorithm should be one of: [ppo, happo, hatrpo, mappo]"
    )


def set_seed(seed, torch_deterministic=False):
    if seed == -1 and torch_deterministic:
        seed = 42
    elif seed == -1:
        seed = np.random.randint(0, 10000)
    print("Setting seed: {}".format(seed))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if torch_deterministic:
        # refer to https://docs.nvidia.com/cuda/cublas/index.html#cublasApi_reproducibility
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_deterministic(True)
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    return seed


def retrieve_cfg(args, use_rlg_config=False):
    # TODO: add config files of sac, td3
    # 这里的设计有点不合理 可以修正
    if args.task == "DexterousHandArctic":
        return (
            os.path.join(args.logdir, "dexterous_hand_arctic/{}/{}".format(args.algo, args.algo)),
            "cfg/{}/config.yaml".format(args.algo),
            "cfg/dexterous_hand_arctic.yaml",
        )

    else:
        warn_task_name()


def load_cfg(args, use_rlg_config=False):
    with open(os.path.join(os.getcwd(), args.cfg_train), 'r') as f:
        cfg_train = yaml.load(f, Loader=yaml.SafeLoader)

    with open(os.path.join(os.getcwd(), args.cfg_env), 'r') as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)

    # Override number of environments if passed on the command line
    if args.num_envs > 0:
        cfg["env"]["numEnvs"] = args.num_envs

    if args.episode_length > 0:
        cfg["env"]["episodeLength"] = args.episode_length

    cfg["name"] = args.task
    cfg["headless"] = args.headless

    # Set physics domain randomization
    if "task" in cfg:
        if "randomize" not in cfg["task"]:
            cfg["task"]["randomize"] = args.randomize
        else:
            cfg["task"]["randomize"] = args.randomize or cfg["task"]["randomize"]
    else:
        cfg["task"] = {"randomize": False}

    logdir = args.logdir
    if use_rlg_config:
        # Set deterministic mode
        if args.torch_deterministic:
            cfg_train["params"]["torch_deterministic"] = True

        exp_name = cfg_train["params"]["config"]['name']

        if args.experiment != 'Base':
            if args.metadata:
                exp_name = "{}_{}_{}_{}".format(
                    args.experiment,
                    args.task_type,
                    args.device,
                    str(args.physics_engine).split("_")[-1],
                )

                if cfg["task"]["randomize"]:
                    exp_name += "_DR"
            else:
                exp_name = args.experiment

        # Override config name
        cfg_train["params"]["config"]['name'] = exp_name

        if args.resume > 0:
            cfg_train["params"]["load_checkpoint"] = True

        if args.checkpoint != "Base":
            cfg_train["params"]["load_path"] = args.checkpoint

        # Set maximum number of training iterations (epochs)
        if args.max_iterations > 0:
            cfg_train["params"]["config"]['max_epochs'] = args.max_iterations

        cfg_train["params"]["config"]["num_actors"] = cfg["env"]["numEnvs"]

        seed = cfg_train["params"].get("seed", -1)
        if args.seed is not None:
            seed = args.seed
        cfg["seed"] = seed
        cfg_train["params"]["seed"] = seed

        cfg["args"] = args
    else:
        # Set deterministic mode
        if args.torch_deterministic:
            cfg_train["torch_deterministic"] = True

        # Override seed if passed on the command line
        if args.seed is not None:
            cfg_train["seed"] = args.seed

        log_id = args.logdir
        if args.experiment != 'Base':
            if args.metadata:
                log_id = args.logdir + "_{}_{}_{}_{}".format(
                    args.experiment,
                    args.task_type,
                    args.device,
                    str(args.physics_engine).split("_")[-1],
                )
                if cfg["task"]["randomize"]:
                    log_id += "_DR"
            else:
                log_id = args.logdir + "_{}".format(args.experiment)

        logdir = os.path.realpath(log_id)
        # os.makedirs(logdir, exist_ok=True)

    return cfg, cfg_train, logdir


def parse_sim_params(args, cfg, cfg_train):
    # initialize sim
    sim_params = gymapi.SimParams()
    sim_params.dt = 1.0 / 60.0
    sim_params.num_client_threads = args.slices

    if args.physics_engine == gymapi.SIM_FLEX:
        if args.device != "cpu":
            print("WARNING: Using Flex with GPU instead of PHYSX!")
        sim_params.flex.shape_collision_margin = 0.01
        sim_params.flex.num_outer_iterations = 4
        sim_params.flex.num_inner_iterations = 10
    elif args.physics_engine == gymapi.SIM_PHYSX:
        sim_params.physx.solver_type = 1
        sim_params.physx.num_position_iterations = 4
        sim_params.physx.num_velocity_iterations = 0
        sim_params.physx.num_threads = 4
        sim_params.physx.use_gpu = args.use_gpu
        sim_params.physx.num_subscenes = args.subscenes
        sim_params.physx.max_gpu_contact_pairs = 8 * 1024 * 1024

    sim_params.use_gpu_pipeline = args.use_gpu_pipeline
    sim_params.physx.use_gpu = args.use_gpu

    # if sim options are provided in cfg, parse them and update/override above:
    if "sim" in cfg:
        gymutil.parse_sim_config(cfg["sim"], sim_params)

    # own_microwave's VHACD hulls x 2048 envs overflow the 8M contact-pair
    # default the moment many envs make contact at once ("Contact buffer
    # overflow detected, ... at least 8391914") and the overflow cascades into
    # GPU illegal memory access. 16M costs a few hundred MB of VRAM and gives
    # 2x headroom. ARCTIC objects keep the 8M default (matching the buffer the
    # existing checkpoints were trained with).
    # PaXini arms carry ~45% more collision shapes than Allegro (35 vs 24 per
    # arm), so hand-vs-hull contact pairs scale past even the 16M buffer on
    # many-hull ARCTIC objects: microwave's uncapped VHACD is 21 hulls, and
    # 2048-env paxini runs on it died with GPU illegal-memory-access hours in
    # (ep 2000-3000, 2026-08-23/24), exactly when the policy starts making
    # sustained contact. Give paxini 32M (~+600MB VRAM); buffer capacity does
    # not change physics, so checkpoints stay compatible.
    # XHand matches paxini's 35 shapes/arm and its convex-hull fingers are
    # chunkier still; 8M overflowed the same way (microwave xhand died with
    # GPU illegal-memory-access at sustained contact, coverage ~0.6,
    # 2026-08-30), so both hands get 32M.
    # Contact pairs scale with env count: the 32M headroom is only needed for
    # the 2048-env training bursts. Small-env play/replay keeps the 8M default
    # so a viewer/play process still fits NEXT TO a running training (the old
    # workflow; 32M everywhere broke it, 2026-08-31).
    if (
        args.physics_engine == gymapi.SIM_PHYSX
        and getattr(args, "hand", None) in ("paxini", "xhand")
        and getattr(args, "num_envs", 0) >= 512
    ):
        sim_params.physx.max_gpu_contact_pairs = 32 * 1024 * 1024
    elif args.physics_engine == gymapi.SIM_PHYSX and (
        getattr(args, "object", None) == "own_microwave"
    ):
        sim_params.physx.max_gpu_contact_pairs = 16 * 1024 * 1024

    # --stiff_contact: PhysGraph-style solver (theirs: 20 iters, offset 0.002;
    # see /home/david/PhysGraph physgraph_envs/lib/envs/core/sim_config.py).
    # 16 iterations measured on notebook 08_03 paxini: max probe depth drops
    # from +1.2 cm (pierces the 3 mm cover visually) to -0.25 cm (no
    # penetration). Applied after the cfg["sim"] yaml merge so it wins over
    # the yaml's 8 iterations / 0.02 offset.
    if args.physics_engine == gymapi.SIM_PHYSX and (
        getattr(args, "stiff_contact", False)
        or getattr(args, "stiff_contact_20", False)
    ):
        # --stiff_contact_20: 20 iterations (PhysGraph main config) — 16 still
        # leaves ~1.2 cm residual thumb penetration in pinch grips (the thumb
        # opposes all other fingers' force between the notebook's two hulls).
        sim_params.physx.num_position_iterations = (
            20 if getattr(args, "stiff_contact_20", False) else 16
        )
        sim_params.physx.contact_offset = 0.005
        # The yaml's 10000 m/s depenetration cap is effectively unlimited:
        # with the tighter contact offset, an occasional deep interpenetration
        # gets resolved by ejecting the body at absurd speed, and with
        # --disable_early_reset the diverged episode then racks up reward
        # ~-1e8 (observed notebook finetune 2026-08-24), destroying the
        # critic. 5 m/s bounds the ejection without affecting normal contact.
        sim_params.physx.max_depenetration_velocity = 5.0

    # Override num_threads if passed on the command line
    if args.physics_engine == gymapi.SIM_PHYSX and args.num_threads > 0:
        sim_params.physx.num_threads = args.num_threads

    return sim_params

def parse_arguments(description="Isaac Gym Example", headless=False, no_graphics=False, custom_parameters=[]):
    parser = argparse.ArgumentParser(description=description)
    if headless:
        parser.add_argument('--headless', action='store_true', help='Run headless without creating a viewer window')
    if no_graphics:
        parser.add_argument('--nographics', action='store_true',
                            help='Disable graphics context creation, no viewer window is created, and no headless rendering is available')
    parser.add_argument('--sim_device', type=str, default="cuda:0", help='Physics Device in PyTorch-like syntax')
    parser.add_argument('--pipeline', type=str, default="gpu", help='Tensor API pipeline (cpu/gpu)')
    parser.add_argument('--graphics_device_id', type=int, default=0, help='Graphics Device ID')

    physics_group = parser.add_mutually_exclusive_group()
    physics_group.add_argument('--flex', action='store_true', help='Use FleX for physics')
    physics_group.add_argument('--physx', action='store_true', help='Use PhysX for physics')

    parser.add_argument('--num_threads', type=int, default=0, help='Number of cores used by PhysX')
    parser.add_argument('--subscenes', type=int, default=0, help='Number of PhysX subscenes to simulate in parallel')
    parser.add_argument('--slices', type=int, help='Number of client threads that process env slices')

    for argument in custom_parameters:
        if ("name" in argument) and ("type" in argument or "action" in argument):
            help_str = ""
            if "help" in argument:
                help_str = argument["help"]

            if "type" in argument:
                if "default" in argument:
                    parser.add_argument(argument["name"], type=argument["type"], default=argument["default"], help=help_str)
                else:
                    parser.add_argument(argument["name"], type=argument["type"], help=help_str)
            elif "action" in argument:
                parser.add_argument(argument["name"], action=argument["action"], help=help_str)

        else:
            print()
            print("ERROR: command line argument name, type/action must be defined, argument not added to parser")
            print("supported keys: name, type, default, action, help")
            print()

    args = parser.parse_args()

    args.sim_device_type, args.compute_device_id = gymutil.parse_device_str(args.sim_device)
    pipeline = args.pipeline.lower()

    assert (pipeline == 'cpu' or pipeline in ('gpu', 'cuda')), f"Invalid pipeline '{args.pipeline}'. Should be either cpu or gpu."
    args.use_gpu_pipeline = (pipeline in ('gpu', 'cuda'))

    if args.sim_device_type != 'cuda' and args.flex:
        print("Can't use Flex with CPU. Changing sim device to 'cuda:0'")
        args.sim_device = 'cuda:0'
        args.sim_device_type, args.compute_device_id = gymutil.parse_device_str(args.sim_device)

    if (args.sim_device_type != 'cuda' and pipeline == 'gpu'):
        print("Can't use GPU pipeline with CPU Physics. Changing pipeline to 'CPU'.")
        args.pipeline = 'CPU'
        args.use_gpu_pipeline = False

    # Default to PhysX
    args.physics_engine = gymapi.SIM_PHYSX
    args.use_gpu = (args.sim_device_type == 'cuda')

    if args.flex:
        args.physics_engine = gymapi.SIM_FLEX

    # Using --nographics implies --headless
    if no_graphics and args.nographics:
        args.headless = True

    if args.slices is None:
        args.slices = args.subscenes

    return args



def get_args(benchmark=False, use_rlg_config=False):
    custom_parameters = [
        {
            "name": "--test",
            "action": "store_true",
            "default": False,
            "help": "Run trained policy, no training",
        },
        {
            "name": "--play",
            "action": "store_true",
            "default": False,
            "help": "Run trained policy, the same as test, can be used only by rl_games RL library",
        },
        {
            "name": "--resume",
            "type": int,
            "default": 0,
            "help": "Resume training or start testing from a checkpoint",
        },
        {
            "name": "--checkpoint",
            "type": str,
            "default": "Base",
            "help": "Path to the saved weights, only for rl_games RL library",
        },
        {
            "name": "--headless",
            "action": "store_true",
            "default": False,
            "help": "Force display off at all times",
        },
        {
            "name": "--fast_viz",
            "action": "store_true",
            "default": False,
            "help": "Cheaper physics (substeps=1, 4 solver iterations) for smoother viewer playback; dynamics differ slightly from training, so do not use for eval numbers",
        },
        {
            "name": "--stiff_contact",
            "action": "store_true",
            "default": False,
            "help": "PhysGraph-style stiff contact (position iterations 8->16, "
                    "contact_offset 0.02->0.005): fingertips stop at the surface "
                    "instead of sinking ~1 cm in, so thin parts (notebook cover) "
                    "no longer look pierced. Stock-physics checkpoints fail under "
                    "this (their grip depends on the sink) - finetune with the "
                    "flag, then play/eval with the same flag",
        },
        {
            "name": "--stiff_contact_20",
            "action": "store_true",
            "default": False,
            "help": "Like --stiff_contact but with 20 position iterations "
                    "(PhysGraph main config level) instead of 16; contact_offset "
                    "0.005 and the 5 m/s depenetration cap stay. Added because "
                    "16 iterations still leaves ~1.2 cm residual thumb "
                    "penetration in pinch grips (notebook). Checkpoints "
                    "trained with this flag must be played/evaluated with it",
        },
        {
            "name": "--disable_early_reset",
            "action": "store_true",
            "default": False,
            "help": "Train with failure resets off (episodes always run the "
                    "full trajectory). Use when a physics change makes every "
                    "episode die at the same early step - the cliff starves "
                    "exploration, and the dense tracking reward past the cliff "
                    "is the only learning signal (stiff-contact notebook "
                    "finetune, 2026-08-24: all episodes reset at step 42)",
        },
        {
            "name": "--horovod",
            "action": "store_true",
            "default": False,
            "help": "Use horovod for multi-gpu training, have effect only with rl_games RL library",
        },
        {
            "name": "--task",
            "type": str,
            "default": "ShadowHandOver",
            "help": "Can be BallBalance, Cartpole, CartpoleYUp, Ant, Humanoid, Anymal, FrankaCabinet, Quadcopter, ShadowHand, Ingenuity",
        },
        {"name": "--task_type", "type": str, "default": "Python", "help": "Choose Python or C++"},
        {
            "name": "--rl_device",
            "type": str,
            "default": "cuda:0",
            "help": "Choose CPU or GPU device for inferencing policy network",
        },
        {"name": "--logdir", "type": str, "default": "logs/"},
        {
            "name": "--experiment",
            "type": str,
            "default": "Base",
            "help": "Experiment name. If used with --metadata flag an additional information about physics engine, sim device, pipeline and domain randomization will be added to the name",
        },
        {
            "name": "--metadata",
            "action": "store_true",
            "default": False,
            "help": "Requires --experiment flag, adds physics engine, sim device, pipeline info and if domain randomization is used to the experiment name provided by user",
        },
        {"name": "--cfg_train", "type": str, "default": "Base"},
        {"name": "--cfg_env", "type": str, "default": "Base"},
        {
            "name": "--num_envs",
            "type": int,
            "default": 0,
            "help": "Number of environments to create - override config file",
        },
        {
            "name": "--episode_length",
            "type": int,
            "default": 0,
            "help": "Episode length, by default is read from yaml config",
        },
        {"name": "--seed", "type": int, "help": "Random seed"},
        {
            "name": "--max_iterations",
            "type": int,
            "default": 0,
            "help": "Set a maximum number of training iterations",
        },
        {
            "name": "--steps_num",
            "type": int,
            "default": -1,
            "help": "Set number of simulation steps per 1 PPO iteration. Supported only by rl_games. If not -1 overrides the config settings.",
        },
        {
            "name": "--minibatch_size",
            "type": int,
            "default": -1,
            "help": "Set batch size for PPO optimization step. Supported only by rl_games. If not -1 overrides the config settings.",
        },
        {
            "name": "--randomize",
            "action": "store_true",
            "default": False,
            "help": "Apply physics domain randomization",
        },
        {
            "name": "--torch_deterministic",
            "action": "store_true",
            "default": False,
            "help": "Apply additional PyTorch settings for more deterministic behaviour",
        },
        {"name": "--algo", "type": str, "default": "maddpg", "help": "Choose an algorithm"},
        {"name": "--model_dir", "type": str, "default": "", "help": "Choose a model dir"},
        {
            "name": "--before_checkpoint",
            "type": str,
            "default": "",
            "help": "Only for policy sequencing",
        },
        {
            "name": "--after_checkpoint",
            "type": str,
            "default": "",
            "help": "Only for policy sequencing",
        },
        {"name": "--record_video", "type": bool, "default": False, "help": "Record video"},
        {
            "name": "--record_video_interval",
            "type": int,
            "default": 1,
            "help": "Interval (episodes) for recording videos",
        },
        {
            "name": "--record_video_path",
            "type": str,
            "default": "data/videos",
            "help": "Path for recording videos",
        },
        {
            "name": "--object",
            "type": str,
            "default": "",
            "help": "manipulated object type (only in ARCTIC)",
        },
        {
            "name": "--object_scale",
            "type": float,
            "default": 1.0,
            "help": "uniform size multiplier for the manipulated object (only in "
                    "ARCTIC). Loads arctic_assets/object_urdf/<object>_x<percent>.urdf "
                    "(e.g. 1.3 -> microwave_x130.urdf, written by "
                    "make_scaled_arctic_seq.py) and lowers/widens the support box to "
                    "keep the same resting relationship as the unscaled object. "
                    "1.0 keeps the stock URDF and support box",
        },
        {
            "name": "--hand",
            "type": str,
            "default": "shadow",
            "help": "dexterous hand type: shadow | allegro | paxini | xhand (only in ARCTIC)",
        },
        {
            "name": "--enable_camera",
            "action": "store_true",
            "default": False,
            "help": "dexterous hand type (only in ARCTIC)",
        },
        {
            "name": "--traj_index",
            "type": str,
            "default": "01_01",
            "help": "dexterous hand type (only in ARCTIC)",
        },
        {
            "name": "--hide_right_hand",
            "action": "store_true",
            "default": False,
            "help": "draw the RIGHT arm+hand with no visual meshes (physics and "
                    "observations unchanged) -- for left-hand-only rigs where "
                    "the parked right arm is just visual clutter (only in ARCTIC)",
        },
        {
            "name": "--fix_object_base",
            "action": "store_true",
            "default": False,
            "help": "anchor the manipulated object's base link to the world "
                    "(position AND rotation immovable, like furniture); the "
                    "hinge joint still articulates and collisions stay on. Use "
                    "for captured sequences whose object root pose is constant "
                    "(only in ARCTIC)",
        },
        {
            "name": "--wrist_pred_path",
            "type": str,
            "default": "",
            "help": "Pre-exported direct wrist trajectory for DexterousHandArctic",
        },
        {
            "name": "--hand_base_setback",
            "type": float,
            "default": None,
            "help": "Pull both xArm bases back (+y, meters) from the object "
                    "workspace; default 0.15 for shadow (longer forearm), 0 otherwise",
        },
        {
            "name": "--hand_base_spread",
            "type": float,
            "default": None,
            "help": "Widen the xArm bases laterally (meters per side, right -x / "
                    "left +x); default 0.05 for shadow, 0 otherwise",
        },
        {
            "name": "--no_contact_target",
            "action": "store_true",
            "default": False,
            "help": "ablation: ignore pred_contact (no contact obs channels, "
                    "no coverage/penalty reward)",
        },
        {
            "name": "--retarget_npz",
            "type": str,
            "default": "",
            "help": "regrind retarget trajectory (dir or file, or 'auto') whose "
                    "wrists replace the ARCTIC wrist targets",
        },
        {
            "name": "--use_fingertip_reward",
            "action": "store_true",
            "default": False,
            "help": "dexterous hand type (only in ARCTIC)",
        },
        {
            "name": "--use_fingertip_ik",
            "action": "store_true",
            "default": False,
            "help": "dexterous hand type (only in ARCTIC)",
        },
        {
            "name": "--use_joint_space_ik",
            "action": "store_true",
            "default": False,
            "help": "dexterous hand type (only in ARCTIC)",
        },
        {
            "name": "--use_hierarchy",
            "action": "store_true",
            "default": False,
            "help": "dexterous hand type (only in ARCTIC)",
        },
        {
            "name": "--print_reset_metrics",
            "action": "store_true",
            "default": False,
            "help": "on every env reset, print tracked frames and episode-mean "
                    "object position/rotation/joint errors",
        },
    ]

    if benchmark:
        custom_parameters += [
            {
                "name": "--num_proc",
                "type": int,
                "default": 1,
                "help": "Number of child processes to launch",
            },
            {
                "name": "--random_actions",
                "action": "store_true",
                "help": "Run benchmark with random actions instead of inferencing",
            },
            {"name": "--bench_len", "type": int, "default": 10, "help": "Number of timing reports"},
            {
                "name": "--bench_file",
                "action": "store",
                "help": "Filename to store benchmark results",
            },
        ]

    # parse arguments
    args = parse_arguments(description="RL Policy", custom_parameters=custom_parameters)

    # allignment with examples
    args.device_id = args.compute_device_id
    args.device = args.sim_device_type if args.use_gpu_pipeline else 'cpu'

    if args.test:
        args.play = args.test
        args.train = False
    elif args.play:
        args.train = False
    else:
        args.train = True

    logdir, cfg_train, cfg_env = retrieve_cfg(args, use_rlg_config)

    if use_rlg_config == False:
        if args.horovod:
            print(
                "Distributed multi-gpu training with Horovod is not supported by rl-pytorch. Use rl_games for distributed training."
            )
        if args.steps_num != -1:
            print(
                "Setting number of simulation steps per iteration from command line is not supported by rl-pytorch."
            )
        if args.minibatch_size != -1:
            print("Setting minibatch size from command line is not supported by rl-pytorch.")
        if args.checkpoint != "Base":
            raise ValueError(
                "--checkpoint is not supported by rl-pytorch. Please use --resume <iteration number>"
            )

    # use custom parameters if provided by user
    if args.logdir == "logs/":
        args.logdir = logdir

    if args.cfg_train == "Base":
        args.cfg_train = cfg_train

    if args.cfg_env == "Base":
        args.cfg_env = cfg_env
        
    return args
