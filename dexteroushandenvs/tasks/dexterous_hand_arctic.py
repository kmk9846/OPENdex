# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from matplotlib.pyplot import axis
import numpy as np
import math
import os
import random
import torch
import torch.nn.functional as F

from utils.torch_jit_utils import *

from tasks.hand_base.base_task import BaseTask
from isaacgym import gymtorch
from isaacgym import gymapi


def strip_urdf_visuals(asset_root, relative_path):
    """Write a visually-invisible copy of a URDF next to the original.

    Each link's <visual> elements are replaced with a single sub-pixel sphere
    (Isaac Gym renders the COLLISION geometry when a link has no visual at
    all, so simply deleting them does not hide the actor). Collision, inertial
    and joint definitions are untouched, so the asset's physics and
    body/shape/DOF counts are identical to the original. Returns the copy's
    asset-root-relative path.
    """
    import xml.etree.ElementTree as ET

    source = os.path.join(asset_root, relative_path)
    target_relative = relative_path[: -len(".urdf")] + "_novis.urdf"
    target = os.path.join(asset_root, target_relative)
    tree = ET.parse(source)
    for link in tree.getroot().iter("link"):
        replace = bool(link.findall("visual"))
        for visual in link.findall("visual"):
            link.remove(visual)
        if replace:
            visual = ET.SubElement(link, "visual")
            geometry = ET.SubElement(visual, "geometry")
            ET.SubElement(geometry, "sphere", {"radius": "0.0001"})
    tree.write(target)
    return target_relative


class DexterousHandArctic(BaseTask):
    def __init__(
        self,
        cfg,
        sim_params,
        physics_engine,
        device_type,
        device_id,
        headless,
        agent_index=[[[0, 1, 2, 3, 4, 5]], [[0, 1, 2, 3, 4, 5]]],
        is_multi_agent=False,
    ):
        self.cfg = cfg
        self.sim_params = sim_params
        self.physics_engine = physics_engine
        self.agent_index = agent_index

        self.is_multi_agent = is_multi_agent

        self.randomize = self.cfg["task"]["randomize"]
        self.randomization_params = self.cfg["task"]["randomization_params"]
        self.aggregate_mode = self.cfg["env"]["aggregateMode"]

        self.dist_reward_scale = self.cfg["env"]["distRewardScale"]
        self.rot_reward_scale = self.cfg["env"]["rotRewardScale"]
        self.action_penalty_scale = self.cfg["env"]["actionPenaltyScale"]
        self.success_tolerance = self.cfg["env"]["successTolerance"]
        self.reach_goal_bonus = self.cfg["env"]["reachGoalBonus"]
        self.fall_dist = self.cfg["env"]["fallDistance"]
        self.fall_penalty = self.cfg["env"]["fallPenalty"]
        self.rot_eps = self.cfg["env"]["rotEps"]

        self.vel_obs_scale = 0.2  # scale factor of velocity based observations
        self.force_torque_obs_scale = 10.0  # scale factor of velocity based observations

        self.reset_position_noise = self.cfg["env"]["resetPositionNoise"]
        self.reset_rotation_noise = self.cfg["env"]["resetRotationNoise"]
        self.reset_dof_pos_noise = self.cfg["env"]["resetDofPosRandomInterval"]
        self.reset_dof_vel_noise = self.cfg["env"]["resetDofVelRandomInterval"]

        self.dexterous_hand_dof_speed_scale = self.cfg["env"]["dofSpeedScale"]
        self.use_relative_control = self.cfg["env"]["useRelativeControl"]
        self.act_moving_average = self.cfg["env"]["actionsMovingAverage"]
        # Reward-only smoothness term for the 3D wrist-rotation residual
        # actions (both hands): penalizes their step-to-step change. Leaves
        # dynamics, action mapping, and observations untouched. Gated on
        # training progress: activates only after the mean episode return
        # exceeds wristRotPenaltyRewardGate (i.e. after grasp takeoff), then
        # ramps to the final coefficient. With wristRotPenaltyEnable False the
        # reward path is byte-identical to the original environment.
        self.wrist_rot_penalty_enable = bool(
            self.cfg["env"].get("wristRotPenaltyEnable", False)
        )
        self.wrist_rot_rate_coef = float(
            self.cfg["env"].get("wristRotRatePenalty", 0.0)
        )
        self.wrist_pos_rate_coef = float(
            self.cfg["env"].get("wristPosRatePenalty", 0.0)
        )
        self.wrist_rot_reward_gate = float(
            self.cfg["env"].get("wristRotPenaltyRewardGate", 200.0)
        )
        self.wrist_rot_ramp_steps = int(
            self.cfg["env"].get("wristRotPenaltyRampSteps", 8000)
        )

        self.debug_viz = self.cfg["env"]["enableDebugVis"]

        self.max_episode_length = self.cfg["env"]["episodeLength"]
        self.reset_time = self.cfg["env"].get("resetTime", -1.0)
        self.print_success_stat = self.cfg["env"]["printNumSuccesses"]
        self.max_consecutive_successes = self.cfg["env"]["maxConsecutiveSuccesses"]
        self.av_factor = self.cfg["env"].get("averFactor", 0.01)
        print("Averaging factor: ", self.av_factor)

        self.arctic_raw_data_path = self.cfg["env"]["arctic_raw_data_path"]
        self.arctic_processed_path = self.cfg["env"]["arctic_processed_path"]
        self.wrist_pred_path = self.cfg["env"].get("wrist_pred_path", "")
        # Contact-target mode: active when the wrist prediction also carries a
        # predicted contact map (train_wrist_retarget.py pred_*.npz). Adds a
        # hand-centered BPS of the predicted contact region to the policy
        # observation and a coverage/penalty reward term.
        # use_contact_target=False in cfg (--no_contact_target) forces the
        # ablation path even when the npz carries pred_contact.
        self.use_contact_target = False
        if self.wrist_pred_path and bool(self.cfg["env"].get("use_contact_target", True)):
            probe_path = os.path.abspath(os.path.expanduser(self.wrist_pred_path))
            if os.path.isfile(probe_path):
                with np.load(probe_path, allow_pickle=False) as probe:
                    self.use_contact_target = "pred_contact" in probe.files
        self.contact_bps_channels = 32  # per hand
        self.contact_target_cap = 64  # max predicted-contact points kept per hand
        self.contact_target_threshold = float(
            self.cfg["env"].get("contact_target_threshold", 0.02)
        )
        self.contact_bps_clip = float(self.cfg["env"].get("contact_bps_clip", 0.3))
        self.contact_cov_sigma = float(self.cfg["env"].get("contact_cov_sigma", 0.03))
        self.contact_pen_distance = float(
            self.cfg["env"].get("contact_pen_distance", 0.10)
        )
        self.contact_cov_scale = float(self.cfg["env"].get("contact_cov_scale", 0.5))
        self.contact_pen_scale = float(self.cfg["env"].get("contact_pen_scale", 0.1))

        # Object-tracking reward shaping (see cfg/dexterous_hand_arctic.yaml).
        self.obj_pos_reward_coef = float(self.cfg["env"].get("obj_pos_reward_coef", 20.0))
        self.obj_rot_reward_coef = float(self.cfg["env"].get("obj_rot_reward_coef", 2.0))
        self.obj_joint_reward_coef = float(
            self.cfg["env"].get("obj_joint_reward_coef", 2.0)
        )
        self.obj_pos_deadzone = float(self.cfg["env"].get("obj_pos_deadzone", 0.05))
        self.obj_rot_deadzone = float(self.cfg["env"].get("obj_rot_deadzone", 0.1))
        self.energy_penalty_scale = float(
            self.cfg["env"].get("energy_penalty_scale", 1.0e-6)
        )

        # Tracking-deviation reset thresholds (object pose vs. reference traj).
        # The joint threshold (object_joint_reset) has per-object defaults and
        # is resolved later, once the training object is known.
        self.object_pos_reset = float(self.cfg["env"].get("object_pos_reset", 0.05))
        self.object_rot_reset = float(self.cfg["env"].get("object_rot_reset", 0.5))

        control_freq_inv = self.cfg["env"].get("controlFrequencyInv", 1)
        if self.reset_time > 0.0:
            self.max_episode_length = int(
                round(self.reset_time / (control_freq_inv * self.sim_params.dt))
            )
            print("Reset time: ", self.reset_time)
            print("New episode length: ", self.max_episode_length)

        self.asset_files_dict = {
            "box": "arctic_assets/object_urdf/box.urdf",
            "scissors": "arctic_assets/object_urdf/scissors.urdf",
            "microwave": "arctic_assets/object_urdf/microwave.urdf",
            "laptop": "arctic_assets/object_urdf/laptop.urdf",
            "capsulemachine": "arctic_assets/object_urdf/capsulemachine.urdf",
            "ketchup": "arctic_assets/object_urdf/ketchup.urdf",
            "mixer": "arctic_assets/object_urdf/mixer.urdf",
            "notebook": "arctic_assets/object_urdf/notebook.urdf",
            "phone": "arctic_assets/object_urdf/phone.urdf",
            "waffleiron": "arctic_assets/object_urdf/waffleiron.urdf",
            "espressomachine": "arctic_assets/object_urdf/espressomachine.urdf",
            "own_microwave": "arctic_assets/object_urdf/own_microwave.urdf",
        }

        self.used_training_objects = self.cfg["env"]["used_training_objects"]
        self.used_hand_type = self.cfg["env"]["used_hand_type"]
        # The Allegro, Shadow and PaXini assets all use the same fixed-base
        # xArm6 chain as their first six movable joints.
        self.is_xarm_hand = self.used_hand_type in ("allegro", "shadow", "paxini", "xhand")
        # PaXini DexH13 mirrors the Allegro layout (4 fingers x 4 DOF, 16 hand
        # DOFs, tips [ff, mf, rf, th]) so it shares every Allegro code path.
        self.is_allegro_like = self.used_hand_type in ("allegro", "paxini")
        self.traj_index = self.cfg["env"]["traj_index"]
        
        if self.used_training_objects[0] == "all":
            self.used_training_objects = ["box", "capsulemachine", "espressomachine", "ketchup", "laptop", "microwave", "mixer", "notebook", "phone", "scissors", "waffleiron"]

        # Object size study: --object_scale 1.3 swaps in the pre-generated
        # <object>_x130.urdf (make_scaled_arctic_seq.py). The tag is dot-free
        # because Isaac Gym guesses the asset format from the extension and
        # silently loads an empty asset from "microwave_x1.30.urdf".
        self.object_scale = float(self.cfg["env"].get("object_scale", 1.0))
        if self.object_scale != 1.0:
            tag = f"x{round(self.object_scale * 100):03d}"
            for name in self.used_training_objects:
                scaled = f"arctic_assets/object_urdf/{name}_{tag}.urdf"
                if not os.path.isfile(self._asset_abspath(scaled)):
                    raise FileNotFoundError(
                        f"--object_scale {self.object_scale} needs {scaled}; generate it "
                        f"with make_scaled_arctic_seq.py --object {name} "
                        f"--scale {self.object_scale}"
                    )
                self.asset_files_dict[name] = scaled
            print(f"object_scale {self.object_scale}: using {self.asset_files_dict[self.used_training_objects[0]]}")

        self.obs_type = self.cfg["env"]["observationType"]

        print("Obs type:", self.obs_type)

        self.num_point_cloud_feature_dim = 384
        self.one_frame_num_obs = 178
        # The full-state tail stores one contact bit per rigid body. The
        # xArm6+Shadow assets have five more bodies per hand than the legacy
        # UR10+Shadow assets (40 instead of 35), hence ten extra channels.
        # xArm6+PaXini has 42 bodies per arm (8 arm + 34 hand) -> 84 + 6 = 90
        # contact channels after the 495-channel head (Shadow: 80 + 6 = 86).
        # xArm6+XHand: 38 bodies per arm -> 76 + 6 = 82 contact channels.
        full_state_size = {"shadow": 581, "paxini": 585, "xhand": 577}.get(self.used_hand_type, 571)
        self.num_obs_dict = {
            "full_state": full_state_size,
        }
        if self.use_contact_target:
            # Per hand: 32 BPS distances + centroid-relative vector (3) + valid
            # flag (1) -> 72 extra observation channels appended after the
            # embodiment-specific full-state block.
            self.num_obs_dict["full_state"] += 2 * (self.contact_bps_channels + 4)

        if self.is_xarm_hand:
            self.contact_sensor_names = ["link1", "link2", "link3", "link4", "link5"]
        else:
            self.contact_sensor_names = ["wrist_2_link", "wrist_1_link", "shoulder_link", "upper_arm_link", "forearm_link"]

        self.up_axis = 'z'

        self.use_vel_obs = False
        self.fingertip_obs = True
        self.asymmetric_obs = self.cfg["env"]["asymmetric_observations"]

        num_states = 0
        if self.asymmetric_obs:
            num_states = self.num_obs_dict["full_state"]

        self.cfg["env"]["numObservations"] = self.num_obs_dict[self.obs_type]
        self.cfg["env"]["numStates"] = num_states
        if self.is_multi_agent:
            self.num_agents = 2
            self.cfg["env"]["numActions"] = 30

        else:
            self.num_agents = 1
            self.cfg["env"]["numActions"] = (
                36 if self.used_hand_type == "xhand"
                else 44 if self.is_allegro_like else 60
            )

        self.cfg["device_type"] = device_type
        self.cfg["device_id"] = device_id
        self.cfg["headless"] = headless

        self.enable_camera_sensors = self.cfg["env"]["enableCameraSensors"]
        self.camera_debug = self.cfg["env"].get("cameraDebug", False)
        self.point_cloud_debug = self.cfg["env"].get("pointCloudDebug", False)
        self.num_envs = cfg["env"]["numEnvs"]
        
        # ablation study
        self.use_fingertip_reward = self.cfg["env"]["use_fingertip_reward"]
        self.use_hierarchy = self.cfg["env"]["use_hierarchy"]
        self.use_p_c_impro_loop = self.cfg["env"]["use_p_c_impro_loop"]
        self.test_wrist_tracking = bool(self.cfg["env"].get("test_wrist_tracking", False))
        self.disable_collisions = bool(self.cfg["env"].get("disable_collisions", False))
        # Debug/visualization: drop all failure resets (object deviation, arm
        # contact, fall) and keep only the end-of-trajectory reset.
        self.disable_early_reset = bool(
            self.cfg["env"].get("disableEarlyReset", False)
        )
        # Print per-step reset reasons to the terminal; on by default in play/
        # test mode, silent during training unless explicitly enabled.
        self.print_reset_reason = bool(
            self.cfg["env"].get("print_reset_reason", self.cfg["env"].get("test", False))
        )
        self.print_reset_metrics = bool(self.cfg["env"].get("print_reset_metrics", False))
        self.show_mano_skeleton = bool(self.cfg["env"].get("show_mano_skeleton", False))
        self.replay_object_motion = bool(
            self.cfg["env"].get("replay_object_motion", False)
        )
        # The ARCTIC object URDFs ship a generic [0, 3.14] hinge limit and no
        # joint damping, and the object DOF is imported in DOF_MODE_NONE, so a
        # passive lid pushed past its balance point swings all the way to 180
        # deg -- an angle that never occurs in the demonstrations. Cap it at the
        # widest angle the reference sequence actually reaches. Keyed by object
        # name and looked up per env, so objects absent from this table keep
        # their URDF limit untouched.
        # laptop: 2.3281 rad (133.4 deg), the maximum of s09 laptop_use_02
        # (== laptop_09_02); all other laptop sequences stay within 2.36.
        self.object_dof_upper_limits = {"laptop": 2.3281}
        self.wrist_tracking_rotation_gain = float(
            self.cfg["env"].get("wrist_tracking_rotation_gain", 1.0)
        )
        self.right_wrist_tracking_rotation_gain = float(
            self.cfg["env"].get(
                "right_wrist_tracking_rotation_gain",
                self.wrist_tracking_rotation_gain,
            )
        )
        self.align_xarm_bases_to_wrist = bool(
            self.cfg["env"].get("align_xarm_bases_to_wrist", False)
        )
        self.xarm_bases_aligned = False
        self.wrist_tracking_start_step = int(
            self.cfg["env"].get("wrist_tracking_start_step", -1)
        )
        self.wrist_tracking_start_distance = float(
            self.cfg["env"].get("wrist_tracking_start_distance", 0.4)
        )
        self.wrist_tracking_approach_steps = max(
            0, int(self.cfg["env"].get("wrist_tracking_approach_steps", 0))
        )
        self.wrist_tracking_time_scale = max(
            1, int(self.cfg["env"].get("wrist_tracking_time_scale", 1))
        )
        # Global-z offset added to both captured wrist home poses. The arm IK
        # lifts each wrist_link by this amount while the xArm bases stay fixed.
        self.wrist_home_z_offset = float(
            self.cfg["env"].get("wrist_home_z_offset", 0.0)
        )

        super().__init__(cfg=self.cfg, enable_camera_sensors=self.enable_camera_sensors)

        if self.viewer != None:
            # Same default viewpoint as tasks/visualize_wrist_retarget.py
            # (captured on microwave 04_01). Override with absolute coords via
            # VIS_CAM_POS="x,y,z" / VIS_CAM_TARGET="x,y,z".
            cam_pos = [0.105, 0.756, 1.664]
            cam_target = [0.111, -0.021, 1.095]
            if os.environ.get("VIS_CAM_POS"):
                cam_pos = [float(v) for v in os.environ["VIS_CAM_POS"].split(",")]
            if os.environ.get("VIS_CAM_TARGET"):
                cam_target = [
                    float(v) for v in os.environ["VIS_CAM_TARGET"].split(",")
                ]

            self.gym.viewer_camera_look_at(
                self.viewer, None, gymapi.Vec3(*cam_pos), gymapi.Vec3(*cam_target)
            )

        # get gym GPU state tensors
        actor_root_state_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        rigid_body_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        contact_tensor = self.gym.acquire_net_contact_force_tensor(self.sim)
        self.jacobian_tensor = gymtorch.wrap_tensor(
            self.gym.acquire_jacobian_tensor(self.sim, "hand")
        )
        self.another_jacobian_tensor = gymtorch.wrap_tensor(
            self.gym.acquire_jacobian_tensor(self.sim, "another_hand")
        )
        
        dof_force_tensor = self.gym.acquire_dof_force_tensor(self.sim)
        self.dof_force_tensor = gymtorch.wrap_tensor(dof_force_tensor).view(self.num_envs, self.num_dexterous_hand_dofs*2 + 2)

        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_dof_force_tensor(self.sim)

        # create some wrapper tensors for different slices
        self.another_dexterous_hand_default_dof_pos = torch.zeros(
            self.num_dexterous_hand_dofs, dtype=torch.float, device=self.device
        )

        # A single, nonsingular table-mounted home configuration is shared by
        # every ARCTIC object/trajectory.  Wrist tracking blends from the wrist
        # transform produced by this pose, so task-specific seed IK is unnecessary.
        # Settled IK solution with both wrist_links raised 0.15 m in global z
        # from the previous table-mounted home (bases unchanged).
        allegro_left_arm_home = [
            -1.39752829, -0.54299778, -0.45110089, 1.75652516, 1.02259660,
            3.13998723,
        ]
        # allegro_left_arm_home = [-1.4571, -0.0763, -0.4008, 2.0003, 1.2551, 3.1416]
        allegro_right_arm_home = [
            -2.13867307, -1.12936008, -0.26366377, -1.35938716, 0.46008137,
            2.17681241,
        ]
        # allegro_right_arm_home = [-2.0247, -0.8700, -0.0715, -2.1296, 0.6553, 3.1416]
        if self.used_hand_type == "paxini":
            # PaXini-specific home: the LEFT arm's last joint (joint6, the
            # flange roll) is turned 180 deg relative to the Allegro home so
            # the DexH13 palm starts facing the other way; wrapped to
            # (-pi, pi] to stay well inside the +-2pi joint limit.
            allegro_left_arm_home = list(allegro_left_arm_home)
            allegro_left_arm_home[5] = math.remainder(
                allegro_left_arm_home[5] + math.pi, 2.0 * math.pi
            )

        if self.is_xarm_hand:
            self.another_dexterous_hand_default_dof_pos[:] = tensor_clamp(
                self.another_dexterous_hand_default_dof_pos,
                self.a_dexterous_hand_dof_lower_limits,
                self.a_dexterous_hand_dof_upper_limits,
            )
            self.another_dexterous_hand_default_dof_pos[:6] = to_torch(
                allegro_left_arm_home,
                dtype=torch.float,
                device=self.device,
            )
        else:
            self.another_dexterous_hand_default_dof_pos[:6] = to_torch(
                [3.4991441036750577, -1.310780687961321, -2.128748927522598, -2.84180679300243, -1.2157104341775433, 3.1342631916289605-3.1415],
                dtype=torch.float,
                device=self.device,
            )

        self.dexterous_hand_default_dof_pos = torch.zeros(
            self.num_dexterous_hand_dofs, dtype=torch.float, device=self.device
        )

        if self.is_xarm_hand:
            self.dexterous_hand_default_dof_pos[:] = tensor_clamp(
                self.dexterous_hand_default_dof_pos,
                self.dexterous_hand_dof_lower_limits,
                self.dexterous_hand_dof_upper_limits,
            )
            self.dexterous_hand_default_dof_pos[:6] = to_torch(
                allegro_right_arm_home,
                dtype=torch.float,
                device=self.device,
            )
        else:
            self.dexterous_hand_default_dof_pos[:6] = to_torch(
                [-0.4235312584306925, -1.8417856713793022, 2.1118022259904565, -0.26705746630618066, 1.1434836562123438, -3.150733285519455],
                dtype=torch.float,
                device=self.device,
            )

        self.object_default_dof_pos = to_torch(
            [self.obj_params[0, 0, 0]], dtype=torch.float, device=self.device
        )
        
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dexterous_hand_dof_state = self.dof_state.view(self.num_envs, -1, 2)[
            :, : self.num_dexterous_hand_dofs
        ]
        self.dexterous_hand_dof_pos = self.dexterous_hand_dof_state[..., 0]
        self.dexterous_hand_dof_vel = self.dexterous_hand_dof_state[..., 1]

        self.dexterous_hand_another_dof_state = self.dof_state.view(self.num_envs, -1, 2)[
            :, self.num_dexterous_hand_dofs : self.num_dexterous_hand_dofs * 2
        ]
        self.dexterous_hand_another_dof_pos = self.dexterous_hand_another_dof_state[..., 0]
        self.dexterous_hand_another_dof_vel = self.dexterous_hand_another_dof_state[..., 1]

        self.env_dof_state = self.dof_state.view(self.num_envs, -1, 2)

        self.object_dof_state = self.dof_state.view(self.num_envs, -1, 2)[
            :, self.num_dexterous_hand_dofs * 2 : self.num_dexterous_hand_dofs * 2 + 1
        ]
        self.object_dof_pos = self.object_dof_state[..., 0]
        self.object_dof_vel = self.object_dof_state[..., 1]

        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_tensor).view(self.num_envs, -1, 13)
        self.num_bodies = self.rigid_body_states.shape[1]

        self.root_state_tensor = gymtorch.wrap_tensor(actor_root_state_tensor).view(-1, 13)
        self.hand_positions = self.root_state_tensor[:, 0:3]
        self.hand_orientations = self.root_state_tensor[:, 3:7]
        self.hand_linvels = self.root_state_tensor[:, 7:10]
        self.hand_angvels = self.root_state_tensor[:, 10:13]
        self.saved_root_tensor = self.root_state_tensor.clone()

        self.contact_tensor = gymtorch.wrap_tensor(contact_tensor).view(self.num_envs, -1)

        self.num_dofs = self.gym.get_sim_dof_count(self.sim) // self.num_envs
        self.prev_targets = torch.zeros(
            (self.num_envs, self.num_dofs), dtype=torch.float, device=self.device
        )
        self.cur_targets = torch.zeros(
            (self.num_envs, self.num_dofs), dtype=torch.float, device=self.device
        )
        self.object_init_quat = torch.zeros(
            (self.num_envs, 4), dtype=torch.float, device=self.device
        )

        self.x_unit_tensor = to_torch([1, 0, 0], dtype=torch.float, device=self.device).repeat(
            (self.num_envs, 1)
        )
        self.y_unit_tensor = to_torch([0, 1, 0], dtype=torch.float, device=self.device).repeat(
            (self.num_envs, 1)
        )
        self.z_unit_tensor = to_torch([0, 0, 1], dtype=torch.float, device=self.device).repeat(
            (self.num_envs, 1)
        )

        self.reset_goal_buf = self.reset_buf.clone()
        self.successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.consecutive_successes = torch.zeros(1, dtype=torch.float, device=self.device)

        # per-episode accumulators for --print_reset_metrics
        self.episode_obj_pos_err_sum = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.episode_obj_rot_err_sum = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.episode_obj_joint_err_sum = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        self.av_factor = to_torch(self.av_factor, dtype=torch.float, device=self.device)
        self.object_pose_for_open_loop = torch.zeros_like(
            self.root_state_tensor[self.object_indices, 0:7]
        )

        self.total_successes = 0
        self.total_resets = 0

        self.object_seq_len = 20
        self.object_state_stack_frames = torch.zeros(
            (self.num_envs, self.object_seq_len * 3), dtype=torch.float, device=self.device
        )
        
        if self.is_xarm_hand:
            self.another_hand_base_rigid_body_index = self.gym.find_actor_rigid_body_index(
                self.envs[0], self.another_hand_actor_handles[0], self.hand_base_name, gymapi.DOMAIN_ENV
            )
            self.hand_base_rigid_body_index = self.gym.find_actor_rigid_body_index(
                self.envs[0], self.hand_actor_handles[0], self.hand_base_name, gymapi.DOMAIN_ENV
            )
        elif self.used_hand_type == "schunk":
            self.another_hand_base_rigid_body_index = self.gym.find_actor_rigid_body_index(
                self.envs[0], self.another_hand_indices[0], "left_hand_k", gymapi.DOMAIN_ENV
            )
            self.hand_base_rigid_body_index = self.gym.find_actor_rigid_body_index(
                self.envs[0], self.hand_indices[0], "right_hand_k", gymapi.DOMAIN_ENV
            )
        elif self.used_hand_type == "ability":
            self.another_hand_base_rigid_body_index = self.gym.find_actor_rigid_body_index(
                self.envs[0], self.another_hand_indices[0], "index_L1", gymapi.DOMAIN_ENV
            )
            self.hand_base_rigid_body_index = self.gym.find_actor_rigid_body_index(
                self.envs[0], self.hand_indices[0], "index_L1", gymapi.DOMAIN_ENV
            )
        print("hand_base_rigid_body_index: ", self.hand_base_rigid_body_index)
        print("another_hand_base_rigid_body_index: ", self.another_hand_base_rigid_body_index)
        if self.hand_base_rigid_body_index < 0 or self.another_hand_base_rigid_body_index < 0:
            raise RuntimeError("Could not resolve one or both hand base rigid bodies")
        if self.is_xarm_hand:
            # The tracked wrist body: "wrist" for Allegro/Shadow, "palm_link"
            # for PaXini (= hand_base_name in every case).
            self.right_allegro_wrist_index = self.gym.find_actor_rigid_body_index(
                self.envs[0],
                self.hand_actor_handles[0],
                self.hand_base_name,
                gymapi.DOMAIN_ENV,
            )
            self.left_allegro_wrist_index = self.gym.find_actor_rigid_body_index(
                self.envs[0],
                self.another_hand_actor_handles[0],
                self.hand_base_name,
                gymapi.DOMAIN_ENV,
            )
            if (
                self.right_allegro_wrist_index < 0
                or self.left_allegro_wrist_index < 0
            ):
                raise RuntimeError("Could not resolve xArm hand wrist rigid bodies")
        self.hand_base_jacobian_index = (
            self.hand_base_asset_index - 1
            if self.is_xarm_hand
            else self.hand_base_rigid_body_index - 1
        )
        self.right_hand_state_index = (
            self.hand_base_rigid_body_index if self.is_xarm_hand else 6
        )
        self.left_hand_state_index = (
            self.another_hand_base_rigid_body_index
            if self.is_xarm_hand
            else 6 + self.num_dexterous_hand_bodies
        )

        self.rb_forces = torch.zeros(
            (self.num_envs, self.num_bodies, 3), dtype=torch.float, device=self.device
        )
        object_rb_count = self.gym.get_asset_rigid_body_count(self.object_asset)
        self.object_rb_handles = 94
        self.perturb_direction = torch_rand_float(
            -1, 1, (self.num_envs, 6), device=self.device
        ).squeeze(-1)

        self.predict_pose = self.goal_init_state[:, 0:3].clone()

        self.apply_forces = torch.zeros(
            (self.num_envs, self.num_bodies, 3), device=self.device, dtype=torch.float
        )
        self.apply_torque = torch.zeros(
            (self.num_envs, self.num_bodies, 3), device=self.device, dtype=torch.float
        )

        self.r_pos_global_init = self.trans_r[:, 0].clone()
        self.r_rot_global_init = self.rot_r_quat[:, 0].clone()
        self.l_pos_global_init = self.trans_l[:, 0].clone()
        self.l_rot_global_init = self.rot_l_quat[:, 0].clone()
        self.obj_pos_global_init = self.obj_params[:, 0, 4:7]
        self.obj_rot_global_init = self.obj_rot_quat[:, 0, 0:4].clone()
        self.obj_joint_init = self.obj_params[:, 0, 0:1].clone()

        self.max_episode_length = self.trans_r.shape[1]
        self.init_step_buf = torch.zeros_like(self.progress_buf)
        self.end_step_buf = torch.zeros_like(self.progress_buf)

        self.last_actions = torch.zeros(
            (self.num_envs, self.num_actions), device=self.device, dtype=torch.float
        )
        # Wrist-rotation penalty gate state: per-env return accumulator and an
        # EMA of finished-episode returns; the penalty latches on once the EMA
        # crosses the configured gate.
        self.episode_return_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float
        )
        self.mean_episode_return = 0.0
        self.wrist_penalty_active = False
        self.wrist_penalty_gate_step = 0

        self.dexterous_right_hand_pos = self.rigid_body_states[:, self.right_hand_state_index, 0:3]
        self.dexterous_right_hand_rot = self.rigid_body_states[:, self.right_hand_state_index, 3:7]
        self.dexterous_left_hand_pos = self.rigid_body_states[:, self.left_hand_state_index, 0:3]
        self.dexterous_left_hand_rot = self.rigid_body_states[:, self.left_hand_state_index, 3:7]
        self.wrist_tracking_home_pose_captured = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.wrist_tracking_approach_buf = torch.zeros_like(self.progress_buf)
        self.right_wrist_home_pos = torch.zeros(
            (self.num_envs, 3), dtype=torch.float, device=self.device
        )
        self.right_wrist_home_rot = torch.zeros(
            (self.num_envs, 4), dtype=torch.float, device=self.device
        )
        self.left_wrist_home_pos = torch.zeros(
            (self.num_envs, 3), dtype=torch.float, device=self.device
        )
        self.left_wrist_home_rot = torch.zeros(
            (self.num_envs, 4), dtype=torch.float, device=self.device
        )

        self.train_teacher_policy = True
        self.apply_perturbation = False

        self.r2 = torch.tensor([[-0.999999,  0.0000e+00,  0.0000e+00],
         [ 0.0000e+00,  0.0,  0.999999],
         [ 0.0000e+00,  0.999999,  0.0]], device=self.device)
        self.sim_to_real_rotation_quaternion = torch.tensor([[0.0000, 0.0000, -0.7071, 0.7071]], device=self.device)
        self.sim_to_real_translation_matrix = torch.tensor([[0.0, -1.0, -0.0, -0.0],
                                            [1.0, 0.0, 0.0, 0.0],
                                            [0.0, -0.0, 1.0, 0],
                                            [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=self.device)
        self.sim_to_real_object_quaternion = torch.tensor([[-0.0000, -0.0000, -0.3825,  0.9240]], device=self.device)
        
        self.left_hand_fingertip_pos_list = torch.zeros((5, self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.right_hand_fingertip_pos_list = torch.zeros((5, self.num_envs, 3), device=self.device, dtype=torch.float32)

    def create_sim(self):
        self.dt = self.sim_params.dt
        self.up_axis_idx = self.set_sim_params_up_axis(self.sim_params, self.up_axis)

        self.sim = super().create_sim(
            self.device_id, self.graphics_device_id, self.physics_engine, self.sim_params
        )
        self.create_object_asset_dict(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../assets')
        )
        self._create_ground_plane()
        self._create_envs(self.num_envs, self.cfg["env"]['envSpacing'], int(np.sqrt(self.num_envs)))

    def _parse_raw_wrist_prediction(self, prediction, prediction_path):
        """Split raw (T, 18) pred_wrist into per-hand pos/quat plus object poses."""
        from scipy.spatial.transform import Rotation

        pred_wrist = np.asarray(prediction["pred_wrist"], dtype=np.float64)
        if pred_wrist.ndim != 2 or pred_wrist.shape[1] != 18:
            raise ValueError(
                f"pred_wrist must have shape (T, 18), got {pred_wrist.shape}"
            )
        if not np.isfinite(pred_wrist).all():
            raise ValueError("pred_wrist contains non-finite values")
        frame_count = pred_wrist.shape[0]

        def rot6d_columns_to_quat(value):
            first = value[:, 0:3]
            first = first / np.linalg.norm(first, axis=-1, keepdims=True)
            second = value[:, 3:6]
            second = second - np.sum(first * second, axis=-1, keepdims=True) * first
            second = second / np.linalg.norm(second, axis=-1, keepdims=True)
            third = np.cross(first, second)
            matrix = np.stack([first, second, third], axis=-1)
            return Rotation.from_matrix(matrix).as_quat().astype(np.float32)

        arrays = {}
        for side, offset in (("left", 0), ("right", 9)):
            arrays[f"{side}_pos"] = pred_wrist[:, offset : offset + 3].astype(
                np.float32
            )
            arrays[f"{side}_quat"] = rot6d_columns_to_quat(
                pred_wrist[:, offset + 3 : offset + 9]
            )
        # Allegro priors predict the "wrist" body pose directly; PaXini priors
        # predict the palm_link pose, which is exactly the tracked body
        # (hand_base_name), so neither needs a conversion here.
        if self.used_hand_type == "shadow":
            # Shadow priors predict the PALM pose (the retarget-GT/embodiment-
            # token frame), but the tracker follows the URDF "wrist" body one
            # WRJ1 joint below it (origin 0 0 0.034, no rpy). Convert assuming
            # WRJ1 = 0: wrist = palm shifted -3.4cm along the palm z axis, same
            # orientation. With a bent WRJ1 the realized palm departs from the
            # prediction by that joint's rotation — accepted prior slack.
            for side in ("left", "right"):
                rot = Rotation.from_quat(arrays[f"{side}_quat"].astype(np.float64))
                arrays[f"{side}_pos"] = (
                    arrays[f"{side}_pos"].astype(np.float64)
                    + rot.apply([0.0, 0.0, -0.034])
                ).astype(np.float32)

        # The raw file carries no object poses; recover the world frame from
        # the object trajectory the prediction was canonicalised with.
        # Retarget-supervised predictions (tasks/train_wrist_retarget.py) use
        # the ARCTIC object pose embedded in the matching retarget-GT export;
        # legacy curriculum predictions used the rollout condition instead.
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        object_name = self.used_training_objects[0]
        # export_retarget_wristcontact_gt.py derives the traj token from the
        # asset folder name (s_04_01 -> "_04_01"), so its exports carry a
        # double underscore: box__04_01_retarget_wristcontact_gt.npz. Accept
        # the plain single-underscore form too for hand-named files.
        # The object track is robot-independent (verified identical across the
        # allegro/shadow retargets), so either robot's GT recovers the frame;
        # the shadow dir covers shadow-only trajectories.
        gt_dirs = [os.path.join(repo, "results/retarget_gt", object_name)]
        if self.used_hand_type in ("shadow", "paxini", "xhand"):
            gt_dirs.insert(
                0, os.path.join(repo, f"results/retarget_gt_{self.used_hand_type}", object_name)
            )
        retarget_gt_candidates = [
            os.path.join(
                gt_dir,
                f"{object_name}_{sep}{self.traj_index}_retarget_wristcontact_gt.npz",
            )
            for gt_dir in gt_dirs
            for sep in ("_", "")
        ]
        legacy_condition_path = os.path.join(
            repo, "results/wrist_curriculum/data/condition.npz"
        )
        condition_path = next(
            (
                path
                for path in retarget_gt_candidates + [legacy_condition_path]
                if os.path.isfile(path)
            ),
            None,
        )
        if condition_path is None:
            raise FileNotFoundError(
                f"{prediction_path} is a raw canonical-frame prediction and "
                f"needs object poses, but none of "
                f"{retarget_gt_candidates + [legacy_condition_path]} exist"
            )
        print(f"Wrist prediction world frame from: {condition_path}")
        with np.load(condition_path, allow_pickle=False) as condition:
            if "obj_state" not in condition:
                raise KeyError(f"{condition_path} does not contain obj_state")
            obj_state = np.asarray(condition["obj_state"], dtype=np.float64)
        if obj_state.ndim != 2 or obj_state.shape[1] != 7:
            raise ValueError(
                f"obj_state must have shape (T, 7) [arti, rotvec3, trans3], "
                f"got {obj_state.shape}"
            )
        if obj_state.shape[0] != frame_count:
            raise ValueError(
                f"obj_state has {obj_state.shape[0]} frames, "
                f"prediction has {frame_count}"
            )
        object_quat = Rotation.from_rotvec(obj_state[:, 1:4]).as_quat()
        object_pose7 = np.concatenate(
            [obj_state[:, 4:7], object_quat], axis=1
        ).astype(np.float32)
        return arrays, object_pose7

    def _replace_wrist_trajectory(self, prediction_path):
        """Replace ARCTIC wrist targets with direct prediction poses."""
        if not self.is_xarm_hand:
            raise ValueError("--wrist_pred_path is supported only for xArm hand tasks")
        if len(self.seq_list) != 1:
            raise ValueError(
                "A single wrist prediction cannot be mapped safely to multiple "
                f"ARCTIC sequences (loaded {len(self.seq_list)})"
            )

        prediction_path = os.path.abspath(os.path.expanduser(prediction_path))
        if not os.path.isfile(prediction_path):
            raise FileNotFoundError(prediction_path)

        required = ("left_pos", "left_quat", "right_pos", "right_quat")
        contact_prediction = None
        with np.load(prediction_path, allow_pickle=False) as prediction:
            if self.use_contact_target:
                contact_prediction = np.asarray(
                    prediction["pred_contact"], dtype=np.float32
                )
            if "pred_wrist" in prediction:
                # Raw curriculum output (train_wrist_stage_curriculum.py):
                # (T, 18) = [left pos3 + rot6d, right pos3 + rot6d] in the
                # object-canonical frame with column-style (BimArt) rot6d.
                arrays, object_pose7 = self._parse_raw_wrist_prediction(
                    prediction, prediction_path
                )
            else:
                missing = [name for name in required if name not in prediction]
                if missing:
                    raise KeyError(
                        f"{prediction_path} is not a wrist prediction; missing "
                        f"pred_wrist and {missing}."
                    )
                coordinate_frame = (
                    str(prediction["coordinate_frame"].item())
                    if "coordinate_frame" in prediction
                    else ""
                )
                quaternion_order = (
                    str(prediction["quaternion_order"].item())
                    if "quaternion_order" in prediction
                    else ""
                )
                allowed_frames = ("isaac_world", "prediction_direct")
                if coordinate_frame not in allowed_frames or quaternion_order != "xyzw":
                    raise ValueError(
                        "Wrist prediction must declare coordinate_frame in "
                        f"{allowed_frames} and quaternion_order='xyzw'"
                    )
                arrays = {
                    name: np.asarray(prediction[name], dtype=np.float32).copy()
                    for name in required
                }
                object_pose7 = None
                if coordinate_frame == "prediction_direct":
                    # Object-canonical poses need the per-frame object pose to
                    # be mapped back into the simulator world frame.
                    if "object_pose7" not in prediction:
                        raise KeyError(
                            f"{prediction_path} declares coordinate_frame="
                            "'prediction_direct' but carries no object_pose7 array; "
                            "re-run tasks/export_wrist_curriculum_world.py to embed it"
                        )
                    object_pose7 = np.asarray(
                        prediction["object_pose7"], dtype=np.float32
                    ).copy()

        frame_count = arrays["left_pos"].shape[0]
        expected_shapes = {
            "left_pos": (frame_count, 3),
            "left_quat": (frame_count, 4),
            "right_pos": (frame_count, 3),
            "right_quat": (frame_count, 4),
        }
        for name, expected in expected_shapes.items():
            if arrays[name].shape != expected:
                raise ValueError(
                    f"{name} must have shape {expected}, got {arrays[name].shape}"
                )
            if not np.isfinite(arrays[name]).all():
                raise ValueError(f"{name} contains non-finite values")
        if frame_count == 0:
            raise ValueError("Wrist prediction contains no frames")

        object_position = None
        object_quaternion = None
        if object_pose7 is not None:
            if object_pose7.shape != (frame_count, 7):
                raise ValueError(
                    f"object_pose7 must have shape {(frame_count, 7)}, "
                    f"got {object_pose7.shape}"
                )
            if not np.isfinite(object_pose7).all():
                raise ValueError("object_pose7 contains non-finite values")
            object_position = to_torch(
                object_pose7[:, :3], dtype=torch.float, device=self.device
            )
            object_quaternion = to_torch(
                object_pose7[:, 3:7], dtype=torch.float, device=self.device
            )
            object_quaternion_norm = torch.linalg.vector_norm(
                object_quaternion, dim=-1, keepdim=True
            )
            if torch.any(object_quaternion_norm < 1e-8):
                raise ValueError("object_pose7 contains a zero quaternion")
            object_quaternion = object_quaternion / object_quaternion_norm

        # Predictions follow the rollout convention: the raw URDF wrist-link
        # frame (extract_rollout_data.wrist_pose_from_base_link). The tracking
        # loop, however, measures the hand as R_wrist_link @ r2, so targets
        # must be right-multiplied by r2 to land the wrist on the recorded pose.
        r2_quaternion = to_torch(
            [0.0, 0.70710678, 0.70710678, 0.0], dtype=torch.float, device=self.device
        )

        sequence = self.seq_list[0]
        for side in ("left", "right"):
            quaternion = to_torch(
                arrays[f"{side}_quat"], dtype=torch.float, device=self.device
            )
            quaternion_norm = torch.linalg.vector_norm(
                quaternion, dim=-1, keepdim=True
            )
            if torch.any(quaternion_norm < 1e-8):
                raise ValueError(f"{side}_quat contains a zero quaternion")
            quaternion = quaternion / quaternion_norm
            position = to_torch(
                arrays[f"{side}_pos"], dtype=torch.float, device=self.device
            )
            if object_pose7 is not None:
                # world = object_pose ∘ canonical
                position = quat_apply(object_quaternion, position) + object_position
                quaternion = quat_mul(object_quaternion, quaternion)
            quaternion = quat_mul(
                quaternion, r2_quaternion.unsqueeze(0).expand_as(quaternion)
            )
            sequence[f"trans_{side[0]}"] = position
            sequence[f"rot_{side[0]}_quat"] = quaternion

        print(
            f"Loaded {frame_count} direct wrist prediction targets from "
            f"{prediction_path}"
        )
        if self.use_contact_target:
            self._setup_contact_targets(contact_prediction, frame_count)

    def _setup_contact_targets(self, contact_prediction, frame_count):
        """Precompute per-frame predicted-contact target points (part-local).

        ``pred_contact`` holds, per object surface point, the predicted nearest
        distance to the Allegro hand (left 1024 | right 1024). Points below
        ``contact_target_threshold`` form each hand's target region; they are
        stored part-local so every step can articulate them with the SIM object
        pose and door angle (door targets move with the simulated door).
        """
        from rollout_data_utils import (
            load_collision_meshes,
            parse_revolute_joint,
            sample_collision_meshes,
        )

        if contact_prediction is None:
            raise ValueError("use_contact_target is set but pred_contact is missing")
        expected = (frame_count, 2048)
        if contact_prediction.shape != expected:
            raise ValueError(
                f"pred_contact must have shape {expected}, got {contact_prediction.shape}"
            )
        if not np.isfinite(contact_prediction).all():
            raise ValueError("pred_contact contains non-finite values")
        contact_prediction = np.clip(contact_prediction, 0.0, None)

        from pathlib import Path

        object_name = self.used_training_objects[0]
        # Same asset as the simulated object, so a scaled run samples the scaled
        # surface and pred_contact channel i keeps pointing at the same point.
        urdf_path = Path(self._asset_abspath(self.asset_files_dict[object_name]))
        # Identical sampling to export_retarget_wristcontact_gt.py so channel i
        # of pred_contact corresponds to exactly this surface point.
        samples = sample_collision_meshes(
            load_collision_meshes(urdf_path, lambda name: name in {"bottom", "top"}),
            1024,
            minimum=128,
            seed=271828,
        )
        hinge = parse_revolute_joint(urdf_path)
        if np.linalg.norm(hinge["origin_rpy"]) > 1e-6:
            raise ValueError("Contact targets assume an unrotated hinge joint origin")
        # A translated hinge origin (e.g. own_microwave's door-corner axis) is
        # composed into the door articulation: part-local door points transform
        # as t + R(angle) @ p, matching rollout_data_utils.hinge_child_pose.
        hinge_origin = np.asarray(hinge["origin_xyz"], dtype=np.float32)
        axis = np.asarray(hinge["axis"], dtype=np.float32) * float(
            hinge.get("direction", 1.0)
        )

        n_points = samples.points.shape[0]
        cap = self.contact_target_cap
        points = np.zeros((frame_count, 2, cap, 3), dtype=np.float32)
        mask = np.zeros((frame_count, 2, cap), dtype=bool)
        door = np.zeros((frame_count, 2, cap), dtype=bool)
        for frame in range(frame_count):
            for hand in range(2):  # contact order contract: left first
                values = contact_prediction[
                    frame, hand * n_points : (hand + 1) * n_points
                ]
                selected = np.nonzero(values < self.contact_target_threshold)[0]
                if selected.size == 0:
                    continue
                selected = selected[np.argsort(values[selected])][:cap]
                count = selected.size
                points[frame, hand, :count] = samples.points[selected]
                mask[frame, hand, :count] = True
                door[frame, hand, :count] = samples.labels[selected] == 1
        self.contact_target_pts = to_torch(points, dtype=torch.float, device=self.device)
        self.contact_target_mask = torch.tensor(mask, device=self.device)
        self.contact_target_door = torch.tensor(door, device=self.device)
        self.contact_hinge_axis = to_torch(axis, dtype=torch.float, device=self.device)
        self.contact_hinge_origin = to_torch(
            hinge_origin, dtype=torch.float, device=self.device
        )
        self.contact_frames = frame_count

        # Hand-centered BPS basis: two fibonacci-sphere shells fixed in the
        # measured palm frame; deterministic and shared by both hands.
        def fibonacci_sphere(count):
            index = np.arange(count, dtype=np.float64)
            z = 1.0 - 2.0 * (index + 0.5) / count
            radius = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
            theta = 2.0 * np.pi * index / ((1.0 + np.sqrt(5.0)) / 2.0)
            return np.stack([radius * np.cos(theta), radius * np.sin(theta), z], axis=1)

        half = self.contact_bps_channels // 2
        basis = np.concatenate(
            [
                fibonacci_sphere(half) * 0.12,
                fibonacci_sphere(self.contact_bps_channels - half) * 0.25,
            ]
        ).astype(np.float32)
        self.contact_bps_basis = to_torch(basis, dtype=torch.float, device=self.device)
        self.contact_bps_obs = torch.ones(
            (self.num_envs, 2 * self.contact_bps_channels),
            dtype=torch.float,
            device=self.device,
        )
        self.contact_summary_obs = torch.zeros(
            (self.num_envs, 8), dtype=torch.float, device=self.device
        )
        self.contact_reward_term = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device
        )
        self.contact_cov_metric = torch.zeros_like(self.contact_reward_term)
        self.contact_pen_metric = torch.zeros_like(self.contact_reward_term)
        self._contact_fingertip_idx = None
        target_frames = int(mask.any(axis=(1, 2)).sum())
        print(
            f"Contact targets active: {frame_count} frames "
            f"({target_frames} with a predicted region), "
            f"tau={self.contact_target_threshold} m, cap={cap} pts/hand, "
            f"BPS {self.contact_bps_channels}/hand"
        )

    def _update_contact_targets(self):
        """Refresh contact-target observations and reward terms for this step."""
        idx = torch.clamp(self.progress_buf, max=self.contact_frames - 1)
        points = self.contact_target_pts[idx]  # (N, 2, K, 3) part-local
        mask = self.contact_target_mask[idx]  # (N, 2, K)
        door = self.contact_target_door[idx]

        # Articulate with the SIM object: door-part targets rotate about the
        # hinge axis by the simulated door angle, then everything follows the
        # simulated base pose (targets track the object even if it drifts).
        num_envs = self.num_envs
        cap = points.shape[2]
        half_angle = 0.5 * self.object_dof_pos[:, 0]
        door_quat = torch.cat(
            [
                self.contact_hinge_axis.unsqueeze(0) * torch.sin(half_angle).unsqueeze(-1),
                torch.cos(half_angle).unsqueeze(-1),
            ],
            dim=-1,
        )
        flat = points.reshape(num_envs, -1, 3)
        rotated = quat_apply(
            door_quat.unsqueeze(1).expand(-1, flat.shape[1], -1).reshape(-1, 4),
            flat.reshape(-1, 3),
        ).view(num_envs, -1, 3) + self.contact_hinge_origin
        local = torch.where(door.reshape(num_envs, -1, 1), rotated, flat)
        world = quat_apply(
            self.object_rot.unsqueeze(1).expand(-1, local.shape[1], -1).reshape(-1, 4),
            local.reshape(-1, 3),
        ).view(num_envs, -1, 3) + self.object_pos.unsqueeze(1)
        world = world.view(num_envs, 2, cap, 3)

        if self._contact_fingertip_idx is None:
            # (F, K) candidate bodies per finger; a finger's flag is the max
            # over its group (paxini reads distal shell + tactile pad, other
            # hands keep their single tip body).
            self._contact_fingertip_idx = {
                "left": torch.tensor(
                    getattr(
                        self,
                        "left_fingertip_contact_indices",
                        [[i] for i in self.left_fingertip_indices],
                    ),
                    dtype=torch.long,
                    device=self.device,
                ),
                "right": torch.tensor(
                    getattr(
                        self,
                        "right_fingertip_contact_indices",
                        [[i] for i in self.right_fingertip_indices],
                    ),
                    dtype=torch.long,
                    device=self.device,
                ),
            }

        palms = {
            "left": (self.dexterous_left_hand_pos, self.dexterous_left_hand_rot),
            "right": (self.dexterous_right_hand_pos, self.dexterous_right_hand_rot),
        }
        # Fingertip probe order MUST match hand_fingertip_names (= the column
        # order of the contact flags gathered below): allegro tips are
        # [ff, mf, rf, th], shadow adds the little finger as [ff, lf, mf, rf, th].
        finger_order = (
            ["ff", "lf", "mf", "rf", "th"]
            if self.used_hand_type in ("shadow", "xhand")
            else ["ff", "mf", "rf", "th"]  # allegro / paxini
        )
        probes = {
            side: torch.stack(
                [getattr(self, f"{side}_hand_{finger}_pos") for finger in finger_order]
                + [palms[side][0]],
                dim=1,
            )
            for side in ("left", "right")
        }

        coverage_total = torch.zeros(num_envs, device=self.device)
        penalty_total = torch.zeros(num_envs, device=self.device)
        channels = self.contact_bps_channels
        for hand_index, side in enumerate(("left", "right")):  # left first
            hand_world = world[:, hand_index]
            hand_mask = mask[:, hand_index]
            valid = hand_mask.any(dim=1)
            palm_pos, palm_rot = palms[side]

            # BPS: distance from each palm-frame basis point to the target set.
            basis_world = palm_pos.unsqueeze(1) + quat_apply(
                palm_rot.unsqueeze(1).expand(-1, channels, -1).reshape(-1, 4),
                self.contact_bps_basis.unsqueeze(0)
                .expand(num_envs, -1, -1)
                .reshape(-1, 3),
            ).view(num_envs, channels, 3)
            basis_delta = torch.cdist(basis_world, hand_world)
            basis_delta = torch.where(
                hand_mask.unsqueeze(1), basis_delta, torch.full_like(basis_delta, 1e6)
            )
            bps = (
                torch.clamp(basis_delta.min(dim=-1).values, max=self.contact_bps_clip)
                / self.contact_bps_clip
            )
            bps = torch.where(valid.unsqueeze(-1), bps, torch.ones_like(bps))
            self.contact_bps_obs[
                :, hand_index * channels : (hand_index + 1) * channels
            ] = bps

            # Summary: target centroid relative to the palm (palm frame) + flag.
            weights = hand_mask.float()
            counts = torch.clamp(weights.sum(dim=1), min=1.0)
            centroid = (hand_world * weights.unsqueeze(-1)).sum(dim=1) / counts.unsqueeze(-1)
            relative = quat_apply(quat_conjugate(palm_rot), centroid - palm_pos)
            relative = torch.where(
                valid.unsqueeze(-1), relative, torch.zeros_like(relative)
            )
            self.contact_summary_obs[:, hand_index * 4 : hand_index * 4 + 3] = relative
            self.contact_summary_obs[:, hand_index * 4 + 3] = valid.float()

            # Coverage: each target point rewarded for proximity to the nearest
            # probe (fingertips + palm).
            probe_delta = torch.cdist(hand_world, probes[side])
            nearest = probe_delta.min(dim=-1).values
            coverage = (
                torch.exp(-nearest / self.contact_cov_sigma) * weights
            ).sum(dim=1) / counts
            coverage_total += torch.where(valid, coverage, torch.zeros_like(coverage))

            # Penalty: fingertip in contact while far from the target region,
            # or any fingertip contact on frames with no predicted contact.
            tips = probes[side][:, : len(finger_order)]
            flags = self.all_contact[:, self._contact_fingertip_idx[side]].amax(dim=-1)
            tip_delta = torch.cdist(tips, hand_world)
            tip_delta = torch.where(
                hand_mask.unsqueeze(1), tip_delta, torch.full_like(tip_delta, 1e6)
            )
            tip_nearest = tip_delta.min(dim=-1).values
            wrong = flags * torch.where(
                valid.unsqueeze(-1),
                (tip_nearest > self.contact_pen_distance).float(),
                torch.ones_like(tip_nearest),
            )
            penalty_total += torch.clamp(wrong.sum(dim=1), max=3.0)

        self.contact_cov_metric = coverage_total
        self.contact_pen_metric = penalty_total
        self.contact_reward_term = (
            self.contact_cov_scale * coverage_total
            - self.contact_pen_scale * penalty_total
        )

    def _create_ground_plane(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        self.gym.add_ground(self.sim, plane_params)

    def _asset_abspath(self, relative_path):
        """Resolve a path relative to the ``../assets`` root used by _create_envs."""
        return os.path.abspath(
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "../../assets", relative_path
            )
        )

    def _support_box_fit(self, object_name):
        """Where the SCALED object actually rests: (centre_xy, extent_xy, drop).

        The mesh scales about its own local origin while the demonstrated root pose
        stays put, so the object's world-frame footprint both moves and resizes.
        Two consequences, and the second one is easy to miss:

        * ``drop`` -- the base's world minimum z shifts by
          ``(scale - 1) * |min_z of the initially-rotated unscaled mesh|``. Lower
          the box top by this to preserve the resting relationship the unscaled
          setup has (a ~5 mm penetration for the microwave, not zero).
        * ``centre`` -- the footprint migrates toward the object's local origin as
          the scale shrinks. The hand-tuned box xy is only valid at scale 1.0: for
          the microwave the box sits at (0.1, -0.20) while the object origin is at
          (0.178, -0.126), so at scale 0.1 the footprint lands at (0.167, -0.127)
          -- 7 cm away from a box that is itself only 3 cm wide by then. The object
          ends up with nothing under it. So the box has to follow the footprint
          instead of keeping the tuned offset.
        """
        from pathlib import Path
        from scipy.spatial.transform import Rotation

        from rollout_data_utils import load_collision_meshes

        stock = self._asset_abspath(
            f"arctic_assets/object_urdf/{object_name}.urdf"
        )
        meshes = load_collision_meshes(Path(stock), lambda name: name in {"bottom", "top"})
        vertices = np.concatenate([mesh.vertices for mesh in meshes.values()], axis=0)
        # obj_params rows are [articulation, rotvec3, trans3]; the door angle only
        # moves the top part, and the base is what the box has to hold up.
        state = self.obj_params[0, 0].cpu().numpy().astype(np.float64)
        rotated = vertices @ Rotation.from_rotvec(state[1:4]).as_matrix().T
        drop = (self.object_scale - 1.0) * abs(float(rotated[:, 2].min()))
        world = self.object_scale * rotated + state[4:7]
        centre = (float(world[:, 0].mean()), float(world[:, 1].mean()))
        extent = (float(np.ptp(world[:, 0])), float(np.ptp(world[:, 1])))
        return centre, extent, drop

    def create_object_asset_dict(self, asset_root):
        self.object_asset_dict = {}
        print("ENTER ASSET CREATING!")
        for used_objects in self.used_training_objects:
            object_asset_file = self.asset_files_dict[used_objects]
            object_asset_options = gymapi.AssetOptions()
            object_asset_options.density = 1000
            # --fix_object_base: anchor the base link to the world (constant
            # captured root pose); the hinge DOF still articulates and the
            # reset's root-state writes become physical no-ops at the same pose.
            object_asset_options.fix_base_link = bool(
                self.cfg["env"].get("fix_object_base", False)
            )
            object_asset_options.flip_visual_attachments = False
            object_asset_options.collapse_fixed_joints = True
            object_asset_options.disable_gravity = self.disable_collisions
            object_asset_options.thickness = 0.001
            object_asset_options.angular_damping = 0.01
            object_asset_options.mesh_normal_mode = gymapi.COMPUTE_PER_VERTEX
            object_asset_options.override_com = True
            object_asset_options.override_inertia = True
            object_asset_options.vhacd_enabled = True
            object_asset_options.vhacd_params = gymapi.VhacdParams()
            object_asset_options.vhacd_params.resolution = 100000
            # Cap the decomposition for own_microwave only: the default (64)
            # let it shatter into 24 hulls, and hands-vs-hulls contact pairs at
            # 2048 envs then exhaust GPU memory mid-training
            # (PxgCudaDeviceMemoryAllocator fail ... Result = 2 -> illegal
            # memory access). A dozen hulls is plenty for a box-with-door
            # shape. ARCTIC objects keep the default so collision geometry
            # matches previously trained checkpoints.
            if used_objects == "own_microwave":
                object_asset_options.vhacd_params.max_convex_hulls = 12
            # paxini + ARCTIC microwave hits the same failure at 21 hulls: the
            # xarm6+DexH13 arm has 35 collision shapes, and hands-vs-hulls
            # contact pairs blow past even a 32M pair buffer's solver memory.
            # The cap must not leak into shadow/allegro runs, but the VHACD
            # cache (~/.isaacgym/vhacd) is keyed by mesh path alone — so the
            # capped decomposition loads from a path-distinct asset copy
            # (microwave_paxini.urdf -> object_vtemplates/microwave_paxini/).
            # Goal/predict assets below keep the stock file (no VHACD there).
            # max_convex_hulls is per collision mesh (bottom + top), so 12
            # would still yield ~20 hulls; 4 gives 8 total, and a flat door +
            # box body lose nothing the door-opening task touches.
            if used_objects == "microwave" and self.used_hand_type == "paxini":
                object_asset_file = "arctic_assets/object_urdf/microwave_paxini.urdf"
                object_asset_options.vhacd_params.max_convex_hulls = 4

            self.object_asset = self.gym.load_asset(
                self.sim, asset_root, object_asset_file, object_asset_options
            )

            object_asset_file = self.asset_files_dict[used_objects]
            object_asset_options = gymapi.AssetOptions()
            object_asset_options.density = 2000
            object_asset_options.disable_gravity = True
            object_asset_options.fix_base_link = True

            goal_asset = self.gym.load_asset(
                self.sim, asset_root, object_asset_file, object_asset_options
            )

            predict_goal_asset = self.gym.load_asset(
                self.sim, asset_root, object_asset_file, object_asset_options
            )

            self.object_asset_dict[used_objects] = {
                'obj': self.object_asset,
                'goal': goal_asset,
                'predict goal': predict_goal_asset,
            }

    def _create_envs(self, num_envs, spacing, num_per_row):
        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)

        asset_root = "../assets"

        if self.used_hand_type == "shadow":
            dexterous_hand_asset_file = "urdf/xarm6_shadow/xarm6/xarm6_shadow_right.urdf"
            dexterous_hand_another_asset_file = "urdf/xarm6_shadow/xarm6/xarm6_shadow_left.urdf"
            self.hand_base_name = "wrist"
            self.hand_fingertip_names = [
                "ffdistal",
                "lfdistal",
                "mfdistal",
                "rfdistal",
                "thdistal",
            ]
            self.hand_fingertip_offset = 0.02
            self.hand_base_offset = 0.0

        elif self.used_hand_type == "allegro":
            dexterous_hand_asset_file = "urdf/xarm6_allegro/xarm6/xarm6_allegro_right.urdf"
            dexterous_hand_another_asset_file = "urdf/xarm6_allegro/xarm6/xarm6_allegro_left.urdf"
            # The Allegro wrist origin coincides with the xArm flange after the two
            # opposing 9.5 cm fixed offsets, while providing the desired hand frame.
            self.hand_base_name = "wrist"
            self.hand_fingertip_names = [
                "link_3.0_tip",
                "link_7.0_tip",
                "link_11.0_tip",
                "link_15.0_tip",
            ]
            self.hand_fingertip_offset = 0.02
            self.hand_base_offset = 0.0

        elif self.used_hand_type == "paxini":
            # xArm6 + PaXini DexH13 (make_xarm6_paxini_urdf.py). The tracked
            # body is palm_link = the wrist frame of the paxini retarget GT and
            # embodiment tokens, so prior predictions map onto it 1:1.
            dexterous_hand_asset_file = "urdf/xarm6_paxini/xarm6/xarm6_paxini_right.urdf"
            dexterous_hand_another_asset_file = "urdf/xarm6_paxini/xarm6/xarm6_paxini_left.urdf"
            self.hand_base_name = "palm_link"
            self.hand_fingertip_names = [
                "index_tip",
                "middle_tip",
                "ring_tip",
                "thumb_tip",
            ]
            # The *_tip links are bare frames with no collision shapes, so the
            # net-contact-force flags on them are identically zero (the contact
            # penalty silently never fired for paxini). Gather each finger's
            # flag from the bodies that actually collide: distal shell + the
            # distal-most tactile pad (thumb only has tactile 0..1).
            self.hand_fingertip_contact_names = [
                ["index_link_3", "index_tactile_link_2"],
                ["middle_link_3", "middle_tactile_link_2"],
                ["ring_link_3", "ring_tactile_link_2"],
                ["thumb_link_3", "thumb_tactile_link_1"],
            ]
            self.hand_fingertip_offset = 0.0  # *_tip links already sit on the pad
            self.hand_base_offset = 0.0

        elif self.used_hand_type == "xhand":
            # xArm6 + XHand (make_xarm6_xhand_urdf.py). Tracked body hand_link =
            # the palm = the prior/GT wrist frame, so predictions map 1:1.
            # Five fingers -> the Shadow-style [ff, lf, mf, rf, th] probe order
            # (lf = pinky).
            dexterous_hand_asset_file = "urdf/xarm6_xhand/xarm6/xarm6_xhand_right.urdf"
            dexterous_hand_another_asset_file = "urdf/xarm6_xhand/xarm6/xarm6_xhand_left.urdf"
            self.hand_base_name = "hand_link"
            self.hand_fingertip_names = [
                "hand_index_rota_tip",
                "hand_pinky_tip",
                "hand_mid_tip",
                "hand_ring_tip",
                "hand_thumb_rota_tip",
            ]
            self.hand_fingertip_offset = 0.0
            self.hand_base_offset = 0.0

        elif self.used_hand_type == "schunk":
            dexterous_hand_asset_file = "urdf/shadow_hand_description/ur10e_schunkhand_right_digital_twin.urdf"
            dexterous_hand_another_asset_file = "urdf/shadow_hand_description/ur10e_schunkhand_left_digital_twin.urdf"
            self.hand_fingertip_index = [9, 13, 17, 22, 26]
            self.hand_fingertip_offset = 0.0
            self.hand_base_offset = 0.18

        elif self.used_hand_type == "ability":
            dexterous_hand_asset_file = "urdf/shadow_hand_description/ur10e_abilityhand_right_digital_twin.urdf"
            dexterous_hand_another_asset_file = "urdf/shadow_hand_description/ur10e_abilityhand_left_digital_twin.urdf"
            self.hand_fingertip_index = [8, 10, 12, 12, 16]
            self.hand_fingertip_offset = 0.0
            self.hand_base_offset = 0.13

        else:
            raise Exception(
        "Unrecognized hand type! Hand type should be one of: [shadow, allegro, paxini, xhand, schunk, ability]"
    )
        # load shadow hand_ asset
        asset_options = gymapi.AssetOptions()
        asset_options.flip_visual_attachments = False
        asset_options.fix_base_link = True
        # Keep the fixed wrist and flange links so the named xArm Jacobian
        # target remains available for wrist tracking.
        asset_options.collapse_fixed_joints = not self.is_xarm_hand
        asset_options.disable_gravity = True
        asset_options.thickness = 0.001
        asset_options.angular_damping = 0.01

        if self.physics_engine == gymapi.SIM_PHYSX:
            asset_options.use_physx_armature = True
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_POS
        if self.cfg["env"].get("hide_right_hand", False):
            # Swap the RIGHT arm+hand URDF for an auto-generated copy with every
            # <visual> element stripped: collision, inertia, joints and DOF/body
            # counts are untouched, so the physics and all tensor indexing stay
            # identical -- the actor just draws nothing (left-hand-only rigs).
            dexterous_hand_asset_file = strip_urdf_visuals(
                asset_root, dexterous_hand_asset_file
            )
            print(f"[hide_right_hand] right arm drawn from {dexterous_hand_asset_file}")
        dexterous_hand_asset = self.gym.load_asset(
            self.sim, asset_root, dexterous_hand_asset_file, asset_options
        )
        dexterous_hand_another_asset = self.gym.load_asset(
            self.sim, asset_root, dexterous_hand_another_asset_file, asset_options
        )

        self.num_dexterous_hand_bodies = self.gym.get_asset_rigid_body_count(dexterous_hand_asset)
        self.num_dexterous_hand_shapes = self.gym.get_asset_rigid_shape_count(dexterous_hand_asset)
        self.num_dexterous_hand_dofs = self.gym.get_asset_dof_count(dexterous_hand_asset)
        self.num_dexterous_hand_actuators = self.gym.get_asset_dof_count(dexterous_hand_asset)
        self.num_dexterous_hand_tendons = self.gym.get_asset_tendon_count(dexterous_hand_asset)

        if self.is_xarm_hand:
            body_names = self.gym.get_asset_rigid_body_names(dexterous_hand_asset)
            dof_names = self.gym.get_asset_dof_names(dexterous_hand_asset)
            another_body_names = self.gym.get_asset_rigid_body_names(dexterous_hand_another_asset)
            another_dof_names = self.gym.get_asset_dof_names(dexterous_hand_another_asset)
            print(f"xArm+{self.used_hand_type} right body names:", body_names)
            print(f"xArm+{self.used_hand_type} right DOF names:", dof_names)
            if body_names != another_body_names or dof_names != another_dof_names:
                raise RuntimeError("Left/right xArm hand assets have different body or DOF layouts")
            body_dict = self.gym.get_asset_rigid_body_dict(dexterous_hand_asset)
            expected_dofs = (
                18 if self.used_hand_type == "xhand"
                else 22 if self.is_allegro_like else 30
            )
            if self.num_dexterous_hand_dofs != expected_dofs:
                raise RuntimeError(
                    f"Expected xArm6+{self.used_hand_type} to have "
                    f"{expected_dofs} DOFs, got {self.num_dexterous_hand_dofs}"
                )
            required_names = [self.hand_base_name] + self.hand_fingertip_names + self.contact_sensor_names
            missing_names = [name for name in required_names if name not in body_dict]
            if missing_names:
                raise RuntimeError("Missing xArm hand rigid bodies: {}".format(missing_names))
            self.hand_base_asset_index = body_dict[self.hand_base_name]
            self.hand_fingertip_index = [body_dict[name] for name in self.hand_fingertip_names]

        print("self.num_dexterous_hand_bodies: ", self.num_dexterous_hand_bodies)
        print("self.num_dexterous_hand_shapes: ", self.num_dexterous_hand_shapes)
        print("self.num_dexterous_hand_dofs: ", self.num_dexterous_hand_dofs)
        print("self.num_dexterous_hand_actuators: ", self.num_dexterous_hand_actuators)
        print("self.num_dexterous_hand_tendons: ", self.num_dexterous_hand_tendons)

        self.actuated_dof_indices = [i for i in range(16)]

        # set dexterous_hand dof properties
        dexterous_hand_dof_props = self.gym.get_asset_dof_properties(dexterous_hand_asset)
        dexterous_hand_another_dof_props = self.gym.get_asset_dof_properties(
            dexterous_hand_another_asset
        )

        self.dexterous_hand_dof_lower_limits = []
        self.dexterous_hand_dof_upper_limits = []
        self.a_dexterous_hand_dof_lower_limits = []
        self.a_dexterous_hand_dof_upper_limits = []
        self.dexterous_hand_dof_default_pos = []
        self.dexterous_hand_dof_default_vel = []
        self.dexterous_hand_dof_stiffness = []
        self.dexterous_hand_dof_damping = []
        self.dexterous_hand_dof_effort = []
        self.sensors = []
        sensor_pose = gymapi.Transform()

        for i in range(self.num_dexterous_hand_dofs):
            self.dexterous_hand_dof_lower_limits.append(dexterous_hand_dof_props['lower'][i])
            self.dexterous_hand_dof_upper_limits.append(dexterous_hand_dof_props['upper'][i])
            self.a_dexterous_hand_dof_lower_limits.append(dexterous_hand_another_dof_props['lower'][i])
            self.a_dexterous_hand_dof_upper_limits.append(dexterous_hand_another_dof_props['upper'][i])
            self.dexterous_hand_dof_default_pos.append(0.0)
            self.dexterous_hand_dof_default_vel.append(0.0)

            drive_mode = (
                gymapi.DOF_MODE_POS
                if self.is_xarm_hand
                else gymapi.DOF_MODE_NONE
            )
            dexterous_hand_dof_props['driveMode'][i] = drive_mode
            dexterous_hand_another_dof_props['driveMode'][i] = drive_mode
            if i < 6:
                if self.is_xarm_hand:
                    arm_effort_limits = [50.0, 50.0, 32.0, 32.0, 32.0, 20.0]
                    dexterous_hand_dof_props['stiffness'][i] = 600
                    dexterous_hand_dof_props['effort'][i] = arm_effort_limits[i]
                    dexterous_hand_dof_props['damping'][i] = 10
                    dexterous_hand_dof_props['velocity'][i] = min(
                        dexterous_hand_dof_props['velocity'][i], 3.14
                    )
                    dexterous_hand_another_dof_props['stiffness'][i] = 600
                    dexterous_hand_another_dof_props['effort'][i] = arm_effort_limits[i]
                    dexterous_hand_another_dof_props['damping'][i] = 10
                    dexterous_hand_another_dof_props['velocity'][i] = min(
                        dexterous_hand_another_dof_props['velocity'][i], 3.14
                    )
                else:
                    dexterous_hand_dof_props['stiffness'][i] = 1000
                    dexterous_hand_dof_props['effort'][i] = 2000
                    dexterous_hand_dof_props['damping'][i] = 100
                    dexterous_hand_dof_props['velocity'][i] = 4
                    dexterous_hand_another_dof_props['stiffness'][i] = 1000
                    dexterous_hand_another_dof_props['effort'][i] = 2000
                    dexterous_hand_another_dof_props['damping'][i] = 100
                    dexterous_hand_another_dof_props['velocity'][i] = 4

            else:
                if self.is_allegro_like or self.used_hand_type == "xhand":
                    dexterous_hand_dof_props['velocity'][i] = min(
                        dexterous_hand_dof_props['velocity'][i], 3.14
                    )
                    dexterous_hand_dof_props['stiffness'][i] = 3
                    dexterous_hand_dof_props['effort'][i] = 0.7
                    dexterous_hand_dof_props['damping'][i] = 0.2
                    dexterous_hand_another_dof_props['velocity'][i] = min(
                        dexterous_hand_another_dof_props['velocity'][i], 3.14
                    )
                    dexterous_hand_another_dof_props['stiffness'][i] = 3
                    dexterous_hand_another_dof_props['effort'][i] = 0.7
                    dexterous_hand_another_dof_props['damping'][i] = 0.2
                else:
                    dexterous_hand_dof_props['velocity'][i] = 3.0
                    dexterous_hand_dof_props['stiffness'][i] = 30
                    dexterous_hand_dof_props['effort'][i] = 5
                    dexterous_hand_dof_props['damping'][i] = 1
                    dexterous_hand_another_dof_props['velocity'][i] = 3.0
                    dexterous_hand_another_dof_props['stiffness'][i] = 30
                    dexterous_hand_another_dof_props['effort'][i] = 5
                    dexterous_hand_another_dof_props['damping'][i] = 1

            if self.used_hand_type == "shadow":
                if 8 > i > 6:
                    dexterous_hand_dof_props['velocity'][i] = 3.0
                    dexterous_hand_dof_props['stiffness'][i] = 150
                    dexterous_hand_dof_props['effort'][i] = 25
                    dexterous_hand_dof_props['damping'][i] = 10
                    dexterous_hand_another_dof_props['velocity'][i] = 3.0
                    dexterous_hand_another_dof_props['stiffness'][i] = 150
                    dexterous_hand_another_dof_props['effort'][i] = 25
                    dexterous_hand_another_dof_props['damping'][i] = 10

        self.actuated_dof_indices = to_torch(
            self.actuated_dof_indices, dtype=torch.long, device=self.device
        )
        self.dexterous_hand_dof_lower_limits = to_torch(
            self.dexterous_hand_dof_lower_limits, device=self.device
        )
        self.dexterous_hand_dof_upper_limits = to_torch(
            self.dexterous_hand_dof_upper_limits, device=self.device
        )
        self.a_dexterous_hand_dof_lower_limits = to_torch(
            self.a_dexterous_hand_dof_lower_limits, device=self.device
        )
        self.a_dexterous_hand_dof_upper_limits = to_torch(
            self.a_dexterous_hand_dof_upper_limits, device=self.device
        )
        self.dexterous_hand_dof_default_pos = to_torch(
            self.dexterous_hand_dof_default_pos, device=self.device
        )
        self.dexterous_hand_dof_default_vel = to_torch(
            self.dexterous_hand_dof_default_vel, device=self.device
        )

        self.object_name = self.used_training_objects
                
        if self.traj_index == "all":
            self.functional = ["use", "grab"]
            used_seq_list = ["01", "02", "04", "07", "08", "09"]
            used_sub_seq_list = ["01", "02", "03", "04"]
 
        else:
            # The retarget data indexes every object (laptop and capsulemachine
            # included) by its ARCTIC "use_JJ" sequences — the sub-sequence
            # layout (e.g. capsulemachine 08_01..08_04) only exists for "use";
            # grab sequences are a single _01 per subject. Request grab
            # explicitly via a "_grab" traj_index suffix.
            self.functional = ["use"]
            if self.traj_index.split("_")[-1] == "grab":
                self.functional = ["grab"]
            
            used_seq_list = [self.traj_index.split("_")[0]] 
            used_sub_seq_list = [self.traj_index.split("_")[1]]         
            
        from high_level_planner.data_utils import DataLoader
        self.interpolate_time = 1

        self.dl = DataLoader(
            self.gym,
            self.sim,
            used_seq_list,
            self.functional,
            used_sub_seq_list,
            self.object_name,
            self.device,
            interpolate_time=self.interpolate_time,
            load_mano_mesh=self.show_mano_skeleton,
            hand_type=self.used_hand_type,
        )
        self.seq_list, self.texture_list, self.obj_name_seq = self.dl.load_arctic_data(self.arctic_processed_path, self.arctic_raw_data_path)
        if self.wrist_pred_path:
            self._replace_wrist_trajectory(self.wrist_pred_path)
        if self.show_mano_skeleton:
            self.mano_edges_right = self._mano_unique_edges(self.dl.mano_faces_right)
            self.mano_edges_left = self._mano_unique_edges(self.dl.mano_faces_left)

        print("seq_num: ", len(self.seq_list))
        self.seq_list_i = [i for i in range(len(self.seq_list))]

        self.tracking_source_steps = 500
        self.tracking_steps = (
            self.tracking_source_steps * self.wrist_tracking_time_scale
            if self.test_wrist_tracking
            else self.tracking_source_steps
        )
        # Observation construction reads up to nine future frames.
        self.traj_len = max(1000, self.tracking_steps + 10)
            
        self.rot_r = torch.zeros((self.num_envs, self.traj_len, 3), device=self.device, dtype=torch.float)
        self.trans_r = torch.zeros((self.num_envs, self.traj_len, 3), device=self.device, dtype=torch.float)
        self.rot_l = torch.zeros((self.num_envs, self.traj_len, 3), device=self.device, dtype=torch.float)
        self.trans_l = torch.zeros((self.num_envs, self.traj_len, 3), device=self.device, dtype=torch.float)
        self.obj_params = torch.zeros(
            (self.num_envs, self.traj_len, 7), device=self.device, dtype=torch.float
        )
        self.obj_rot_quat = torch.zeros(
            (self.num_envs, self.traj_len, 4), device=self.device, dtype=torch.float
        )
        self.rot_r_quat = torch.zeros(
            (self.num_envs, self.traj_len, 4), device=self.device, dtype=torch.float
        )
        self.rot_l_quat = torch.zeros(
            (self.num_envs, self.traj_len, 4), device=self.device, dtype=torch.float
        )
        self.mano_r_quat = torch.zeros(
            (self.num_envs, self.traj_len, 4), device=self.device, dtype=torch.float
        )
        self.mano_l_quat = torch.zeros(
            (self.num_envs, self.traj_len, 4), device=self.device, dtype=torch.float
        )
        self.left_fingertip = torch.zeros(
            (self.num_envs, self.traj_len, 15), device=self.device, dtype=torch.float
        )
        self.right_fingertip = torch.zeros(
            (self.num_envs, self.traj_len, 15), device=self.device, dtype=torch.float
        )
        self.left_middle_finger = torch.zeros(
            (self.num_envs, self.traj_len, 15), device=self.device, dtype=torch.float
        )
        self.right_middle_finger = torch.zeros(
            (self.num_envs, self.traj_len, 15), device=self.device, dtype=torch.float
        )
        self.left_joints = torch.zeros(
            (self.num_envs, self.traj_len, 63), device=self.device, dtype=torch.float
        )
        self.right_joints = torch.zeros(
            (self.num_envs, self.traj_len, 63), device=self.device, dtype=torch.float
        )
        if self.show_mano_skeleton:
            self.left_vertices = torch.zeros(
                (self.num_envs, self.traj_len, 778 * 3), device=self.device, dtype=torch.float
            )
            self.right_vertices = torch.zeros(
                (self.num_envs, self.traj_len, 778 * 3), device=self.device, dtype=torch.float
            )
        
        def tracking_resample(sequence, quaternion=False, start_step=0):
            source = sequence[start_step:]
            if not self.test_wrist_tracking or self.wrist_tracking_time_scale == 1:
                result = source[: self.traj_len]
                if result.shape[0] < self.traj_len:
                    padding = result[-1:].repeat(self.traj_len - result.shape[0], 1)
                    result = torch.cat((result, padding), dim=0)
                return result
            source = source[: self.tracking_source_steps]
            result = F.interpolate(
                source.transpose(0, 1).unsqueeze(0),
                size=self.tracking_steps,
                mode="linear",
                align_corners=True,
            ).squeeze(0).transpose(0, 1)
            if quaternion:
                result = result / torch.clamp(
                    torch.linalg.vector_norm(result, dim=-1, keepdim=True), min=1e-8
                )
            padding = result[-1:].repeat(self.traj_len - self.tracking_steps, 1)
            return torch.cat((result, padding), dim=0)

        for i in range(self.num_envs):
            seq_idx = i % len(self.seq_list)
            self.seq_idx_tensor = to_torch([range(self.num_envs)], dtype=int, device=self.device)
            sequence = self.seq_list[seq_idx]
            start_step = self.wrist_tracking_start_step
            if self.wrist_pred_path:
                # Direct predictions are exported on the episode timeline
                # (frame t <-> sequence frame t <-> raw ARCTIC frame 30 + t/2);
                # any start offset would shear them against the object replay.
                if start_step > 0 and i == 0:
                    print(
                        f"wrist_pred_path active: overriding "
                        f"wrist_tracking_start_step {start_step} -> 0"
                    )
                start_step = 0
            elif self.test_wrist_tracking and start_step < 0:
                object_position = sequence["obj_params"][:, 4:7]
                right_distance = torch.linalg.vector_norm(
                    sequence["trans_r"] - object_position, dim=-1
                )
                left_distance = torch.linalg.vector_norm(
                    sequence["trans_l"] - object_position, dim=-1
                )
                close_frames = torch.nonzero(
                    torch.maximum(right_distance, left_distance)
                    <= self.wrist_tracking_start_distance,
                    as_tuple=False,
                ).squeeze(-1)
                if close_frames.numel() > 0:
                    start_step = int(close_frames[0].item())
                else:
                    start_step = int(
                        torch.argmin(torch.maximum(right_distance, left_distance)).item()
                    )
            start_step = max(0, start_step)

            self.rot_r[i] = tracking_resample(sequence["rot_r"], start_step=start_step)
            self.trans_r[i] = tracking_resample(sequence["trans_r"], start_step=start_step)
            self.rot_l[i] = tracking_resample(sequence["rot_l"], start_step=start_step)
            self.trans_l[i] = tracking_resample(sequence["trans_l"], start_step=start_step)
            self.obj_params[i] = tracking_resample(sequence["obj_params"], start_step=start_step)
            self.obj_rot_quat[i] = tracking_resample(sequence["obj_rot_quat"], quaternion=True, start_step=start_step)
            self.rot_r_quat[i] = tracking_resample(sequence["rot_r_quat"], quaternion=True, start_step=start_step)
            self.rot_l_quat[i] = tracking_resample(sequence["rot_l_quat"], quaternion=True, start_step=start_step)
            self.mano_r_quat[i] = tracking_resample(sequence["mano_r_quat"], quaternion=True, start_step=start_step)
            self.mano_l_quat[i] = tracking_resample(sequence["mano_l_quat"], quaternion=True, start_step=start_step)
            self.left_fingertip[i] = tracking_resample(sequence["left_fingertip"], start_step=start_step)
            self.right_fingertip[i] = tracking_resample(sequence["right_fingertip"], start_step=start_step)
            self.left_middle_finger[i] = tracking_resample(sequence["left_middle_finger"], start_step=start_step)
            self.right_middle_finger[i] = tracking_resample(sequence["right_middle_finger"], start_step=start_step)
            self.left_joints[i] = tracking_resample(sequence["left_joints"].view(-1, 63), start_step=start_step)
            self.right_joints[i] = tracking_resample(sequence["right_joints"].view(-1, 63), start_step=start_step)
            if self.show_mano_skeleton:
                self.left_vertices[i] = tracking_resample(
                    sequence["left_vertices"].view(-1, 778 * 3), start_step=start_step
                )
                self.right_vertices[i] = tracking_resample(
                    sequence["right_vertices"].view(-1, 778 * 3), start_step=start_step
                )
            
        if self.used_training_objects[0] == "espressomachine":
            self.object_joint_tolerate = 0.05
            self.object_joint_reset = 0.2
        else:
            self.object_joint_tolerate = 0.1
            self.object_joint_reset = 0.5
        # Optional cfg overrides of the per-object defaults above.
        self.object_joint_tolerate = float(
            self.cfg["env"].get("object_joint_tolerate", self.object_joint_tolerate)
        )
        self.object_joint_reset = float(
            self.cfg["env"].get("object_joint_reset", self.object_joint_reset)
        )
            
        dexterous_hand_start_pose = gymapi.Transform()
        dexterous_hand_start_pose.p = gymapi.Vec3(-0.5, 0.95, 0.7)
        dexterous_hand_start_pose.r = gymapi.Quat().from_euler_zyx(0, 0, 1.571)

        dexterous_another_hand_start_pose = gymapi.Transform()
        dexterous_another_hand_start_pose.p = gymapi.Vec3(0.5, 0.95, 0.7)
        dexterous_another_hand_start_pose.r = gymapi.Quat().from_euler_zyx(0, 0, 1.571)

        if self.is_xarm_hand:
            dexterous_hand_start_pose.p = gymapi.Vec3(-0.4, 0.40, 0.76)
            dexterous_another_hand_start_pose.p = gymapi.Vec3(0.5, 0.45, 0.76)
            dexterous_another_hand_start_pose.r = gymapi.Quat().from_euler_zyx(
                0, 0, -1.571
            )
            # Shadow's tracked wrist link sits a forearm (~21cm) in front of
            # the xArm flange, whereas Allegro's coincides with it — with the
            # Allegro base placement the arm works folded up against the
            # object. Pull both bases back (+y = away from the ARCTIC
            # workspace at y~-0.15) so the flange extension returns to the
            # Allegro-tuned range. Override with env cfg 'hand_base_setback'
            # (meters); larger values risk xarm6 reach limits (~0.70m) when
            # the palm faces sideways.
            setback = float(
                self.cfg["env"].get(
                    "hand_base_setback",
                    0.15 if self.used_hand_type == "shadow" else 0.0,
                )
            )
            # Lateral spread: move the right base -x and the left base +x so
            # the longer Shadow forearms work beside the object instead of
            # crowding it. Override with env cfg 'hand_base_spread' (meters,
            # per side).
            spread = float(
                self.cfg["env"].get(
                    "hand_base_spread",
                    0.05 if self.used_hand_type == "shadow" else 0.0,
                )
            )
            if setback or spread:
                dexterous_hand_start_pose.p.y += setback
                dexterous_another_hand_start_pose.p.y += setback
                dexterous_hand_start_pose.p.x -= spread
                dexterous_another_hand_start_pose.p.x += spread
                print(
                    f"[env] xArm bases for {self.used_hand_type}: setback "
                    f"{setback:.2f}m, spread {spread:.2f}m -> right "
                    f"({dexterous_hand_start_pose.p.x:.2f}, {dexterous_hand_start_pose.p.y:.2f}), "
                    f"left ({dexterous_another_hand_start_pose.p.x:.2f}, "
                    f"{dexterous_another_hand_start_pose.p.y:.2f})"
                )

        object_start_pose = gymapi.Transform()
        object_start_pose.p = gymapi.Vec3(0, -0.25, 0)
        object_start_pose.r = gymapi.Quat().from_euler_zyx(0, 0, 0.0)
        if self.cfg["env"].get("fix_object_base", False):
            # A fixed-base actor keeps its CREATION pose forever -- the reset's
            # root-state teleports become no-ops -- so it must be created at the
            # trajectory's (constant) root pose rather than the placeholder the
            # free-base path teleports away from.
            first = self.obj_params[0, 0]
            quat = self.obj_rot_quat[0, 0]
            object_start_pose.p = gymapi.Vec3(*[float(v) for v in first[4:7]])
            object_start_pose.r = gymapi.Quat(*[float(v) for v in quat])
            print(
                f"[fix_object_base] object anchored at p=({first[4]:.3f}, "
                f"{first[5]:.3f}, {first[6]:.3f}), quat=({quat[0]:.3f}, "
                f"{quat[1]:.3f}, {quat[2]:.3f}, {quat[3]:.3f})"
            )

        self.goal_displacement = gymapi.Vec3(-0.0, 0.0, 0.0)
        self.goal_displacement_tensor = to_torch(
            [self.goal_displacement.x, self.goal_displacement.y, self.goal_displacement.z],
            device=self.device,
        )
        goal_start_pose = gymapi.Transform()
        # The goal/predict-goal ghosts are fixed-base and keep their creation
        # pose; park them at the free-base path's placeholder (inside the
        # table, invisible) rather than inheriting the fix_object_base
        # override, which would leave a grey object copy standing in view.
        goal_start_pose.p = gymapi.Vec3(0, -0.25, 0) + self.goal_displacement

        goal_start_pose.p.z -= 0.0

        # create table asset
        table_dims = gymapi.Vec3(1.5, 2.2, 0.76)
        table_asset_options = gymapi.AssetOptions()
        table_asset_options.fix_base_link = True
        table_asset_options.flip_visual_attachments = True
        table_asset_options.collapse_fixed_joints = True
        table_asset_options.disable_gravity = True
        table_asset_options.thickness = 0.001

        table_asset = self.gym.create_box(
            self.sim, table_dims.x, table_dims.y, table_dims.z, table_asset_options
        )
        table_pose = gymapi.Transform()
        table_pose.p = gymapi.Vec3(0.0, 0.0, 0.5 * table_dims.z)
        table_pose.r = gymapi.Quat().from_euler_zyx(-0, 0, 0.0)

        # create support box asset
        support_box_dims = gymapi.Vec3(0.15, 0.15, 0.20)
        if self.used_training_objects[0] in ["microwave", "own_microwave", "notebook", "espressomachine"]:
            # Microwave footprint is roughly 24 x 28 cm in ARCTIC.
            support_box_dims = gymapi.Vec3(0.30, 0.30, 0.20)
        # if self.used_training_objects[0] == "notebook":
        #     # Notebook slides over a wide range; use a larger resting box.
        #     support_box_dims = gymapi.Vec3(0.3, 0.3, 0.20) ## 0.15 0.3 0.2
        if self.used_training_objects[0] == "laptop":
            # Notebook slides over a wide range; use a larger resting box.
            support_box_dims = gymapi.Vec3(0.40, 0.30, 0.20)
        scaled_box_centre = None
        if self.object_scale != 1.0:
            # Fit the box to where the scaled object actually lands, in all three
            # axes. The per-object xy offsets below are hand-tuned for scale 1.0
            # only -- see _support_box_fit for why keeping them strands a shrunken
            # object off the box entirely. SLACK reproduces the clearance the
            # unscaled microwave has (0.30 m box under a 0.28 m footprint).
            SLACK = 0.02
            scaled_box_centre, extent, drop = self._support_box_fit(
                self.used_training_objects[0]
            )
            support_box_dims = gymapi.Vec3(
                extent[0] + SLACK, extent[1] + SLACK, support_box_dims.z - drop
            )
            print(
                f"object_scale {self.object_scale}: support box -> "
                f"{support_box_dims.x:.3f} x {support_box_dims.y:.3f} x "
                f"{support_box_dims.z:.3f} m at "
                f"({scaled_box_centre[0]:.3f}, {scaled_box_centre[1]:.3f}) "
                f"(top {'lowered' if drop >= 0 else 'raised'} {abs(drop) * 100:.1f} cm)"
            )
            if support_box_dims.z <= 0.0:
                raise ValueError(
                    f"object_scale {self.object_scale} sinks the object {drop:.3f} m, "
                    f"below the support box height; raise the table or lower the scale"
                )
        support_box_asset_options = gymapi.AssetOptions()
        support_box_asset_options.fix_base_link = True
        support_box_asset_options.flip_visual_attachments = True
        support_box_asset_options.collapse_fixed_joints = True
        support_box_asset_options.disable_gravity = True
        support_box_asset_options.thickness = 0.001

        support_box_asset = self.gym.create_box(
            self.sim,
            support_box_dims.x,
            support_box_dims.y,
            support_box_dims.z,
            support_box_asset_options,
        )
        support_box_pose = gymapi.Transform()
        support_box_pose.p = gymapi.Vec3(0.0, -0.10, 0.5 * (2 * table_dims.z + support_box_dims.z))
        if self.used_training_objects[0] == "scissors":
            support_box_pose.p = gymapi.Vec3(0.0, 0.00, 0.5 * (2 * table_dims.z + support_box_dims.z))
        if self.used_training_objects[0] == "laptop":
            # Laptop rests near (X~+0.07, Y~-0.15) in world frame; the default
            # (0.0, -0.10) box leaves it hanging off the +X/-Y edge.
            support_box_pose.p = gymapi.Vec3(0.0, -0.15, 0.5 * (2 * table_dims.z + support_box_dims.z))
        # if self.used_training_objects[0] == "notebook":
        #     # Notebook starts near (X~+0.11, Y~-0.10); center the larger box there.
        #     support_box_pose.p = gymapi.Vec3(0.11, -0.10, 0.5 * (2 * table_dims.z + support_box_dims.z))
        if self.used_training_objects[0] == "ketchup":
            support_box_pose.p = gymapi.Vec3(0.1, -0.10, 0.5 * (2 * table_dims.z + support_box_dims.z))
        # if self.used_training_objects[0] in ["espressomachine", "microwave"]:
        #     support_box_pose.p = gymapi.Vec3(0.1, -0.10, 0.5 * (2 * table_dims.z + support_box_dims.z))
        if self.used_training_objects[0] in ["espressomachine", "microwave", "own_microwave"]:
            support_box_pose.p = gymapi.Vec3(
                0.1,
                -0.20,
                0.5 * (2 * table_dims.z + support_box_dims.z),
            )
        if scaled_box_centre is not None:
            # Overrides every hand-tuned offset above: those are scale-1.0 values.
            support_box_pose.p = gymapi.Vec3(
                scaled_box_centre[0],
                scaled_box_centre[1],
                0.5 * (2 * table_dims.z + support_box_dims.z),
            )
        support_box_pose.r = gymapi.Quat().from_euler_zyx(-0, 0, 0.0)

        # compute aggregate size
        # PaXini: 42 bodies / 35 shapes per arm (vs 31/24 Allegro) exhaust the
        # legacy "+2 +50" constants below once the ARCTIC object's VHACD hulls
        # are added, which overflows the declared aggregate and dies mid-run
        # with GPU illegal-memory-access (seen 2026-08-23). No PaXini
        # checkpoints predate this, so count real assets for it as well.
        if (
            self.used_training_objects[0] == "own_microwave"
            or self.used_hand_type in ("paxini", "xhand")
        ):
            # The object contributes far more than the "2" the constant formula
            # below assumes: its VHACD decomposition can be dozens of convex
            # shapes per link (own_microwave overflows the +50 slack, PhysX
            # prints "User aggregate size exceeded" and the GPU pipeline later
            # dies with illegal-memory-access kernel failures). Count the
            # actual assets: object + goal + predict_goal copies, table,
            # support box.
            object_assets = self.object_asset_dict[self.used_training_objects[0]]
            object_bodies = sum(
                self.gym.get_asset_rigid_body_count(a) for a in object_assets.values()
            )
            object_shapes = sum(
                self.gym.get_asset_rigid_shape_count(a) for a in object_assets.values()
            )
            max_agg_bodies = self.num_dexterous_hand_bodies * 2 + object_bodies + 2 + 50
            max_agg_shapes = self.num_dexterous_hand_shapes * 2 + object_shapes + 2 + 50
            print(f"[aggregate] object bodies {object_bodies}, shapes {object_shapes} -> "
                  f"max_agg_bodies {max_agg_bodies}, max_agg_shapes {max_agg_shapes}")
            # Isaac Gym's GPU pipeline corrupts the heap when an aggregate this
            # big is actually created (empirical: own_microwave's 72 VHACD
            # shapes push the aggregate to 184 shapes -> "corrupted size vs.
            # prev_size" abort at env creation; declaring less instead silently
            # overflows and dies later with GPU illegal-memory-access).
            # Aggregates are only a broadphase optimisation, so past the safe
            # size just build without them.
            if self.aggregate_mode >= 1 and max_agg_shapes > 128:
                print(f"[aggregate] {max_agg_shapes} shapes exceeds the GPU-safe "
                      f"aggregate size; disabling aggregates for this scene")
                self.aggregate_mode = 0
            if self.aggregate_mode >= 1 and self.used_hand_type == "xhand":
                # notebook+xhand lands exactly ON the 128-shape boundary and
                # keeps aggregates enabled; at 2048 envs the chunky convex-hull
                # fingers then corrupt the GPU narrowphase (cudaMainGjkEpa /
                # prepareLostFoundPairs kernel-launch failures from the first
                # steps, 2026-08-30). microwave+xhand already runs
                # aggregate-free (>128) and is stable for hours, so xhand
                # simply never uses aggregates.
                print("[aggregate] xhand: disabling aggregates (GPU narrowphase "
                      "corruption at 2048 envs with aggregates on)")
                self.aggregate_mode = 0
        else:
            # ARCTIC objects: keep the original constants so scene construction
            # (and hence physics behaviour) matches previously trained
            # checkpoints exactly.
            max_agg_bodies = self.num_dexterous_hand_bodies * 2 + 2 + 50
            max_agg_shapes = self.num_dexterous_hand_shapes * 2 + 2 + 50

        self.dexterous_hands = []
        self.hand_actor_handles = []
        self.another_hand_actor_handles = []
        self.envs = []
        printed_dof_limits = set()

        self.object_init_state = []
        self.hand_start_states = []
        self.another_hand_start_states = []

        self.hand_indices = []
        self.another_hand_indices = []
        self.fingertip_indices = []
        self.object_indices = []
        self.goal_object_indices = []
        self.predict_goal_object_indices = []

        self.table_indices = []
        self.support_box_indices = []

        for i in range(self.num_envs):
            # create env instance
            env_ptr = self.gym.create_env(self.sim, lower, upper, num_per_row)

            if self.aggregate_mode >= 1:
                self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)

            # A shared non-zero filter bit masks all replay actors from colliding.
            collision_filter = 1 if self.disable_collisions else 0
            dexterous_hand_actor = self.gym.create_actor(
                env_ptr,
                dexterous_hand_asset,
                dexterous_hand_start_pose,
                "hand",
                i,
                collision_filter,
                0,
            )
            dexterous_hand_another_actor = self.gym.create_actor(
                env_ptr,
                dexterous_hand_another_asset,
                dexterous_another_hand_start_pose,
                "another_hand",
                i,
                collision_filter,
                0,
            )

            self.hand_start_states.append(
                [
                    dexterous_hand_start_pose.p.x,
                    dexterous_hand_start_pose.p.y,
                    dexterous_hand_start_pose.p.z,
                    dexterous_hand_start_pose.r.x,
                    dexterous_hand_start_pose.r.y,
                    dexterous_hand_start_pose.r.z,
                    dexterous_hand_start_pose.r.w,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ]
            )

            self.another_hand_start_states.append(
                [
                    dexterous_another_hand_start_pose.p.x,
                    dexterous_another_hand_start_pose.p.y,
                    dexterous_another_hand_start_pose.p.z,
                    dexterous_another_hand_start_pose.r.x,
                    dexterous_another_hand_start_pose.r.y,
                    dexterous_another_hand_start_pose.r.z,
                    dexterous_another_hand_start_pose.r.w,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ]
            )

            self.gym.set_actor_dof_properties(env_ptr, dexterous_hand_actor, dexterous_hand_dof_props)
            hand_idx = self.gym.get_actor_index(env_ptr, dexterous_hand_actor, gymapi.DOMAIN_SIM)
            self.hand_indices.append(hand_idx)

            self.gym.set_actor_dof_properties(
                env_ptr, dexterous_hand_another_actor, dexterous_hand_another_dof_props
            )
            another_hand_idx = self.gym.get_actor_index(
                env_ptr, dexterous_hand_another_actor, gymapi.DOMAIN_SIM
            )
            self.another_hand_indices.append(another_hand_idx)

            self.gym.enable_actor_dof_force_sensors(env_ptr, dexterous_hand_actor)
            self.gym.enable_actor_dof_force_sensors(env_ptr, dexterous_hand_another_actor)

            # Play-only recording knob (cfg set by train_rlgames/play_stochastic
            # under --play): a positive rest_offset on the hand shapes moves
            # the contact equilibrium that far outside the collision surface,
            # so fingertips no longer sink ~1 cm in and visibly pierce thin
            # parts (notebook's cover is ~3 mm). Hand-side only — offsetting
            # the object instead would also float it above the table.
            play_rest_offset = float(self.cfg["env"].get("play_rest_offset", 0.0))
            if play_rest_offset > 0.0:
                for hand_actor in (dexterous_hand_actor, dexterous_hand_another_actor):
                    hand_shape_props = self.gym.get_actor_rigid_shape_properties(
                        env_ptr, hand_actor
                    )
                    for hand_shape_prop in hand_shape_props:
                        hand_shape_prop.rest_offset = play_rest_offset
                        # PhysX requires contact_offset > rest_offset.
                        hand_shape_prop.contact_offset = max(
                            hand_shape_prop.contact_offset, 2.0 * play_rest_offset
                        )
                    self.gym.set_actor_rigid_shape_properties(
                        env_ptr, hand_actor, hand_shape_props
                    )
            
            # add object
            index = i % len(self.obj_name_seq)
            select_obj = self.obj_name_seq[index]

            object_handle = self.gym.create_actor(
                env_ptr,
                self.object_asset_dict[select_obj]['obj'],
                object_start_pose,
                "object",
                i,
                collision_filter,
                0,
            )

            # object_handle = self.gym.create_actor(env_ptr, object_asset, object_start_pose, "object", i, 0, 0)
            self.object_init_state.append(
                [
                    object_start_pose.p.x,
                    object_start_pose.p.y,
                    object_start_pose.p.z,
                    object_start_pose.r.x,
                    object_start_pose.r.y,
                    object_start_pose.r.z,
                    object_start_pose.r.w,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ]
            )
            object_idx = self.gym.get_actor_index(env_ptr, object_handle, gymapi.DOMAIN_SIM)
            self.gym.set_rigid_body_texture(
                env_ptr, object_handle, 0, gymapi.MESH_VISUAL, self.texture_list[index]
            )
            self.gym.set_rigid_body_texture(
                env_ptr, object_handle, 1, gymapi.MESH_VISUAL, self.texture_list[index]
            )
            self.object_indices.append(object_idx)

            lego_body_props = self.gym.get_actor_rigid_body_properties(env_ptr, object_handle)
            for lego_body_prop in lego_body_props:
                lego_body_prop.mass *= 1.0
                if self.used_training_objects[0] == "notebook":
                    lego_body_prop.mass *= 1.5
            self.gym.set_actor_rigid_body_properties(env_ptr, object_handle, lego_body_props)

            object_dof_props = self.gym.get_actor_dof_properties(env_ptr, object_handle)
            for object_dof_prop in object_dof_props:
                object_dof_prop[4] = 100
                object_dof_prop[5] = 50
                object_dof_prop[6] = 5
                object_dof_prop[7] = 1
            object_dof_upper_limit = self.object_dof_upper_limits.get(select_obj)
            if object_dof_upper_limit is not None:
                object_dof_props["hasLimits"][:] = True
                object_dof_props["lower"][:] = 0.0
                object_dof_props["upper"][:] = object_dof_upper_limit
                if select_obj not in printed_dof_limits:
                    printed_dof_limits.add(select_obj)
                    print(
                        f"{select_obj} joint limit: [0.0, {object_dof_upper_limit:.4f}] rad "
                        f"({np.rad2deg(object_dof_upper_limit):.1f} deg)"
                    )
            self.gym.set_actor_dof_properties(env_ptr, object_handle, object_dof_props)

            object_shape_props = self.gym.get_actor_rigid_shape_properties(env_ptr, object_handle)
            for object_shape_prop in object_shape_props:
                object_shape_prop.restitution = 0.0
            self.gym.set_actor_rigid_shape_properties(env_ptr, object_handle, object_shape_props)
            
            # add goal object
            goal_handle = self.gym.create_actor(
                env_ptr,
                self.object_asset_dict[select_obj]['goal'],
                goal_start_pose,
                "goal_object",
                i + self.num_envs,
                collision_filter,
                0,
            )
            goal_object_idx = self.gym.get_actor_index(env_ptr, goal_handle, gymapi.DOMAIN_SIM)
            self.goal_object_indices.append(goal_object_idx)

            # add table
            table_handle = self.gym.create_actor(
                env_ptr, table_asset, table_pose, "table", i, collision_filter, 0
            )
            table_idx = self.gym.get_actor_index(env_ptr, table_handle, gymapi.DOMAIN_SIM)
            self.gym.set_rigid_body_color(
                env_ptr, table_handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(1, 0.9, 0.8)
            )
            self.table_indices.append(table_idx)

            # add support box
            support_box_handle = self.gym.create_actor(
                env_ptr,
                support_box_asset,
                support_box_pose,
                "support_box",
                i,
                collision_filter,
                0,
            )
            support_box_idx = self.gym.get_actor_index(
                env_ptr, support_box_handle, gymapi.DOMAIN_SIM
            )
            self.gym.set_rigid_body_color(
                env_ptr, support_box_handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(1, 0.9, 0.8)
            )
            self.support_box_indices.append(support_box_idx)

            if self.aggregate_mode > 0:
                self.gym.end_aggregate(env_ptr)

            self.envs.append(env_ptr)
            self.dexterous_hands.append(dexterous_hand_actor)
            self.hand_actor_handles.append(dexterous_hand_actor)
            self.another_hand_actor_handles.append(dexterous_hand_another_actor)

        another_sensor_handles = [
            self.gym.find_actor_rigid_body_index(
                env_ptr, dexterous_hand_another_actor, sensor_name, gymapi.DOMAIN_ENV
            )
            for sensor_name in self.contact_sensor_names
        ]

        sensor_handles = [
            self.gym.find_actor_rigid_body_index(
                env_ptr, dexterous_hand_actor, sensor_name, gymapi.DOMAIN_ENV
            )
            for sensor_name in self.contact_sensor_names
        ]

        object_sensor_handles = [
            self.gym.find_actor_rigid_body_index(
                env_ptr, object_handle, sensor_name, gymapi.DOMAIN_ENV
            )
            for sensor_name in ["bottom", "top"]
        ]

        all_sensor_handles = sensor_handles + another_sensor_handles + object_sensor_handles
        if any(handle < 0 for handle in all_sensor_handles):
            raise RuntimeError("Could not resolve one or more contact rigid-body indices")

        if self.is_xarm_hand:
            self.right_fingertip_indices = [
                self.gym.find_actor_rigid_body_index(
                    env_ptr, dexterous_hand_actor, name, gymapi.DOMAIN_ENV
                )
                for name in self.hand_fingertip_names
            ]
            self.left_fingertip_indices = [
                self.gym.find_actor_rigid_body_index(
                    env_ptr, dexterous_hand_another_actor, name, gymapi.DOMAIN_ENV
                )
                for name in self.hand_fingertip_names
            ]
            if any(index < 0 for index in self.right_fingertip_indices + self.left_fingertip_indices):
                raise RuntimeError("Could not resolve xArm hand fingertip indices")
            # Contact-flag bodies may differ from the tip position frames
            # (paxini's tips carry no collision shapes); default: the tips.
            contact_name_groups = getattr(
                self,
                "hand_fingertip_contact_names",
                [[name] for name in self.hand_fingertip_names],
            )
            self.right_fingertip_contact_indices = [
                [
                    self.gym.find_actor_rigid_body_index(
                        env_ptr, dexterous_hand_actor, name, gymapi.DOMAIN_ENV
                    )
                    for name in group
                ]
                for group in contact_name_groups
            ]
            self.left_fingertip_contact_indices = [
                [
                    self.gym.find_actor_rigid_body_index(
                        env_ptr, dexterous_hand_another_actor, name, gymapi.DOMAIN_ENV
                    )
                    for name in group
                ]
                for group in contact_name_groups
            ]
            if any(
                index < 0
                for group in self.right_fingertip_contact_indices
                + self.left_fingertip_contact_indices
                for index in group
            ):
                raise RuntimeError("Could not resolve fingertip contact-flag indices")
            if self.used_hand_type in ("shadow", "xhand"):
                # The Shadow observation path historically consumes the right
                # actor's environment-domain indices and offsets them by one
                # complete actor body layout for the left hand.
                self.hand_fingertip_index = self.right_fingertip_indices

        self.sensor_handle_indices = to_torch(sensor_handles, dtype=torch.int64, device=self.device)
        self.another_sensor_handle_indices = to_torch(another_sensor_handles, dtype=torch.int64, device=self.device)
        self.object_sensor_handles_indices = to_torch(object_sensor_handles, dtype=torch.int64, device=self.device)

        object_rb_props = self.gym.get_actor_rigid_body_properties(env_ptr, object_handle)
        self.object_rb_masses = [prop.mass for prop in object_rb_props]

        self.object_init_state = to_torch(
            self.object_init_state, device=self.device, dtype=torch.float
        ).view(self.num_envs, 13)
        self.goal_states = self.object_init_state.clone()
        self.goal_pose = self.goal_states[:, 0:7]
        self.goal_pos = self.goal_states[:, 0:3]
        self.goal_rot = self.goal_states[:, 3:7]
        self.goal_init_state = self.goal_states.clone()
        self.hand_start_states = to_torch(self.hand_start_states, device=self.device).view(
            self.num_envs, 13
        )
        self.another_hand_start_states = to_torch(
            self.another_hand_start_states, device=self.device
        ).view(self.num_envs, 13)

        self.hand_indices = to_torch(self.hand_indices, dtype=torch.long, device=self.device)
        self.another_hand_indices = to_torch(
            self.another_hand_indices, dtype=torch.long, device=self.device
        )

        self.object_indices = to_torch(self.object_indices, dtype=torch.long, device=self.device)
        self.goal_object_indices = to_torch(
            self.goal_object_indices, dtype=torch.long, device=self.device
        )
        self.predict_goal_object_indices = to_torch(
            self.predict_goal_object_indices, dtype=torch.long, device=self.device
        )

        self.table_indices = to_torch(self.table_indices, dtype=torch.long, device=self.device)
        self.support_box_indices = to_torch(
            self.support_box_indices, dtype=torch.long, device=self.device
        )

        self.total_steps = 0
        self.success_buf = torch.zeros_like(self.rew_buf)

    def compute_reward(self, actions):
        pos_reset_thr = self.object_pos_reset
        rot_reset_thr = self.object_rot_reset
        joint_reset_thr = self.object_joint_reset
        (
            self.rew_buf[:],
            self.reset_buf[:],
            self.reset_goal_buf[:],
            self.progress_buf[:],
            self.successes[:],
            self.consecutive_successes[:],
            self.reset_reason,
        ) = compute_hand_reward(
            self.rew_buf,
            self.reset_buf,
            self.reset_goal_buf,
            self.progress_buf,
            self.successes,
            self.consecutive_successes,
            self.object_contacts,
            self.left_contacts,
            self.right_contacts,
            self.dexterous_left_hand_pos,
            self.dexterous_right_hand_pos,
            self.dexterous_left_hand_rot,
            self.dexterous_right_hand_rot,
            self.max_episode_length,
            self.object_base_pos,
            self.object_base_rot,
            self.goal_pos,
            self.goal_rot,
            self.dexterous_left_hand_dof,
            self.dexterous_right_hand_dof,
            self.object_dof,
            self.trans_r,
            self.trans_l,
            self.rot_r_quat,
            self.rot_l_quat,
            self.obj_params,
            self.obj_rot_quat,
            self.dist_reward_scale,
            self.rot_reward_scale,
            self.rot_eps,
            self.actions,
            self.action_penalty_scale,
            self.a_hand_palm_pos,
            self.last_actions,
            self.success_tolerance,
            self.reach_goal_bonus,
            self.fall_dist,
            self.fall_penalty,
            self.right_hand_energy_penalty,
            self.left_hand_energy_penalty,
            self.end_step_buf,
            self.seq_idx_tensor,
            self.max_consecutive_successes,
            self.av_factor,
            (False),
            self.object_joint_tolerate,
            joint_reset_thr,
            pos_reset_thr,
            rot_reset_thr,
            self.obj_pos_reward_coef,
            self.obj_rot_reward_coef,
            self.obj_joint_reward_coef,
            self.obj_pos_deadzone,
            self.obj_rot_deadzone,
            self.energy_penalty_scale,
            self.use_fingertip_reward,
            self.use_hierarchy,
            self.left_fingertip_global,
            self.right_fingertip_global,
            self.left_hand_fingertip_pos_list,
            self.right_hand_fingertip_pos_list,
            self.test_wrist_tracking,
        )
        # Physics blow-ups under stiff contact make the unbounded energy
        # penalty (torque x joint velocity) inject one-step rewards on the
        # order of -1e6, which permanently destroys the PPO value function
        # (seen on xhand microwave 2026-08-29: mean_episode_return -2.7e6).
        # Normal steps stay within roughly [-2, 2], so this clamp only
        # engages during explosions and is inert for all other hands/runs.
        self.rew_buf[:] = torch.clamp(self.rew_buf, -10.0, 10.0)

        if self.disable_early_reset:
            # Keep only the end-of-trajectory reset; failure resets (object
            # deviation, arm contact, fall) are dropped for visualization.
            self.reset_buf[:] = torch.where(
                self.progress_buf >= self.end_step_buf,
                torch.ones_like(self.reset_buf),
                torch.zeros_like(self.reset_buf),
            )

        if self.use_contact_target:
            # Coverage of the predicted contact region minus wrong-contact
            # penalty, on top of the unchanged tracking reward.
            self.rew_buf += self.contact_reward_term
            self.extras['contact_coverage'] = self.contact_cov_metric.mean()
            self.extras['contact_penalty'] = self.contact_pen_metric.mean()

        if self.wrist_rot_penalty_enable and (
            self.wrist_rot_rate_coef > 0.0 or self.wrist_pos_rate_coef > 0.0
        ):
            # Track the EMA of finished-episode returns (pre-penalty) and
            # latch the penalty on only after takeoff (EMA > gate), so runs
            # that have not learned to grasp keep the exact original reward.
            self.episode_return_buf += self.rew_buf
            done = self.reset_buf.bool()
            if torch.any(done):
                finished = self.episode_return_buf[done].mean().item()
                self.mean_episode_return = (
                    0.99 * self.mean_episode_return + 0.01 * finished
                )
                self.episode_return_buf[done] = 0.0
            if (
                not self.wrist_penalty_active
                and self.mean_episode_return > self.wrist_rot_reward_gate
            ):
                self.wrist_penalty_active = True
                self.wrist_penalty_gate_step = self.total_steps
            ramp_frac = 0.0
            if self.wrist_penalty_active:
                ramp = max(1, self.wrist_rot_ramp_steps)
                ramp_frac = min(
                    1.0,
                    float(self.total_steps - self.wrist_penalty_gate_step) / ramp,
                )
                # last_actions still holds the previous step (updated below).
                nd = self.num_dexterous_hand_dofs
                wrist_rot_rate = torch.sum(
                    (self.actions[:, 3:6] - self.last_actions[:, 3:6]) ** 2, dim=-1
                ) + torch.sum(
                    (self.actions[:, nd + 3 : nd + 6]
                     - self.last_actions[:, nd + 3 : nd + 6]) ** 2,
                    dim=-1,
                )
                wrist_pos_rate = torch.sum(
                    (self.actions[:, 0:3] - self.last_actions[:, 0:3]) ** 2, dim=-1
                ) + torch.sum(
                    (self.actions[:, nd : nd + 3]
                     - self.last_actions[:, nd : nd + 3]) ** 2,
                    dim=-1,
                )
                self.rew_buf -= ramp_frac * (
                    self.wrist_rot_rate_coef * wrist_rot_rate
                    + self.wrist_pos_rate_coef * wrist_pos_rate
                )
                self.extras['wrist_rot_rate'] = wrist_rot_rate.mean()
                self.extras['wrist_pos_rate'] = wrist_pos_rate.mean()
            self.extras['wrist_rot_rate_coef'] = ramp_frac * self.wrist_rot_rate_coef
            self.extras['wrist_pos_rate_coef'] = ramp_frac * self.wrist_pos_rate_coef
            self.extras['mean_episode_return'] = self.mean_episode_return

        self.last_actions = self.actions.clone()

        self.extras['successes'] = self.successes
        self.extras['consecutive_successes'] = self.consecutive_successes

        self.total_steps += 1

        if self.print_reset_metrics:
            metric_seq = self.seq_idx_tensor.view(-1).long()
            target_idx = torch.clamp(self.progress_buf.long(), max=self.obj_params.shape[1] - 1)
            target_pos = self.obj_params[metric_seq, target_idx, 4:7]
            target_rot = self.obj_rot_quat[metric_seq, target_idx]
            step_pos_err = torch.linalg.vector_norm(self.object_base_pos - target_pos, dim=-1)
            quat_dot = torch.sum(self.object_base_rot * target_rot, dim=-1).abs().clamp(max=1.0)
            step_rot_err = 2.0 * torch.acos(quat_dot)
            step_joint_err = torch.abs(self.object_dof_pos[:, 0] - self.obj_params[metric_seq, target_idx, 0])
            self.episode_obj_pos_err_sum += step_pos_err
            self.episode_obj_rot_err_sum += step_rot_err
            self.episode_obj_joint_err_sum += step_joint_err
            metric_done_ids = torch.nonzero(self.reset_buf, as_tuple=False).squeeze(-1)
            for env_id in metric_done_ids.tolist():
                frames = int(self.progress_buf[env_id].item())
                denom = max(frames, 1)
                print(
                    f"[reset-metrics] env={env_id} frames={frames} "
                    f"obj_pos_err_cm={self.episode_obj_pos_err_sum[env_id].item() / denom * 100.0:.2f} "
                    f"obj_rot_err_deg={np.degrees(self.episode_obj_rot_err_sum[env_id].item() / denom):.2f} "
                    f"obj_joint_err_deg={np.degrees(self.episode_obj_joint_err_sum[env_id].item() / denom):.2f}"
                )
            if metric_done_ids.numel() > 0:
                self.episode_obj_pos_err_sum[metric_done_ids] = 0.0
                self.episode_obj_rot_err_sum[metric_done_ids] = 0.0
                self.episode_obj_joint_err_sum[metric_done_ids] = 0.0

        if self.print_reset_reason and hasattr(self, "reset_reason"):
            done_mask = self.reset_buf.bool()
            if torch.any(done_mask):
                # Mask reasons to envs that actually reset this step (a
                # disable_early_reset override can drop failure resets).
                reason = self.reset_reason.clone()
                reason[~done_mask] = 0
                names = {
                    1: "object-fell", 2: "object-pos", 3: "object-rot",
                    4: "object-joint", 5: "left-contact", 6: "right-contact",
                    7: "timeout", 0: "other",
                }
                parts = []
                detail = []
                for code in (1, 2, 3, 4, 5, 6, 7, 0):
                    ids = torch.nonzero(reason == code, as_tuple=False).squeeze(-1)
                    if ids.numel() == 0:
                        continue
                    parts.append(f"{names[code]}x{ids.numel()}")
                    if self.num_envs <= 32:
                        detail.append(f"{names[code]}->{ids.tolist()}")
                msg = f"[reset] step {int(self.total_steps)}: " + ", ".join(parts)
                if detail:
                    msg += "  (" + " ".join(detail) + ")"
                print(msg)

        if self.print_success_stat:
            self.total_resets = self.total_resets + self.reset_buf.sum()
            direct_average_successes = self.total_successes + self.successes.sum()
            self.total_successes = self.total_successes + (self.successes * self.reset_buf).sum()

            # The direct average shows the overall result more quickly, but slightly undershoots long term
            # policy performance.
            print(
                "Direct average consecutive successes = {:.1f}".format(
                    direct_average_successes / (self.total_resets + self.num_envs)
                )
            )
            if self.total_resets > 0:
                print(
                    "Post-Reset average consecutive successes = {:.1f}".format(
                        self.total_successes / self.total_resets
                    )
                )

    def compute_observations(self):
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)
        self.gym.refresh_dof_force_tensor(self.sim)

        self.dexterous_right_hand_base_pos = self.root_state_tensor[self.hand_indices, 0:3]
        self.dexterous_right_hand_base_rot = self.root_state_tensor[self.hand_indices, 3:7]

        self.dexterous_left_hand_base_pos = self.root_state_tensor[self.another_hand_indices, 0:3]
        self.dexterous_left_hand_base_rot = self.root_state_tensor[self.another_hand_indices, 3:7]

        self.object_base_pos = self.root_state_tensor[self.object_indices, 0:3]
        self.object_base_rot = self.root_state_tensor[self.object_indices, 3:7]

        self.dexterous_right_hand_pos = self.rigid_body_states[:, self.right_hand_state_index, 0:3]
        self.dexterous_right_hand_rot = self.rigid_body_states[:, self.right_hand_state_index, 3:7]
        self.dexterous_right_hand_linvel = self.rigid_body_states[:, self.right_hand_state_index, 7:10]
        self.dexterous_right_hand_angvel = self.rigid_body_states[:, self.right_hand_state_index, 10:13]

        self.dexterous_left_hand_pos = self.rigid_body_states[:, self.left_hand_state_index, 0:3]
        self.dexterous_left_hand_rot = self.rigid_body_states[:, self.left_hand_state_index, 3:7]
        self.dexterous_left_hand_linvel = self.rigid_body_states[:, self.left_hand_state_index, 7:10]
        self.dexterous_left_hand_angvel = self.rigid_body_states[:, self.left_hand_state_index, 10:13]

        self.a_hand_palm_pos = self.dexterous_left_hand_pos.clone()
        
        self.object_pose = self.root_state_tensor[self.object_indices, 0:7]
        self.object_pos = self.root_state_tensor[self.object_indices, 0:3]
        self.object_rot = self.root_state_tensor[self.object_indices, 3:7]
        self.object_linvel = self.root_state_tensor[self.object_indices, 7:10]
        self.object_angvel = self.root_state_tensor[self.object_indices, 10:13]

        self.object_bottom_pose = self.rigid_body_states[:, self.num_dexterous_hand_bodies*2 + 0, 0:7]
        self.object_bottom_pos = self.rigid_body_states[:, self.num_dexterous_hand_bodies*2 + 0, 0:3]
        self.object_bottom_rot = self.rigid_body_states[:, self.num_dexterous_hand_bodies*2 + 0, 3:7]
        
        self.object_bottom_rot = quaternion_multiply(self.object_bottom_rot, self.sim_to_real_object_quaternion)
        self.object_bottom_pos = self.object_bottom_pos + quat_apply(self.object_bottom_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * 0.08)
        self.object_bottom_pos = self.object_bottom_pos + quat_apply(self.object_bottom_rot, to_torch([0, 1, 0], device=self.device).repeat(self.num_envs, 1) * 0.13)
        self.object_bottom_pos = self.object_bottom_pos + quat_apply(self.object_bottom_rot, to_torch([1, 0, 0], device=self.device).repeat(self.num_envs, 1) * -0.03)
        
        self.object_top_pose = self.rigid_body_states[:, self.num_dexterous_hand_bodies*2 + 1, 0:7]
        self.object_top_pos = self.rigid_body_states[:, self.num_dexterous_hand_bodies*2 + 1, 0:3]
        self.object_top_rot = self.rigid_body_states[:, self.num_dexterous_hand_bodies*2 + 1, 3:7]

        self.object_top_rot = quaternion_multiply(self.object_top_rot, self.sim_to_real_object_quaternion)
        self.object_top_pos = self.object_top_pos + quat_apply(self.object_top_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * 0.08)
        self.object_top_pos = self.object_top_pos + quat_apply(self.object_top_rot, to_torch([0, 1, 0], device=self.device).repeat(self.num_envs, 1) * 0.13)
        self.object_top_pos = self.object_top_pos + quat_apply(self.object_top_rot, to_torch([1, 0, 0], device=self.device).repeat(self.num_envs, 1) * 0.03)

        self.dexterous_right_hand_dof = self.dexterous_hand_dof_pos.clone()
        self.dexterous_left_hand_dof = self.dexterous_hand_another_dof_pos.clone()
        self.object_dof = self.object_dof_pos.clone()

        self.goal_pose = self.goal_states[:, 0:7]
        self.goal_pos = self.goal_states[:, 0:3]
        self.goal_rot = self.goal_states[:, 3:7]
        
        # right hand finger
        if self.used_hand_type in ["shadow", "xhand", "schunk", "ability"]:
            self.dexterous_right_hand_pos = self.dexterous_right_hand_pos + quat_apply(self.dexterous_right_hand_rot, to_torch([0, 1, 0], device=self.device).repeat(self.num_envs, 1) * self.hand_base_offset).clone()
            a = quaternion_to_rotation_matrix(self.dexterous_right_hand_rot)
            c = a @ self.r2
            self.dexterous_right_hand_rot = rotation_matrix_to_quaternion(c)
            
            self.dexterous_left_hand_pos = self.dexterous_left_hand_pos + quat_apply(self.dexterous_left_hand_rot, to_torch([0, 1, 0], device=self.device).repeat(self.num_envs, 1) * self.hand_base_offset).clone()
            a = quaternion_to_rotation_matrix(self.dexterous_left_hand_rot)
            c = a @ self.r2
            self.dexterous_left_hand_rot = rotation_matrix_to_quaternion(c)
        
            self.right_hand_ff_pos = self.rigid_body_states[:, self.hand_fingertip_index[0], 0:3]
            self.right_hand_ff_rot = self.rigid_body_states[:, self.hand_fingertip_index[0], 3:7]
            self.right_hand_ff_pos = self.right_hand_ff_pos + quat_apply(self.right_hand_ff_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.right_hand_lf_pos = self.rigid_body_states[:, self.hand_fingertip_index[1], 0:3]
            self.right_hand_lf_rot = self.rigid_body_states[:, self.hand_fingertip_index[1], 3:7]
            self.right_hand_lf_pos = self.right_hand_lf_pos + quat_apply(self.right_hand_lf_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.right_hand_mf_pos = self.rigid_body_states[:, self.hand_fingertip_index[2], 0:3]
            self.right_hand_mf_rot = self.rigid_body_states[:, self.hand_fingertip_index[2], 3:7]
            self.right_hand_mf_pos = self.right_hand_mf_pos + quat_apply(self.right_hand_mf_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.right_hand_rf_pos = self.rigid_body_states[:, self.hand_fingertip_index[3], 0:3]
            self.right_hand_rf_rot = self.rigid_body_states[:, self.hand_fingertip_index[3], 3:7]
            self.right_hand_rf_pos = self.right_hand_rf_pos + quat_apply(self.right_hand_rf_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.right_hand_th_pos = self.rigid_body_states[:, self.hand_fingertip_index[4], 0:3]
            self.right_hand_th_rot = self.rigid_body_states[:, self.hand_fingertip_index[4], 3:7]
            self.right_hand_th_pos = self.right_hand_th_pos + quat_apply(self.right_hand_th_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)

            self.right_hand_ff_state = self.rigid_body_states[:, self.hand_fingertip_index[0], 0:13]
            self.right_hand_lf_state = self.rigid_body_states[:, self.hand_fingertip_index[1], 0:13]
            self.right_hand_mf_state = self.rigid_body_states[:, self.hand_fingertip_index[2], 0:13]
            self.right_hand_rf_state = self.rigid_body_states[:, self.hand_fingertip_index[3], 0:13]
            self.right_hand_th_state = self.rigid_body_states[:, self.hand_fingertip_index[4], 0:13]

            self.left_hand_ff_pos = self.rigid_body_states[:, self.hand_fingertip_index[0] + self.num_dexterous_hand_bodies, 0:3]
            self.left_hand_ff_rot = self.rigid_body_states[:, self.hand_fingertip_index[0] + self.num_dexterous_hand_bodies, 3:7]
            self.left_hand_ff_pos = self.left_hand_ff_pos + quat_apply(self.left_hand_ff_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.left_hand_lf_pos = self.rigid_body_states[:, self.hand_fingertip_index[1] + self.num_dexterous_hand_bodies, 0:3]
            self.left_hand_lf_rot = self.rigid_body_states[:, self.hand_fingertip_index[1] + self.num_dexterous_hand_bodies, 3:7]
            self.left_hand_lf_pos = self.left_hand_lf_pos + quat_apply(self.left_hand_lf_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.left_hand_mf_pos = self.rigid_body_states[:, self.hand_fingertip_index[2] + self.num_dexterous_hand_bodies, 0:3]
            self.left_hand_mf_rot = self.rigid_body_states[:, self.hand_fingertip_index[2] + self.num_dexterous_hand_bodies, 3:7]
            self.left_hand_mf_pos = self.left_hand_mf_pos + quat_apply(self.left_hand_mf_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.left_hand_rf_pos = self.rigid_body_states[:, self.hand_fingertip_index[3] + self.num_dexterous_hand_bodies, 0:3]
            self.left_hand_rf_rot = self.rigid_body_states[:, self.hand_fingertip_index[3] + self.num_dexterous_hand_bodies, 3:7]
            self.left_hand_rf_pos = self.left_hand_rf_pos + quat_apply(self.left_hand_rf_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.left_hand_th_pos = self.rigid_body_states[:, self.hand_fingertip_index[4] + self.num_dexterous_hand_bodies, 0:3]
            self.left_hand_th_rot = self.rigid_body_states[:, self.hand_fingertip_index[4] + self.num_dexterous_hand_bodies, 3:7]
            self.left_hand_th_pos = self.left_hand_th_pos + quat_apply(self.left_hand_th_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)

            self.left_hand_ff_state = self.rigid_body_states[:, self.hand_fingertip_index[0] + self.num_dexterous_hand_bodies, 0:13]
            self.left_hand_lf_state = self.rigid_body_states[:, self.hand_fingertip_index[1] + self.num_dexterous_hand_bodies, 0:13]
            self.left_hand_mf_state = self.rigid_body_states[:, self.hand_fingertip_index[2] + self.num_dexterous_hand_bodies, 0:13]
            self.left_hand_rf_state = self.rigid_body_states[:, self.hand_fingertip_index[3] + self.num_dexterous_hand_bodies, 0:13]
            self.left_hand_th_state = self.rigid_body_states[:, self.hand_fingertip_index[4] + self.num_dexterous_hand_bodies, 0:13]

        elif self.is_allegro_like:
            self.dexterous_right_hand_pos = self.dexterous_right_hand_pos + quat_apply(self.dexterous_right_hand_rot, to_torch([0, 1, 0], device=self.device).repeat(self.num_envs, 1) * self.hand_base_offset).clone()
            a = quaternion_to_rotation_matrix(self.dexterous_right_hand_rot)
            c = a @ self.r2
            self.dexterous_right_hand_rot = rotation_matrix_to_quaternion(c)
            
            self.dexterous_left_hand_pos = self.dexterous_left_hand_pos + quat_apply(self.dexterous_left_hand_rot, to_torch([0, 1, 0], device=self.device).repeat(self.num_envs, 1) * self.hand_base_offset).clone()
            a = quaternion_to_rotation_matrix(self.dexterous_left_hand_rot)
            c = a @ self.r2
            self.dexterous_left_hand_rot = rotation_matrix_to_quaternion(c)
        
            self.right_hand_ff_pos = self.rigid_body_states[:, self.right_fingertip_indices[0], 0:3]
            self.right_hand_ff_rot = self.rigid_body_states[:, self.right_fingertip_indices[0], 3:7]
            self.right_hand_ff_pos = self.right_hand_ff_pos + quat_apply(self.right_hand_ff_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.right_hand_mf_pos = self.rigid_body_states[:, self.right_fingertip_indices[1], 0:3]
            self.right_hand_mf_rot = self.rigid_body_states[:, self.right_fingertip_indices[1], 3:7]
            self.right_hand_mf_pos = self.right_hand_mf_pos + quat_apply(self.right_hand_mf_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.right_hand_rf_pos = self.rigid_body_states[:, self.right_fingertip_indices[2], 0:3]
            self.right_hand_rf_rot = self.rigid_body_states[:, self.right_fingertip_indices[2], 3:7]
            self.right_hand_rf_pos = self.right_hand_rf_pos + quat_apply(self.right_hand_rf_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.right_hand_th_pos = self.rigid_body_states[:, self.right_fingertip_indices[3], 0:3]
            self.right_hand_th_rot = self.rigid_body_states[:, self.right_fingertip_indices[3], 3:7]
            self.right_hand_th_pos = self.right_hand_th_pos + quat_apply(self.right_hand_th_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.right_hand_lf_pos = self.right_hand_rf_pos
            self.right_hand_lf_rot = self.right_hand_rf_rot

            self.right_hand_ff_state = self.rigid_body_states[:, self.right_fingertip_indices[0], 0:13]
            self.right_hand_mf_state = self.rigid_body_states[:, self.right_fingertip_indices[1], 0:13]
            self.right_hand_rf_state = self.rigid_body_states[:, self.right_fingertip_indices[2], 0:13]
            self.right_hand_th_state = self.rigid_body_states[:, self.right_fingertip_indices[3], 0:13]
            self.right_hand_lf_state = self.right_hand_rf_state

            self.left_hand_ff_pos = self.rigid_body_states[:, self.left_fingertip_indices[0], 0:3]
            self.left_hand_ff_rot = self.rigid_body_states[:, self.left_fingertip_indices[0], 3:7]
            self.left_hand_ff_pos = self.left_hand_ff_pos + quat_apply(self.left_hand_ff_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.left_hand_mf_pos = self.rigid_body_states[:, self.left_fingertip_indices[1], 0:3]
            self.left_hand_mf_rot = self.rigid_body_states[:, self.left_fingertip_indices[1], 3:7]
            self.left_hand_mf_pos = self.left_hand_mf_pos + quat_apply(self.left_hand_mf_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.left_hand_rf_pos = self.rigid_body_states[:, self.left_fingertip_indices[2], 0:3]
            self.left_hand_rf_rot = self.rigid_body_states[:, self.left_fingertip_indices[2], 3:7]
            self.left_hand_rf_pos = self.left_hand_rf_pos + quat_apply(self.left_hand_rf_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.left_hand_th_pos = self.rigid_body_states[:, self.left_fingertip_indices[3], 0:3]
            self.left_hand_th_rot = self.rigid_body_states[:, self.left_fingertip_indices[3], 3:7]
            self.left_hand_th_pos = self.left_hand_th_pos + quat_apply(self.left_hand_th_rot, to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * self.hand_fingertip_offset)
            self.left_hand_lf_pos = self.left_hand_rf_pos
            self.left_hand_lf_rot = self.left_hand_rf_rot

            self.left_hand_ff_state = self.rigid_body_states[:, self.left_fingertip_indices[0], 0:13]
            self.left_hand_mf_state = self.rigid_body_states[:, self.left_fingertip_indices[1], 0:13]
            self.left_hand_rf_state = self.rigid_body_states[:, self.left_fingertip_indices[2], 0:13]
            self.left_hand_th_state = self.rigid_body_states[:, self.left_fingertip_indices[3], 0:13]
            self.left_hand_lf_state = self.left_hand_rf_state

        self.right_hand_fingertip_pos_list[0] = self.right_hand_th_pos
        self.right_hand_fingertip_pos_list[1] = self.right_hand_ff_pos
        self.right_hand_fingertip_pos_list[2] = self.right_hand_mf_pos
        self.right_hand_fingertip_pos_list[3] = self.right_hand_rf_pos
        self.right_hand_fingertip_pos_list[4] = self.right_hand_lf_pos

        self.left_hand_fingertip_pos_list[0] = self.left_hand_th_pos
        self.left_hand_fingertip_pos_list[1] = self.left_hand_ff_pos
        self.left_hand_fingertip_pos_list[2] = self.left_hand_mf_pos
        self.left_hand_fingertip_pos_list[3] = self.left_hand_rf_pos
        self.left_hand_fingertip_pos_list[4] = self.left_hand_lf_pos
        
        # generate random values
        self.right_hand_dof_vel_finite_diff = self.dexterous_hand_dof_vel[:, 6:self.num_dexterous_hand_dofs].clone()
        self.left_hand_dof_vel_finite_diff = self.dexterous_hand_another_dof_vel[:, 6:self.num_dexterous_hand_dofs].clone()
        self.right_hand_dof_torque = self.dof_force_tensor[:, 6:self.num_dexterous_hand_dofs].clone()
        self.left_hand_dof_torque = self.dof_force_tensor[:, self.num_dexterous_hand_dofs+6:self.num_dexterous_hand_dofs*2].clone()

        self.right_hand_energy_penalty = ((self.right_hand_dof_torque * self.right_hand_dof_vel_finite_diff).sum(-1)) ** 2
        self.left_hand_energy_penalty = ((self.left_hand_dof_torque * self.left_hand_dof_vel_finite_diff).sum(-1)) ** 2

        contacts = self.contact_tensor.reshape(self.num_envs, -1, 3)  # 39+27
        
        self.object_contacts = contacts[:, self.object_sensor_handles_indices, :]  # 12
        self.object_contacts = torch.norm(self.object_contacts, dim=-1)
        self.object_contacts = torch.where(self.object_contacts >= 0.1, 1.0, 0.0)
        
        self.right_contacts = contacts[:, self.sensor_handle_indices, :]  # 12
        self.right_contacts = torch.norm(self.right_contacts, dim=-1)
        self.right_contacts = torch.where(self.right_contacts >= 0.1, 1.0, 0.0)

        self.left_contacts = contacts[:, self.another_sensor_handle_indices, :]  # 12
        self.left_contacts = torch.norm(self.left_contacts, dim=-1)
        self.left_contacts = torch.where(self.left_contacts >= 0.1, 1.0, 0.0)

        self.all_contact = torch.norm(self.contact_tensor.reshape(self.num_envs, -1, 3), dim=-1)
        self.all_contact = torch.where(self.all_contact >= 0.1, 1.0, 0.0)
        
        rand_floats = torch_rand_float(-1.0, 1.0, (self.num_envs, 63), device=self.device)

        if self.use_contact_target:
            self._update_contact_targets()
        self.compute_sim2real_asymmetric_obs(rand_floats)
        self.compute_sim2real_observation(rand_floats)

    def compute_sim2real_observation(self, rand_floats):
        if self.train_teacher_policy:
            self.obs_buf = self.states_buf.clone()

    def compute_sim2real_asymmetric_obs(self, rand_floats):
        # visualize
        self.states_buf[:, 0 : self.num_dexterous_hand_dofs] = unscale(
            self.dexterous_hand_dof_pos[:, 0 : self.num_dexterous_hand_dofs],
            self.dexterous_hand_dof_lower_limits[0 : self.num_dexterous_hand_dofs],
            self.dexterous_hand_dof_upper_limits[0 : self.num_dexterous_hand_dofs],
        )
        self.states_buf[:, self.num_dexterous_hand_dofs : 2 * self.num_dexterous_hand_dofs] = unscale(
            self.dexterous_hand_another_dof_pos[:, 0 : self.num_dexterous_hand_dofs],
            self.dexterous_hand_dof_lower_limits[0 : self.num_dexterous_hand_dofs],
            self.dexterous_hand_dof_upper_limits[0 : self.num_dexterous_hand_dofs],
        )

        self.states_buf[:, 84:87] = self.dexterous_right_hand_linvel
        self.states_buf[:, 87:90] = self.dexterous_right_hand_angvel
        self.states_buf[:, 90:93] = self.dexterous_left_hand_linvel
        self.states_buf[:, 93:96] = self.dexterous_left_hand_angvel

        self.states_buf[:, 96:99] = self.dexterous_right_hand_pos
        self.states_buf[:, 99:103] = self.dexterous_right_hand_rot

        self.states_buf[:, 103:106] = self.dexterous_left_hand_pos
        self.states_buf[:, 106:110] = self.dexterous_left_hand_rot

        self.states_buf[:, 110:117] = self.object_pose
        self.states_buf[:, 117:120] = self.object_linvel
        self.states_buf[:, 120:123] = self.object_angvel

        self.states_buf[:, 123:126] = self.object_pos - self.obj_params[
            self.seq_idx_tensor, self.progress_buf, 4:7
        ].squeeze(0)
        
        self.states_buf[:, 126:133] = self.object_bottom_pose
        self.states_buf[:, 133:134] = self.object_dof_pos
        self.states_buf[:, 134:141] = self.object_top_pose
        
        skip_frame = 1
        for i in range(10):
            self.states_buf[:, 144 + 22 * i : 147 + 22 * i] = self.obj_params[
                self.seq_idx_tensor, self.progress_buf + i*skip_frame, 4:7
            ].squeeze(0)
            self.states_buf[:, 147 + 22 * i : 151 + 22 * i] = self.obj_rot_quat[
                self.seq_idx_tensor, self.progress_buf + i*skip_frame
            ].squeeze(0)
            self.states_buf[:, 151 + 22 * i : 154 + 22 * i] = self.trans_l[
                self.seq_idx_tensor, self.progress_buf + i*skip_frame
            ].squeeze(0)
            self.states_buf[:, 154 + 22 * i : 158 + 22 * i] = self.rot_l_quat[
                self.seq_idx_tensor, self.progress_buf + i*skip_frame
            ].squeeze(0)
            self.states_buf[:, 158 + 22 * i : 161 + 22 * i] = self.trans_r[
                self.seq_idx_tensor, self.progress_buf + i*skip_frame
            ].squeeze(0)
            self.states_buf[:, 161 + 22 * i : 165 + 22 * i] = self.rot_r_quat[
                self.seq_idx_tensor, self.progress_buf + i*skip_frame
            ].squeeze(0)
            self.states_buf[:, 165 + 22 * i : 166 + 22 * i] = self.obj_params[
                self.seq_idx_tensor, self.progress_buf + i*skip_frame, 0:1
            ].squeeze(0)

        self.index_after_future_frame = 166 + 22 * 9
        
        self.states_buf[:, self.index_after_future_frame:self.index_after_future_frame+1] = self.object_dof - self.obj_params[
            self.seq_idx_tensor, self.progress_buf, 0:1
        ].squeeze(0)
        
        if self.used_hand_type in ["shadow", "xhand", "schunk", "ability"]:
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 0 : self.index_after_future_frame+1 + 13 * 1] = self.left_hand_ff_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 1 : self.index_after_future_frame+1 + 13 * 2] = self.left_hand_lf_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 2 : self.index_after_future_frame+1 + 13 * 3] = self.left_hand_mf_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 3 : self.index_after_future_frame+1 + 13 * 4] = self.left_hand_rf_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 4 : self.index_after_future_frame+1 + 13 * 5] = self.left_hand_th_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 5 : self.index_after_future_frame+1 + 13 * 6] = self.right_hand_ff_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 6 : self.index_after_future_frame+1 + 13 * 7] = self.right_hand_lf_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 7 : self.index_after_future_frame+1 + 13 * 8] = self.right_hand_mf_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 8 : self.index_after_future_frame+1 + 13 * 9] = self.right_hand_rf_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 9 : self.index_after_future_frame+1 + 13 * 10] = self.right_hand_th_state
            
        elif self.is_allegro_like:
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 0 : self.index_after_future_frame+1 + 13 * 1] = self.left_hand_ff_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 1 : self.index_after_future_frame+1 + 13 * 2] = self.left_hand_lf_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 3 : self.index_after_future_frame+1 + 13 * 4] = self.left_hand_rf_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 4 : self.index_after_future_frame+1 + 13 * 5] = self.left_hand_th_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 5 : self.index_after_future_frame+1 + 13 * 6] = self.right_hand_ff_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 6 : self.index_after_future_frame+1 + 13 * 7] = self.right_hand_lf_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 8 : self.index_after_future_frame+1 + 13 * 9] = self.right_hand_rf_state
            self.states_buf[:, self.index_after_future_frame+1 + 13 * 9 : self.index_after_future_frame+1 + 13 * 10] = self.right_hand_th_state

        self.states_buf[:, self.index_after_future_frame+1 + 13 * 10: self.index_after_future_frame+1 + 13 * 10 + self.all_contact.shape[1]] = self.all_contact

        if self.use_contact_target:
            # Predicted-contact target block (appended at 571): hand-centered
            # BPS of the target region (32/hand) + per-hand centroid-relative
            # vector and validity flag (4/hand).
            base = (
                self.index_after_future_frame + 1 + 13 * 10 + self.all_contact.shape[1]
            )
            channels = 2 * self.contact_bps_channels
            self.states_buf[:, base : base + channels] = self.contact_bps_obs
            self.states_buf[:, base + channels : base + channels + 8] = (
                self.contact_summary_obs
            )

    def reset(self, env_ids, goal_env_ids):
        if self.randomize:
            self.apply_randomizations(self.randomization_params)

        self.perturb_direction[env_ids] = torch_rand_float(
            -1, 1, (len(env_ids), 6), device=self.device
        ).squeeze(-1)

        # reset object
        self.root_state_tensor[self.object_indices[env_ids]] = self.object_init_state[
            env_ids
        ].clone()
        self.root_state_tensor[self.hand_indices[env_ids]] = self.hand_start_states[env_ids].clone()
        self.root_state_tensor[self.another_hand_indices[env_ids]] = self.another_hand_start_states[
            env_ids
        ].clone()

        self.object_pose_for_open_loop[env_ids] = self.root_state_tensor[
            self.object_indices[env_ids], 0:7
        ].clone()

        object_indices = torch.unique(
            torch.cat(
                [
                    self.object_indices[env_ids],
                    self.goal_object_indices[env_ids],
                    self.table_indices[env_ids],
                    self.support_box_indices[env_ids],
                    self.goal_object_indices[goal_env_ids],
                ]
            ).to(torch.int32)
        )
        
        # reset shadow hand
        pos = self.dexterous_hand_default_dof_pos
        another_pos = self.another_dexterous_hand_default_dof_pos

        self.dexterous_hand_dof_pos[env_ids, :] = pos
        self.dexterous_hand_another_dof_pos[env_ids, :] = another_pos

        self.dexterous_hand_dof_vel[env_ids, :] = self.dexterous_hand_dof_default_vel
        self.dexterous_hand_another_dof_vel[env_ids, :] = self.dexterous_hand_dof_default_vel

        self.prev_targets[env_ids, : self.num_dexterous_hand_dofs] = pos
        self.cur_targets[env_ids, : self.num_dexterous_hand_dofs] = pos

        self.prev_targets[
            env_ids, self.num_dexterous_hand_dofs : self.num_dexterous_hand_dofs * 2
        ] = another_pos
        self.cur_targets[
            env_ids, self.num_dexterous_hand_dofs : self.num_dexterous_hand_dofs * 2
        ] = another_pos

        # reset object
        self.object_dof_pos[env_ids, :] = self.object_default_dof_pos
        self.object_dof_vel[env_ids, :] = torch.zeros_like(self.object_dof_vel[env_ids, :])

        self.prev_targets[env_ids, 2 * self.num_dexterous_hand_dofs :] = self.object_default_dof_pos
        self.cur_targets[env_ids, 2 * self.num_dexterous_hand_dofs :] = self.object_default_dof_pos

        hand_indices = self.hand_indices[env_ids].to(torch.int32)
        another_hand_indices = self.another_hand_indices[env_ids].to(torch.int32)
        all_hand_indices = torch.unique(
            torch.cat(
                [
                    hand_indices,
                    another_hand_indices,
                    self.object_indices[env_ids],
                    self.goal_object_indices[env_ids],
                ]
            ).to(torch.int32)
        )

        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(all_hand_indices),
            len(all_hand_indices),
        )

        self.gym.set_dof_position_target_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.prev_targets),
            gymtorch.unwrap_tensor(all_hand_indices),
            len(all_hand_indices),
        )

        all_indices = torch.unique(torch.cat([all_hand_indices, object_indices]).to(torch.int32))

        self.init_step = 0
        self.end_step_buf[env_ids] = self.init_step + self.tracking_steps

        self.r_pos_global_init[env_ids] = self.trans_r[env_ids, 0]
        self.r_rot_global_init[env_ids] = self.rot_r_quat[env_ids, 0]
        self.l_pos_global_init[env_ids] = self.trans_l[env_ids, 0]
        self.l_rot_global_init[env_ids] = self.rot_l_quat[env_ids, 0]
        self.obj_pos_global_init[env_ids] = self.obj_params[env_ids, 0, 4:7]
        self.obj_rot_global_init[env_ids] = self.obj_rot_quat[env_ids, 0, 0:4]

        self.root_state_tensor[self.object_indices[env_ids], 0:3] = self.obj_pos_global_init[
            env_ids
        ]
        self.root_state_tensor[self.object_indices[env_ids], 3:7] = self.obj_rot_global_init[
            env_ids
        ]
        self.root_state_tensor[self.object_indices[env_ids], 7:10] = 0
        self.root_state_tensor[self.object_indices[env_ids], 10:13] = 0

        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_state_tensor),
            gymtorch.unwrap_tensor(all_indices),
            len(all_indices),
        )
        self.object_pose_for_open_loop[env_ids] = self.root_state_tensor[
            self.object_indices[env_ids], 0:7
        ].clone()

        # post reset
        self.progress_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        self.successes[env_ids] = 0
        self.last_actions[env_ids] = torch.zeros_like(self.actions[env_ids])
        if self.test_wrist_tracking:
            self.wrist_tracking_home_pose_captured[env_ids] = False
            self.wrist_tracking_approach_buf[env_ids] = 0

    def pre_physics_step(self, actions):
        self.actions = actions.clone().to(self.device)

        env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        goal_env_ids = self.reset_goal_buf.nonzero(as_tuple=False).squeeze(-1)

        if len(env_ids) > 0:
            self.reset(env_ids, goal_env_ids)
            # NOTE (2026-08-30): do NOT zero self.actions for freshly reset
            # envs here. It was tried against the stale-reset-action artifact,
            # but rl_games stores the action IT computed in the rollout buffer
            # while the env would execute zero instead -- every reset step
            # becomes an off-policy sample, and once episodes are short that
            # corruption fraction (1/ep_len) collapses training entirely
            # (notebook xhand: reward 73 -> 8, coverage -> 0 within ~300
            # iters). The stale action stays, as it always has.

        self.r_pos_global = self.trans_r[self.seq_idx_tensor, self.progress_buf].clone().squeeze(0)
        self.r_rot_global = (
            self.rot_r_quat[self.seq_idx_tensor, self.progress_buf].clone().squeeze(0)
        )
        self.l_pos_global = self.trans_l[self.seq_idx_tensor, self.progress_buf].clone().squeeze(0)
        self.l_rot_global = (
            self.rot_l_quat[self.seq_idx_tensor, self.progress_buf].clone().squeeze(0)
        )
        if self.test_wrist_tracking:
            capture = ~self.wrist_tracking_home_pose_captured
            if torch.any(capture):
                self.right_wrist_home_pos[capture] = self.dexterous_right_hand_pos[capture]
                self.right_wrist_home_rot[capture] = self.dexterous_right_hand_rot[capture]
                self.left_wrist_home_pos[capture] = self.dexterous_left_hand_pos[capture]
                self.left_wrist_home_rot[capture] = self.dexterous_left_hand_rot[capture]
                self.right_wrist_home_pos[capture, 2] += self.wrist_home_z_offset
                self.left_wrist_home_pos[capture, 2] += self.wrist_home_z_offset
                self.wrist_tracking_home_pose_captured[capture] = True

            if self.wrist_tracking_approach_steps > 0:
                blend = torch.clamp(
                    self.wrist_tracking_approach_buf.float()
                    / float(self.wrist_tracking_approach_steps),
                    min=0.0,
                    max=1.0,
                ).unsqueeze(-1)
                # Smoothstep starts and finishes with zero Cartesian velocity.
                blend = blend * blend * (3.0 - 2.0 * blend)
                self.r_pos_global = torch.lerp(
                    self.right_wrist_home_pos, self.r_pos_global, blend
                )
                self.l_pos_global = torch.lerp(
                    self.left_wrist_home_pos, self.l_pos_global, blend
                )
                self.r_rot_global = normalized_quat_lerp(
                    self.right_wrist_home_rot, self.r_rot_global, blend
                )
                self.l_rot_global = normalized_quat_lerp(
                    self.left_wrist_home_rot, self.l_rot_global, blend
                )
        self.mano_r_rot_global = (
            self.mano_r_quat[self.seq_idx_tensor, self.progress_buf].clone().squeeze(0)
        )
        self.mano_l_rot_global = (
            self.mano_l_quat[self.seq_idx_tensor, self.progress_buf].clone().squeeze(0)
        )
        self.left_fingertip_global = self.left_fingertip[self.seq_idx_tensor, self.progress_buf].clone().squeeze(0)
        self.right_fingertip_global = (
            self.right_fingertip[self.seq_idx_tensor, self.progress_buf].clone().squeeze(0)
        )
        self.left_middle_finger_global = self.left_middle_finger[self.seq_idx_tensor, self.progress_buf].clone().squeeze(0)
        self.right_middle_finger_global = (
            self.right_middle_finger[self.seq_idx_tensor, self.progress_buf].clone().squeeze(0)
        )
        self.left_joints_global = (
            self.left_joints[self.seq_idx_tensor, self.progress_buf]
            .clone()
            .squeeze(0)
            .view(-1, 21, 3)
        )
        self.right_joints_global = (
            self.right_joints[self.seq_idx_tensor, self.progress_buf]
            .clone()
            .squeeze(0)
            .view(-1, 21, 3)
        )
        if self.show_mano_skeleton:
            self.left_vertices_global = (
                self.left_vertices[self.seq_idx_tensor, self.progress_buf]
                .clone()
                .squeeze(0)
                .view(-1, 778, 3)
            )
            self.right_vertices_global = (
                self.right_vertices[self.seq_idx_tensor, self.progress_buf]
                .clone()
                .squeeze(0)
                .view(-1, 778, 3)
            )

        if self.test_wrist_tracking and self.replay_object_motion:
            object_params_global = self.obj_params[
                self.seq_idx_tensor, self.progress_buf
            ].clone().squeeze(0)
            object_rot_global = self.obj_rot_quat[
                self.seq_idx_tensor, self.progress_buf
            ].clone().squeeze(0)
            self.object_replay_pos_global = object_params_global[:, 4:7].clone()
            self.object_replay_rot_global = object_rot_global.clone()
            self.object_replay_joint_global = object_params_global[:, 0:1].clone()

            # Kinematically replay the demonstrated object root pose. With
            # collisions disabled this is visualization-only and cannot push
            # either robot hand.
            self.root_state_tensor[self.object_indices, 0:3] = object_params_global[:, 4:7]
            self.root_state_tensor[self.object_indices, 3:7] = object_rot_global
            self.root_state_tensor[self.object_indices, 7:13] = 0.0
            object_actor_indices = self.object_indices.to(torch.int32)
            self.gym.set_actor_root_state_tensor_indexed(
                self.sim,
                gymtorch.unwrap_tensor(self.root_state_tensor),
                gymtorch.unwrap_tensor(object_actor_indices),
                len(object_actor_indices),
            )

        self.cur_targets[:, 6 : self.num_dexterous_hand_dofs] = scale(
            self.actions[:, 6:self.num_dexterous_hand_dofs],
            self.dexterous_hand_dof_lower_limits[6 : self.num_dexterous_hand_dofs],
            self.dexterous_hand_dof_upper_limits[6 : self.num_dexterous_hand_dofs],
        )
        self.cur_targets[:, 6 : self.num_dexterous_hand_dofs] = self.act_moving_average * self.cur_targets[:,
                                                                                                    6 : self.num_dexterous_hand_dofs] + (1.0 - self.act_moving_average) * self.prev_targets[:, 6 : self.num_dexterous_hand_dofs]
        self.cur_targets[
            :, self.num_dexterous_hand_dofs + 6 : self.num_dexterous_hand_dofs * 2
        ] = scale(
            self.actions[:, self.num_dexterous_hand_dofs+6:self.num_dexterous_hand_dofs*2],
            self.a_dexterous_hand_dof_lower_limits[6 : self.num_dexterous_hand_dofs],
            self.a_dexterous_hand_dof_upper_limits[6 : self.num_dexterous_hand_dofs],
        )
        self.cur_targets[:,self.num_dexterous_hand_dofs + 6 : self.num_dexterous_hand_dofs * 2] = self.act_moving_average * self.cur_targets[:,
                                                                                                    self.num_dexterous_hand_dofs + 6 : self.num_dexterous_hand_dofs * 2] + (1.0 - self.act_moving_average) * self.prev_targets[:, self.num_dexterous_hand_dofs + 6 : self.num_dexterous_hand_dofs * 2]
        
        if self.test_wrist_tracking and self.replay_object_motion:
            self.cur_targets[
                :, self.num_dexterous_hand_dofs * 2 : self.num_dexterous_hand_dofs * 2 + 1
            ] = self.object_replay_joint_global
        else:
            self.cur_targets[
                :, self.num_dexterous_hand_dofs * 2 : self.num_dexterous_hand_dofs * 2 + 1
            ] = self.object_dof_pos

        right_pos_err = (self.r_pos_global - self.dexterous_right_hand_pos)
        right_target_rot = self.r_rot_global
        right_rot_err = orientation_error(right_target_rot, self.dexterous_right_hand_rot)
        if self.test_wrist_tracking:
            right_rot_err *= self.right_wrist_tracking_rotation_gain
        right_pos_err += self.actions[:, 0:3] * 0.1
        right_rot_err += self.actions[:, 3:6] * 0.2
        
        if self.use_hierarchy:
            right_pos_err = self.actions[:, 0:3] * 0.04
            right_rot_err = self.actions[:, 3:6] * 0.5
            
        right_dpose = torch.cat([right_pos_err, right_rot_err], -1).unsqueeze(-1)
        right_jacobian = self.jacobian_tensor[:, self.hand_base_jacobian_index, :, :6]
        # The right xArm base is pose-aligned once at startup, so the full 6D
        # solver can track orientation without the large initial branch change.
        right_delta = control_ik(
            right_jacobian, self.device, right_dpose, self.num_envs
        )
                
        right_targets = self.dexterous_hand_dof_pos[:, 0:6] + right_delta[:, :6]

        left_pos_err = (self.l_pos_global - self.dexterous_left_hand_pos)
        left_target_rot = self.l_rot_global
        left_rot_err = orientation_error(left_target_rot, self.dexterous_left_hand_rot)
        if self.test_wrist_tracking:
            left_rot_err *= self.wrist_tracking_rotation_gain
        left_pos_err += self.actions[:, self.num_dexterous_hand_dofs:self.num_dexterous_hand_dofs+3] * 0.1
        left_rot_err += self.actions[:, self.num_dexterous_hand_dofs+3:self.num_dexterous_hand_dofs+6] * 0.2
            
        if self.use_hierarchy:
            left_pos_err = self.actions[:, self.num_dexterous_hand_dofs:self.num_dexterous_hand_dofs+3] * 0.04
            left_rot_err = self.actions[:, self.num_dexterous_hand_dofs+3:self.num_dexterous_hand_dofs+6] * 0.5
            
        left_dpose = torch.cat([left_pos_err, left_rot_err], -1).unsqueeze(-1)
        left_jacobian = self.another_jacobian_tensor[
            :, self.hand_base_jacobian_index, :, :6
        ]
        # Full 6D IK is important when approaching from the shared home pose:
        # position-priority IK can only correct a large initial orientation
        # difference in a small null-space and may never join the trajectory.
        left_delta = control_ik(
            left_jacobian, self.device, left_dpose, self.num_envs
        )
        left_targets = self.dexterous_hand_another_dof_pos[:, 0:6] + left_delta[:, :6]

        self.cur_targets[:, :6] = right_targets[:, :6].clone()
        self.cur_targets[:, self.num_dexterous_hand_dofs:self.num_dexterous_hand_dofs+6] = left_targets[:, :6].clone()

        self.cur_targets[:, : self.num_dexterous_hand_dofs] = tensor_clamp(
            self.cur_targets[:, 0 : self.num_dexterous_hand_dofs],
            self.dexterous_hand_dof_lower_limits[:],
            self.dexterous_hand_dof_upper_limits[:],
        )

        self.cur_targets[
            :, self.num_dexterous_hand_dofs : self.num_dexterous_hand_dofs * 2
        ] = tensor_clamp(
            self.cur_targets[:, self.num_dexterous_hand_dofs : self.num_dexterous_hand_dofs * 2],
            self.a_dexterous_hand_dof_lower_limits[:],
            self.a_dexterous_hand_dof_upper_limits[:],
        )

        self.prev_targets[:, :] = self.cur_targets[:, :].clone()

        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.cur_targets))

        if os.environ.get("OBJDEX_JITTER_LOG"):
            self._log_jitter_diag()

        ############################################################
        if self.apply_perturbation:
            rand_floats = torch_rand_float(-1.0, 1.0, (self.num_envs, 3), device=self.device)
            self.apply_forces[:, 31*2 + 0, :] = rand_floats * 20
            self.gym.apply_rigid_body_force_tensors(self.sim, gymtorch.unwrap_tensor(self.apply_forces), gymtorch.unwrap_tensor(self.apply_torque), gymapi.ENV_SPACE)
        #############################################################

    def _log_jitter_diag(self):
        # TEMPORARY diagnostic (enable with OBJDEX_JITTER_LOG=<csv path>):
        # logs per-step action/target deltas vs fingertip contact force for
        # env 0 to tell policy-side chatter apart from solver-side jitter.
        n = self.num_dexterous_hand_dofs
        if not hasattr(self, "_jitter_log_file"):
            self._jitter_log_file = open(os.environ["OBJDEX_JITTER_LOG"], "w", buffering=1)
            self._jitter_log_file.write(
                "step,act_delta_wrist,act_delta_finger,tgt_delta_arm,tgt_delta_finger,"
                "dofvel_arm,dofvel_finger,contact_ftip,contact_total,"
                "act_delta_wrist_pos,act_delta_wrist_rot\n"
            )
            self._jitter_prev_actions = self.actions.clone()
            self._jitter_prev_targets = self.cur_targets.clone()
        act_d = (self.actions - self._jitter_prev_actions)[0]
        tgt_d = (self.cur_targets - self._jitter_prev_targets)[0]
        cf = self.contact_tensor.view(self.num_envs, -1, 3)
        ftip = cf[0, self.right_fingertip_indices].norm(dim=-1).sum()
        total = cf[0].norm(dim=-1).sum()
        self._jitter_log_file.write(
            "%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.3f,%.3f,%.5f,%.5f\n"
            % (
                int(self.progress_buf[0]),
                act_d[0:6].norm(),
                act_d[6:n].norm(),
                tgt_d[0:6].norm(),
                tgt_d[6:n].norm(),
                self.dexterous_hand_dof_vel[0, 0:6].norm(),
                self.dexterous_hand_dof_vel[0, 6:n].norm(),
                ftip,
                total,
                act_d[0:3].norm(),
                act_d[3:6].norm(),
            )
        )
        self._jitter_prev_actions = self.actions.clone()
        self._jitter_prev_targets = self.cur_targets.clone()

    def post_physics_step(self):
        self.progress_buf += 1
        if self.test_wrist_tracking and self.wrist_tracking_approach_steps > 0:
            approaching = (
                self.wrist_tracking_approach_buf
                < self.wrist_tracking_approach_steps
            )
            self.wrist_tracking_approach_buf[approaching] += 1
            # Hold the selected ARCTIC source frame until the robot has reached
            # it from home. Tracking then starts without skipping any frames.
            self.progress_buf[approaching] -= 1
        self.randomize_buf += 1

        self.compute_observations()
        self.compute_reward(self.actions)

        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        if (
            self.test_wrist_tracking
            and self.is_xarm_hand
            and self.align_xarm_bases_to_wrist
            and not self.xarm_bases_aligned
        ):
            self._align_xarm_bases_to_current_wrist_targets()
        if self.viewer is not None and self.test_wrist_tracking:
            self.add_debug_lines(
                self.envs[0],
                self.dexterous_right_hand_pos[0],
                self.dexterous_right_hand_rot[0],
                line_width=3,
            )
            self.add_debug_lines(
                self.envs[0],
                self.dexterous_left_hand_pos[0],
                self.dexterous_left_hand_rot[0],
                line_width=3,
            )
            if self.show_mano_skeleton:
                self.add_mano_mesh_lines(
                    self.envs[0],
                    self.right_vertices_global[0],
                    self.mano_edges_right,
                    [0.1, 0.85, 1.0],
                )
                self.add_mano_mesh_lines(
                    self.envs[0],
                    self.left_vertices_global[0],
                    self.mano_edges_left,
                    [1.0, 0.35, 0.75],
                )

    def _align_xarm_bases_to_current_wrist_targets(self):
        """Translate the left fixed base once; keep the right base on the table."""
        # The right arm now starts from a fixed-base IK solution, so its original
        # table-mounted root pose must not be rotated or translated here.
        left_offset = self.l_pos_global - self.dexterous_left_hand_pos

        self.root_state_tensor[self.another_hand_indices, 0:3] += left_offset
        self.another_hand_start_states[:, 0:3] += left_offset

        actor_indices = self.another_hand_indices.to(torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_state_tensor),
            gymtorch.unwrap_tensor(actor_indices),
            len(actor_indices),
        )
        self.xarm_bases_aligned = True
        print("Kept right xArm base at its original table-mounted pose")
        print("left translation:", left_offset.detach().cpu().tolist())

    @staticmethod
    def _mano_unique_edges(faces):
        """Return each undirected MANO triangle edge exactly once."""
        faces = np.asarray(faces, dtype=np.int64)
        edges = np.concatenate(
            (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0
        )
        return np.unique(np.sort(edges, axis=1), axis=0)

    def add_mano_mesh_lines(self, env, points, edges, color):
        """Draw the actual 778-vertex ARCTIC MANO surface as a wire mesh."""
        points = points.detach().cpu().numpy()
        vertices = np.concatenate((points[edges[:, 0]], points[edges[:, 1]]), axis=1)
        vertices = np.asarray(vertices, dtype=np.float32).reshape(-1)
        line_count = edges.shape[0]
        colors = np.tile(np.asarray(color, dtype=np.float32), (line_count, 1)).reshape(-1)
        self.gym.add_lines(self.viewer, env, line_count, vertices, colors)

    def add_debug_lines(self, env, pos, rot, line_width=1):
        # Reference (human/MANO) axes are shorter; actual robot axes are longer and
        # thicker, so both remain recognizable when their wrists overlap.
        axis_length = 0.15 if line_width == 1 else 0.24
        axis_thickness = 0.0015 if line_width == 1 else 0.0035
        axes = (
            ([1, 0, 0], [1.0, 0.05, 0.05]),
            ([0, 1, 0], [0.05, 1.0, 0.05]),
            ([0, 0, 1], [0.1, 0.45, 1.0]),
        )
        vertices = []
        colors = []
        local_basis = torch.eye(3, dtype=torch.float, device=self.device)
        world_basis = torch.stack([quat_apply(rot, axis) for axis in local_basis])
        for axis_index, (_, color) in enumerate(axes):
            direction = world_basis[axis_index]
            endpoint = pos + direction * axis_length
            perpendicular = [index for index in range(3) if index != axis_index]
            offsets = [torch.zeros(3, device=self.device)]
            for perpendicular_index in perpendicular:
                offset = world_basis[perpendicular_index] * axis_thickness
                offsets.extend((offset, -offset))
            for offset in offsets:
                start_np = (pos + offset).detach().cpu().numpy()
                end_np = (endpoint + offset).detach().cpu().numpy()
                vertices.extend([*start_np, *end_np])
                colors.extend(color)
        line_count = len(vertices) // 6
        self.gym.add_lines(self.viewer, env, line_count, vertices, colors)

#####################################################################
###=========================jit functions=========================###
#####################################################################

@torch.jit.script
def compute_hand_reward(
    rew_buf,
    reset_buf,
    reset_goal_buf,
    progress_buf,
    successes,
    consecutive_successes,
    object_contact,
    left_contact,
    right_contact,
    dexterous_left_hand_pos,
    dexterous_right_hand_pos,
    dexterous_left_hand_rot,
    dexterous_right_hand_rot,
    max_episode_length: float,
    object_pos,
    object_rot,
    target_pos,
    target_rot,
    dexterous_left_hand_dof,
    dexterous_right_hand_dof,
    object_dof,
    trans_r,
    trans_l,
    rot_r_quat,
    rot_l_quat,
    obj_params,
    obj_quat,
    dist_reward_scale: float,
    rot_reward_scale: float,
    rot_eps: float,
    actions,
    action_penalty_scale: float,
    a_hand_palm_pos,
    last_actions,
    success_tolerance: float,
    reach_goal_bonus: float,
    fall_dist: float,
    fall_penalty: float,
    right_hand_energy_penalty,
    left_hand_energy_penalty,
    end_step_buf,
    seq_idx_tensor,
    max_consecutive_successes: int,
    av_factor: float,
    ignore_z_rot: bool,
    object_joint_tolerate: float,
    object_joint_reset: float,
    object_pos_reset_threshold: float,
    object_rot_reset_threshold: float,
    obj_pos_reward_coef: float,
    obj_rot_reward_coef: float,
    obj_joint_reward_coef: float,
    obj_pos_deadzone: float,
    obj_rot_deadzone: float,
    energy_penalty_scale: float,
    use_fingertip_reward: int,
    use_hierarchy: int,
    left_fingertip_global,
    right_fingertip_global,
    left_fingertip_pos_list,
    right_fingertip_pos_list,
    test_wrist_tracking: bool,
):
    object_pos_dist = torch.norm(
        object_pos - obj_params[seq_idx_tensor, progress_buf, 4:7].squeeze(0), p=2, dim=-1
    )
    object_quat_diff = quat_mul(
        object_rot, quat_conjugate(obj_quat[seq_idx_tensor, progress_buf].squeeze(0))
    )
    object_rot_dist = 2.0 * torch.asin(
        torch.clamp(torch.norm(object_quat_diff[:, 0:3], p=2, dim=-1), max=1.0)
    )
    object_joint_dist = torch.abs(
        object_dof[:, 0] - obj_params[seq_idx_tensor, progress_buf, 0].squeeze(0)
    )
    
    object_pos_dist = torch.clamp(object_pos_dist - obj_pos_deadzone, 0, None)
    object_rot_dist = torch.clamp(object_rot_dist - obj_rot_deadzone, 0, None)
    object_joint_dist = torch.clamp(object_joint_dist - object_joint_tolerate, 0, None)

    left_hand_pos_dist = torch.norm(
        dexterous_left_hand_pos - trans_l[seq_idx_tensor, progress_buf].squeeze(0), p=2, dim=-1
    )
    left_hand_quat_diff = quat_mul(
        dexterous_left_hand_rot, quat_conjugate(rot_l_quat[seq_idx_tensor, progress_buf].squeeze(0))
    )
    left_hand_rot_dist = 2.0 * torch.asin(
        torch.clamp(torch.norm(left_hand_quat_diff[:, 0:3], p=2, dim=-1), max=1.0)
    )

    left_hand_pos_dist = torch.clamp(left_hand_pos_dist - 0.15, 0, None)
    left_hand_rot_dist = torch.clamp(left_hand_rot_dist - 0.5, 0, None)

    right_hand_pos_dist = torch.norm(
        dexterous_right_hand_pos - trans_r[seq_idx_tensor, progress_buf].squeeze(0), p=2, dim=-1
    )
    right_hand_quat_diff = quat_mul(
        dexterous_right_hand_rot, quat_conjugate(rot_r_quat[seq_idx_tensor, progress_buf].squeeze(0))
    )
    right_hand_rot_dist = 2.0 * torch.asin(
        torch.clamp(torch.norm(right_hand_quat_diff[:, 0:3], p=2, dim=-1), max=1.0)
    )

    right_hand_pos_dist = torch.clamp(right_hand_pos_dist - 0.15, 0, None)
    right_hand_rot_dist = torch.clamp(right_hand_rot_dist - 0.5, 0, None)

    object_reward = 1 * torch.exp(
        -obj_rot_reward_coef * object_rot_dist
        - obj_pos_reward_coef * object_pos_dist
        - obj_joint_reward_coef * object_joint_dist
    )
    left_hand_reward = 1 * torch.exp(-1 * left_hand_rot_dist - 20 * left_hand_pos_dist)
    right_hand_reward = 1 * torch.exp(-1 * right_hand_rot_dist - 20 * right_hand_pos_dist)

    is_left_contact = (left_contact == 1).any(dim=1, keepdim=False)
    is_right_contact = (right_contact == 1).any(dim=1, keepdim=False)

    jittering_penalty = 0.003 * torch.sum(actions**2, dim=-1)
    energy_penalty = -energy_penalty_scale * (
        right_hand_energy_penalty + left_hand_energy_penalty
    )
    
    reward = (object_reward + energy_penalty)

    if use_fingertip_reward:
        reward *= torch.exp((torch.norm(left_fingertip_global[:, 0:3] - left_fingertip_pos_list[0], p=2, dim=-1) + torch.norm(left_fingertip_global[:, 3:6] - left_fingertip_pos_list[1], p=2, dim=-1) +
                   torch.norm(left_fingertip_global[:, 6:9] - left_fingertip_pos_list[2], p=2, dim=-1) + torch.norm(left_fingertip_global[:, 9:12] - left_fingertip_pos_list[3], p=2, dim=-1) + 
                   torch.norm(left_fingertip_global[:, 12:15] - left_fingertip_pos_list[4], p=2, dim=-1)) / 5 * (-20))                                                                                                   
        reward *= torch.exp((torch.norm(right_fingertip_global[:, 0:3] - right_fingertip_pos_list[0], p=2, dim=-1) + torch.norm(right_fingertip_global[:, 3:6] - right_fingertip_pos_list[1], p=2, dim=-1) +
                   torch.norm(right_fingertip_global[:, 6:9] - right_fingertip_pos_list[2], p=2, dim=-1) + torch.norm(right_fingertip_global[:, 9:12] - right_fingertip_pos_list[3], p=2, dim=-1) + 
                   torch.norm(right_fingertip_global[:, 12:15] - right_fingertip_pos_list[4], p=2, dim=-1)) / 5 * (-20))
        
    if use_hierarchy:
        reward *= right_hand_reward * left_hand_reward

    # Check env termination conditions, including maximum success number
    resets = torch.where(object_pos[:, 2] <= -10.15, torch.ones_like(reset_buf), reset_buf)

    if not test_wrist_tracking:
        resets = torch.where(object_pos_dist >= object_pos_reset_threshold, torch.ones_like(resets), resets)
        resets = torch.where(object_rot_dist >= object_rot_reset_threshold, torch.ones_like(resets), resets)
        resets = torch.where(object_joint_dist >= object_joint_reset, torch.ones_like(resets), resets)
        resets = torch.where(is_left_contact, torch.ones_like(resets), resets)
        resets = torch.where(is_right_contact, torch.ones_like(resets), resets)

    # hard constraint finger motion
    goal_resets = torch.where(
        object_pos[:, 2] <= -10, torch.ones_like(reset_goal_buf), reset_goal_buf
    )
    successes = successes + goal_resets

    # Success bonus: orientation is within `success_tolerance` of goal orientation
    resets = torch.where(progress_buf >= end_step_buf, torch.ones_like(resets), resets)

    # Apply penalty for not reaching the goal
    if max_consecutive_successes > 0:
        reward = torch.where(
            progress_buf >= max_episode_length, reward + 0.5 * fall_penalty, reward
        )

    # Per-env reset reason for diagnostics (0 = not reset). Assigned lowest to
    # highest priority so the most informative failure wins over a plain
    # timeout, mirroring the reset conditions above.
    #   1 object-fell  2 object-pos  3 object-rot  4 object-joint
    #   5 left-contact 6 right-contact  7 timeout
    reset_reason = torch.zeros_like(resets)
    reset_reason = torch.where(
        progress_buf >= end_step_buf, torch.full_like(reset_reason, 7), reset_reason
    )
    if not test_wrist_tracking:
        reset_reason = torch.where(is_right_contact, torch.full_like(reset_reason, 6), reset_reason)
        reset_reason = torch.where(is_left_contact, torch.full_like(reset_reason, 5), reset_reason)
        reset_reason = torch.where(
            object_joint_dist >= object_joint_reset, torch.full_like(reset_reason, 4), reset_reason
        )
        reset_reason = torch.where(
            object_rot_dist >= object_rot_reset_threshold, torch.full_like(reset_reason, 3), reset_reason
        )
        reset_reason = torch.where(
            object_pos_dist >= object_pos_reset_threshold, torch.full_like(reset_reason, 2), reset_reason
        )
    reset_reason = torch.where(
        object_pos[:, 2] <= -10.15, torch.full_like(reset_reason, 1), reset_reason
    )

    num_resets = torch.sum(resets)
    finished_cons_successes = torch.sum(successes * resets.float())

    cons_successes = torch.where(
        num_resets > 0,
        av_factor * finished_cons_successes / num_resets
        + (1.0 - av_factor) * consecutive_successes,
        consecutive_successes,
    )

    return reward, resets, goal_resets, progress_buf, successes, cons_successes, reset_reason

@torch.jit.script
def orientation_error(desired, current):
    cc = quat_conjugate(current)
    q_r = quat_mul(desired, cc)
    return q_r[:, 0:3] * torch.sign(q_r[:, 3]).unsqueeze(-1)

@torch.jit.script
def normalized_quat_lerp(start, target, blend):
    """Shortest-path normalized quaternion interpolation for batched poses."""
    target_sign = torch.where(
        torch.sum(start * target, dim=-1, keepdim=True) < 0.0,
        -torch.ones_like(blend),
        torch.ones_like(blend),
    )
    result = start * (1.0 - blend) + target * target_sign * blend
    return result / torch.clamp(
        torch.linalg.vector_norm(result, dim=-1, keepdim=True), min=1e-8
    )

@torch.jit.script
def control_ik(j_eef, device: str, dpose, num_envs: int):
    # Set controller parameters
    # IK params
    damping = 0.05
    # solve damped least squares
    j_eef_T = torch.transpose(j_eef, 1, 2)
    lmbda = torch.eye(6, device=device) * (damping**2)
    u = (j_eef_T @ torch.inverse(j_eef @ j_eef_T + lmbda) @ dpose).view(num_envs, -1)
    return u

@torch.jit.script
def control_ik_position_priority(j_eef, device: str, dpose, num_envs: int):
    """Solve position first and orientation only in the position null-space."""
    damping = 0.05
    position_jacobian = j_eef[:, 0:3, :]
    rotation_jacobian = j_eef[:, 3:6, :]

    position_jacobian_t = torch.transpose(position_jacobian, 1, 2)
    position_regularizer = torch.eye(3, device=device) * (damping**2)
    position_pinv = position_jacobian_t @ torch.inverse(
        position_jacobian @ position_jacobian_t + position_regularizer
    )
    position_delta = position_pinv @ dpose[:, 0:3, :]

    joint_identity = torch.eye(6, device=device).unsqueeze(0).repeat(num_envs, 1, 1)
    position_nullspace = joint_identity - position_pinv @ position_jacobian
    nullspace_rotation_jacobian = rotation_jacobian @ position_nullspace
    nullspace_rotation_jacobian_t = torch.transpose(
        nullspace_rotation_jacobian, 1, 2
    )
    rotation_regularizer = torch.eye(3, device=device) * (damping**2)
    rotation_pinv = nullspace_rotation_jacobian_t @ torch.inverse(
        nullspace_rotation_jacobian @ nullspace_rotation_jacobian_t
        + rotation_regularizer
    )
    remaining_rotation = dpose[:, 3:6, :] - rotation_jacobian @ position_delta
    rotation_delta = position_nullspace @ rotation_pinv @ remaining_rotation

    # Do not let an unreachable wrist orientation drag the hand away from its
    # positional target or drive the arm rapidly into a joint limit.
    position_error = torch.linalg.vector_norm(dpose[:, 0:3, 0], dim=-1)
    rotation_gate = torch.clamp((0.03 - position_error) / 0.02, 0.0, 1.0)
    rotation_delta = torch.clamp(rotation_delta, -0.02, 0.02)
    rotation_delta *= rotation_gate.view(num_envs, 1, 1)

    return (position_delta + rotation_delta).view(num_envs, -1)

@torch.jit.script
def quaternion_to_rotation_matrix(quaternion):
    """
    Convert quaternion to rotation matrix.
    
    Args:
        quaternion (torch.Tensor): Input quaternion tensor with shape (batch_size, 4).
        
    Returns:
        torch.Tensor: Rotation matrix tensor with shape (batch_size, 3, 3).
    """
    q1, q2, q3, q0 = quaternion.unbind(dim=-1)  # Assuming xyzw order
    batch_size = quaternion.size(0)

    # Compute rotation matrix
    rotation_matrix = torch.zeros(batch_size, 3, 3, dtype=quaternion.dtype, device=quaternion.device)
    rotation_matrix[:, 0, 0] = 1 - 2*q2*q2 - 2*q3*q3
    rotation_matrix[:, 0, 1] = 2*q1*q2 - 2*q0*q3
    rotation_matrix[:, 0, 2] = 2*q1*q3 + 2*q0*q2
    rotation_matrix[:, 1, 0] = 2*q1*q2 + 2*q0*q3
    rotation_matrix[:, 1, 1] = 1 - 2*q1*q1 - 2*q3*q3
    rotation_matrix[:, 1, 2] = 2*q2*q3 - 2*q0*q1
    rotation_matrix[:, 2, 0] = 2*q1*q3 - 2*q0*q2
    rotation_matrix[:, 2, 1] = 2*q2*q3 + 2*q0*q1
    rotation_matrix[:, 2, 2] = 1 - 2*q1*q1 - 2*q2*q2

    return rotation_matrix

@torch.jit.script
def rotation_matrix_to_quaternion(rotation_matrix):
    """
    Convert rotation matrix to quaternion representation of rotation.
    
    Args:
        rotation_matrix (torch.Tensor): Rotation matrix tensor with shape (batch_size, 3, 3).
        
    Returns:
        torch.Tensor: Quaternion representation of rotation with shape (batch_size, 4).
    """
    batch_size = rotation_matrix.size(0)

    # Extract elements from rotation matrix
    r11, r12, r13 = rotation_matrix[:, 0, 0], rotation_matrix[:, 0, 1], rotation_matrix[:, 0, 2]
    r21, r22, r23 = rotation_matrix[:, 1, 0], rotation_matrix[:, 1, 1], rotation_matrix[:, 1, 2]
    r31, r32, r33 = rotation_matrix[:, 2, 0], rotation_matrix[:, 2, 1], rotation_matrix[:, 2, 2]

    # Calculate quaternion components
    qw = torch.sqrt(1.0 + r11 + r22 + r33) / 2.0
    qx = (r32 - r23) / (4.0 * qw)
    qy = (r13 - r31) / (4.0 * qw)
    qz = (r21 - r12) / (4.0 * qw)

    quaternion = torch.stack((qx, qy, qz, qw), dim=-1)
    return quaternion

@torch.jit.script
def quaternion_multiply(q1, q2):
    """
    Multiply two quaternions.
    
    Args:
        q1 (torch.Tensor): First quaternion with shape (batch_size, 4).
        q2 (torch.Tensor): Second quaternion with shape (batch_size, 4).
        
    Returns:
        torch.Tensor: Product quaternion with shape (batch_size, 4).
    """
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return torch.stack((x, y, z, w), dim=-1)
