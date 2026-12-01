// State_RLSafe: like State_RLBase, for policies that run tilted (hind-leg
// stance, getting up from the ground). Differences from State_RLBase:
//  - no automatic Passive on bad orientation (the biped stance is ~80 deg);
//  - optional fallback policy (`fallback_dir`, the landing policy). The state
//    switches to it for good (until the state is left) when the robot tips:
//      angle < fwd_deg (only once armed), angle > back_deg, |roll| > roll_deg,
//    angle = atan2(-g_x, -g_z) [deg] (90 = base upright, > 90 = leaning back),
//    roll = asin(g_y). "Armed" = the angle stayed in [arm_min_deg, arm_max_deg]
//    with |roll| < arm_roll_deg for arm_time s (so the quadruped start of the
//    stand-up policy, angle ~0, is not taken as a forward fall).
//    Same rule as scripts/eval_switch.py / play_biped_switch.py (notes/mjlab/11).
// Config keys (FSM.<name>): policy_dir, fallback_dir (optional), fwd_deg,
// back_deg, roll_deg, arm_min_deg, arm_max_deg, arm_roll_deg, arm_time.

#pragma once

#include <atomic>
#include <memory>
#include <thread>

#include "FSM/FSMState.h"
#include "isaaclab/envs/manager_based_rl_env.h"

class State_RLSafe : public FSMState
{
public:
    State_RLSafe(int state_mode, std::string state_string);

    ~State_RLSafe() override { exit(); }

    void enter() override;
    void run() override;
    void exit() override;

private:
    std::unique_ptr<isaaclab::ManagerBasedRLEnv> make_env(const std::string& dir);
    bool tipping(const Eigen::Vector3f& g);

    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;       // main policy
    std::unique_ptr<isaaclab::ManagerBasedRLEnv> fallback;  // landing policy (optional)
    std::atomic<bool> use_fallback{false};

    float fwd_deg = 60.f, back_deg = 105.f, roll_deg = 20.f;
    float arm_min_deg = 70.f, arm_max_deg = 100.f, arm_roll_deg = 10.f, arm_time = 0.5f;
    float armed_for = 0.f;
    bool armed = false;

    std::thread policy_thread;
    std::atomic<bool> policy_thread_running{false};
};

REGISTER_FSM(State_RLSafe)
