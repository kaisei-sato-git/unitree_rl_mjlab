#include "State_RLSafe.h"

#include <cmath>

#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"

namespace
{
float get_or(const YAML::Node& cfg, const char* key, float def)
{
    return cfg[key] ? cfg[key].as<float>() : def;
}
constexpr float kRad2Deg = 180.f / static_cast<float>(M_PI);
}

State_RLSafe::State_RLSafe(int state_mode, std::string state_string)
: FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];
    env = make_env(cfg["policy_dir"].as<std::string>());
    if (cfg["fallback_dir"]) {
        fallback = make_env(cfg["fallback_dir"].as<std::string>());
    }
    fwd_deg = get_or(cfg, "fwd_deg", fwd_deg);
    back_deg = get_or(cfg, "back_deg", back_deg);
    roll_deg = get_or(cfg, "roll_deg", roll_deg);
    arm_min_deg = get_or(cfg, "arm_min_deg", arm_min_deg);
    arm_max_deg = get_or(cfg, "arm_max_deg", arm_max_deg);
    arm_roll_deg = get_or(cfg, "arm_roll_deg", arm_roll_deg);
    arm_time = get_or(cfg, "arm_time", arm_time);
    if (fallback && fallback->step_dt != env->step_dt) {
        throw std::runtime_error("State_RLSafe: policy and fallback step_dt differ");
    }
}

std::unique_ptr<isaaclab::ManagerBasedRLEnv> State_RLSafe::make_env(const std::string& dir)
{
    auto policy_dir = param::parser_policy_dir(dir);
    spdlog::info("{}: policy directory {}", getStateString(), policy_dir.string());
    auto e = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(policy_dir / "params" / "deploy.yaml"),
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate)
    );
    e->alg = std::make_unique<isaaclab::OrtRunner>(policy_dir / "exported" / "policy.onnx");
    return e;
}

bool State_RLSafe::tipping(const Eigen::Vector3f& g)
{
    const float angle = std::atan2(-g[0], -g[2]) * kRad2Deg;
    const float roll = std::abs(std::asin(std::clamp(g[1], -1.f, 1.f))) * kRad2Deg;

    if (!armed) {
        const bool upright = angle >= arm_min_deg && angle <= arm_max_deg && roll < arm_roll_deg;
        armed_for = upright ? armed_for + env->step_dt : 0.f;
        if (armed_for >= arm_time) {
            armed = true;
            spdlog::info("{}: armed (angle {:.0f} deg)", getStateString(), angle);
        }
    }
    const bool fwd = armed && angle < fwd_deg;
    const bool back = angle > back_deg;
    const bool side = roll > roll_deg;
    if (fwd || back || side) {
        spdlog::warn("{}: tipping ({}{}{}) angle {:.0f} roll {:.0f} -> fallback policy",
                     getStateString(), fwd ? "fwd " : "", back ? "back " : "", side ? "roll" : "",
                     angle, roll);
        return true;
    }
    return false;
}

void State_RLSafe::enter()
{
    use_fallback = false;
    armed = false;
    armed_for = 0.f;
    // Gains of the main policy (run() rewrites them every tick from the active env).
    env->reset();
    if (fallback) fallback->reset();

    policy_thread_running = true;
    policy_thread = std::thread([this]()
    {
        using clock = std::chrono::steady_clock;
        const std::chrono::duration<double> desired_duration(env->step_dt);
        const auto dt = std::chrono::duration_cast<clock::duration>(desired_duration);
        auto sleep_till = clock::now() + dt;
        while (policy_thread_running)
        {
            if (fallback && !use_fallback) {
                env->robot->update();
                if (tipping(env->robot->data.projected_gravity_b)) {
                    fallback->reset();  // last action = 0, as in the Python switch test
                    fallback->step();   // first landing action before run() uses it
                    use_fallback = true;
                    std::this_thread::sleep_until(sleep_till);
                    sleep_till += dt;
                    continue;
                }
            }
            (use_fallback ? fallback : env)->step();
            std::this_thread::sleep_until(sleep_till);
            sleep_till += dt;
        }
    });
}

void State_RLSafe::run()
{
    auto& e = use_fallback ? fallback : env;
    auto action = e->action_manager->processed_actions();
    auto& d = e->robot->data;
    for (size_t i = 0; i < d.joint_ids_map.size(); i++) {
        auto& m = lowcmd->msg_.motor_cmd()[d.joint_ids_map[i]];
        m.q() = action[i];
        m.dq() = 0.f;
        m.tau() = 0.f;
        m.kp() = d.joint_stiffness[i];
        m.kd() = d.joint_damping[i];
    }
}

void State_RLSafe::exit()
{
    policy_thread_running = false;
    if (policy_thread.joinable()) {
        policy_thread.join();
    }
}
