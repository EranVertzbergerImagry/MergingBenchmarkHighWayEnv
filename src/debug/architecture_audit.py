"""Read-only architecture audit: real parameter counts of the continuous agents, instantiated from their profiles.

    python -m src.debug.architecture_audit                          # ppo_v3, ppo_v4, sac
    python -m src.debug.architecture_audit --algos ppo_v3 ppo_v4 --json audit.json

For each profile it builds the SB3 model exactly as training does (``build_sb3_agent``, CPU, seed 0; nothing is
trained or saved) and reports, from the instantiated modules:

- the model / policy / distribution / encoder classes, and every encoder object with its ``id()`` (shared objects
  appear once, with every role that uses them)
- actor and critic parameter counts by component (encoder, MLP, heads)
- unique online trainable parameters: every tensor the optimizers update, de-duplicated by tensor identity; a
  tensor in two roles (e.g. a shared encoder) is counted once
- SAC: the twin Q heads separately, the target critic (not optimized, Polyak copy) as ``target`` and the entropy
  temperature ``log_ent_coef`` (its own optimizer) separately
"""
import argparse
import json

from src.common.config import load_config
from src.models.sb3_agents import build_sb3_agent
from src.simulation.env_factory import make_env

DEFAULT_ALGOS = ("ppo_v3", "ppo_v4", "sac")


def _params(*modules_or_tensors):
    """Unique tensors (by identity) of the given modules / parameters, in order."""
    seen, out = set(), []
    for m in modules_or_tensors:
        if m is None:
            continue
        tensors = m.parameters() if hasattr(m, "parameters") else [m]
        for p in tensors:
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


def count(*modules_or_tensors, trainable_only=True):
    return sum(p.numel() for p in _params(*modules_or_tensors) if p.requires_grad or not trainable_only)


def _optimizer_tensors(*optimizers):
    seen, out = set(), []
    for opt in optimizers:
        for group in opt.param_groups:
            for p in group["params"]:
                if id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
    return out


def _encoders(roles):
    """``{id: {"class", "roles", "params"}}`` for (role, encoder) pairs; one entry per distinct object."""
    out = {}
    for role, enc in roles:
        entry = out.setdefault(id(enc), {"id": hex(id(enc)), "class": type(enc).__name__, "roles": [],
                                         "params": count(enc)})
        entry["roles"].append(role)
    return list(out.values())


def audit_ppo(model):
    policy = model.policy
    std_part = getattr(policy, "log_std_net", None)
    std_name = "log_std_net (state-dependent head)" if std_part is not None else "log_std (state-independent)"
    if std_part is None:
        std_part = policy.log_std
    actor = {"encoder": count(policy.pi_features_extractor), "mlp": count(policy.mlp_extractor.policy_net),
             "mu head (action_net)": count(policy.action_net), std_name: count(std_part)}
    critic = {"encoder": count(policy.vf_features_extractor), "mlp": count(policy.mlp_extractor.value_net),
              "value head": count(policy.value_net)}
    actor_tensors = _params(policy.pi_features_extractor, policy.mlp_extractor.policy_net, policy.action_net,
                            std_part)
    critic_tensors = _params(policy.vf_features_extractor, policy.mlp_extractor.value_net, policy.value_net)
    optimized = _optimizer_tensors(policy.optimizer)
    return {
        "classes": {"model": type(model).__name__, "policy": type(policy).__name__,
                    "action_dist": type(policy.action_dist).__name__},
        "encoders": _encoders([("policy.features_extractor", policy.features_extractor),
                               ("actor (pi_features_extractor)", policy.pi_features_extractor),
                               ("critic (vf_features_extractor)", policy.vf_features_extractor)]),
        "actor": {**actor, "total": count(*actor_tensors)},
        "critic": {**critic, "total": count(*critic_tensors)},
        "shared_actor_critic": sum(p.numel() for p in actor_tensors if any(p is q for q in critic_tensors)),
        "unique_trainable_total": count(policy),
        "optimized_total": sum(p.numel() for p in optimized),
        "unassigned": count(policy) - count(*actor_tensors, *critic_tensors),
        "target": 0,
        "other": {},
    }


def audit_sac(model):
    policy = model.policy
    actor, critic, target = policy.actor, policy.critic, policy.critic_target
    actor_parts = {"encoder": count(actor.features_extractor), "mlp (latent_pi)": count(actor.latent_pi),
                   "mu head": count(actor.mu), "log_std head (state-dependent)": count(actor.log_std)}
    critic_parts = {"encoder": count(critic.features_extractor)}
    for i, q in enumerate(critic.q_networks):
        critic_parts[f"q{i + 1} head (mlp + output)"] = count(q)
    optimized = _optimizer_tensors(actor.optimizer, critic.optimizer)
    online = _params(actor, critic)
    other = {}
    if getattr(model, "log_ent_coef", None) is not None:
        other["log_ent_coef (entropy temperature, own optimizer)"] = model.log_ent_coef.numel()
    return {
        "classes": {"model": type(model).__name__, "policy": type(policy).__name__, "actor": type(actor).__name__,
                    "critic": type(critic).__name__, "action_dist": type(actor.action_dist).__name__},
        "encoders": _encoders([("policy.actor.features_extractor", actor.features_extractor),
                               ("policy.critic.features_extractor (shared by the twin Q heads)",
                                critic.features_extractor),
                               ("policy.critic_target.features_extractor", target.features_extractor)]),
        "actor": {**actor_parts, "total": count(actor)},
        "critic": {**critic_parts, "total": count(critic)},
        "shared_actor_critic": sum(p.numel() for p in _params(actor) if any(p is q for q in _params(critic))),
        "unique_trainable_total": sum(p.numel() for p in online if p.requires_grad),
        "optimized_total": sum(p.numel() for p in optimized),
        "unassigned": 0,
        "target": count(target, trainable_only=False),
        "target_in_optimizer": any(any(p is q for q in optimized) for p in target.parameters()),
        "other": other,
    }


def audit(algo):
    config = load_config(algo=algo, sets=["agent.device=cpu"])
    env = make_env(config["env"])
    try:
        model = build_sb3_agent(config["agent"], env, seed=0).model
        result = audit_ppo(model) if config["agent"]["algo"] == "ppo" else audit_sac(model) \
            if config["agent"]["algo"] == "sac" else None
        if result is None:
            raise ValueError(f"audit supports PPO and SAC profiles, not '{config['agent']['algo']}'")
        result["profile"] = algo
        result["policy_kwargs"] = config["agent"]["policy"]
        return result
    finally:
        env.close()


def format_audit(r):
    lines = [f"=== {r['profile']}: {r['classes']['model']} / {r['classes']['policy']}",
             "  classes:  " + ", ".join(f"{k}={v}" for k, v in r["classes"].items()),
             f"  policy kwargs: {r['policy_kwargs']}",
             "  encoders (distinct objects):"]
    for e in r["encoders"]:
        lines.append(f"    {e['class']} @ {e['id']}  {e['params']:>8,d} params  used as: {'; '.join(e['roles'])}")
    for part in ("actor", "critic"):
        lines.append(f"  {part}:")
        for k, v in r[part].items():
            lines.append(f"    {k:<40s} {v:>10,d}")
    lines.append(f"  shared between actor and critic         {r['shared_actor_critic']:>10,d}")
    lines.append(f"  UNIQUE ONLINE TRAINABLE TOTAL           {r['unique_trainable_total']:>10,d}")
    lines.append(f"  in the optimizer(s)                     {r['optimized_total']:>10,d}")
    if r["unassigned"]:
        lines.append(f"  trainable, neither actor nor critic     {r['unassigned']:>10,d}")
    if r["target"]:
        lines.append(f"  target critic (not trained, Polyak)     {r['target']:>10,d}"
                     f"  (in an optimizer: {r['target_in_optimizer']})")
    for k, v in r["other"].items():
        lines.append(f"  {k:<40s} {v:>10,d}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algos", nargs="+", default=list(DEFAULT_ALGOS), help="profiles to audit")
    parser.add_argument("--json", help="also write the results to this JSON file")
    args = parser.parse_args(argv)
    results = [audit(a) for a in args.algos]
    for r in results:
        print(format_audit(r))
        print()
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Wrote {args.json}")
    return results


if __name__ == "__main__":
    main()
