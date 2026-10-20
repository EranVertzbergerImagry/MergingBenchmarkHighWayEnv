"""Episode outcome classification and route bookkeeping."""

ARRIVED, CRASHED, STALL = "arrived", "crashed", "stall"


def episode_outcome(info):
    """Outcome of an episode from its final ``info`` dict. Arrival wins over a simultaneous crash."""
    if info.get("rewards", {}).get("arrived_reward", 0) > 0:
        return ARRIVED
    return CRASHED if info.get("crashed", False) else STALL


def destination_of(env):
    """Exit node of the ego's planned route, e.g. ``"o2"``; ``"?"`` when there is no route."""
    try:
        route = env.unwrapped.vehicle.route
        return route[-1][1] if route else "?"
    except (AttributeError, IndexError):
        return "?"


def entry_of(env):
    """Entry node of the ego's planned route, e.g. ``"o0"``; ``"?"`` when there is no route."""
    try:
        route = env.unwrapped.vehicle.route
        return route[0][0] if route else "?"
    except (AttributeError, IndexError):
        return "?"
