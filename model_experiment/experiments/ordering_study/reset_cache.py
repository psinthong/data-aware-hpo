"""Drop the DataCacheActor so the next arm of a paired run starts cold.

Both arms of an ordering comparison run inside one Slurm allocation against one
Ray cluster. Without this, the second arm would attach to a cache the first arm
already populated and report fabricated load times.

Killing the named actor releases the ObjectRefs held in its CacheEntry values,
which lets the object store evict the underlying buffers. Coldness is not taken
on trust: verify_pair.py asserts afterwards that each arm's first trial recorded
ray_cache_hit == 0.
"""
import argparse
import os
import sys
import time

import ray


def main() -> int:
    ap = argparse.ArgumentParser(description="Kill a named Ray cache actor.")
    ap.add_argument("--actor-name", default="PatchTST_DataCache")
    ap.add_argument("--address", default=None,
                    help="Defaults to $HEAD_NODE:$RAY_PORT, else 'auto'.")
    ap.add_argument(
        "--settle-seconds",
        type=float,
        default=5.0,
        help="Pause after killing so eviction completes before the next arm starts.",
    )
    args = ap.parse_args()

    # Mirror BaseRayTuneExperiment.init_ray(). Cluster nodes may have several
    # interfaces, so Ray needs the node IP pinned explicitly; attaching with a
    # bare address="auto" fails there.
    head_node = os.environ.get("HEAD_NODE")
    ray_port = os.environ.get("RAY_PORT")
    init_kwargs = {"ignore_reinit_error": True, "log_to_driver": False}
    if args.address:
        init_kwargs["address"] = args.address
    elif head_node and ray_port:
        init_kwargs["address"] = f"{head_node}:{ray_port}"
        init_kwargs["_node_ip_address"] = head_node
    else:
        init_kwargs["address"] = "auto"

    try:
        ray.init(**init_kwargs)
    except Exception as exc:  # cluster already gone -> nothing cached
        print(f"[reset_cache] Could not attach to Ray at "
              f"{init_kwargs.get('address')} ({exc}); nothing to reset.")
        return 0

    try:
        actor = ray.get_actor(args.actor_name)
    except ValueError:
        print(f"[reset_cache] No actor named {args.actor_name}; already cold.")
        ray.shutdown()
        return 0

    try:
        keys = ray.get(actor.keys.remote())
        print(f"[reset_cache] {args.actor_name} held {len(keys)} entries: {keys}")
    except Exception:
        print(f"[reset_cache] {args.actor_name} present but unqueryable; killing anyway.")

    ray.kill(actor)
    print(f"[reset_cache] Killed {args.actor_name}.")
    time.sleep(args.settle_seconds)

    try:
        ray.get_actor(args.actor_name)
        print(f"[reset_cache] WARNING: {args.actor_name} still resolvable after kill.")
    except ValueError:
        print("[reset_cache] Confirmed gone.")

    ray.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
