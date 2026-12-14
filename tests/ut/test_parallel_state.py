"""Check communicator isolation and topology with real CPU/Gloo workers."""

# Regression coverage for split_comm_groups:
# Disabled: preserve the existing process-group creation behavior.
# Enabled: isolate every base and flattened domain from WORLD and other domains,
# including groups with identical membership and groups with a single member.
# Both modes preserve rank layout, membership, local ranks, collective results,
# and FSDP mesh views. Reject unsupported _flatten APIs before creating groups.
# These CPU/Gloo tests cover correctness, not NPU/HCCL overlap or performance.

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _check_mesh(mesh, require_isolated, seen_groups):
    rank = dist.get_rank()
    for dimension, name in enumerate(mesh.mesh_dim_names):
        partitions = mesh.mesh.movedim(dimension, -1).reshape(-1, mesh.size(dimension)).tolist()
        ranks = next(partition for partition in partitions if rank in partition)
        group = mesh.get_group(name)
        # Group membership and local rank must match the mesh coordinates.
        assert dist.get_process_group_ranks(group) == ranks
        assert mesh.get_local_rank(name) == ranks.index(rank)
        if require_isolated:
            # Track groups across both meshes and their flattened domains to catch reuse,
            # including groups with identical membership and groups with a single member.
            assert group is not dist.group.WORLD, f"{name} reuses WORLD"
            assert group not in seen_groups, f"{name} reuses another logical domain"
        seen_groups.add(group)
        # Real collectives verify that each group communicates with the expected members.
        value = torch.tensor(float(rank + 1))
        dist.all_reduce(value, group=group)
        assert value.item() == sum(member + 1 for member in ranks)


def _parallel_state_worker(rank, store_directory):
    from fsdp_training.distributed import parallel_state

    torch.set_num_threads(1)
    layouts = [
        # FSDP and EP span WORLD: domains with identical membership must remain isolated.
        dict(data_parallel_size=4, fully_shard_parallel_size=4, expert_parallel_size=4),
        # HSDP: exercise dp_replicate/dp_shard and expert edp/ep with multiple members.
        dict(data_parallel_size=4, fully_shard_parallel_size=2, expert_parallel_size=2),
        # CP + TP: combine Ulysses and tensor parallelism, including singleton base dimensions.
        dict(data_parallel_size=1, fully_shard_parallel_size=2,
             ulysses_parallel_size=2, tensor_parallel_size=2, expert_parallel_size=2),
        # KV-AllGather + Ulysses: flatten multiple CP dimensions alongside expert efsdp/ep.
        dict(data_parallel_size=1, fully_shard_parallel_size=4,
             kvallgather_parallel_size=2, ulysses_parallel_size=2,
             expert_parallel_size=2, expert_fully_shard_parallel_size=2, vocab_parallel_size=2),
    ]
    expected_shapes = [
        ((1, 4, 1, 1, 1, 1), (1, 1, 4)),
        ((2, 2, 1, 1, 1, 1), (2, 1, 2)),
        ((1, 1, 1, 2, 1, 2), (2, 1, 2)),
        ((1, 1, 2, 2, 1, 1), (1, 2, 2)),
    ]
    # Exercise each layout with the switch off and on to guard compatibility and isolation.
    for split in (False, True):
        for index, layout in enumerate(layouts):
            store = Path(store_directory) / f"store-{split}-{index}"
            dist.init_process_group(
                "gloo", init_method=store.as_uri(), rank=rank, world_size=4,
                timeout=timedelta(seconds=60),
            )
            parallel_state.Singleton._instances.pop(parallel_state.ParallelState, None)
            try:
                with patch.object(parallel_state, "get_device_type", return_value="cpu"):
                    # Use the public initializer to verify that the switch reaches ParallelState.
                    state = parallel_state.init_parallel_state(split_comm_groups=split, **layout)
                dense_shape, expert_shape = expected_shapes[index]
                # Splitting groups must preserve both mesh shapes and rank arrangements.
                assert torch.equal(state.device_mesh.mesh, torch.arange(4).reshape(dense_shape))
                assert torch.equal(state.ep_fsdp_device_mesh.mesh, torch.arange(4).reshape(expert_shape))
                seen_groups = set()
                # Cover all base dimensions and the dp/cp/dp_shard_cp/dp_cp/ehsdp flattened domains.
                _check_mesh(state.device_mesh, split, seen_groups)
                _check_mesh(state.ep_fsdp_device_mesh, split, seen_groups)
                for name in ("dp", "cp", "dp_shard_cp", "dp_cp"):
                    _check_mesh(state.device_mesh[name], split, seen_groups)
                _check_mesh(state.ep_fsdp_device_mesh["ehsdp"], split, seen_groups)

                # Getters and mesh accessors for the same logical domain must return the same group.
                assert state.get_fsdp_group() is state.device_mesh.get_group("dp_shard_cp")
                assert state.get_hsdp_group() is state.device_mesh.get_group("dp_cp")
                assert state.get_ep_group() is state.ep_fsdp_device_mesh.get_group("ep")
                for name in ("dp", "cp", "ulysses", "kvallgather", "ring", "tp"):
                    assert state.get_group(name) is state.device_mesh.get_group(name)
                    assert state.get_device_mesh(name).get_group() is state.get_group(name)
                # HSDP/EHSDP views must reuse their dimension groups to preserve FSDP mesh semantics.
                hsdp = state.get_hsdp_device_mesh()
                if layout["data_parallel_size"] == 4 and layout["fully_shard_parallel_size"] == 2:
                    assert hsdp.ndim == 2
                    assert hsdp.get_group("dp_replicate") is state.device_mesh.get_group("dp_replicate")
                assert hsdp.get_group("dp_shard_cp") is state.get_fsdp_group()
                ehsdp = state.get_ehsdp_device_mesh()
                assert ehsdp.get_group("efsdp") is state.get_efsdp_group()
                if state.expert_data_parallel_size > 1:
                    assert ehsdp.ndim == 2
                    assert ehsdp.get_group("edp") is state.get_edp_group()
                with patch.object(parallel_state, "get_device_type", return_value="cpu"):
                    mesh = state.get_or_create_vocab_mesh()
                    assert mesh is state.get_or_create_vocab_mesh()
                vp = layout.get("vocab_parallel_size", 1)
                assert mesh.mesh_dim_names == ("vdp", "vfsdp", "vp")
                assert torch.equal(mesh.mesh, torch.arange(4).reshape(4 // vp, 1, vp))
                assert state.get_vp_group() is mesh["vp"].get_group()
                _check_mesh(mesh, split, seen_groups)
                if not split and index == 0:
                    # With splitting disabled, the full-world FSDP group still reuses WORLD.
                    assert state.get_fsdp_group() is dist.group.WORLD
            finally:
                parallel_state.Singleton._instances.pop(parallel_state.ParallelState, None)
                parallel_state._PARALLEL_STATE = None
                dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU distributed test requires Gloo")
def test_split_comm_groups_preserves_topology_and_isolates_all_domains(tmp_path):
    # Four real processes exercise four layouts and both switch states, including collectives.
    mp.spawn(_parallel_state_worker, args=(str(tmp_path),), nprocs=4, join=True)


def test_split_comm_groups_rejects_unsupported_flatten_before_creating_groups():
    from fsdp_training.distributed import parallel_state

    # Simulate an API without backend_override; do not silently fall back to group reuse.
    def legacy_flatten(self, mesh_dim_name=None):
        raise AssertionError("Must reject before flattening")

    parallel_state.Singleton._instances.pop(parallel_state.ParallelState, None)
    # No default group is initialized here: report the unsupported API before group creation.
    with patch.object(parallel_state.DeviceMesh, "_flatten", legacy_flatten):
        with pytest.raises(RuntimeError, match="backend_override"):
            parallel_state.ParallelState(split_comm_groups=True)
