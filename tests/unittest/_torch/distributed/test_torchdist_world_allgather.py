# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import datetime
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.distributed.communicator import TorchDist

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif(
        not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is required"
    ),
]


def _gloo_worker(rank, init_method):
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=15),
    )
    try:
        # Exercise the real world collective without the unrelated GPU/Ray setup.
        td = TorchDist.__new__(TorchDist)
        td.mapping = SimpleNamespace(world_size=2)
        td._cuda_obj_pgs = {}

        mixed = td.allgather(torch.arange(2) if rank == 0 else None)
        torch.testing.assert_close(mixed[0], torch.arange(2))
        assert mixed[1] is None

        variable = td.allgather(torch.arange(rank + 2, dtype=torch.float32))
        for peer, tensor in enumerate(variable):
            torch.testing.assert_close(tensor, torch.arange(peer + 2, dtype=torch.float32))
    finally:
        dist.destroy_process_group()


def test_world_allgather_mixed_and_variable_tensor_payloads(tmp_path):
    mp.spawn(_gloo_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
