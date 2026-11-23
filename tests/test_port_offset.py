# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SRTCTL_PORT_OFFSET moves every port srtctl names, so single-GPU slots sharing a node never collide."""

import os
import subprocess
import sys

PROBE = (
    "import srtctl.ports as p, srtctl.services.exporters as e, srtctl.core.schema as s; "
    "print(p.FRONTEND_PUBLIC_PORT, p.HTTP_PORTS.base, p.HTTP_PORTS.stride, p.NCCL_PORTS.base, p.SGLANG_HTTP_PORT_STRIDE, "
    "e.DCGM_EXPORTER_PORT, s.DEFAULT_DCGM_EXPORTER.port, s.DEFAULT_NODE_EXPORTER.port, s.DEFAULT_PROCESS_EXPORTER.port)"
)


def _ports(offset: str | None) -> list[int]:
    env = {k: v for k, v in os.environ.items() if k != "SRTCTL_PORT_OFFSET"}
    if offset is not None:
        env["SRTCTL_PORT_OFFSET"] = offset
    out = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True, check=True).stdout
    return [int(x) for x in out.split()]


def test_no_offset_keeps_the_ports() -> None:
    assert _ports(None) == [8000, 6100, 32, 17500, 32, 9401, 9401, 9101, 9256]


def test_an_offset_moves_every_port_but_no_stride() -> None:
    assert _ports("14") == [8014, 6114, 32, 17514, 32, 9415, 9415, 9115, 9270]
