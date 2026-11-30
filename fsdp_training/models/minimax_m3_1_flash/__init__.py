# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""MiniMax-M3.1-Flash Training plugin.

The plugin loader imports every module in this package, so the model bridge and the
weight converter register themselves on plugin import. Nothing is re-exported here:
the converter must stay importable without the FSDPTurbo modeling package installed.
"""
