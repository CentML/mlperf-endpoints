# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter

import msgspec.json
import pytest
from inference_endpoint.dataset_manager import CuaLiteOSWorld, Dataset

pytestmark = pytest.mark.unit


def _document(task_set: str = "cua_lite_osworld_275") -> dict:
    return msgspec.json.decode(CuaLiteOSWorld.task_set_path(task_set).read_bytes())


# cua_lite_osworld_275 per domain: CUA-Lite's 328 scored tasks minus 49 live-website
# and 4 architecture-split tasks.
APPS_275 = {
    "chrome": 9,
    "gimp": 16,
    "libreoffice_calc": 46,
    "libreoffice_impress": 46,
    "libreoffice_writer": 22,
    "multi_apps": 73,
    "os": 19,
    "thunderbird": 14,
    "vlc": 12,
    "vs_code": 18,
}
ARCH_SPLIT = {
    "osworld_chrome_93eabf48",
    "osworld_libreoffice_impress_7dbc52a6",
    "osworld_vlc_8ba5ae7a",
    "osworld_vlc_9195653c",
}


def test_task_set_275():
    document = _document("cua_lite_osworld_275")
    tasks = document["tasks"]
    ids = [t["task_id"] for t in tasks]
    assert document["n"] == len(tasks) == len(set(ids)) == 275
    assert ids == sorted(ids)
    assert Counter(t["app"] for t in tasks) == APPS_275 == document["apps"]
    assert not ARCH_SPLIT & set(ids)
    for task in tasks:
        uuid = task["osworld_id"]
        assert re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", uuid)
        assert task["task_id"] == f"osworld_{task['app']}_{uuid[:8]}"
    assert re.fullmatch(r"[0-9a-f]{40}", document["osworld_fork_commit"])


def test_dataset_loads_the_task_set():
    assert Dataset.PREDEFINED["cua_lite_osworld"] is CuaLiteOSWorld
    df = CuaLiteOSWorld.generate(datasets_dir=None, task_set="cua_lite_osworld_275")
    assert list(df.columns) == CuaLiteOSWorld.COLUMN_NAMES
    assert len(df) == 275
    assert (df["prompt"] == df["task_id"]).all()
    assert list(df["task_id"]) == [t["task_id"] for t in _document()["tasks"]]


def test_default_task_set_is_275():
    assert len(CuaLiteOSWorld.generate(datasets_dir=None)) == 275


def test_unknown_task_set():
    with pytest.raises(ValueError, match="Unknown OSWorld task set"):
        CuaLiteOSWorld.generate(datasets_dir=None, task_set="osworld_all")
