import numpy as np

from semantic_otfs.data.csi_deepmimo import build_split_plan


def test_deepmimo_split_plan_is_disjoint_and_expands_over_transmitters():
    counts = {"train": 16, "val": 8, "test": 8}
    plan = build_split_plan(counts, {0: 20, 1: 20}, (2, 3), seed=7)

    for split, expected_channels in counts.items():
        users = sum(len(indices) for indices in plan[split].values())
        assert users * 2 == expected_channels

    for receiver_set in (0, 1):
        selections = [set(plan[split][receiver_set]) for split in counts]
        assert selections[0].isdisjoint(selections[1])
        assert selections[0].isdisjoint(selections[2])
        assert selections[1].isdisjoint(selections[2])
        assert all(array.dtype == np.int64 for array in (
            plan["train"][receiver_set],
            plan["val"][receiver_set],
            plan["test"][receiver_set],
        ))
