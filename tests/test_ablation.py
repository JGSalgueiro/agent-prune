from agent_prune.model import Tool
from agent_prune.ablation import leave_one_out_subsets


def test_loo_generates_full_baseline_and_minus_each():
    tools = [Tool(name="a"), Tool(name="b"), Tool(name="c")]
    subsets = leave_one_out_subsets(tools)
    assert [t.name for t in subsets["__full__"]] == ["a", "b", "c"]
    assert subsets["__baseline__"] == []
    assert [t.name for t in subsets["a"]] == ["b", "c"]
    assert [t.name for t in subsets["b"]] == ["a", "c"]
    assert [t.name for t in subsets["c"]] == ["a", "b"]


def test_loo_single_tool():
    subsets = leave_one_out_subsets([Tool(name="only")])
    assert [t.name for t in subsets["__full__"]] == ["only"]
    assert subsets["only"] == []
    assert subsets["__baseline__"] == []
