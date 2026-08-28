from agent_prune.model import Tool


def leave_one_out_subsets(tools: list[Tool]) -> dict[str | None, list[Tool]]:
    subsets: dict[str | None, list[Tool]] = {
        "__full__": list(tools),
        "__baseline__": [],
    }
    for excluded in tools:
        subsets[excluded.name] = [t for t in tools if t.name != excluded.name]
    return subsets
