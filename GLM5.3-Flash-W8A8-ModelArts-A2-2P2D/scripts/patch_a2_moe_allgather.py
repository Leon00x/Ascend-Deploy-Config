import ast
from importlib.util import find_spec
import os
from pathlib import Path
import stat
import sys
import tempfile


A2_SELECTOR = "_select_capacity_and_expert_density_moe_comm_method"


def patch_selector(path: Path) -> bool:
    source = path.read_text(encoding="utf-8")
    selector = next(
        (node for node in ast.parse(source).body
         if isinstance(node, ast.FunctionDef) and node.name == A2_SELECTOR),
        None,
    )
    if selector is None:
        raise ValueError(f"A2 MoE selector {A2_SELECTOR} is missing in {path}")

    returns = sorted(
        node.lineno - 1 for node in ast.walk(selector) if isinstance(node, ast.Return)
    )
    lines = source.splitlines(keepends=True)
    if len(returns) != 2 or lines[returns[1]].strip() != "return MoECommType.ALLGATHER":
        raise ValueError(f"Unexpected A2 MoE selector in {path}")

    first_return = returns[0]
    current = lines[first_return].strip()
    if current == "return MoECommType.ALLGATHER":
        return False
    if current != "return MoECommType.MC2":
        raise ValueError(f"Unexpected A2 MoE return in {path}: {current}")
    lines[first_return] = lines[first_return].replace("MoECommType.MC2", "MoECommType.ALLGATHER")

    mode = stat.S_IMODE(path.stat().st_mode)
    fd, filename = tempfile.mkstemp(prefix=".ascend_forward_context.", dir=path.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            output.writelines(lines)
        temporary.chmod(mode)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def main() -> None:
    package = find_spec("vllm_ascend")
    if package is None or not package.origin:
        raise ValueError("Cannot locate the installed vllm_ascend package")
    path = Path(package.origin).with_name("ascend_forward_context.py").resolve()
    changed = patch_selector(path)
    status = "applied" if changed else "already applied"
    print(f"A2 MoE communication set to ALLGATHER ({status}): {path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, SyntaxError, ValueError) as error:
        sys.exit(f"[ERROR] Cannot set A2 MoE communication to ALLGATHER: {error}")
