"""``main`` of ``inverse.py`` must not import a name that the module already has from
``gadopt``: an import inside a function makes the name local to the whole function, so
every use on a path that skips the import raises ``UnboundLocalError`` (gate 186181568)."""

import symtable
from pathlib import Path

SOURCE = Path(__file__).with_name("inverse.py")
MODULE_NAMES = {"Function", "Constant", "assemble", "dx", "ds", "action", "TestFunction"}


def test_main_imports_no_module_name():
    table = symtable.symtable(SOURCE.read_text(), str(SOURCE), "exec")
    for child in table.get_children():
        if child.get_name() in ("main", "main_two_stage"):
            imported = {s.get_name() for s in child.get_symbols()
                        if s.is_local() and s.is_imported()}
            assert not imported & MODULE_NAMES, (child.get_name(), imported & MODULE_NAMES)
