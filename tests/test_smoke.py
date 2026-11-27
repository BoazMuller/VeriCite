import importlib
import pkgutil

import vericite


def test_all_modules_import():
    for module in pkgutil.walk_packages(vericite.__path__, "vericite."):
        importlib.import_module(module.name)
