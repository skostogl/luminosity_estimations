"""Old module name, kept so that existing scripts keep working; the code is now in lumimodel.model.

`import lumi_class` returns that module itself, so attributes set on it apply everywhere."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("lumimodel.model")
