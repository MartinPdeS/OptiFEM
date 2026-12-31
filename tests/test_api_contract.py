"""Reviewable call shapes for the public engine namespace."""

from dataclasses import fields, is_dataclass
import inspect
import json
from typing import get_type_hints
from pathlib import Path
import OptiFEM as fem


def contract():
    """Record accepted arguments, defaults for primitives and descriptor types.

    Returns
    -------
    dict
        Public exports and declared public class members. Free function return types
        are resolved at runtime. Opaque defaults are excluded.
    """
    entries = {}
    for name in sorted(fem.__all__):
        exported = getattr(fem, name)
        members = {name: exported}
        if inspect.isclass(exported) and is_dataclass(exported):
            entries[f"{name}.__fields__"] = [field.name for field in fields(exported) if not field.name.startswith("_")]
        if inspect.isclass(exported):
            members.update({f"{name}.{key}": getattr(exported, key) for key, value in vars(exported).items() if not key.startswith("_") and (isinstance(value, (property, staticmethod, classmethod)) or inspect.isfunction(value))})
        for path, member in members.items():
            if inspect.isclass(member) and issubclass(member, Exception):
                entries[path] = "exception " + member.__base__.__name__
            elif isinstance(member, property):
                entries[path] = "read-write" if member.fset else "read-only"
            elif not callable(member):
                entries[path] = type(member).__name__
            else:
                parameters = []
                for parameter in inspect.signature(member).parameters.values():
                    default = parameter.default
                    if default is not inspect.Parameter.empty and type(default) not in (int, float, bool, str, complex, type(None)):
                        default = Ellipsis
                    parameters.append(parameter.replace(annotation=inspect.Parameter.empty, default=default))
                entries[path] = ("class " if inspect.isclass(member) else "") + str(inspect.Signature(parameters))
                if path == name and inspect.isfunction(member):
                    result = get_type_hints(member)["return"]
                    entries[path] += " -> " + (result.__qualname__ if inspect.isclass(result) else str(result))
    return entries


def test_api_contract():
    """Catch removals and changed parameter conventions during normal tests."""
    expected = json.loads(Path(__file__).with_name("public_api.json").read_text())
    assert len(fem.__all__) == len(set(fem.__all__))
    for name in fem.__all__:
        member = getattr(fem, name)
        if callable(member):
            assert name == member.__name__
        if inspect.isfunction(member):
            assert all(parameter.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD for parameter in inspect.signature(member).parameters.values())
    assert expected == contract()


if __name__ == "__main__":
    print(json.dumps(contract(), indent=2, sort_keys=True))
