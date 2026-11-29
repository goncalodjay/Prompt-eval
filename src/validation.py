"""JSON Schema validation and expected-answer comparison."""

from __future__ import annotations

from typing import Any
from urllib.parse import unquote

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for

# Keywords whose subschemas apply to the same instance value (no progress made).
_SAME_VALUE_ONE = ("not", "if", "then", "else")
_SAME_VALUE_LIST = ("allOf", "anyOf", "oneOf")
_SAME_VALUE_MAP = ("dependentSchemas", "dependencies")
# Keywords whose subschemas apply to a nested value (or are only definitions).
_NESTED_ONE = (
    "additionalProperties",
    "unevaluatedProperties",
    "additionalItems",
    "unevaluatedItems",
    "contains",
    "propertyNames",
    "items",
)
_NESTED_LIST = ("items", "prefixItems")
_NESTED_MAP = ("properties", "patternProperties", "$defs", "definitions")


def _validator_class(schema: dict[str, Any]):
    return validator_for(schema, default=Draft202012Validator)


def _resolve_ref(root: Any, ref: str) -> Any:
    """Resolve a local JSON pointer reference, or raise ``ValueError``."""
    error = ValueError(f"Unresolvable or non-local $ref: {ref}")
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        raise error
    node = root
    for part in unquote(ref).split("/")[1:]:
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            raise error
    if not isinstance(node, (dict, bool)):
        raise ValueError(f"$ref does not point to a schema: {ref}")
    return node


def _subschemas(node: dict[str, Any], one, many, mapping) -> list[dict[str, Any]]:
    found: list[Any] = [node[k] for k in one if k in node]
    for key in many:
        if isinstance(node.get(key), list):
            found += node[key]
    for key in mapping:
        if isinstance(node.get(key), dict):
            found += node[key].values()
    return [s for s in found if isinstance(s, dict)]


def _walk_schema(root: dict[str, Any]) -> None:
    """Check every reference and reject loops that never consume the instance.

    Recursion through ``properties`` or ``items`` is fine: it ends with the data.
    """
    same_value: dict[int, list[int]] = {}
    queue: list[dict[str, Any]] = [root]
    while queue:
        node = queue.pop()
        if id(node) in same_value:
            continue
        if "$dynamicRef" in node or "$recursiveRef" in node:
            raise ValueError("$dynamicRef and $recursiveRef are not supported.")
        if node is not root and isinstance(node.get("$id"), str):
            raise ValueError("Nested $id is not supported.")
        direct = _subschemas(node, _SAME_VALUE_ONE, _SAME_VALUE_LIST, _SAME_VALUE_MAP)
        if "$ref" in node:
            target = _resolve_ref(root, str(node["$ref"]))
            if isinstance(target, dict):
                direct.append(target)
        same_value[id(node)] = [id(s) for s in direct]
        queue += direct
        queue += _subschemas(node, _NESTED_ONE, _NESTED_LIST, _NESTED_MAP)

    done: set[int] = set()
    for first in same_value:
        if first in done:
            continue
        active = {first}
        stack = [(first, iter(same_value[first]))]
        while stack:
            current, children = stack[-1]
            child = next(children, None)
            if child is None:
                stack.pop()
                active.discard(current)
                done.add(current)
            elif child in active:
                raise ValueError("Recursive $ref loop: validation would never terminate.")
            elif child not in done:
                active.add(child)
                stack.append((child, iter(same_value[child])))


def check_schema(schema: Any) -> None:
    """Raise ``ValueError`` if the schema cannot be used as a tool input schema.

    Only local references are supported: validation must never need the network.
    """
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError('The schema root must be an object with "type": "object".')
    try:
        _validator_class(schema).check_schema(schema)
        _walk_schema(schema)
        validate_instance(schema, {})  # probe for errors only raised while validating
    except SchemaError as exc:
        raise ValueError(f"Invalid JSON Schema at {exc.json_path}: {exc.message}") from exc
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - recursion, reference errors, etc.
        raise ValueError(f"Unusable JSON Schema: {type(exc).__name__}") from exc


def declared_names(schema: Any) -> set[str]:
    """Every property name written in the schema (safe to show in logs)."""
    names: set[str] = set()
    stack = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if isinstance(node.get("properties"), dict):
                names.update(node["properties"])
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return names


def _log_path(parts, names: set[str]) -> str:
    """JSON path with keys that are not declared in the schema masked."""
    path = "$"
    for part in parts:
        if isinstance(part, int):
            path += f"[{part}]"
        else:
            path += f".{part}" if part in names else ".<key>"
    return path


def validate_instance(schema: dict[str, Any], instance: Any) -> list[dict[str, str]]:
    """Return one ``{path, log_path, message, rule}`` entry per schema violation.

    ``path`` and ``message`` may contain document-derived content; ``log_path``
    and ``rule`` never do.
    """
    validator = _validator_class(schema)(schema)
    errors = sorted(validator.iter_errors(instance), key=lambda e: (e.json_path, e.message))
    names = declared_names(schema)
    return [
        {
            "path": e.json_path,
            "log_path": _log_path(e.absolute_path, names),
            "message": e.message,
            "rule": str(e.validator),
        }
        for e in errors
    ]


# --------------------------------------------------------------------------- #
# Expected-answer comparison
# --------------------------------------------------------------------------- #
def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _scalars_equal(expected: Any, actual: Any) -> bool:
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip() == actual.strip()
    if _is_number(expected) and _is_number(actual):
        return expected == actual
    # Everything else (bool, null, empty containers) needs the same type and value.
    return type(expected) is type(actual) and expected == actual


def _leaf_count(value: Any) -> int:
    if isinstance(value, dict) and value:
        return sum(_leaf_count(v) for v in value.values())
    if isinstance(value, list) and value:
        return sum(_leaf_count(v) for v in value)
    return 1


_MISSING = object()


def _compare(expected: Any, actual: Any, path: str, mismatches: list) -> tuple[int, int]:
    """Return ``(matched_leaves, total_leaves)`` and collect mismatches."""
    if expected is _MISSING or actual is _MISSING:
        present = actual if expected is _MISSING else expected
        entry: dict[str, Any] = {"path": path}
        if expected is _MISSING:
            entry.update(problem="unexpected", actual=actual)
        else:
            entry.update(problem="missing", expected=expected)
        mismatches.append(entry)
        return 0, _leaf_count(present)

    if isinstance(expected, dict) and isinstance(actual, dict) and (expected or actual):
        keys = list(expected) + [k for k in actual if k not in expected]
        pairs = [
            (expected.get(k, _MISSING), actual.get(k, _MISSING), f"{path}.{k}")
            for k in keys
        ]
    elif isinstance(expected, list) and isinstance(actual, list) and (expected or actual):
        pairs = [
            (
                expected[i] if i < len(expected) else _MISSING,
                actual[i] if i < len(actual) else _MISSING,
                f"{path}[{i}]",
            )
            for i in range(max(len(expected), len(actual)))
        ]
    else:
        if _scalars_equal(expected, actual):
            return 1, 1
        mismatches.append(
            {"path": path, "problem": "different", "expected": expected, "actual": actual}
        )
        return 0, max(_leaf_count(expected), _leaf_count(actual))

    matched = total = 0
    for exp, act, child_path in pairs:
        m, t = _compare(exp, act, child_path, mismatches)
        matched += m
        total += t
    return matched, total


def compare_expected(expected: Any, actual: Any) -> tuple[float, list[dict[str, Any]]]:
    """Compare an extraction with the expected answer, leaf by leaf.

    Accuracy is ``matched leaves / total leaves``. Objects are compared by key
    and arrays by position; missing and extra entries count against the score.
    The only normalization is: strings are trimmed, and int/float values are
    compared numerically (booleans are not numbers).
    """
    mismatches: list[dict[str, Any]] = []
    matched, total = _compare(expected, actual, "$", mismatches)
    return matched / total, mismatches
