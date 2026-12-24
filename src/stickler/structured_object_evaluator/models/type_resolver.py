"""Type resolution system for dynamic model creation.

This module provides utilities for converting string type names to Python types,
enabling configuration-based type specification in model_from_json().
"""

import re
from typing import Any, Dict, List, Tuple, Type, Union


class TypeResolver:
    """Resolver for converting string type names to Python types."""

    def __init__(self):
        """Initialize the resolver with built-in types."""
        self._type_registry: Dict[str, Any] = {}
        self._register_builtin_types()

    def _register_builtin_types(self):
        """Register all built-in Python types."""
        # Basic types
        self._type_registry["str"] = str
        self._type_registry["int"] = int
        self._type_registry["float"] = float
        self._type_registry["bool"] = bool
        self._type_registry["bytes"] = bytes

        # Container types
        self._type_registry["list"] = list
        self._type_registry["dict"] = dict
        self._type_registry["tuple"] = tuple
        self._type_registry["set"] = set

        # Typing module types
        from typing import Any, Dict, List, Optional, Set, Tuple

        self._type_registry["List"] = List
        self._type_registry["Dict"] = Dict
        self._type_registry["Tuple"] = Tuple
        self._type_registry["Set"] = Set
        self._type_registry["Optional"] = Optional
        self._type_registry["Union"] = Union
        self._type_registry["Any"] = Any

        # Structured model types (special handling)
        self._type_registry["structured_model"] = "structured_model"
        self._type_registry["list_structured_model"] = "list_structured_model"
        self._type_registry["optional_structured_model"] = "optional_structured_model"

    def resolve_type_string(self, type_string: str) -> Type:
        """Resolve a string type specification to a Python type.

        Supports:
        - Basic types: "str", "int", "float", "bool"
        - Generic types: "List[str]", "Dict[str, int]", "Optional[str]"
        - Union types: "Union[str, int]"
        - Nested generics: "List[Dict[str, int]]"
        - Variable-length tuples: "Tuple[int, ...]"

        Args:
            type_string: String representation of the type

        Returns:
            Resolved Python type

        Raises:
            ValueError: If type string cannot be resolved
        """
        type_string = type_string.strip()

        # A bare `Union` or `Optional` names no type. Before, the result
        # depended on the Python version: an error, a field that accepts any
        # value unvalidated (`list[Union]` up to 3.13), or one that rejects
        # every value (3.14 made `Union` a class). One rule for all versions.
        if type_string in ("Union", "Optional"):
            example = "Union[int, str]" if type_string == "Union" else "Optional[int]"
            raise ValueError(
                f"Invalid type '{type_string}': give its arguments, as in "
                f"'{example}', or use 'Any' to accept any value"
            )

        # Handle simple types first
        if type_string in self._type_registry:
            return self._type_registry[type_string]

        # Handle generic types like List[str], Dict[str, int], etc.
        if "[" in type_string and "]" in type_string:
            return self._resolve_generic_type(type_string)

        # If not found, raise error with helpful message
        available_types = list(self._type_registry.keys())
        raise ValueError(
            f"Unknown type: '{type_string}'. Available types: {available_types}"
        )

    def _resolve_generic_type(self, type_string: str) -> Type:
        """Resolve generic type specifications like List[str], Dict[str, int].

        Args:
            type_string: Generic type string like "List[str]"

        Returns:
            Resolved generic type

        Raises:
            ValueError: If generic type cannot be resolved
        """
        # Parse the generic type structure
        match = re.match(r"^([^[]+)\[(.+)\]$", type_string)
        if not match:
            raise ValueError(f"Invalid generic type format: '{type_string}'")

        base_type_name = match.group(1).strip()
        args_string = match.group(2).strip()

        # Get the base type
        if base_type_name not in self._type_registry:
            raise ValueError(f"Unknown base type: '{base_type_name}'")

        base_type = self._type_registry[base_type_name]

        # Parse the type arguments
        type_args = self._parse_type_arguments(args_string)

        # `...` is read only as the second of two Tuple arguments, as in
        # `Tuple[int, ...]`.
        is_variable_length_tuple = "..." in type_args
        if is_variable_length_tuple and not (
            base_type in (Tuple, tuple)
            and len(type_args) == 2
            and type_args[0] != "..."
            and type_args[1] == "..."
        ):
            raise ValueError(
                f"Invalid type '{type_string}': '...' is read only as the "
                f"second of two Tuple arguments, as in 'Tuple[int, ...]'"
            )

        # Resolve each argument
        resolved_args = []
        for arg in type_args[:1] if is_variable_length_tuple else type_args:
            resolved_args.append(self.resolve_type_string(arg))

        # Create the generic type
        try:
            if is_variable_length_tuple:
                return base_type[resolved_args[0], ...]
            if len(resolved_args) == 1:
                return base_type[resolved_args[0]]
            else:
                return base_type[tuple(resolved_args)]
        except (TypeError, AttributeError) as e:
            raise ValueError(
                f"Cannot create generic type {base_type_name}[{', '.join(type_args)}]: {e}"
            )

    def _parse_type_arguments(self, args_string: str) -> List[str]:
        """Parse type arguments from a string like 'str, int' or 'Dict[str, int], bool'.

        Handles nested brackets correctly.

        Args:
            args_string: String containing type arguments

        Returns:
            List of individual type argument strings
        """
        args = []
        current_arg = ""
        bracket_depth = 0

        for char in args_string:
            if char == "," and bracket_depth == 0:
                # End of current argument
                args.append(current_arg.strip())
                current_arg = ""
            else:
                if char == "[":
                    bracket_depth += 1
                elif char == "]":
                    bracket_depth -= 1
                current_arg += char

        # Add the last argument
        if current_arg.strip():
            args.append(current_arg.strip())

        return args


# Global resolver instance
_global_resolver = TypeResolver()


def resolve_type_string(type_string: str) -> Type:
    """Resolve a type string using the global resolver.

    Args:
        type_string: String representation of the type

    Returns:
        Resolved Python type
    """
    return _global_resolver.resolve_type_string(type_string)
