"""Unit tests for the shared optional-annotation helper.

Every spelling of "may be None" must be recognised, and a genuine multi-arm
union must not be mistaken for one.
"""

import ast
import importlib.util
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, NewType, Optional, Union

from pydantic import Field
from typing_extensions import TypeAliasType

from stickler.structured_object_evaluator.models import (
    optional_annotation as model_optional_annotation,
)
from stickler.structured_object_evaluator.models.optional_annotation import (
    annotation_is_nullable,
    is_optional_union,
    is_union,
    union_args,
    unwrap_annotated,
    unwrap_optional,
)
from stickler.utils import optional_annotation as shared_optional_annotation


class _A:
    pass


class _B:
    pass


class TestIsOptionalUnion:
    def test_all_three_spellings_of_an_optional_agree(self):
        assert is_optional_union(Optional[str]) is True
        assert is_optional_union(Union[str, None]) is True
        assert is_optional_union(str | None) is True

    def test_optional_of_a_class(self):
        assert is_optional_union(Optional[_A]) is True
        assert is_optional_union(_A | None) is True

    def test_optional_of_a_generic(self):
        assert is_optional_union(Optional[List[_A]]) is True
        assert is_optional_union(list[_A] | None) is True
        assert is_optional_union(Optional[Dict[str, int]]) is True
        assert is_optional_union(dict[str, int] | None) is True

    def test_multi_arm_union_with_none_is_not_an_optional(self):
        """No single inner type to descend into, so it must be left alone."""
        assert is_optional_union(Union[_A, _B, None]) is False
        assert is_optional_union(_A | _B | None) is False

    def test_union_without_none_is_not_an_optional(self):
        assert is_optional_union(Union[_A, _B]) is False
        assert is_optional_union(_A | _B) is False

    def test_bare_types_are_not_optional(self):
        assert is_optional_union(str) is False
        assert is_optional_union(_A) is False
        assert is_optional_union(List[str]) is False
        assert is_optional_union(list[str]) is False

    def test_none_itself_is_not_an_optional_wrapper(self):
        assert is_optional_union(None) is False
        assert is_optional_union(type(None)) is False

    def test_nested_optional_collapses_to_a_single_optional(self):
        """Python flattens ``Optional[Optional[T]]``; it stays an optional."""
        assert is_optional_union(Optional[Optional[str]]) is True


class TestIsUnionAndUnionArgs:
    """The permissive pair, for sites that search a union's arms.

    Eight of the ten converted sites ask "does *any* arm look like X", not "is
    there a single inner type". Narrowing them to the latter broke issue #33's
    models, which are annotated ``Optional[List[str]] | Any``.
    """

    def test_is_union_covers_any_arity_and_spelling(self):
        assert is_union(Optional[str]) is True
        assert is_union(Union[str, None]) is True
        assert is_union(str | None) is True
        assert is_union(Union[_A, _B]) is True
        assert is_union(_A | _B | None) is True

    def test_is_union_is_false_for_non_unions(self):
        assert is_union(str) is False
        assert is_union(List[str]) is False
        assert is_union(None) is False

    def test_union_args_drops_none_and_keeps_the_rest(self):
        assert union_args(Optional[str]) == (str,)
        assert union_args(str | None) == (str,)
        assert set(union_args(Union[_A, _B, None])) == {_A, _B}
        assert set(union_args(_A | _B | None)) == {_A, _B}

    def test_union_args_is_empty_for_a_non_union(self):
        """So callers can loop unconditionally."""
        assert union_args(str) == ()
        assert union_args(List[str]) == ()

    def test_union_args_finds_a_list_arm_in_a_wide_union(self):
        """The issue #33 shape: three arms, one of which is a list."""
        annotation = Optional[List[str]] | Any
        assert is_optional_union(annotation) is False  # not a single inner type
        assert any(
            getattr(arg, "__origin__", None) is list for arg in union_args(annotation)
        )

    def test_the_two_spellings_of_a_wide_union_agree(self):
        """Same arms, differing only in how the *union* is written."""
        assert set(union_args(Union[list[str], None, int])) == set(
            union_args(list[str] | None | int)
        )


class TestUnwrapOptional:
    def test_unwraps_every_spelling_to_the_same_inner_type(self):
        assert unwrap_optional(Optional[str]) == (str, True)
        assert unwrap_optional(Union[str, None]) == (str, True)
        assert unwrap_optional(str | None) == (str, True)

    def test_unwraps_a_generic_inner_type(self):
        assert unwrap_optional(Optional[List[_A]]) == (List[_A], True)
        assert unwrap_optional(list[_A] | None) == (list[_A], True)

    def test_returns_a_bare_type_unchanged(self):
        assert unwrap_optional(str) == (str, False)
        assert unwrap_optional(List[str]) == (List[str], False)

    def test_does_not_unwrap_a_multi_arm_union(self):
        """Must not pick an arbitrary arm."""
        assert unwrap_optional(Union[_A, _B, None]) == (Union[_A, _B, None], False)
        multi = _A | _B | None
        assert unwrap_optional(multi) == (multi, False)

    def test_the_two_spellings_unwrap_identically(self):
        assert unwrap_optional(Optional[_A]) == unwrap_optional(_A | None)
        assert unwrap_optional(Optional[List[_A]])[1] == unwrap_optional(list[_A] | None)[1]


class TestAnnotationIsNullable:
    def test_every_union_with_a_none_arm_is_nullable(self):
        assert annotation_is_nullable(Optional[str]) is True
        assert annotation_is_nullable(str | None) is True
        assert annotation_is_nullable(Union[_A, _B, None]) is True
        assert annotation_is_nullable(_A | _B | None) is True

    def test_sees_through_annotated(self):
        assert annotation_is_nullable(Annotated[Union[_A, _B, None], "m"]) is True
        assert annotation_is_nullable(Annotated[str, "m"]) is False

    def test_sees_through_aliases_newtypes_literals_and_nested_union_arms(self):
        maybe_str = TypeAliasType("MaybeStr", str | None)
        ns = NewType("NS", Optional[str])
        assert annotation_is_nullable(maybe_str) is True
        assert annotation_is_nullable(ns) is True
        assert annotation_is_nullable(Union[Annotated[Optional[str], "m"], Literal["b"]]) is True
        assert annotation_is_nullable(Literal["a", None]) is True
        assert annotation_is_nullable(TypeAliasType("PlainStr", str)) is False
        assert annotation_is_nullable(NewType("StrictStr", str)) is False
        assert annotation_is_nullable(Literal["a", "b"]) is False

    def test_shared_with_type_resolver_and_auto_inference(self):
        from stickler.auto.inference import unwrap_optional as auto_unwrap
        from stickler.structured_object_evaluator.models.type_resolver import (
            is_optional_type,
        )

        maybe_str = TypeAliasType("MaybeStr", str | None)
        for ann in (maybe_str, NewType("NS", Optional[str]), Literal["a", None]):
            assert is_optional_type(ann) is True
            assert auto_unwrap(ann)[1] is True

    def test_a_union_without_none_or_a_bare_type_is_not_nullable(self):
        assert annotation_is_nullable(Union[_A, _B]) is False
        assert annotation_is_nullable(str) is False
        assert annotation_is_nullable(List[Optional[str]]) is False


class TestUnwrapAnnotated:
    def test_strips_the_wrapper_down_to_the_wrapped_type(self):
        assert unwrap_annotated(Annotated[str, "m"]) is str
        assert unwrap_annotated(Annotated[List[str], "m"]) == List[str]
        assert unwrap_annotated(Annotated[list, "m"]) is list

    def test_keeps_multiple_metadata_entries_out_of_the_result(self):
        assert unwrap_annotated(Annotated[int, "a", "b", "c"]) is int

    def test_unwraps_a_pydantic_field_as_metadata(self):
        """The spelling a `Field(description=...)` produces."""
        assert unwrap_annotated(Annotated[List[str], Field(description="d")]) == List[str]

    def test_returns_anything_else_unchanged(self):
        assert unwrap_annotated(str) is str
        assert unwrap_annotated(List[str]) == List[str]
        assert unwrap_annotated(Optional[str]) == Optional[str]
        assert unwrap_annotated(list) is list

    def test_does_not_reach_inside_a_union(self):
        """A union is not `Annotated`; destructuring it is `union_args`' job.

        `Optional[Annotated[T, ...]]` therefore comes back untouched -- the
        wrapper is on the *arm*, so a caller has to unwrap after descending.
        """
        wrapped = Optional[Annotated[List[str], "m"]]
        assert unwrap_annotated(wrapped) == wrapped

    def test_composes_with_union_args_to_reach_the_inner_type(self):
        """How the readers actually use it: descend, then unwrap."""
        arms = union_args(Optional[Annotated[List[str], "m"]])
        assert [unwrap_annotated(arm) for arm in arms] == [List[str]]

    def test_nested_annotated_is_flattened_by_typing_so_one_pass_suffices(self):
        assert unwrap_annotated(Annotated[Annotated[str, "a"], "b"]) is str

    def test_pep604_annotated_optional_normalises_to_the_subscript_form(self):
        """`Annotated[T, ...] | None` and `Optional[Annotated[T, ...]]` are one type."""
        assert (Annotated[List[str], "m"] | None) == Optional[Annotated[List[str], "m"]]


class TestSharedOptionalAnnotationModule:
    """Verify the shared module is the single source of truth without heavy imports."""

    def test_models_module_reexports_shared_functions(self):
        for name in (
            "annotation_is_nullable",
            "is_union",
            "union_args",
            "is_optional_union",
            "unwrap_optional",
            "unwrap_annotated",
        ):
            assert getattr(model_optional_annotation, name) is getattr(
                shared_optional_annotation, name
            )

    def test_shared_module_handles_optional_and_pep604_directly(self):
        assert shared_optional_annotation.unwrap_optional(Optional[_A]) == (_A, True)
        assert shared_optional_annotation.unwrap_optional(_A | None) == (_A, True)
        assert shared_optional_annotation.is_optional_union(Optional[_A]) is True
        assert shared_optional_annotation.is_optional_union(_A | None) is True
        assert shared_optional_annotation.is_union(_A | _B) is True
        assert set(shared_optional_annotation.union_args(_A | _B | None)) == {_A, _B}

    def test_shared_module_and_consumers_introduce_no_heavy_cross_package_edges(self):
        """The shared module stays stdlib-only and data_extractors stays decoupled."""
        shared_path = Path(shared_optional_annotation.__file__).resolve()
        shared_tree = ast.parse(shared_path.read_text(encoding="utf-8"))
        shared_imports = set()
        for node in ast.walk(shared_tree):
            if isinstance(node, ast.Import):
                shared_imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                shared_imports.add(node.module.split(".")[0])
        assert shared_imports <= {"types", "typing"}

        # Loading the shared module in isolation succeeds with zero stickler/pydantic imports.
        spec = importlib.util.spec_from_file_location(
            "_isolated_optional_annotation", shared_path
        )
        assert spec is not None and spec.loader is not None
        isolated = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(isolated)
        assert isolated.unwrap_optional(_A | None) == (_A, True)

        # data_extractors must not import auto, structured_object_evaluator, or pydantic.
        from stickler.reporting.html.utils import data_extractors

        extractor_path = Path(data_extractors.__file__).resolve()
        extractor_tree = ast.parse(extractor_path.read_text(encoding="utf-8"))
        extractor_modules = []
        for node in ast.walk(extractor_tree):
            if isinstance(node, ast.Import):
                extractor_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                extractor_modules.append(node.module)
        for forbidden in (
            "pydantic",
            "stickler.auto",
            "stickler.structured_object_evaluator",
        ):
            assert not any(
                m == forbidden or m.startswith(f"{forbidden}.")
                for m in extractor_modules
            ), f"data_extractors.py unexpectedly imports {forbidden}"
