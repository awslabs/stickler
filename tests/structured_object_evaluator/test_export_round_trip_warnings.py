"""Regression tests for export round-trip warnings (#891)."""

import warnings
from typing import Dict, List

import pytest
from pydantic import BaseModel

from stickler import ComparableField, StructuredModel


class _Sub(StructuredModel):
    v: str = ComparableField()


class _Card(StructuredModel):
    a: str = ComparableField(threshold=1.0)
    b: str = ComparableField(threshold=1.0)


class _Plain(BaseModel):
    a: str
    b: str


class TestDroppedModelDefaultWarnings:
    @pytest.mark.parametrize("export", ["to_json_schema", "to_stickler_config"])
    def test_list_of_model_default_warns(self, export):
        class Doc(StructuredModel):
            k: str = ComparableField()
            f: List[_Sub] = ComparableField(default=[_Sub(v="a")])

        with pytest.warns(UserWarning, match=r"Doc\.f.*drops its default"):
            getattr(Doc, export)()

    @pytest.mark.parametrize("export", ["to_json_schema", "to_stickler_config"])
    def test_single_model_default_warns(self, export):
        class Doc(StructuredModel):
            k: str = ComparableField()
            f: _Sub = ComparableField(default=_Sub(v="a"))

        with pytest.warns(UserWarning, match=r"Doc\.f.*drops its default"):
            getattr(Doc, export)()

    @pytest.mark.parametrize("export", ["to_json_schema", "to_stickler_config"])
    @pytest.mark.parametrize("annotation", [List[_Sub], _Sub, _Plain, Dict[str, _Card]])
    def test_custom_default_factory_on_model_field_warns_without_calling_it(
        self, export, annotation
    ):
        def _boom():
            raise AssertionError("default_factory must not be invoked during export")

        cls = type(
            "FactoryDoc",
            (StructuredModel,),
            {
                "__annotations__": {"k": str, "f": annotation},
                "k": ComparableField(),
                "f": ComparableField(default_factory=_boom),
            },
        )

        with pytest.warns(UserWarning, match=r"FactoryDoc\.f.*drops its default"):
            getattr(cls, export)()

    @pytest.mark.parametrize(
        "annotation, default_val",
        [
            (_Plain, _Plain(a="x", b="y")),
            (List[_Plain], [_Plain(a="x", b="y")]),
            (Dict[str, _Card], {"q": _Card(a="hi", b="bye")}),
        ],
    )
    def test_to_json_schema_warns_on_plain_model_and_mapping_model_defaults(
        self, annotation, default_val
    ):
        cls = type(
            "Doc",
            (StructuredModel,),
            {
                "__annotations__": {"k": str, "f": annotation},
                "k": ComparableField(),
                "f": ComparableField(default=default_val),
            },
        )

        with pytest.warns(UserWarning, match=r"Doc\.f.*drops its default"):
            cls.to_json_schema()

    @pytest.mark.parametrize("export", ["to_json_schema", "to_stickler_config"])
    def test_empty_and_none_model_defaults_do_not_warn(self, export):
        class Doc(StructuredModel):
            single_none: _Sub | None = ComparableField(default=None)
            items_empty: List[_Sub] = ComparableField(default=[])
            items_factory: List[_Sub] = ComparableField(default_factory=list)
            required_single: _Sub = ComparableField(default=...)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            getattr(Doc, export)()

        assert caught == []


class TestNestedListModelWarnings:
    @pytest.mark.parametrize("export", ["to_json_schema", "to_stickler_config"])
    @pytest.mark.parametrize(
        "annotation, model_name",
        [
            (List[List[Dict[str, _Card]]], "_Card"),
            (List[List[Dict[str, _Plain]]], "_Plain"),
            (List[List[_Plain]], "_Plain"),
        ],
    )
    def test_model_inside_nested_list_warns(self, export, annotation, model_name):
        cls = type(
            "Nested",
            (StructuredModel,),
            {"__annotations__": {"m": annotation}, "m": ComparableField()},
        )

        with pytest.warns(UserWarning, match=rf"Nested\.m.*{model_name}.*dicts"):
            getattr(cls, export)()

    @pytest.mark.parametrize("export", ["to_json_schema", "to_stickler_config"])
    @pytest.mark.parametrize(
        "annotation",
        [
            Dict[str, _Card],
            List[Dict[str, _Card]],
            List[_Plain],
            List[List[int]],
        ],
    )
    def test_non_diverging_shapes_do_not_warn(self, export, annotation):
        cls = type(
            "NoWarn",
            (StructuredModel,),
            {"__annotations__": {"m": annotation}, "m": ComparableField()},
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            getattr(cls, export)()

        assert caught == []
