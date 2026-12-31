"""Parameters for the windowed (3-D sequence) equities generator."""

# Project:       Juniper
# Sub-Project:   JuniperData
# Application:   juniper_data
# File Name:     params.py
# Author:        Paul Calnon
# Version:       0.6.0
# License:       MIT License

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, SerializerFunctionWrapHandler, model_serializer, model_validator

from juniper_data.generators.equities.defaults import EQUITIES_SEQ_DEFAULT_FEATURE_SET, EQUITIES_SEQ_FEATURE_SET_LEVELS
from juniper_data.generators.equities.params import EquitiesParams


class EquitiesSeqParams(EquitiesParams):
    """Parameters for the windowed equities time-series generator.

    Inherits the full equities configuration (universe, date range, cost basis,
    conditioning, normalization) and adds a ``lookback`` window length and the
    ``feature_set`` the windows carry. The train/test boundary is a single
    chronological cut per ticker at ``round(n * train_ratio)`` mapped to that row's
    date; windows are assigned to a split by their target date. ``test_ratio`` is
    retained for API parity but does not gate the windowed cut — the test split is
    every window after the cut.
    """

    lookback: int = Field(
        default=64,
        ge=2,
        le=512,
        description="Number of past trading-day steps per sequence window (L).",
    )
    feature_set: Literal["levels", "log_return_range"] = Field(
        default=EQUITIES_SEQ_DEFAULT_FEATURE_SET,
        description=(
            "The columns of X (juniper-data#560). 'levels' (the default) is the 15 level features of EQUITIES_FEATURE_COLUMNS. "
            "'log_return_range' replaces them with two scale-free columns computed from the prices alone, in this order: "
            "log_return = ln(close_t / close_{t-1}) (a ticker's first row has no previous close and uses its own open) and "
            "log_range = ln(high_t / low_t). The rows, windows, dates, dt and targets are the same for both sets, so two requests "
            "that differ only here are a like-for-like comparison. 'log_return_range' refuses normalize_features=true (it is "
            "already scale-free) and refuses a ticker with a non-positive or non-finite price it reads. The fundamentals options "
            "(fundamentals_fill, incomplete_rows, allow_truncation) apply unchanged, although neither column reads a fundamental. "
            "The default is left out of the hashed params, so a request that omits this field, or states 'levels', keeps the "
            "dataset_id it had before the field existed. A deployment older than the field ignores it, as it ignores any key "
            "it does not declare, and returns the 15 levels: check that meta.n_features is 2."
        ),
    )

    @model_validator(mode="after")
    def _validate_feature_set(self) -> EquitiesSeqParams:
        """Refuse producer normalization of a scale-free feature set.

        Min-max scaling fitted on the training rows would move a zero return off zero and set the
        column's bounds from the training fold's largest moves. The combination is refused rather
        than one of the two settings being ignored without a word; the refusal is a 400 at the
        create route, before any download (the same path as the ``fundamentals_fill="drop"``
        purchase-date refusal in the parent's validator).

        Raises:
            ValueError: when ``feature_set`` is not ``"levels"`` and ``normalize_features`` is true.
        """
        if self.feature_set != EQUITIES_SEQ_FEATURE_SET_LEVELS and self.normalize_features:
            raise ValueError(f"feature_set={self.feature_set!r} is scale-free and takes no producer normalization: set normalize_features=false, or use feature_set='levels'.")
        return self

    @model_serializer(mode="wrap")
    def _omit_default_feature_set(self, handler: SerializerFunctionWrapHandler):
        """Dump without ``feature_set`` while it holds the default (juniper-data#560).

        ``generate_dataset_id`` hashes ``params.model_dump()``, and a dump fills Field defaults, so
        a field added with a default would move the ``dataset_id`` of every request that omits it:
        each cached ``equities_seq`` artifact would be minted again (from a fresh download, unless the raw
        download cache holds that ticker and date range), and two
        mints of one request can differ (``generator.py``'s module docstring). Leaving the default
        out keeps the dump, the hash and the stored ``meta.params`` of such a request exactly what
        they were before the field existed. A request that opts in dumps the field and hashes to an
        id of its own. A stored ``meta.params`` without the key validates back to the default.

        A wrap serializer rather than ``Field(exclude_if=...)``: the dependency floor is
        ``pydantic>=2.0.0``, ``exclude_if`` is newer than that, and a pydantic without it accepts
        the unknown keyword with only a deprecation warning -- the id of every default request
        would move while the tests here ran green on a newer one.

        No return annotation, on purpose: pydantic builds the serialization-mode JSON schema from
        it, and ``-> dict[str, Any]`` made ``model_json_schema(mode="serialization")`` an open
        object with no properties at all. Unannotated, that schema is the model's own and the dump
        is byte-for-byte what it was (``test_the_serialization_schema_still_lists_the_fields``).
        """
        data: dict[str, Any] = handler(self)
        if data.get("feature_set") == EQUITIES_SEQ_DEFAULT_FEATURE_SET:
            del data["feature_set"]
        return data
