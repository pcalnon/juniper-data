"""``equities_seq``'s opt-in scale-free feature set (juniper-data#560, R4 of juniper-ml's LMU equities study).

``feature_set="log_return_range"`` replaces the 15 level columns of ``X`` with ``log_return``
(``ln(close_t / close_{t-1})``; a ticker's first row uses its own open) and ``log_range``
(``ln(high_t / low_t)``). What these tests pin:

- the default is unchanged, down to the ``dataset_id``: the ids below were computed on ``main`` at
  ``9d9bb8b4``, before the field existed, and a request that omits the field or states the
  default must still hash to them;
- the opt-in changes the columns of ``X`` and nothing else -- the windows, dates, ``dt`` and
  targets equal the levels run's for the same request;
- each value is the log ratio of the conditioned series' own prices, the previous ROW's close
  included, which is where the study's prototype (per window, the window's own open on its first
  step) and the generator differ;
- the refusals: producer normalization (400 at the route, before the cache), and a non-positive
  or non-finite price that a column reads.
"""

# Project:       Juniper
# Sub-Project:   JuniperData
# Application:   juniper_data
# File Name:     test_equities_seq_feature_set.py
# Author:        Paul Calnon
# Version:       0.6.0
# License:       MIT License

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

pd = pytest.importorskip("pandas")
pytest.importorskip("yfinance")

from fastapi.testclient import TestClient  # noqa: E402

from juniper_data.api.app import create_app  # noqa: E402
from juniper_data.api.routes import datasets  # noqa: E402
from juniper_data.api.settings import Settings  # noqa: E402
from juniper_data.core.dataset_id import generate_dataset_id  # noqa: E402
from juniper_data.generators.equities.defaults import (  # noqa: E402
    EQUITIES_FEATURE_COLUMNS,
    EQUITIES_SEQ_DEFAULT_FEATURE_SET,
    EQUITIES_SEQ_FEATURE_SET_LEVELS,
    EQUITIES_SEQ_FEATURE_SET_LOG_RETURN_RANGE,
    EQUITIES_SEQ_LOG_RETURN_RANGE_COLUMNS,
)
from juniper_data.generators.equities.params import EquitiesParams  # noqa: E402
from juniper_data.generators.equities_seq import VERSION, EquitiesSeqGenerator, EquitiesSeqParams, get_schema  # noqa: E402
from juniper_data.storage.memory import InMemoryDatasetStore  # noqa: E402
from juniper_data.tests.unit.test_equities_seq_generator import _generate, _mocked, _ohlcv, _shares  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.generators]

_LRR = EQUITIES_SEQ_FEATURE_SET_LOG_RETURN_RANGE
_SPLITS = ("train", "val", "test")
# Every per-window key but ``X``: the feature set must leave each of them exactly as it was.
_NON_FEATURE_KEYS = ("y", "y_reg", "date", "dt", "target_dt", "window_end_date", "ticker_code", "observed_mask")

# (params, dataset_id) computed on juniper-data ``main`` at 9d9bb8b4, the commit before the field.
_PRE_FIELD_IDS: tuple[tuple[dict[str, object], str], ...] = (
    ({}, "equities_seq-6.0.0-20281beac618a62a"),
    ({"symbols": ["AAPL"], "fundamentals_fill": "drop", "normalize_features": False, "regression_target": "log_return"}, "equities_seq-6.0.0-50f0249a21462fbc"),
    ({"symbols": ["AAPL", "MSFT"], "start_date": "2008-01-01", "end_date": "2011-01-01", "use_cache": False, "lookback": 5}, "equities_seq-6.0.0-03961fc32a8006a7"),
)


def _id(params: EquitiesSeqParams) -> str:
    return generate_dataset_id(generator="equities_seq", version=VERSION, params=params.model_dump())


def _frame(close, high=None, low=None, open_=None):
    """A conditioned-frame stand-in: only the four price columns the feature set reads."""
    close = np.asarray(close, dtype=float)
    index = pd.bdate_range("2020-01-01", periods=len(close))
    return pd.DataFrame(
        {
            "open": close if open_ is None else np.asarray(open_, dtype=float),
            "high": close * 1.01 if high is None else np.asarray(high, dtype=float),
            "low": close * 0.99 if low is None else np.asarray(low, dtype=float),
            "close": close,
        },
        index=index,
    )


class TestTheDefaultIsUnchanged:
    """The field moved no existing ``dataset_id`` and no stored ``meta.params``."""

    @pytest.mark.parametrize(("kwargs", "expected"), _PRE_FIELD_IDS)
    def test_a_request_that_omits_the_field_keeps_its_pre_field_id(self, kwargs, expected) -> None:
        assert _id(EquitiesSeqParams(**kwargs)) == expected

    @pytest.mark.parametrize(("kwargs", "expected"), _PRE_FIELD_IDS)
    def test_stating_the_default_hashes_like_omitting_it(self, kwargs, expected) -> None:
        assert _id(EquitiesSeqParams(**kwargs, feature_set="levels")) == expected

    def test_the_default_dump_has_exactly_the_pre_field_keys(self) -> None:
        expected = set(EquitiesParams.model_fields) | {"lookback"}
        assert set(EquitiesSeqParams().model_dump()) == expected
        assert set(EquitiesSeqParams().model_dump(mode="json")) == expected

    def test_a_stored_dump_without_the_key_validates_back_to_the_default(self) -> None:
        stored = EquitiesSeqParams(symbols=["AAPL"]).model_dump()
        assert EquitiesSeqParams(**stored).feature_set == EQUITIES_SEQ_DEFAULT_FEATURE_SET == EQUITIES_SEQ_FEATURE_SET_LEVELS

    def test_the_flat_generator_has_no_feature_set(self) -> None:
        assert "feature_set" not in EquitiesParams.model_fields

    def test_the_serialization_schema_still_lists_the_fields(self) -> None:
        # A return annotation on the wrap serializer replaces this schema with an open object.
        properties = EquitiesSeqParams.model_json_schema(mode="serialization").get("properties", {})
        assert set(EquitiesParams.model_fields) | {"lookback", "feature_set"} <= set(properties)


class TestTheOptIn:
    def test_it_dumps_the_field_and_hashes_to_an_id_of_its_own(self) -> None:
        for kwargs, expected in _PRE_FIELD_IDS:
            opted = EquitiesSeqParams(**kwargs, feature_set=_LRR)
            assert opted.model_dump()["feature_set"] == _LRR
            assert opted.model_dump(mode="json")["feature_set"] == _LRR
            assert _id(opted) != expected

    def test_an_explicit_exclude_still_drops_it(self) -> None:
        assert "feature_set" not in EquitiesSeqParams(feature_set=_LRR).model_dump(exclude={"feature_set"})

    def test_an_unknown_value_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="feature_set"):
            EquitiesSeqParams(feature_set="ret_range")

    def test_producer_normalization_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="normalize_features=false"):
            EquitiesSeqParams(feature_set=_LRR, normalize_features=True)

    def test_the_levels_set_still_takes_normalization(self) -> None:
        assert EquitiesSeqParams(feature_set="levels", normalize_features=True).normalize_features is True

    def test_the_schema_documents_both_values_and_the_default(self) -> None:
        prop = get_schema()["properties"]["feature_set"]
        assert prop["enum"] == [EQUITIES_SEQ_FEATURE_SET_LEVELS, _LRR]
        assert prop["default"] == EQUITIES_SEQ_FEATURE_SET_LEVELS
        assert "log_return" in prop["description"] and "log_range" in prop["description"]


class TestLogReturnRangeFeatures:
    """``_log_return_range_features`` on a frame whose answer is known."""

    def test_columns_are_the_previous_rows_close_and_the_high_low_range(self) -> None:
        close = np.array([10.0, 11.0, 9.9, 12.0])
        frame = _frame(close, high=close * 1.05, low=close * 0.97, open_=[9.5, 1.0, 1.0, 1.0])
        out = EquitiesSeqGenerator._log_return_range_features("AAA", frame)
        assert out.dtype == np.float32 and out.shape == (4, len(EQUITIES_SEQ_LOG_RETURN_RANGE_COLUMNS))
        expected_return = np.log([10.0 / 9.5, 11.0 / 10.0, 9.9 / 11.0, 12.0 / 9.9])
        np.testing.assert_array_equal(out[:, 0], expected_return.astype(np.float32))
        np.testing.assert_array_equal(out[:, 1], np.log(np.full(4, 1.05 / 0.97)).astype(np.float32))

    def test_only_the_first_rows_open_is_read(self) -> None:
        # A non-positive open after the first row is not an input, so it is not refused.
        frame = _frame([10.0, 11.0, 12.0], open_=[10.0, 0.0, -1.0])
        assert np.isfinite(EquitiesSeqGenerator._log_return_range_features("AAA", frame)).all()

    @pytest.mark.parametrize(
        ("column", "row", "value"),
        [("close", 2, 0.0), ("close", 1, np.nan), ("close", 1, np.inf), ("high", 3, -1.0), ("high", 2, np.inf), ("low", 0, 0.0), ("low", 2, np.inf), ("open", 0, 0.0), ("open", 0, np.nan), ("open", 0, np.inf)],
    )
    def test_a_bad_price_it_reads_is_refused_naming_the_ticker(self, column, row, value) -> None:
        frame = _frame([10.0, 11.0, 12.0, 13.0])
        frame.iloc[row, frame.columns.get_loc(column)] = value
        with pytest.raises(ValueError, match=r"equities_seq: AAA has 1 row\(s\) with a non-positive or non-finite price") as caught:
            EquitiesSeqGenerator._log_return_range_features("AAA", frame)
        assert str(frame.index[row].date()) in str(caught.value)
        assert "feature_set='levels'" in str(caught.value)

    def test_the_refusal_counts_every_bad_row_and_names_the_first(self) -> None:
        frame = _frame([10.0, 11.0, 12.0, 13.0, 14.0])
        frame.iloc[3, frame.columns.get_loc("low")] = 0.0
        frame.iloc[1, frame.columns.get_loc("close")] = -1.0
        with pytest.raises(ValueError, match=r"AAA has 2 row\(s\)") as caught:
            EquitiesSeqGenerator._log_return_range_features("AAA", frame)
        assert f"(first {frame.index[1].date()})" in str(caught.value)

    @pytest.mark.parametrize(("column", "values"), [("low", [9.9, 5e-324, 11.9]), ("close", [10.0, 5e-324, 12.0])])
    def test_a_ratio_that_overflows_or_underflows_is_refused(self, column, values) -> None:
        # Positive and finite, so the input check passes, but high / low overflows float64 to inf, or
        # close / previous close underflows to 0 (log -inf) and overflows on the next row.
        frame = _frame([10.0, 11.0, 12.0], low=[9.9, 10.9, 11.9]) if column == "close" else _frame([10.0, 11.0, 12.0], low=values)
        if column == "close":
            frame["close"] = values
        with pytest.raises(ValueError, match=r"AAA has \d+ row\(s\) whose price ratio overflows or underflows"):
            EquitiesSeqGenerator._log_return_range_features("AAA", frame)

    def test_an_empty_frame_gives_an_empty_two_column_matrix(self) -> None:
        out = EquitiesSeqGenerator._log_return_range_features("AAA", _frame([]))
        assert out.shape == (0, 2) and out.dtype == np.float32


class TestTheArtifact:
    """End to end through ``generate``, against the source prices and the levels run of the same request."""

    @staticmethod
    def _pair(**overrides):
        ohlcv = {"AAPL": _ohlcv(seed=51), "MSFT": _ohlcv(seed=52)}
        for source in ohlcv.values():
            # A dividend-adjusted close that is NOT the close: log_return is a PRICE return.
            source["Adj Close"] = source["Close"] * np.linspace(0.9, 1.0, len(source))
        levels = _generate(["AAPL", "MSFT"], ohlcv, _shares(), lookback=6, **overrides)
        scale_free = _generate(["AAPL", "MSFT"], ohlcv, _shares(), lookback=6, feature_set=_LRR, **overrides)
        return ohlcv, levels, scale_free

    @staticmethod
    def _expected(source, date: int) -> tuple[np.float32, np.float32]:
        """Both columns for one row, from the mocked download itself.

        Not from the levels run's ``X``, so the expected value does not come out of the code path it
        checks; and the raw download also pins that conditioning dropped no row here (the default
        fill keeps every downloaded row but the last). ``equities_seq`` passes no ``embargo`` to
        ``window_one_ticker``, so no window is purged. Under ``fundamentals_fill='drop'`` the two
        differ at a ticker's first kept row (``test_under_drop_the_first_kept_row_uses_its_open``).
        """
        position = int(np.flatnonzero(source.index.strftime("%Y%m%d").astype(int) == date)[0])
        previous_close = source["Close"].iloc[position - 1] if position else source["Open"].iloc[0]
        log_return = np.float32(np.log(source["Close"].iloc[position] / previous_close))
        log_range = np.float32(np.log(source["High"].iloc[position] / source["Low"].iloc[position]))
        return log_return, log_range

    def test_only_the_columns_of_x_change(self) -> None:
        _, levels, scale_free = self._pair()
        assert set(levels) == set(scale_free)
        for split in _SPLITS:
            assert scale_free[f"X_{split}"].shape[0] > 0, f"the fixture emitted no {split} windows"
            assert scale_free[f"X_{split}"].shape == levels[f"X_{split}"].shape[:2] + (2,)
            assert scale_free[f"X_{split}"].dtype == np.float32
            for key in _NON_FEATURE_KEYS:
                np.testing.assert_array_equal(scale_free[f"{key}_{split}"], levels[f"{key}_{split}"], err_msg=f"{key}_{split}")
        np.testing.assert_array_equal(scale_free["ticker_vocab"], levels["ticker_vocab"])

    def test_every_value_is_the_log_ratio_of_the_series_own_prices(self) -> None:
        ohlcv, _, scale_free = self._pair()
        vocab = scale_free["ticker_vocab"].tolist()
        checked = 0
        for split in _SPLITS:
            for x, dates, code in zip(scale_free[f"X_{split}"], scale_free[f"date_{split}"], scale_free[f"ticker_code_{split}"], strict=True):
                source = ohlcv[vocab[int(code)]]
                for step, date in enumerate(dates):
                    log_return, log_range = self._expected(source, int(date))
                    assert x[step, 0] == log_return, (split, int(code), int(date))
                    assert x[step, 1] == log_range, (split, int(code), int(date))
                    checked += 1
        assert checked == sum(scale_free[f"X_{split}"].shape[0] * scale_free[f"X_{split}"].shape[1] for split in _SPLITS)

    def test_a_tickers_first_row_uses_its_open_and_later_window_starts_do_not(self) -> None:
        ohlcv, _, scale_free = self._pair()
        vocab = scale_free["ticker_vocab"].tolist()
        for code in (0, 1):
            source = ohlcv[vocab[code]]
            first = int(np.flatnonzero(scale_free["ticker_code_train"] == code)[0])
            assert scale_free["date_train"][first, 0] == int(source.index[0].strftime("%Y%m%d"))
            assert scale_free["X_train"][first, 0, 0] == np.float32(np.log(source["Close"].iloc[0] / source["Open"].iloc[0]))
            # The next window starts one row later. Its first step is the close-to-close return the
            # window before it holds at its second step -- not the prototype's intraday return.
            assert scale_free["X_train"][first + 1, 0, 0] == scale_free["X_train"][first, 1, 0]
            assert scale_free["X_train"][first + 1, 0, 0] != np.float32(np.log(source["Close"].iloc[1] / source["Open"].iloc[1]))

    def test_x_is_finite_where_the_bare_levels_carry_nan(self) -> None:
        # The bare defaults leave NaN in columns 7, 8 and 14 before the first SEC filing
        # (test_equities_seq_generator.py). The scale-free set reads no fundamental.
        _, levels, scale_free = self._pair()
        assert not np.isfinite(np.concatenate([levels[f"X_{split}"] for split in _SPLITS])).all()
        assert np.isfinite(np.concatenate([scale_free[f"X_{split}"] for split in _SPLITS])).all()

    def test_a_bad_price_refuses_the_mint(self) -> None:
        bad = _ohlcv(seed=53)
        bad.iloc[40, bad.columns.get_loc("Low")] = 0.0
        with pytest.raises(ValueError, match="equities_seq: AAPL has 1 row"):
            _generate(["AAPL"], {"AAPL": bad}, _shares(), lookback=6, feature_set=_LRR)
        # The same price is a value, not a divisor, under the levels set.
        assert _generate(["AAPL"], {"AAPL": bad}, _shares(), lookback=6)["X_train"].shape[2] == len(EQUITIES_FEATURE_COLUMNS)

    def test_the_refusal_names_the_offending_ticker_among_several(self) -> None:
        bad = _ohlcv(seed=56)
        bad.iloc[40, bad.columns.get_loc("High")] = -1.0
        with pytest.raises(ValueError, match="equities_seq: MSFT has 1 row"):
            _generate(["AAPL", "MSFT"], {"AAPL": _ohlcv(seed=55), "MSFT": bad}, _shares(), lookback=6, feature_set=_LRR)

    def test_under_drop_the_first_kept_row_uses_its_open(self) -> None:
        # 'drop' removes the sessions before the first filing, so the first KEPT row has a previous
        # session in the download; the feature still reads that row's own open, by design
        # (docs/REFERENCE.md, equities_seq Feature Set).
        ohlcv = {"AAPL": _ohlcv(seed=57)}
        arrays = _generate(["AAPL"], ohlcv, _shares(), lookback=6, fundamentals_fill="drop", feature_set=_LRR)
        source = ohlcv["AAPL"]
        position = int(np.flatnonzero(source.index.strftime("%Y%m%d").astype(int) == int(arrays["date_train"][0, 0]))[0])
        assert position > 0, "the fixture no longer drops a leading session under 'drop'"
        assert arrays["X_train"][0, 0, 0] == np.float32(np.log(source["Close"].iloc[position] / source["Open"].iloc[position]))


@pytest.fixture
def client(tmp_path) -> TestClient:
    storage = tmp_path / "juniper_data_storage"
    storage.mkdir()
    datasets.set_store(InMemoryDatasetStore())
    return TestClient(create_app(settings=Settings(storage_path=str(storage))))


class TestTheRoute:
    def test_normalization_is_a_400_decided_before_the_cache(self, client: TestClient) -> None:
        request = {"generator": "equities_seq", "params": {"symbols": ["AAPL"], "feature_set": _LRR, "normalize_features": True}, "persist": True}
        with patch.object(InMemoryDatasetStore, "get_meta", side_effect=AssertionError("the cache was consulted for a refused request")), patch.object(EquitiesSeqGenerator, "generate", side_effect=AssertionError("generate ran for a refused request")):
            response = client.post("/v1/datasets", json=request)
        assert response.status_code == 400
        assert response.json()["detail"].startswith("Invalid parameters:")
        assert "normalize_features=false" in response.json()["detail"]

    def test_the_meta_records_the_opt_in_and_only_the_opt_in(self, client: TestClient) -> None:
        base = {"symbols": ["AAPL"], "start_date": "2008-01-01", "end_date": "2011-01-01", "use_cache": False, "lookback": 6}
        metas = {}
        with _mocked({"AAPL": _ohlcv(seed=54)}, _shares()):
            for name, extra in (("levels", {}), ("scale_free", {"feature_set": _LRR})):
                response = client.post("/v1/datasets", json={"generator": "equities_seq", "params": {**base, **extra}, "persist": False})
                assert response.status_code == 201, response.text
                metas[name] = response.json()["meta"]
        assert metas["levels"]["n_features"] == len(EQUITIES_FEATURE_COLUMNS)
        assert "feature_set" not in metas["levels"]["params"]
        assert metas["scale_free"]["n_features"] == 2
        assert metas["scale_free"]["params"]["feature_set"] == _LRR
        assert metas["levels"]["dataset_id"] != metas["scale_free"]["dataset_id"]
        assert metas["levels"]["n_train"] == metas["scale_free"]["n_train"] and metas["levels"]["n_test"] == metas["scale_free"]["n_test"]
