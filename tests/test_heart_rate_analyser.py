import allure
import pytest

from ecg_interpreter.consts.consts import MAX_HEART_RATE
from ecg_interpreter.ecg.heart_rate_analyser import (
    analyze_heart_rate,
    average_heart_rate,
    heart_rate_range,
)
from ecg_interpreter.models.interpretation import Diagnosis


@allure.feature("Анализ ЧСС")
@allure.story("analyze_heart_rate — классификация")
class TestAnalyzeHeartRate:

    @allure.title("Классификация ЧСС: границы и классы эквивалентности")
    @pytest.mark.parametrize(
        ("heart_rate", "expected"),
        [
            pytest.param(0.0, Diagnosis.BRADYCARDIA, id="min-allowed-value"),
            pytest.param(30.0, Diagnosis.BRADYCARDIA, id="deep-bradycardia"),
            pytest.param(59.9, Diagnosis.BRADYCARDIA, id="bradycardia-below-boundary"),
            pytest.param(60.0, Diagnosis.NORMAL, id="normal-lower-boundary"),
            pytest.param(60.1, Diagnosis.NORMAL, id="normal-just-above-lower-boundary"),
            pytest.param(75.0, Diagnosis.NORMAL, id="inside-normal-range"),
            pytest.param(99.9, Diagnosis.NORMAL, id="normal-just-below-upper-boundary"),
            pytest.param(100.0, Diagnosis.NORMAL, id="normal-upper-boundary"),
            pytest.param(100.1, Diagnosis.TACHYCARDIA, id="tachycardia-just-above-upper-boundary"),
            pytest.param(150.0, Diagnosis.TACHYCARDIA, id="deep-tachycardia"),
            pytest.param(300.0, Diagnosis.TACHYCARDIA, id="max-allowed-value"),
        ],
    )
    def test_analyze_heart_rate_classification(self, heart_rate, expected):
        result = analyze_heart_rate(heart_rate)
        assert result == expected, (
            f"При ЧСС {heart_rate} ожидался диагноз {expected}, получен {result}"
        )

    @allure.title("Некорректные значения ЧСС вызывают ValueError")
    @pytest.mark.parametrize(
        ("heart_rate", "expected_message"),
        [
            pytest.param(None, "Значение ЧСС не может быть пустыми", id="none"),
            pytest.param(-0.1, "Значение ЧСС не может быть отрицательным", id="just-below-zero"),
            pytest.param(-100.0, "Значение ЧСС не может быть отрицательным", id="deep-negative"),
            pytest.param(float("-inf"), "Значение ЧСС не может быть отрицательным", id="negative-infinity"),
            pytest.param(MAX_HEART_RATE + 0.1, "Значение ЧСС физиологически невозможно", id="just-above-max"),
            pytest.param(1000.0, "Значение ЧСС физиологически невозможно", id="deep-above-max"),
            pytest.param(float("inf"), "Значение ЧСС физиологически невозможно", id="positive-infinity"),
            pytest.param(float("nan"), "Значение ЧСС должно быть конечным числом", id="nan"),
        ],
    )
    def test_analyze_heart_rate_invalid_raises(self, heart_rate, expected_message):
        with pytest.raises(ValueError, match=expected_message):
            analyze_heart_rate(heart_rate)


@allure.feature("Анализ ЧСС")
@allure.story("average_heart_rate")
class TestAverageHeartRate:

    @allure.title("Среднее значение для разных видов наборов")
    @pytest.mark.parametrize(
        ("heart_rates", "expected"),
        [
            pytest.param([75.0], 75.0, id="single-reading"),
            pytest.param([80.0, 80.0], 80.0, id="two-identical-readings"),
            pytest.param([80.0, 80.0, 80.0], 80.0, id="three-identical-readings"),
            pytest.param([90.0, 60.0, 60.0], 70.0, id="duplicates-count-separately"),
            pytest.param([60.0, 80.0, 100.0], 80.0, id="sorted-normal-range"),
            pytest.param([100.0, 60.0, 80.0], 80.0, id="unsorted-normal-range"),
            pytest.param([60.5, 80.5], 70.5, id="two-fractional"),
            pytest.param([72.1, 73.2], 72.65, id="fractional-precision"),
            pytest.param([60.0, 60.5, 61.0], 60.5, id="mixed-int-and-fractional"),
            pytest.param([0.0, 300.0], 150.0, id="min-and-max-boundary"),
            pytest.param([0.0, 0.0, 0.0], 0.0, id="all-zero"),
            pytest.param([110.0, 55.0, 75.0, 95.0], 83.75, id="unsorted-mixed-ranges"),
        ],
    )
    def test_average_heart_rate(self, make_reading, heart_rates, expected):
        dataset = [make_reading(heart_rate=hr) for hr in heart_rates]
        result = average_heart_rate(dataset)
        assert result == pytest.approx(expected), (
            f"Ожидалось среднее {expected}, получено {result}"
        )

    @allure.title("Пустой список вызывает ValueError")
    def test_average_heart_rate_empty_raises(self):
        with pytest.raises(ValueError, match="Список измерений не может быть пустым"):
            average_heart_rate([])

    @allure.title("None вызывает ValueError")
    def test_average_heart_rate_none_raises(self):
        with pytest.raises(ValueError, match="Список измерений не может быть пустым"):
            average_heart_rate(None)

    @allure.title("ЧСС элементов не валидируется: отрицательные и >300 участвуют в среднем")
    def test_average_heart_rate_does_not_validate_elements(self, make_reading):
        dataset = [
            make_reading(heart_rate=-10.0),
            make_reading(heart_rate=70.0),
        ]
        result = average_heart_rate(dataset)
        assert result == pytest.approx(30.0), (
            "average_heart_rate не валидирует ЧСС элементов — ожидалось среднее 30.0"
        )


@allure.feature("Анализ ЧСС")
@allure.story("heart_rate_range")
class TestHeartRateRange:

    @allure.title("Диапазон (min, max) для разных видов наборов")
    @pytest.mark.parametrize(
        ("heart_rates", "expected"),
        [
            pytest.param([75.0], (75.0, 75.0), id="single-reading"),
            pytest.param([75.0, 75.0], (75.0, 75.0), id="two-identical-readings"),
            pytest.param([80.0, 80.0, 80.0], (80.0, 80.0), id="three-identical-readings"),
            pytest.param([60.0, 100.0, 80.0], (60.0, 100.0), id="unsorted-normal-range"),
            pytest.param([50.0, 30.0, 45.0], (30.0, 50.0), id="unsorted-all-bradycardia"),
            pytest.param([60.5, 75.5, 80.5], (60.5, 80.5), id="fractional-readings"),
            pytest.param([100.1, 59.9, 100.1], (59.9, 100.1), id="fractional-boundaries"),
            pytest.param([300.0, 0.0, 150.0], (0.0, 300.0), id="min-and-max-unsorted"),
            pytest.param([110.0, 55.0, 75.0, 95.0], (55.0, 110.0), id="unsorted-mixed-ranges"),
        ],
    )
    def test_heart_rate_range(self, make_reading, heart_rates, expected):
        dataset = [make_reading(heart_rate=hr) for hr in heart_rates]
        result = heart_rate_range(dataset)
        assert result == expected, (
            f"Ожидался диапазон {expected}, получен {result}"
        )

    @allure.title("Пустой список вызывает ValueError")
    def test_heart_rate_range_empty_raises(self):
        with pytest.raises(ValueError):
            heart_rate_range([])

    @allure.title("None вызывает TypeError")
    def test_heart_rate_range_none_raises(self):
        with pytest.raises(TypeError):
            heart_rate_range(None)

    @allure.title("ЧСС элементов не валидируется: диапазон считается и для >300")
    def test_heart_rate_range_does_not_validate_elements(self, make_reading):
        dataset = [
            make_reading(heart_rate=100.0),
            make_reading(heart_rate=400.0),
        ]
        result = heart_rate_range(dataset)
        assert result == (100.0, 400.0), (
            "heart_rate_range не валидирует ЧСС элементов — ожидался диапазон (100.0, 400.0)"
        )