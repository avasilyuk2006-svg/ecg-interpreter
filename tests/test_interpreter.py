import allure
import pytest

from ecg_interpreter.ecg.interpreter import interpret_ecg
from ecg_interpreter.models.ecg_data import Rhythm, STSegment
from ecg_interpreter.models.interpretation import Diagnosis, Interpretation, Urgency


@allure.feature("Интерпретация ЭКГ")
@allure.story("Позитивные сценарии interpret_ecg")
class TestInterpretECG:

    @allure.title("Нормальный ритм и нормальная ЧСС -> NORMAL / NONE")
    def test_interpret_normal(self, normal_reading):
        result = interpret_ecg(normal_reading)
        expected = Interpretation(Diagnosis.NORMAL, Urgency.NONE)
        assert result == expected, (
            f"Ожидался результат {expected}, получен {result}"
        )

    @allure.title("ST elevation + q_wave -> INFARCTION / URGENT")
    def test_interpret_infarction(self, infarction_reading):
        result = interpret_ecg(infarction_reading)
        expected = Interpretation(Diagnosis.INFARCTION, Urgency.URGENT)
        assert result == expected, (
            f"Ожидался результат {expected}, получен {result}"
        )

    @allure.title("ST elevation без q_wave -> SUSPECTED_INFARCTION / URGENT")
    def test_interpret_suspected_infarction(self, suspected_infarction_reading):
        result = interpret_ecg(suspected_infarction_reading)
        expected = Interpretation(Diagnosis.SUSPECTED_INFARCTION, Urgency.URGENT)
        assert result == expected, (
            f"Ожидался результат {expected}, получен {result}"
        )

    @allure.title("ST depression -> ISCHEMIA / PLANNED")
    def test_interpret_ischemia(self, ischemia_reading):
        result = interpret_ecg(ischemia_reading)
        expected = Interpretation(Diagnosis.ISCHEMIA, Urgency.PLANNED)
        assert result == expected, (
            f"Ожидался результат {expected}, получен {result}"
        )

    @allure.title("Нерегулярный ритм -> ARRHYTHMIA / PLANNED")
    def test_interpret_arrhythmia(self, arrhythmia_reading):
        result = interpret_ecg(arrhythmia_reading)
        expected = Interpretation(Diagnosis.ARRHYTHMIA, Urgency.PLANNED)
        assert result == expected, (
            f"Ожидался результат {expected}, получен {result}"
        )

    @allure.title("q_wave при нормальном ST и регулярном ритме -> PREVIOUS_INFARCTION / PLANNED")
    def test_interpret_previous_infarction(self, previous_infarction_reading):
        result = interpret_ecg(previous_infarction_reading)
        expected = Interpretation(Diagnosis.PREVIOUS_INFARCTION, Urgency.PLANNED)
        assert result == expected, (
            f"Ожидался результат {expected}, получен {result}"
        )

    @allure.title("Анализ ЧСС при нормальных ST/ритме/q_wave")
    @pytest.mark.parametrize(
        ("heart_rate", "expected_diagnosis", "expected_urgency"),
        [
            pytest.param(0.0, Diagnosis.BRADYCARDIA, Urgency.PLANNED, id="min-allowed-value"),
            pytest.param(30.0, Diagnosis.BRADYCARDIA, Urgency.PLANNED, id="deep-bradycardia"),
            pytest.param(59.9, Diagnosis.BRADYCARDIA, Urgency.PLANNED, id="bradycardia-below-boundary"),
            pytest.param(60.0, Diagnosis.NORMAL, Urgency.NONE, id="normal-lower-boundary"),
            pytest.param(60.1, Diagnosis.NORMAL, Urgency.NONE, id="normal-just-above-lower-boundary"),
            pytest.param(75.0, Diagnosis.NORMAL, Urgency.NONE, id="inside-normal-range"),
            pytest.param(99.9, Diagnosis.NORMAL, Urgency.NONE, id="normal-just-below-upper-boundary"),
            pytest.param(100.0, Diagnosis.NORMAL, Urgency.NONE, id="normal-upper-boundary"),
            pytest.param(100.1, Diagnosis.TACHYCARDIA, Urgency.PLANNED, id="tachycardia-just-above-upper-boundary"),
            pytest.param(150.0, Diagnosis.TACHYCARDIA, Urgency.PLANNED, id="deep-tachycardia"),
            pytest.param(300.0, Diagnosis.TACHYCARDIA, Urgency.PLANNED, id="max-allowed-value"),
        ],
    )
    def test_interpret_heart_rate_boundaries(
        self, make_reading, heart_rate, expected_diagnosis, expected_urgency
    ):
        reading = make_reading(heart_rate=heart_rate)
        result = interpret_ecg(reading)
        expected = Interpretation(expected_diagnosis, expected_urgency)
        assert result == expected, (
            f"При ЧСС {heart_rate} ожидался результат {expected}, получен {result}"
        )

    @allure.title("None вместо ECGData вызывает ValueError")
    def test_interpret_none_raises(self):
        with pytest.raises(ValueError, match="Данные ЭКГ не могут быть пустыми"):
            interpret_ecg(None)