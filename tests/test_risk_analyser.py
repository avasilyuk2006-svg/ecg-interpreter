import allure
import pytest

from ecg_interpreter.ecg.risk_analyser import risk_score
from ecg_interpreter.models.ecg_data import Rhythm, STSegment

# Ожидаемые значения risk_score по текущей формуле реализации:
# (base_by_urgency * heart_rate_component) * multiplier_by_diagnosis
EXPECTED_RISK_NORMAL = 0.0
EXPECTED_RISK_INFARCTION_NORMAL_HR = 0.0
EXPECTED_RISK_INFARCTION_TACHYCARDIA = 80.0 * 0.2 * 2.0   # 32.0
EXPECTED_RISK_ISCHEMIA_BRADYCARDIA = 25.0 * 0.2 * 1.5     # 7.5
EXPECTED_RISK_ARRHYTHMIA_TACHYCARDIA = 25.0 * 0.2 * 1.4    # 7.0


@allure.feature("Анализ риска")
@allure.story("risk_score")
class TestRiskScore:

    @allure.title("Нормальная ЭКГ -> риск 0.0")
    def test_risk_score_normal(self, normal_reading):
        result = risk_score(normal_reading)
        assert result == pytest.approx(EXPECTED_RISK_NORMAL), (
            f"Для нормальной ЭКГ ожидался риск {EXPECTED_RISK_NORMAL}, получен {result}"
        )

    @allure.title("Инфаркт с нормальной ЧСС -> риск 0.0 (текущая формула реализации)")
    def test_risk_score_infarction_normal_hr(self, infarction_reading):
        result = risk_score(infarction_reading)
        assert result == pytest.approx(EXPECTED_RISK_INFARCTION_NORMAL_HR), (
            f"Ожидался риск {EXPECTED_RISK_INFARCTION_NORMAL_HR} по текущей формуле, получен {result}"
        )

    @allure.title("Инфаркт с тахикардией -> 32.0")
    def test_risk_score_infarction_tachycardia(self, make_reading):
        reading = make_reading(
            heart_rate=120.0,
            st_segment=STSegment.ELEVATION,
            q_wave=True,
        )
        result = risk_score(reading)
        assert result == pytest.approx(EXPECTED_RISK_INFARCTION_TACHYCARDIA), (
            f"Ожидался риск {EXPECTED_RISK_INFARCTION_TACHYCARDIA}, получен {result}"
        )

    @allure.title("Ишемия с брадикардией -> 7.5")
    def test_risk_score_ischemia_bradycardia(self, make_reading):
        reading = make_reading(
            heart_rate=50.0,
            st_segment=STSegment.DEPRESSION,
        )
        result = risk_score(reading)
        assert result == pytest.approx(EXPECTED_RISK_ISCHEMIA_BRADYCARDIA), (
            f"Ожидался риск {EXPECTED_RISK_ISCHEMIA_BRADYCARDIA}, получен {result}"
        )

    @allure.title("Аритмия с тахикардией -> 7.0")
    def test_risk_score_arrhythmia_tachycardia(self, make_reading):
        reading = make_reading(
            heart_rate=120.0,
            rhythm=Rhythm.IRREGULAR,
        )
        result = risk_score(reading)
        assert result == pytest.approx(EXPECTED_RISK_ARRHYTHMIA_TACHYCARDIA), (
            f"Ожидался риск {EXPECTED_RISK_ARRHYTHMIA_TACHYCARDIA}, получен {result}"
        )

    @allure.title("None вместо ECGData вызывает ValueError")
    def test_risk_score_none_raises(self):
        with pytest.raises(ValueError, match="Данные ЭКГ не могут быть пустыми"):
            risk_score(None)

    @allure.title("Некорректная ЧСС вызывает ValueError")
    @pytest.mark.parametrize(
        ("heart_rate", "expected_message"),
        [
            pytest.param(None, "Значение ЧСС не может быть пустыми", id="none"),
            pytest.param(-1.0, "Значение ЧСС не может быть отрицательным", id="negative"),
            pytest.param(400.0, "Значение ЧСС физиологически невозможно", id="above-max"),
        ],
    )
    def test_risk_score_invalid_hr_raises(
        self, make_reading, heart_rate, expected_message
    ):
        reading = make_reading(heart_rate=heart_rate)
        with pytest.raises(ValueError, match=expected_message):
            risk_score(reading)