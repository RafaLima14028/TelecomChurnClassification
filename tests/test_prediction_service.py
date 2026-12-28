from telecomchurnclassification.services.prediction_service import Prediction


def test_load_and_unload_model():
    prediction = Prediction()
    assert prediction.check_model_is_loaded() == False

    prediction.load_model()
    assert prediction.check_model_is_loaded() == True

    prediction.unload_model()
    assert prediction.check_model_is_loaded() == False
