import joblib
import pandas as pd
import numpy as np


class TitanicPredictor:
    def __init__(self, model_path='models/best_svm_model_final.pkl',
                 scaler_path='models/scaler.pkl'):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_names = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked',
                              'Has_Cabin', 'Title', 'FamilySize', 'IsAlone', 'AgeGroup']

    def preprocess(self, input_data):
        """Преобразование входных данных как в обучении"""
        # Здесь должен быть код преобразования, аналогичный train
        # Создание признаков Title, FamilySize, IsAlone, AgeGroup и т.д.
        processed_data = self._create_features(input_data)
        scaled_data = self.scaler.transform(processed_data)
        return scaled_data

    def predict(self, input_data):
        """Предсказание для новых данных"""
        processed_data = self.preprocess(input_data)
        prediction = self.model.predict(processed_data)
        probability = self.model.predict_proba(processed_data)
        return prediction, probability

    def _create_features(self, data):
        """Создание features как в процессе обучения"""
        # Реализация аналогичная той, что была в ноутбуке
        pass