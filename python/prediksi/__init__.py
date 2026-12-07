"""Modul Prediksi: Daily Prediction (cnt[t+1]) dan Weekly Prediction (sum cnt[t+1:t+8])."""

from python.prediksi.prediksi_harian import predict_daily
from python.prediksi.prediksi_mingguan import predict_weekly

__all__ = ["predict_daily", "predict_weekly"]
