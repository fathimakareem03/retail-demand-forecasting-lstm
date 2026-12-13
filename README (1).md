# Retail Demand Forecasting with LSTM

Predicting next-day product demand for retail supply chains using deep learning, with an interactive Streamlit app.

## Problem
Retailers lose sales when stock runs out and waste money when they overstock. This project forecasts next-day demand from past sales, holidays and government benefit (SNAP) days, and tests whether a deep learning model beats simple statistical methods.

## Dataset
[M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) (Walmart, via Kaggle)
- 30,490 product-store series, 1,913 days of daily sales (Jan 2011 to Apr 2016)
- 3 categories (Foods, Hobbies, Household) and 3 US states (CA, TX, WI)
- Files used: `sales_train_validation.csv` and `calendar.csv`. `sell_prices.csv` was loaded but not used.

## Approach
1. **Exploration:** plotted the top-selling product and looked for weekly cycles, holiday spikes and stockouts.
2. **Features:** yesterday's sales, sales 7 and 14 days ago, a 7-day rolling average, weekday, holiday flag and SNAP flag.
3. **Split:** time-based. The last 28 days of each product were held out as test data (no random shuffling).
4. **Baselines:** Naive (tomorrow = today) and Moving Average (last 7 days).
5. **Models:** LSTM, plus GRU, Simple RNN and 1D CNN for comparison. Input is a 14-day window, and the output is day 15.
6. **Scaling up:** one shared LSTM (64 units, 17,473 parameters) trained on 20 products (7 Foods, 7 Hobbies, 6 Household). Lag features and sequences are built per product, and each product uses its own state's SNAP calendar.
7. **App:** the trained model is served in a Streamlit app.

## Results
Single product (`FOODS_3_090_CA_3`), last 28 days:

| Model | MAPE |
|---|---|
| Naive baseline | 32.88% |
| Moving Average baseline | 30.38% |
| LSTM (sales only) | about 22–27% across runs |
| LSTM + holiday and SNAP | about 20–23% across runs |

Neural networks start from random values, so results change a little each time the model is retrained. The baselines never change. Treat the LSTM figures as approximate. The LSTM models beat both baselines in the runs I did.

20-product shared model: overall SMAPE about 50–54%. Accuracy depends strongly on sales volume. High-volume Foods products are forecast far better than low-volume Hobbies products, where one or two units of error is a large percentage. MAPE cannot be used here because some products sell zero on some days, so SMAPE is reported.

## Limitations
- The scaler was fitted on all data including the test period (small effect, but it should be fitted on training data only).
- Results come from single training runs and a 28-day test window per product. Averaging several runs would be more reliable.
- The 20-product model was not compared with a baseline at that scale.
- Price data was not used.

## Run the app
```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Then open http://localhost:8501. The first load can take a minute or two.

The app runs the trained LSTM with NumPy (`model_weights.npz`), so TensorFlow is not needed. The NumPy version was checked against the original Keras model and matches to about 7 decimal places.

## Files
| File | Purpose |
|---|---|
| `retail-demand-forecasting-supply-chain-lstm-with-toc.ipynb` | Full notebook: data, features, models, evaluation |
| `app.py` | Streamlit app |
| `model_weights.npz` | Trained LSTM weights and scaler values used by the app |
| `product_data.csv`, `product_list.pkl` | Cleaned data and product list for the 20 products |
| `demand_forecast_model.h5`, `scaler.pkl` | Original Keras model and scaler (reference only) |
| `requirements.txt` | streamlit, pandas, numpy, plotly |

## Tech
Python, pandas, NumPy, TensorFlow/Keras (training), Streamlit, Plotly
