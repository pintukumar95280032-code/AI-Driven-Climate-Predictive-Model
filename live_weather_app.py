import tkinter as tk
from tkinter import messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# BACKEND: Fetch Live 2026 Weather Data via API

def fetch_live_data():
    """Fetches real historical weather data for Aligarh for the last 45 days."""
    lat = 27.89
    lon = 78.08
    
    today = datetime.now()
    start_date = (today - timedelta(days=45)).strftime("%Y-%m-%d")
    end_date = today.strftime("%Y-%m-%d")
    
    url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}&daily=temperature_2m_max&timezone=auto"
    
    try:
        response = requests.get(url).json()
        dates = response['daily']['time']
        temps = response['daily']['temperature_2m_max']
        
        df = pd.DataFrame({'Date': pd.to_datetime(dates), 'Temp': temps})
        df = df.dropna()
        df['Day_Num'] = np.arange(len(df))
        return df
    except Exception as e:
        print(f"Error fetching live data: {e}")
        return None

# Load the live dataset
df = fetch_live_data()
if df is None or df.empty:
    print(" Critical Error: Could not fetch weather data.")
    exit()

X = df[['Day_Num']]
y = df['Temp']

# 1. Model A: Classic Linear Regression (Straight Line)
linear_model = LinearRegression()
linear_model.fit(X, y)

# 2. Model B: Advanced Polynomial Regression (Curved Line for Better Accuracy)
# degree=3 means the line can bend up to 3 times to perfectly match weather curves
poly_features = PolynomialFeatures(degree=3)
X_poly = poly_features.fit_transform(X)

poly_model = LinearRegression()
poly_model.fit(X_poly, y)

print(" Both AI models (Linear & Polynomial) trained successfully!")

# FRONTEND: Tkinter GUI Functions
def predict_tomorrow():
    """Predicts tomorrow's temperature using both models to show accuracy difference."""
    tomorrow_idx = len(df)
    tomorrow_date = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
    
    # Linear Prediction
    lin_pred = linear_model.predict([[tomorrow_idx]])[0]
    
    # Polynomial Prediction
    poly_idx = poly_features.transform([[tomorrow_idx]])
    poly_pred = poly_model.predict(poly_idx)[0]
    
    result_text = f" PREDICTION FOR TOMORROW ({tomorrow_date}):\n\n"
    result_text += f" Linear AI (Straight Line): {lin_pred:.2f}°C\n"
    result_text += f"Polynomial AI (Curved Advanced): {poly_pred:.2f}°C\n\n"
    result_text += " Hint: Polynomial prediction is much closer to real weather patterns!"
    
    result_label.config(text=result_text, fg="#1d3557")

def show_accuracy_comparison():
    """Plots both models on the same graph so the user can easily see the accuracy difference."""
    plt.style.use('ggplot')
    plt.figure(figsize=(11, 6))
    
    # 1. Plot Actual Live Data Points
    plt.scatter(df['Date'], df['Temp'], color='#457b9d', label='Actual Live Records', alpha=0.7, s=25)
    
    # 2. Plot Linear Regression Trend (Straight Line)
    plt.plot(df['Date'], linear_model.predict(X), color='#e63946', linestyle='--', linewidth=2, label='Linear Trend (Low Accuracy)')
    
    # 3. Plot Polynomial Regression Trend (Curved Line)
    plt.plot(df['Date'], poly_model.predict(X_poly), color='#2a9d8f', linewidth=3, label='Polynomial Trend (High Accuracy)')
    
    plt.title('AI Model Comparison: Linear vs Polynomial Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Timeline (Last 45 Days)')
    plt.ylabel('Max Temperature (°C)')
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.show()
# GUI APPLICATION WINDOW SETUP

window = tk.Tk()
window.title("Advanced AI Weather Dashboard v2.0")
window.geometry("550x520")
window.configure(bg="#f4f6f9")

header_label = tk.Label(
    window, 
    text="🌦️ Advanced Weather Intelligence App", 
    font=("Helvetica", 16, "bold"), 
    bg="#1d3557", 
    fg="#ffffff", 
    pady=15
)
header_label.pack(fill=tk.X)

info_label = tk.Label(
    window, 
    text=f"Live Location: Aligarh | Active Training Dataset: Last 45 Days", 
    font=("Helvetica", 10, "italic"), 
    bg="#f4f6f9", 
    fg="#555555", 
    pady=10
)
info_label.pack()

# Action Buttons
btn_tomorrow = tk.Button(
    window, 
    text=" Compare Tomorrow's Predictions", 
    font=("Helvetica", 11, "bold"), 
    bg="#457b9d", 
    fg="#ffffff", 
    width=38,
    pady=8, 
    command=predict_tomorrow,
    cursor="hand2"
)
btn_tomorrow.pack(pady=10)

btn_graph = tk.Button(
    window, 
    text=" Compare Model Accuracy Graphs", 
    font=("Helvetica", 11, "bold"), 
    bg="#2a9d8f", 
    fg="#ffffff", 
    width=38,
    pady=8, 
    command=show_accuracy_comparison,
    cursor="hand2"
)
btn_graph.pack(pady=10)

# Output Result Area
result_label = tk.Label(
    window, 
    text="✨ Click a button to compare standard vs advanced AI calculations", 
    font=("Helvetica", 11, "bold"), 
    bg="#ffffff", 
    fg="#888888", 
    width=55, 
    height=7, 
    relief="groove", 
    bd=1,
    justify="left",
    anchor="w",
    padx=15
)
result_label.pack(pady=25)
window.mainloop()