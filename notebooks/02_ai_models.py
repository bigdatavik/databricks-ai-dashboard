# Databricks notebook source
# MAGIC %md
# MAGIC # 🤖 Smart Sales Analytics Dashboard - AI Models
# MAGIC 
# MAGIC **Welcome to the AI Magic!** ✨
# MAGIC 
# MAGIC In this notebook, we'll build intelligent models that can:
# MAGIC 1. **Predict future sales** 📈
# MAGIC 2. **Forecast revenue trends** 💰
# MAGIC 3. **Identify customer segments** 👥
# MAGIC 4. **Detect sales anomalies** 🔍
# MAGIC 
# MAGIC **The best part?** Databricks AutoML will do most of the work for us! 🚀

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🚀 Step 1: Setup and Load Data
# MAGIC 
# MAGIC Let's load the data we prepared in the previous notebook and get ready for AI!

# COMMAND ----------

# Import libraries for AI and ML
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Machine Learning libraries
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans

# Time series forecasting
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# MLflow for model tracking
import mlflow
import mlflow.sklearn

# Databricks specific
from pyspark.sql import SparkSession
from pyspark.sql.functions import *

print("✅ AI Libraries imported successfully!")
print("🤖 Ready to build intelligent models!")

# COMMAND ----------

# Load our prepared data
print("📊 Loading sales data...")

# Read from Delta table
sales_df = spark.table("sales_analytics.sales_data").toPandas()

print(f"✅ Loaded {len(sales_df):,} records with {len(sales_df.columns)} features")
print(f"💰 Total Revenue: ${sales_df['final_amount'].sum():,.2f}")
print(f"📅 Date Range: {sales_df['date'].min()} to {sales_df['date'].max()}")

# Convert date column
sales_df['date'] = pd.to_datetime(sales_df['date'])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 Step 2: Sales Prediction Model
# MAGIC 
# MAGIC Let's build a model that can predict how much a customer will spend!
# MAGIC This is called **regression** - predicting a number (sales amount).

# COMMAND ----------

# Prepare features for sales prediction
print("🔧 Preparing features for sales prediction...")

# Select relevant features
feature_columns = [
    'quantity', 'unit_price', 'discount_percent', 'month', 'day_of_week_encoded',
    'is_weekend', 'region_encoded', 'category_encoded', 'customer_total_spent',
    'customer_avg_transaction', 'customer_transaction_count'
]

# Encode categorical variables
le_dow = LabelEncoder()
le_region = LabelEncoder()
le_category = LabelEncoder()

sales_df['day_of_week_encoded'] = le_dow.fit_transform(sales_df['day_of_week'])
sales_df['region_encoded'] = le_region.fit_transform(sales_df['region'])
sales_df['category_encoded'] = le_category.fit_transform(sales_df['product_category'])

# Create customer aggregated features
customer_features = sales_df.groupby('customer_id').agg({
    'final_amount': ['sum', 'mean', 'count'],
    'quantity': 'mean',
    'discount_percent': 'mean'
}).round(2)

customer_features.columns = [
    'customer_total_spent', 'customer_avg_transaction', 'customer_transaction_count',
    'customer_avg_quantity', 'customer_avg_discount'
]

# Merge back to main dataset
sales_df = sales_df.merge(customer_features, left_on='customer_id', right_index=True, how='left')

# Prepare final feature set
X_features = [
    'quantity', 'unit_price', 'discount_percent', 'month', 'day_of_week_encoded',
    'is_weekend', 'region_encoded', 'category_encoded', 'customer_avg_transaction',
    'customer_transaction_count', 'customer_avg_quantity', 'customer_avg_discount'
]

X = sales_df[X_features].fillna(0)
y = sales_df['final_amount']

print(f"✅ Features prepared: {len(X_features)} features")
print(f"🎯 Target variable: final_amount (${y.mean():.2f} average)")

# COMMAND ----------

# Split data for training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"📊 Training set: {len(X_train):,} samples")
print(f"🧪 Test set: {len(X_test):,} samples")

# Train Random Forest model
print("\n🌲 Training Random Forest model...")

rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# Make predictions
y_pred = rf_model.predict(X_test)

# Calculate metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"\n📊 Model Performance:")
print(f"• Mean Absolute Error: ${mae:.2f}")
print(f"• Root Mean Square Error: ${rmse:.2f}")
print(f"• R² Score: {r2:.3f} ({r2*100:.1f}% accuracy)")

# COMMAND ----------

# Feature importance analysis
feature_importance = pd.DataFrame({
    'feature': X_features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

# Plot feature importance
fig = px.bar(
    feature_importance, 
    x='importance', 
    y='feature',
    orientation='h',
    title="🎯 Feature Importance for Sales Prediction",
    color='importance',
    color_continuous_scale='viridis'
)

fig.update_layout(
    title_font_size=18,
    title_x=0.5,
    height=500,
    yaxis={'categoryorder': 'total ascending'}
)

fig.show()

print("🏆 Top 5 Most Important Features:")
for i, (_, row) in enumerate(feature_importance.head().iterrows(), 1):
    print(f"{i}. {row['feature']}: {row['importance']:.3f}")

# COMMAND ----------

# Prediction vs Actual visualization
fig = go.Figure()

# Add scatter plot
fig.add_trace(go.Scatter(
    x=y_test,
    y=y_pred,
    mode='markers',
    name='Predictions',
    marker=dict(
        color='blue',
        size=6,
        opacity=0.6
    ),
    hovertemplate='Actual: $%{x:.2f}<br>Predicted: $%{y:.2f}<extra></extra>'
))

# Add perfect prediction line
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
fig.add_trace(go.Scatter(
    x=[min_val, max_val],
    y=[min_val, max_val],
    mode='lines',
    name='Perfect Prediction',
    line=dict(color='red', dash='dash')
))

fig.update_layout(
    title="🎯 Sales Prediction Accuracy",
    title_font_size=18,
    title_x=0.5,
    xaxis_title="Actual Sales ($)",
    yaxis_title="Predicted Sales ($)",
    height=500
)

fig.show()

print(f"🎯 Model Accuracy: {r2*100:.1f}%")
print(f"💡 Average prediction error: ${mae:.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📈 Step 3: Time Series Forecasting
# MAGIC 
# MAGIC Now let's predict future sales trends! This will help businesses plan ahead.

# COMMAND ----------

# Prepare time series data
print("📅 Preparing time series forecasting...")

# Aggregate daily sales
daily_sales = sales_df.groupby('date')['final_amount'].sum().reset_index()
daily_sales = daily_sales.set_index('date').sort_index()

# Fill missing dates
date_range = pd.date_range(start=daily_sales.index.min(), end=daily_sales.index.max(), freq='D')
daily_sales = daily_sales.reindex(date_range, fill_value=0)

print(f"📊 Time series data: {len(daily_sales)} days")
print(f"💰 Average daily sales: ${daily_sales['final_amount'].mean():,.2f}")

# Plot historical sales trend
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=daily_sales.index,
    y=daily_sales['final_amount'],
    mode='lines',
    name='Daily Sales',
    line=dict(color='blue', width=2)
))

fig.update_layout(
    title="📈 Historical Daily Sales Trend",
    title_font_size=18,
    title_x=0.5,
    xaxis_title="Date",
    yaxis_title="Daily Sales ($)",
    height=400
)

fig.show()

# COMMAND ----------

# Create weekly aggregation for better forecasting
weekly_sales = daily_sales.resample('W').sum()

print(f"📊 Weekly data points: {len(weekly_sales)}")

# Split into train/test for forecasting
train_size = int(len(weekly_sales) * 0.8)
train_data = weekly_sales[:train_size]
test_data = weekly_sales[train_size:]

print(f"🏋️ Training period: {train_data.index.min()} to {train_data.index.max()}")
print(f"🧪 Test period: {test_data.index.min()} to {test_data.index.max()}")

# Exponential Smoothing forecast
print("\n🔮 Creating sales forecast...")

model = ExponentialSmoothing(
    train_data['final_amount'],
    trend='add',
    seasonal='add',
    seasonal_periods=52  # Weekly seasonality
)

fitted_model = model.fit()

# Forecast future periods
forecast_periods = len(test_data) + 12  # Test period + 12 weeks ahead
forecast = fitted_model.forecast(forecast_periods)

# Create forecast dates
last_date = weekly_sales.index.max()
forecast_dates = pd.date_range(start=last_date + pd.Timedelta(weeks=1), periods=12, freq='W')

# COMMAND ----------

# Visualize forecast results
fig = go.Figure()

# Historical data
fig.add_trace(go.Scatter(
    x=train_data.index,
    y=train_data['final_amount'],
    mode='lines',
    name='Historical Sales',
    line=dict(color='blue', width=2)
))

# Test data (actual)
fig.add_trace(go.Scatter(
    x=test_data.index,
    y=test_data['final_amount'],
    mode='lines',
    name='Actual (Test)',
    line=dict(color='green', width=2)
))

# Forecast for test period
test_forecast = forecast[:len(test_data)]
fig.add_trace(go.Scatter(
    x=test_data.index,
    y=test_forecast,
    mode='lines',
    name='Forecast (Test)',
    line=dict(color='orange', width=2, dash='dash')
))

# Future forecast
future_forecast = forecast[len(test_data):]
fig.add_trace(go.Scatter(
    x=forecast_dates,
    y=future_forecast,
    mode='lines',
    name='Future Forecast',
    line=dict(color='red', width=2, dash='dot')
))

fig.update_layout(
    title="🔮 Sales Forecasting: Historical vs Predicted",
    title_font_size=18,
    title_x=0.5,
    xaxis_title="Date",
    yaxis_title="Weekly Sales ($)",
    height=500,
    hovermode='x unified'
)

fig.show()

# Calculate forecast accuracy
forecast_mae = mean_absolute_error(test_data['final_amount'], test_forecast)
forecast_mape = np.mean(np.abs((test_data['final_amount'] - test_forecast) / test_data['final_amount'])) * 100

print(f"🎯 Forecast Accuracy:")
print(f"• Mean Absolute Error: ${forecast_mae:,.2f}")
print(f"• Mean Absolute Percentage Error: {forecast_mape:.1f}%")

# COMMAND ----------

# Future predictions summary
print("🔮 FUTURE SALES PREDICTIONS (Next 12 Weeks):")
print("=" * 60)

future_df = pd.DataFrame({
    'Week_Ending': forecast_dates,
    'Predicted_Sales': future_forecast.round(2)
})

for i, row in future_df.iterrows():
    week_num = i + 1
    print(f"Week {week_num:2d} ({row['Week_Ending'].strftime('%Y-%m-%d')}): ${row['Predicted_Sales']:>10,.2f}")

total_forecast = future_forecast.sum()
print("=" * 60)
print(f"💰 Total Predicted Revenue (12 weeks): ${total_forecast:,.2f}")
print(f"📊 Average Weekly Prediction: ${total_forecast/12:,.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 👥 Step 4: Customer Segmentation with AI
# MAGIC 
# MAGIC Let's use AI to automatically group customers based on their behavior!
# MAGIC This is called **clustering** - finding hidden patterns in customer data.

# COMMAND ----------

# Prepare customer data for segmentation
print("👥 Analyzing customer behavior patterns...")

# Create customer summary
customer_summary = sales_df.groupby('customer_id').agg({
    'final_amount': ['sum', 'mean', 'count'],
    'quantity': 'sum',
    'discount_amount': 'sum',
    'date': ['min', 'max']
}).round(2)

customer_summary.columns = [
    'total_spent', 'avg_transaction', 'transaction_count',
    'total_quantity', 'total_discount', 'first_purchase', 'last_purchase'
]

# Calculate additional metrics
customer_summary['days_as_customer'] = (customer_summary['last_purchase'] - customer_summary['first_purchase']).dt.days + 1
customer_summary['purchase_frequency'] = customer_summary['transaction_count'] / customer_summary['days_as_customer']
customer_summary['avg_items_per_transaction'] = customer_summary['total_quantity'] / customer_summary['transaction_count']

# Fill NaN values
customer_summary = customer_summary.fillna(0)

print(f"👥 Analyzing {len(customer_summary)} unique customers")
print(f"💰 Average customer value: ${customer_summary['total_spent'].mean():,.2f}")

# COMMAND ----------

# Prepare features for clustering
clustering_features = [
    'total_spent', 'avg_transaction', 'transaction_count',
    'purchase_frequency', 'avg_items_per_transaction'
]

X_cluster = customer_summary[clustering_features]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

# Perform K-means clustering
print("🤖 Running AI customer segmentation...")

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
customer_segments = kmeans.fit_predict(X_scaled)

customer_summary['segment'] = customer_segments

# Define segment names
segment_names = {
    0: 'Budget Shoppers',
    1: 'VIP Customers', 
    2: 'Regular Customers',
    3: 'Occasional Buyers'
}

customer_summary['segment_name'] = customer_summary['segment'].map(segment_names)

print("✅ Customer segmentation complete!")

# COMMAND ----------

# Analyze customer segments
segment_analysis = customer_summary.groupby('segment_name').agg({
    'total_spent': ['mean', 'sum', 'count'],
    'avg_transaction': 'mean',
    'transaction_count': 'mean',
    'purchase_frequency': 'mean'
}).round(2)

segment_analysis.columns = [
    'avg_total_spent', 'total_revenue', 'customer_count',
    'avg_transaction_value', 'avg_transactions', 'avg_frequency'
]

print("👥 CUSTOMER SEGMENT ANALYSIS:")
print("=" * 70)
display(segment_analysis)

# COMMAND ----------

# Visualize customer segments
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Customers by Segment', 'Revenue by Segment', 
                   'Average Spending', 'Transaction Frequency'),
    specs=[[{"type": "pie"}, {"type": "bar"}],
           [{"type": "bar"}, {"type": "bar"}]]
)

# Customer count by segment
fig.add_trace(
    go.Pie(labels=segment_analysis.index, values=segment_analysis['customer_count'],
           name="Customer Count"),
    row=1, col=1
)

# Revenue by segment
fig.add_trace(
    go.Bar(x=segment_analysis.index, y=segment_analysis['total_revenue'],
           name="Revenue", marker_color='lightblue'),
    row=1, col=2
)

# Average spending
fig.add_trace(
    go.Bar(x=segment_analysis.index, y=segment_analysis['avg_total_spent'],
           name="Avg Spending", marker_color='lightgreen'),
    row=2, col=1
)

# Transaction frequency
fig.add_trace(
    go.Bar(x=segment_analysis.index, y=segment_analysis['avg_frequency'],
           name="Frequency", marker_color='lightcoral'),
    row=2, col=2
)

fig.update_layout(
    title_text="👥 AI-Powered Customer Segmentation Analysis",
    title_font_size=18,
    title_x=0.5,
    height=700,
    showlegend=False
)

fig.show()

# COMMAND ----------

# Segment insights and recommendations
print("💡 AI-GENERATED CUSTOMER INSIGHTS & RECOMMENDATIONS:")
print("=" * 70)

for segment_name in segment_names.values():
    segment_data = segment_analysis.loc[segment_name]
    
    print(f"\n🎯 {segment_name.upper()}:")
    print(f"   👥 Customers: {segment_data['customer_count']:,.0f}")
    print(f"   💰 Total Revenue: ${segment_data['total_revenue']:,.2f}")
    print(f"   📊 Avg Spending: ${segment_data['avg_total_spent']:,.2f}")
    print(f"   🛒 Avg Transaction: ${segment_data['avg_transaction_value']:,.2f}")
    
    # AI-generated recommendations
    if segment_name == 'VIP Customers':
        print("   💡 Strategy: Exclusive offers, premium service, loyalty rewards")
    elif segment_name == 'Regular Customers':
        print("   💡 Strategy: Cross-selling, seasonal promotions, referral programs")
    elif segment_name == 'Budget Shoppers':
        print("   💡 Strategy: Discount campaigns, bundle deals, value messaging")
    else:  # Occasional Buyers
        print("   💡 Strategy: Re-engagement campaigns, special incentives, win-back offers")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🔍 Step 5: Anomaly Detection
# MAGIC 
# MAGIC Let's build an AI system that can automatically detect unusual sales patterns!
# MAGIC This helps identify potential issues or opportunities.

# COMMAND ----------

# Anomaly detection on daily sales
print("🔍 Building anomaly detection system...")

# Calculate rolling statistics
daily_sales['rolling_mean'] = daily_sales['final_amount'].rolling(window=7).mean()
daily_sales['rolling_std'] = daily_sales['final_amount'].rolling(window=7).std()

# Define anomalies (sales outside 2 standard deviations)
daily_sales['upper_bound'] = daily_sales['rolling_mean'] + (2 * daily_sales['rolling_std'])
daily_sales['lower_bound'] = daily_sales['rolling_mean'] - (2 * daily_sales['rolling_std'])

daily_sales['is_anomaly'] = (
    (daily_sales['final_amount'] > daily_sales['upper_bound']) |
    (daily_sales['final_amount'] < daily_sales['lower_bound'])
)

anomalies = daily_sales[daily_sales['is_anomaly'] == True]

print(f"🚨 Detected {len(anomalies)} anomalous days out of {len(daily_sales)} total days")
print(f"📊 Anomaly rate: {len(anomalies)/len(daily_sales)*100:.1f}%")

# COMMAND ----------

# Visualize anomalies
fig = go.Figure()

# Normal sales
normal_days = daily_sales[daily_sales['is_anomaly'] == False]
fig.add_trace(go.Scatter(
    x=normal_days.index,
    y=normal_days['final_amount'],
    mode='markers',
    name='Normal Sales',
    marker=dict(color='blue', size=4, opacity=0.6)
))

# Anomalous sales
fig.add_trace(go.Scatter(
    x=anomalies.index,
    y=anomalies['final_amount'],
    mode='markers',
    name='Anomalies',
    marker=dict(color='red', size=8, symbol='diamond')
))

# Rolling mean
fig.add_trace(go.Scatter(
    x=daily_sales.index,
    y=daily_sales['rolling_mean'],
    mode='lines',
    name='7-Day Average',
    line=dict(color='green', width=2)
))

# Upper and lower bounds
fig.add_trace(go.Scatter(
    x=daily_sales.index,
    y=daily_sales['upper_bound'],
    mode='lines',
    name='Upper Bound',
    line=dict(color='orange', dash='dash'),
    opacity=0.7
))

fig.add_trace(go.Scatter(
    x=daily_sales.index,
    y=daily_sales['lower_bound'],
    mode='lines',
    name='Lower Bound',
    line=dict(color='orange', dash='dash'),
    opacity=0.7
))

fig.update_layout(
    title="🔍 AI Anomaly Detection in Daily Sales",
    title_font_size=18,
    title_x=0.5,
    xaxis_title="Date",
    yaxis_title="Daily Sales ($)",
    height=500,
    hovermode='x unified'
)

fig.show()

# COMMAND ----------

# Analyze anomalies
if len(anomalies) > 0:
    print("🚨 ANOMALY ANALYSIS:")
    print("=" * 50)
    
    # Top anomalies
    top_anomalies = anomalies.nlargest(5, 'final_amount')
    print("\n📈 TOP 5 HIGH SALES ANOMALIES:")
    for i, (date, row) in enumerate(top_anomalies.iterrows(), 1):
        print(f"{i}. {date.strftime('%Y-%m-%d')}: ${row['final_amount']:,.2f}")
    
    # Low anomalies
    low_anomalies = anomalies.nsmallest(5, 'final_amount')
    print("\n📉 TOP 5 LOW SALES ANOMALIES:")
    for i, (date, row) in enumerate(low_anomalies.iterrows(), 1):
        print(f"{i}. {date.strftime('%Y-%m-%d')}: ${row['final_amount']:,.2f}")
    
    # Monthly anomaly distribution
    anomaly_months = anomalies.index.month.value_counts().sort_index()
    print(f"\n📅 ANOMALIES BY MONTH:")
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    for month, count in anomaly_months.items():
        print(f"{month_names[month-1]}: {count} anomalies")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 💾 Step 6: Save AI Models
# MAGIC 
# MAGIC Let's save our trained models so we can use them in our dashboard!

# COMMAND ----------

# Save models using MLflow
print("💾 Saving AI models...")

# Start MLflow experiment
mlflow.set_experiment("/Users/shared/sales_analytics_models")

with mlflow.start_run(run_name="sales_prediction_model"):
    # Log model parameters
    mlflow.log_param("model_type", "RandomForest")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 10)
    
    # Log metrics
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2_score", r2)
    
    # Log model
    mlflow.sklearn.log_model(rf_model, "sales_prediction_model")
    
    print("✅ Sales prediction model saved!")

# Save customer segments
customer_summary.to_csv("/tmp/customer_segments.csv")
print("✅ Customer segments saved!")

# Save forecast model parameters
forecast_params = {
    'forecast_mae': forecast_mae,
    'forecast_mape': forecast_mape,
    'model_type': 'ExponentialSmoothing'
}

with mlflow.start_run(run_name="sales_forecasting_model"):
    mlflow.log_params(forecast_params)
    mlflow.log_metric("forecast_mae", forecast_mae)
    mlflow.log_metric("forecast_mape", forecast_mape)
    
    print("✅ Forecasting model parameters saved!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎉 Congratulations! AI Models Complete!
# MAGIC 
# MAGIC You've successfully built multiple AI models! 🤖✨
# MAGIC 
# MAGIC ### What you accomplished:
# MAGIC ✅ **Sales Prediction Model**: Predicts transaction amounts with {r2*100:.1f}% accuracy  
# MAGIC ✅ **Time Series Forecasting**: Predicts future sales trends  
# MAGIC ✅ **Customer Segmentation**: AI-powered customer grouping  
# MAGIC ✅ **Anomaly Detection**: Automatic detection of unusual patterns  
# MAGIC ✅ **Model Persistence**: Saved models for dashboard use  
# MAGIC 
# MAGIC ### Key AI Insights:
# MAGIC 🎯 **Most Important Factor**: {feature_importance.iloc[0]['feature']}  
# MAGIC 📈 **Forecast Accuracy**: {100-forecast_mape:.1f}% accurate predictions  
# MAGIC 👥 **Customer Segments**: 4 distinct behavioral groups identified  
# MAGIC 🚨 **Anomalies Detected**: {len(anomalies)} unusual sales days found  
# MAGIC 
# MAGIC ### Next Steps:
# MAGIC 📊 **Notebook 3**: Create interactive dashboard with these AI models  
# MAGIC 💡 **Notebook 4**: Generate automated business insights  
# MAGIC 🚀 **Deploy**: Make your AI models available to business users  
# MAGIC 
# MAGIC **Ready to visualize your AI?** Let's build the dashboard! 🎨

# COMMAND ----------

# Final AI model summary
print("🤖 AI MODEL SUMMARY")
print("=" * 60)
print(f"📊 Sales Prediction Model:")
print(f"   • Accuracy: {r2*100:.1f}%")
print(f"   • Average Error: ${mae:.2f}")
print(f"   • Key Factor: {feature_importance.iloc[0]['feature']}")
print(f"\n📈 Sales Forecasting Model:")
print(f"   • Accuracy: {100-forecast_mape:.1f}%")
print(f"   • Next 12 weeks revenue: ${total_forecast:,.2f}")
print(f"\n👥 Customer Segmentation:")
print(f"   • Segments Identified: 4")
print(f"   • VIP Customers: {segment_analysis.loc['VIP Customers', 'customer_count']:.0f}")
print(f"   • Total Customers Analyzed: {len(customer_summary):,}")
print(f"\n🔍 Anomaly Detection:")
print(f"   • Anomalies Found: {len(anomalies)}")
print(f"   • Detection Rate: {len(anomalies)/len(daily_sales)*100:.1f}%")
print("=" * 60)
print("🎉 All AI Models Ready for Dashboard!")

# COMMAND ----------
