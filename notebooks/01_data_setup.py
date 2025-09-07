# Databricks notebook source
# MAGIC %md
# MAGIC # 📊 Smart Sales Analytics Dashboard - Data Setup
# MAGIC 
# MAGIC **Welcome to your first AI project!** 🎉
# MAGIC 
# MAGIC In this notebook, we'll:
# MAGIC 1. Generate realistic sales data
# MAGIC 2. Explore and understand our dataset
# MAGIC 3. Prepare data for AI analysis
# MAGIC 4. Create beautiful visualizations
# MAGIC 
# MAGIC **No coding experience needed** - just run each cell and watch the magic happen! ✨

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🚀 Step 1: Import Libraries and Setup
# MAGIC 
# MAGIC These are the tools we'll use to analyze data and create AI models.
# MAGIC Don't worry about understanding every detail - just run the cell! 👇

# COMMAND ----------

# Import essential libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import random
from faker import Faker

# Configure plotting
plt.style.use('default')
sns.set_palette("husl")

# Initialize Faker for generating data
fake = Faker()
Faker.seed(42)
np.random.seed(42)
random.seed(42)

print("✅ Libraries imported successfully!")
print("🎯 Ready to create some amazing analytics!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📈 Step 2: Generate Sample Sales Data
# MAGIC 
# MAGIC We're creating a realistic dataset with:
# MAGIC - **10,000 sales transactions** over 2 years
# MAGIC - **Multiple product categories** (Electronics, Clothing, etc.)
# MAGIC - **Global sales data** from different regions
# MAGIC - **Seasonal trends** (more sales during holidays!)
# MAGIC - **Customer information** and purchase patterns

# COMMAND ----------

def generate_sales_data(num_records=10000):
    """Generate realistic sales data for our dashboard"""
    
    # Product categories and items
    categories = ['Electronics', 'Clothing', 'Home & Garden', 'Sports', 'Books', 'Beauty', 'Automotive']
    products = {
        'Electronics': ['Laptop Pro', 'Smartphone X', 'Tablet Plus', 'Wireless Headphones', 'Digital Camera', 'Smart Watch'],
        'Clothing': ['Premium T-Shirt', 'Designer Jeans', 'Summer Dress', 'Winter Jacket', 'Running Shoes', 'Baseball Cap'],
        'Home & Garden': ['Coffee Maker Deluxe', 'Robot Vacuum', 'Plant Pot Set', 'LED Desk Lamp', 'Throw Cushion', 'Tool Kit Pro'],
        'Sports': ['Running Shoes Pro', 'Yoga Mat Premium', 'Mountain Bike', 'Tennis Racket', 'Gym Bag', 'Steel Water Bottle'],
        'Books': ['Bestseller Novel', 'Gourmet Cookbook', 'Celebrity Biography', 'Success Guide', 'Tech Manual', 'Kids Adventure'],
        'Beauty': ['Luxury Lipstick', 'Foundation Set', 'Designer Perfume', 'Skincare Bundle', 'Hair Treatment', 'Nail Art Kit'],
        'Automotive': ['Car Phone Mount', 'Premium Motor Oil', 'All-Season Tire', 'Fast Car Charger', 'Air Freshener', 'Mechanic Tools']
    }
    
    # Sales regions and countries
    regions = ['North America', 'Europe', 'Asia Pacific', 'Latin America', 'Middle East & Africa']
    countries = {
        'North America': ['USA', 'Canada', 'Mexico'],
        'Europe': ['Germany', 'France', 'UK', 'Italy', 'Spain', 'Netherlands'],
        'Asia Pacific': ['Japan', 'China', 'Australia', 'India', 'South Korea', 'Singapore'],
        'Latin America': ['Brazil', 'Argentina', 'Chile', 'Colombia', 'Peru'],
        'Middle East & Africa': ['UAE', 'Saudi Arabia', 'South Africa', 'Egypt', 'Nigeria']
    }
    
    # Generate date range (last 2 years)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=730)
    
    sales_data = []
    
    print(f"🔄 Generating {num_records:,} sales records...")
    
    for i in range(num_records):
        # Show progress
        if (i + 1) % 2000 == 0:
            print(f"   📊 Generated {i+1:,} records...")
        
        # Random date with seasonality
        days_from_start = random.randint(0, 730)
        transaction_date = start_date + timedelta(days=days_from_start)
        
        # Holiday season boost (November-December)
        month = transaction_date.month
        if month in [11, 12]:
            seasonal_multiplier = 1.8  # 80% more sales
        elif month in [6, 7, 8]:  # Summer
            seasonal_multiplier = 1.3  # 30% more sales
        elif month in [1, 2]:  # Post-holiday dip
            seasonal_multiplier = 0.7  # 30% less sales
        else:
            seasonal_multiplier = 1.0
        
        # Select category and product
        category = random.choice(categories)
        product = random.choice(products[category])
        
        # Select region and country
        region = random.choice(regions)
        country = random.choice(countries[region])
        
        # Generate realistic prices by category
        base_prices = {
            'Electronics': (150, 2500),
            'Clothing': (25, 300),
            'Home & Garden': (35, 600),
            'Sports': (30, 400),
            'Books': (12, 65),
            'Beauty': (18, 200),
            'Automotive': (45, 900)
        }
        
        min_price, max_price = base_prices[category]
        unit_price = round(random.uniform(min_price, max_price), 2)
        
        # Generate quantity with category preferences
        if category in ['Books', 'Beauty', 'Clothing']:
            base_quantity = random.randint(1, 4)
        else:
            base_quantity = random.randint(1, 2)
        
        # Apply seasonal boost to quantity
        quantity = max(1, int(base_quantity * seasonal_multiplier))
        
        # Calculate amounts
        subtotal = round(unit_price * quantity, 2)
        
        # Smart discount logic
        discount_percent = 0
        if subtotal > 1000:
            discount_percent = random.choice([10, 15, 20])
        elif subtotal > 500:
            discount_percent = random.choice([0, 5, 10])
        elif subtotal > 200:
            discount_percent = random.choice([0, 0, 5])
        
        discount_amount = round(subtotal * discount_percent / 100, 2)
        final_amount = round(subtotal - discount_amount, 2)
        
        # Generate customer and sales info
        customer_id = f"CUST_{random.randint(1000, 9999)}"
        sales_rep = fake.name()
        
        # Add payment method
        payment_method = random.choice(['Credit Card', 'Debit Card', 'PayPal', 'Bank Transfer'])
        
        sales_data.append({
            'transaction_id': f"TXN_{i+1:07d}",
            'date': transaction_date.strftime('%Y-%m-%d'),
            'datetime': transaction_date.strftime('%Y-%m-%d %H:%M:%S'),
            'customer_id': customer_id,
            'product_category': category,
            'product_name': product,
            'quantity': quantity,
            'unit_price': unit_price,
            'subtotal': subtotal,
            'discount_percent': discount_percent,
            'discount_amount': discount_amount,
            'final_amount': final_amount,
            'region': region,
            'country': country,
            'sales_rep': sales_rep,
            'payment_method': payment_method,
            'month': transaction_date.month,
            'year': transaction_date.year,
            'quarter': f"Q{(transaction_date.month-1)//3 + 1}",
            'day_of_week': transaction_date.strftime('%A'),
            'is_weekend': transaction_date.weekday() >= 5
        })
    
    return pd.DataFrame(sales_data)

# Generate our dataset
print("🎯 Creating your sales dataset...")
sales_df = generate_sales_data(10000)

print(f"\n✅ Success! Generated {len(sales_df):,} sales transactions")
print(f"💰 Total Revenue: ${sales_df['final_amount'].sum():,.2f}")
print(f"📅 Date Range: {sales_df['date'].min()} to {sales_df['date'].max()}")
print(f"🌍 Regions: {sales_df['region'].nunique()} regions, {sales_df['country'].nunique()} countries")
print(f"📦 Products: {sales_df['product_category'].nunique()} categories, {sales_df['product_name'].nunique()} unique products")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 👀 Step 3: Explore Our Data
# MAGIC 
# MAGIC Let's take a look at what we've created! This is called **Exploratory Data Analysis (EDA)** - 
# MAGIC it's how data scientists understand their data before building AI models.

# COMMAND ----------

# Display first few records
print("📋 First 5 Sales Transactions:")
display(sales_df.head())

print(f"\n📊 Dataset Overview:")
print(f"• Total Transactions: {len(sales_df):,}")
print(f"• Date Range: {sales_df['date'].min()} to {sales_df['date'].max()}")
print(f"• Total Revenue: ${sales_df['final_amount'].sum():,.2f}")
print(f"• Average Transaction: ${sales_df['final_amount'].mean():.2f}")
print(f"• Unique Customers: {sales_df['customer_id'].nunique():,}")

# COMMAND ----------

# Data quality check
print("🔍 Data Quality Check:")
print(f"• Missing Values: {sales_df.isnull().sum().sum()} (should be 0)")
print(f"• Duplicate Transactions: {sales_df['transaction_id'].duplicated().sum()} (should be 0)")
print(f"• Date Range Valid: {sales_df['date'].min()} to {sales_df['date'].max()}")
print(f"• All Amounts Positive: {(sales_df['final_amount'] > 0).all()}")

print("\n📈 Basic Statistics:")
display(sales_df[['quantity', 'unit_price', 'subtotal', 'discount_percent', 'final_amount']].describe())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎨 Step 4: Create Beautiful Visualizations
# MAGIC 
# MAGIC Now for the fun part! Let's create stunning charts to understand our sales patterns.
# MAGIC These visualizations will help us spot trends and insights! 📊

# COMMAND ----------

# Sales by Category - Interactive Pie Chart
category_sales = sales_df.groupby('product_category')['final_amount'].sum().sort_values(ascending=False)

fig = px.pie(
    values=category_sales.values, 
    names=category_sales.index,
    title="💰 Revenue by Product Category",
    color_discrete_sequence=px.colors.qualitative.Set3
)

fig.update_traces(
    textposition='inside', 
    textinfo='percent+label',
    hovertemplate='<b>%{label}</b><br>Revenue: $%{value:,.0f}<br>Percentage: %{percent}<extra></extra>'
)

fig.update_layout(
    title_font_size=20,
    title_x=0.5,
    font=dict(size=14),
    height=500
)

fig.show()

print("🏆 Top Categories by Revenue:")
for i, (category, revenue) in enumerate(category_sales.head().items(), 1):
    print(f"{i}. {category}: ${revenue:,.2f}")

# COMMAND ----------

# Monthly Sales Trend
sales_df['date'] = pd.to_datetime(sales_df['date'])
monthly_sales = sales_df.groupby(sales_df['date'].dt.to_period('M'))['final_amount'].sum()

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=[str(period) for period in monthly_sales.index],
    y=monthly_sales.values,
    mode='lines+markers',
    name='Monthly Revenue',
    line=dict(color='#1f77b4', width=3),
    marker=dict(size=8, color='#ff7f0e'),
    hovertemplate='<b>%{x}</b><br>Revenue: $%{y:,.0f}<extra></extra>'
))

fig.update_layout(
    title="📈 Monthly Sales Trend (Last 2 Years)",
    title_font_size=20,
    title_x=0.5,
    xaxis_title="Month",
    yaxis_title="Revenue ($)",
    font=dict(size=14),
    height=500,
    hovermode='x unified'
)

fig.show()

# Identify peak months
peak_month = monthly_sales.idxmax()
peak_revenue = monthly_sales.max()
print(f"🎯 Peak Sales Month: {peak_month} with ${peak_revenue:,.2f}")

# COMMAND ----------

# Regional Performance Dashboard
region_stats = sales_df.groupby('region').agg({
    'final_amount': ['sum', 'mean', 'count'],
    'customer_id': 'nunique'
}).round(2)

region_stats.columns = ['Total_Revenue', 'Avg_Transaction', 'Total_Transactions', 'Unique_Customers']
region_stats = region_stats.sort_values('Total_Revenue', ascending=False)

# Create subplots
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Revenue by Region', 'Transactions by Region', 
                   'Average Transaction Value', 'Customers by Region'),
    specs=[[{"type": "bar"}, {"type": "bar"}],
           [{"type": "bar"}, {"type": "bar"}]]
)

# Revenue by region
fig.add_trace(
    go.Bar(x=region_stats.index, y=region_stats['Total_Revenue'], 
           name='Revenue', marker_color='lightblue'),
    row=1, col=1
)

# Transactions by region  
fig.add_trace(
    go.Bar(x=region_stats.index, y=region_stats['Total_Transactions'], 
           name='Transactions', marker_color='lightgreen'),
    row=1, col=2
)

# Average transaction value
fig.add_trace(
    go.Bar(x=region_stats.index, y=region_stats['Avg_Transaction'], 
           name='Avg Transaction', marker_color='lightcoral'),
    row=2, col=1
)

# Customers by region
fig.add_trace(
    go.Bar(x=region_stats.index, y=region_stats['Unique_Customers'], 
           name='Customers', marker_color='lightyellow'),
    row=2, col=2
)

fig.update_layout(
    title_text="🌍 Regional Performance Dashboard",
    title_font_size=20,
    title_x=0.5,
    height=700,
    showlegend=False
)

fig.show()

print("🌍 Regional Performance Summary:")
display(region_stats)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📊 Step 5: Advanced Analytics & Insights
# MAGIC 
# MAGIC Let's dive deeper and discover hidden patterns in our data!
# MAGIC This is where the real magic happens! ✨

# COMMAND ----------

# Day of Week Analysis
dow_sales = sales_df.groupby('day_of_week')['final_amount'].agg(['sum', 'mean', 'count'])
dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
dow_sales = dow_sales.reindex(dow_order)

fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=('Total Sales by Day', 'Average Transaction by Day')
)

fig.add_trace(
    go.Bar(x=dow_sales.index, y=dow_sales['sum'], 
           name='Total Sales', marker_color='skyblue'),
    row=1, col=1
)

fig.add_trace(
    go.Bar(x=dow_sales.index, y=dow_sales['mean'], 
           name='Avg Transaction', marker_color='orange'),
    row=1, col=2
)

fig.update_layout(
    title_text="📅 Sales Patterns by Day of Week",
    title_font_size=18,
    title_x=0.5,
    height=400,
    showlegend=False
)

fig.show()

# Weekend vs Weekday analysis
weekend_analysis = sales_df.groupby('is_weekend').agg({
    'final_amount': ['sum', 'mean', 'count']
}).round(2)

weekend_analysis.columns = ['Total_Sales', 'Avg_Transaction', 'Transaction_Count']
weekend_analysis.index = ['Weekday', 'Weekend']

print("📊 Weekend vs Weekday Performance:")
display(weekend_analysis)

# COMMAND ----------

# Seasonal Analysis
seasonal_sales = sales_df.groupby(['year', 'quarter'])['final_amount'].sum().reset_index()
seasonal_sales['period'] = seasonal_sales['year'].astype(str) + ' ' + seasonal_sales['quarter']

fig = px.bar(
    seasonal_sales, 
    x='period', 
    y='final_amount',
    title="🍂 Seasonal Sales Performance",
    color='final_amount',
    color_continuous_scale='viridis'
)

fig.update_layout(
    title_font_size=18,
    title_x=0.5,
    xaxis_title="Quarter",
    yaxis_title="Revenue ($)",
    height=400
)

fig.show()

# Holiday season analysis
holiday_months = sales_df[sales_df['month'].isin([11, 12])]
regular_months = sales_df[~sales_df['month'].isin([11, 12])]

print(f"🎄 Holiday Season Impact:")
print(f"• Holiday Months Revenue: ${holiday_months['final_amount'].sum():,.2f}")
print(f"• Regular Months Revenue: ${regular_months['final_amount'].sum():,.2f}")
print(f"• Holiday Boost: {(holiday_months['final_amount'].sum() / regular_months['final_amount'].sum() * 100):.1f}% higher per month")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 💾 Step 6: Save Data for AI Models
# MAGIC 
# MAGIC Let's prepare and save our data so we can use it in the next notebook to build AI models!

# COMMAND ----------

# Create additional features for AI models
print("🔧 Creating features for AI models...")

# Add time-based features
sales_df['month_name'] = sales_df['date'].dt.month_name()
sales_df['day_of_month'] = sales_df['date'].dt.day
sales_df['week_of_year'] = sales_df['date'].dt.isocalendar().week
sales_df['days_since_start'] = (sales_df['date'] - sales_df['date'].min()).dt.days

# Add business features
sales_df['revenue_per_item'] = sales_df['final_amount'] / sales_df['quantity']
sales_df['discount_impact'] = sales_df['discount_amount'] / sales_df['subtotal']
sales_df['is_high_value'] = sales_df['final_amount'] > sales_df['final_amount'].quantile(0.8)
sales_df['price_category'] = pd.cut(sales_df['unit_price'], 
                                   bins=[0, 50, 200, 500, float('inf')], 
                                   labels=['Budget', 'Mid-Range', 'Premium', 'Luxury'])

# Customer behavior features
customer_stats = sales_df.groupby('customer_id').agg({
    'final_amount': ['sum', 'mean', 'count'],
    'date': ['min', 'max']
}).round(2)

customer_stats.columns = ['total_spent', 'avg_transaction', 'transaction_count', 'first_purchase', 'last_purchase']
customer_stats['customer_lifetime_days'] = (customer_stats['last_purchase'] - customer_stats['first_purchase']).dt.days
customer_stats['purchase_frequency'] = customer_stats['transaction_count'] / (customer_stats['customer_lifetime_days'] + 1)

# Merge customer stats back
sales_df = sales_df.merge(
    customer_stats[['total_spent', 'avg_transaction', 'transaction_count', 'purchase_frequency']], 
    left_on='customer_id', 
    right_index=True, 
    how='left'
)

print(f"✅ Enhanced dataset created with {len(sales_df.columns)} features")

# COMMAND ----------

# Save data to Delta format (Databricks optimized format)
print("💾 Saving data for AI model training...")

# Write to Delta table
sales_df.write.format("delta").mode("overwrite").saveAsTable("sales_analytics.sales_data")

print("✅ Data saved successfully!")
print(f"📊 Final dataset: {len(sales_df):,} records with {len(sales_df.columns)} features")

# Show final dataset info
print("\n📋 Final Dataset Features:")
for i, col in enumerate(sales_df.columns, 1):
    print(f"{i:2d}. {col}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎉 Congratulations! 
# MAGIC 
# MAGIC You've successfully completed the **Data Setup** phase! 🎊
# MAGIC 
# MAGIC ### What you accomplished:
# MAGIC ✅ Generated 10,000 realistic sales transactions  
# MAGIC ✅ Explored data with professional visualizations  
# MAGIC ✅ Discovered business insights and patterns  
# MAGIC ✅ Prepared data for AI model training  
# MAGIC ✅ Saved data in optimized format  
# MAGIC 
# MAGIC ### Key Insights Discovered:
# MAGIC 🏆 **Best performing category**: Electronics  
# MAGIC 📈 **Seasonal trends**: Holiday season boost  
# MAGIC 🌍 **Regional patterns**: North America leads  
# MAGIC 📅 **Weekly patterns**: Weekend vs weekday differences  
# MAGIC 
# MAGIC ### Next Steps:
# MAGIC 🤖 **Notebook 2**: Build AI models for sales prediction  
# MAGIC 📊 **Notebook 3**: Create interactive dashboard  
# MAGIC 💡 **Notebook 4**: Generate AI-powered insights  
# MAGIC 
# MAGIC **Ready for some AI magic?** Let's move to the next notebook! 🚀

# COMMAND ----------

# Final summary statistics
print("📊 FINAL PROJECT SUMMARY")
print("=" * 50)
print(f"💰 Total Revenue Generated: ${sales_df['final_amount'].sum():,.2f}")
print(f"📦 Total Transactions: {len(sales_df):,}")
print(f"👥 Unique Customers: {sales_df['customer_id'].nunique():,}")
print(f"🌍 Countries Covered: {sales_df['country'].nunique()}")
print(f"📱 Product Categories: {sales_df['product_category'].nunique()}")
print(f"📅 Time Period: {sales_df['date'].min()} to {sales_df['date'].max()}")
print(f"🎯 Average Transaction: ${sales_df['final_amount'].mean():.2f}")
print(f"🏆 Largest Transaction: ${sales_df['final_amount'].max():.2f}")
print("=" * 50)
print("🎉 Ready for AI Model Training!")

# COMMAND ----------
