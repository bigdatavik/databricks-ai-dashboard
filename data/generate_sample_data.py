"""
Sample Data Generator for Sales Analytics Dashboard
This script generates realistic sample data for our AI dashboard project.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from faker import Faker

# Initialize Faker for generating realistic data
fake = Faker()
Faker.seed(42)  # For reproducible results
np.random.seed(42)
random.seed(42)

def generate_sales_data(num_records=10000):
    """Generate realistic sales transaction data"""
    
    # Product categories and names
    categories = ['Electronics', 'Clothing', 'Home & Garden', 'Sports', 'Books', 'Beauty', 'Automotive']
    products = {
        'Electronics': ['Laptop', 'Smartphone', 'Tablet', 'Headphones', 'Camera', 'Smart Watch'],
        'Clothing': ['T-Shirt', 'Jeans', 'Dress', 'Jacket', 'Shoes', 'Hat'],
        'Home & Garden': ['Coffee Maker', 'Vacuum', 'Plant Pot', 'Lamp', 'Cushion', 'Tool Set'],
        'Sports': ['Running Shoes', 'Yoga Mat', 'Bicycle', 'Tennis Racket', 'Gym Bag', 'Water Bottle'],
        'Books': ['Fiction Novel', 'Cookbook', 'Biography', 'Self-Help', 'Technical Manual', 'Children Book'],
        'Beauty': ['Lipstick', 'Foundation', 'Perfume', 'Skincare Set', 'Hair Product', 'Nail Polish'],
        'Automotive': ['Car Accessories', 'Motor Oil', 'Tire', 'Car Charger', 'Air Freshener', 'Tool Kit']
    }
    
    # Generate date range (last 2 years)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=730)
    
    # Sales regions
    regions = ['North America', 'Europe', 'Asia Pacific', 'Latin America', 'Middle East & Africa']
    countries = {
        'North America': ['USA', 'Canada', 'Mexico'],
        'Europe': ['Germany', 'France', 'UK', 'Italy', 'Spain'],
        'Asia Pacific': ['Japan', 'China', 'Australia', 'India', 'South Korea'],
        'Latin America': ['Brazil', 'Argentina', 'Chile', 'Colombia'],
        'Middle East & Africa': ['UAE', 'Saudi Arabia', 'South Africa', 'Egypt']
    }
    
    # Generate sales data
    sales_data = []
    
    for i in range(num_records):
        # Random date with some seasonality (more sales in Nov-Dec)
        days_from_start = random.randint(0, 730)
        transaction_date = start_date + timedelta(days=days_from_start)
        
        # Add seasonality - more sales in holiday season
        month = transaction_date.month
        if month in [11, 12]:  # Holiday season
            seasonal_multiplier = 1.5
        elif month in [6, 7, 8]:  # Summer
            seasonal_multiplier = 1.2
        else:
            seasonal_multiplier = 1.0
        
        # Select category and product
        category = random.choice(categories)
        product = random.choice(products[category])
        
        # Select region and country
        region = random.choice(regions)
        country = random.choice(countries[region])
        
        # Generate price based on category
        base_prices = {
            'Electronics': (200, 2000),
            'Clothing': (20, 200),
            'Home & Garden': (30, 500),
            'Sports': (25, 300),
            'Books': (10, 50),
            'Beauty': (15, 150),
            'Automotive': (50, 800)
        }
        
        min_price, max_price = base_prices[category]
        unit_price = round(random.uniform(min_price, max_price), 2)
        
        # Generate quantity (with some products selling more)
        if category in ['Books', 'Beauty', 'Clothing']:
            quantity = random.randint(1, 5)
        else:
            quantity = random.randint(1, 3)
        
        # Apply seasonal multiplier to quantity
        quantity = max(1, int(quantity * seasonal_multiplier))
        
        # Calculate total
        total_amount = round(unit_price * quantity, 2)
        
        # Generate customer info
        customer_id = f"CUST_{random.randint(1000, 9999)}"
        sales_rep = fake.name()
        
        # Add some discount logic
        discount_percent = 0
        if total_amount > 500:
            discount_percent = random.choice([0, 5, 10, 15])
        elif total_amount > 200:
            discount_percent = random.choice([0, 0, 5, 10])
        
        discount_amount = round(total_amount * discount_percent / 100, 2)
        final_amount = round(total_amount - discount_amount, 2)
        
        sales_data.append({
            'transaction_id': f"TXN_{i+1:06d}",
            'date': transaction_date.strftime('%Y-%m-%d'),
            'customer_id': customer_id,
            'product_category': category,
            'product_name': product,
            'quantity': quantity,
            'unit_price': unit_price,
            'total_amount': total_amount,
            'discount_percent': discount_percent,
            'discount_amount': discount_amount,
            'final_amount': final_amount,
            'region': region,
            'country': country,
            'sales_rep': sales_rep,
            'month': transaction_date.month,
            'year': transaction_date.year,
            'quarter': f"Q{(transaction_date.month-1)//3 + 1}",
            'day_of_week': transaction_date.strftime('%A')
        })
    
    return pd.DataFrame(sales_data)

def generate_customer_data(num_customers=2000):
    """Generate customer demographic data"""
    
    customer_data = []
    
    for i in range(num_customers):
        customer_id = f"CUST_{random.randint(1000, 9999)}"
        
        # Ensure unique customer IDs
        while any(c['customer_id'] == customer_id for c in customer_data):
            customer_id = f"CUST_{random.randint(1000, 9999)}"
        
        age = random.randint(18, 80)
        
        # Age-based preferences
        if age < 30:
            preferred_categories = ['Electronics', 'Clothing', 'Beauty']
        elif age < 50:
            preferred_categories = ['Home & Garden', 'Sports', 'Electronics']
        else:
            preferred_categories = ['Home & Garden', 'Books', 'Automotive']
        
        customer_data.append({
            'customer_id': customer_id,
            'name': fake.name(),
            'email': fake.email(),
            'age': age,
            'gender': random.choice(['Male', 'Female', 'Other']),
            'registration_date': fake.date_between(start_date='-3y', end_date='today').strftime('%Y-%m-%d'),
            'preferred_category': random.choice(preferred_categories),
            'loyalty_tier': random.choice(['Bronze', 'Silver', 'Gold', 'Platinum']),
            'total_lifetime_value': round(random.uniform(100, 5000), 2)
        })
    
    return pd.DataFrame(customer_data)

if __name__ == "__main__":
    print("Generating sample sales data...")
    sales_df = generate_sales_data(10000)
    sales_df.to_csv('sales_data.csv', index=False)
    print(f"✅ Generated {len(sales_df)} sales records")
    
    print("Generating customer data...")
    customer_df = generate_customer_data(2000)
    customer_df.to_csv('customer_data.csv', index=False)
    print(f"✅ Generated {len(customer_df)} customer records")
    
    print("\n📊 Sales Data Preview:")
    print(sales_df.head())
    print(f"\nTotal Revenue: ${sales_df['final_amount'].sum():,.2f}")
    print(f"Date Range: {sales_df['date'].min()} to {sales_df['date'].max()}")
    
    print("\n👥 Customer Data Preview:")
    print(customer_df.head())
    
    print("\n🎉 Sample data generation complete!")
    print("Files created: sales_data.csv, customer_data.csv")
