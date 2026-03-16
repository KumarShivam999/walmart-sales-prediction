import pandas as pd

# Load the data
train = pd.read_csv(r'C:\Users\kumar\Downloads\archive (20)\train.csv')
features = pd.read_csv(r'C:\Users\kumar\Downloads\archive (20)\features.csv')
stores = pd.read_csv(r'C:\Users\kumar\Downloads\archive (20)\stores.csv')

# Merge train with stores (adds Store Type and Size)
train_merged = train.merge(stores, on='Store', how='left')

# Merge with features (adds Temperature, Fuel_Price, CPI, etc.)
# We merge on both Store and Date
df = train_merged.merge(features, on=['Store', 'Date'], how='left')

# Drop duplicate IsHoliday columns if they appear during merge
if 'IsHoliday_y' in df.columns:
    df['IsHoliday'] = df['IsHoliday_x']
    df.drop(['IsHoliday_x', 'IsHoliday_y'], axis=1, inplace=True)

print(df.head())
print(f"Dataframe Shape: {df.shape}")


# 1. Handling Missing Values
# In this dataset, NaN in MarkDowns means there was no promotion. 
# We should fill them with 0 instead of deleting the rows.
markdown_cols = ['MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5']
df[markdown_cols] = df[markdown_cols].fillna(0)

# For CPI and Unemployment, if there are minor missing values, we fill with the median
df['CPI'] = df['CPI'].fillna(df['CPI'].median())
df['Unemployment'] = df['Unemployment'].fillna(df['Unemployment'].median())

# 2. Feature Engineering (The "Secret Sauce")
# AI models cannot understand dates like "2010-02-05". 
# We must break them into numbers the model can use.
df['Date'] = pd.to_datetime(df['Date'])
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Week'] = df['Date'].dt.isocalendar().week
df['Day'] = df['Date'].dt.day

# 3. Encoding Categorical Data
# Convert 'Type' (A, B, C) and 'IsHoliday' (True, False) into numbers
df['Type'] = df['Type'].map({'A': 1, 'B': 2, 'C': 3})
df['IsHoliday'] = df['IsHoliday'].astype(int)

# 4. Final Clean Check
print("Missing values after cleaning:")
print(df.isnull().sum())

print("\nUpdated Dataframe with new features:")
print(df[['Date', 'Year', 'Month', 'Week', 'Type', 'IsHoliday']].head())




import matplotlib.pyplot as plt
import seaborn as sns

# Set the style for the plots
sns.set(style="whitegrid")

# 1. Total Weekly Sales Trend (Overall Time-Series)
plt.figure(figsize=(15, 6))
df_total_sales = df.groupby('Date')['Weekly_Sales'].sum().reset_index()
sns.lineplot(data=df_total_sales, x='Date', y='Weekly_Sales', color='blue')
plt.title('Overall Walmart Weekly Sales Trend', fontsize=16)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Total Sales', fontsize=12)
plt.show()

# 2. Seasonality: Average Sales by Month
plt.figure(figsize=(10, 6))
monthly_sales = df.groupby('Month')['Weekly_Sales'].mean().reset_index()
sns.barplot(data=monthly_sales, x='Month', y='Weekly_Sales', hue='Month', palette='viridis', legend=False)
plt.title('Average Sales by Month (Seasonality Check)', fontsize=16)
plt.xlabel('Month (1=Jan, 12=Dec)', fontsize=12)
plt.ylabel('Average Sales', fontsize=12)
plt.show()

# 3. The "Holiday Effect": Boxplot Comparison
plt.figure(figsize=(8, 6))
sns.boxplot(data=df, x='IsHoliday', y='Weekly_Sales', showfliers=False)
plt.title('Sales Distribution: Holiday vs. Non-Holiday', fontsize=16)
plt.xticks([0, 1], ['Non-Holiday', 'Holiday'])
plt.xlabel('Is it a Holiday Week?', fontsize=12)
plt.ylabel('Weekly Sales', fontsize=12)
plt.show()



from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Prepare the Data
# Drop 'Date' (we already have year/month/week) and 'Weekly_Sales' (this is our target)
X = df.drop(['Weekly_Sales', 'Date'], axis=1)
y = df['Weekly_Sales']

# 2. Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Initialize and Train the XGBoost Model
print("Training the model... please wait (this might take a minute)")
model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)
model.fit(X_train, y_train)

# 4. Make Predictions
y_pred = model.predict(X_test)

# 5. Evaluate Performance
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nModel Performance:")
print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"R-squared Score: {r2:.4f}")

# 6. Feature Importance (Recruiters LOVE this)
plt.figure(figsize=(10, 8))
feat_importances = pd.Series(model.feature_importances_, index=X.columns)
feat_importances.nlargest(10).plot(kind='barh', color='teal')
plt.title('Top 10 Factors Influencing Walmart Sales')
plt.show()




import pickle

# 1. Save the trained model to a file
with open('walmart_model.pkl', 'wb') as f:
    pickle.dump(model, f)

# 2. Save the column names (so the app knows the order of inputs)
model_columns = list(X.columns)
with open('model_columns.pkl', 'wb') as f:
    pickle.dump(model_columns, f)

print("✅ Model and Columns saved successfully as .pkl files!")



from sklearn.metrics import mean_absolute_error, r2_score

# 1. Use the model to make predictions on the test data
y_pred = model.predict(X_test)

# 2. Calculate Accuracy Metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n" + "="*30)
print("📊 MODEL ACCURACY REPORT")
print("="*30)
print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"R-squared (R2) Score: {r2:.4f}")
print("="*30)

# 3. Visual Accuracy: Actual vs Predicted Plot
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.3, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--r', linewidth=2)
plt.title('Actual Sales vs. Predicted Sales')
plt.xlabel('Actual Weekly Sales')
plt.ylabel('Predicted Weekly Sales')
plt.show()
