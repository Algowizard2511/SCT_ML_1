import pandas as pd
from flask import Flask, request, jsonify, render_template
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Load Data and Train Model Once
def train_model():
    print("Loading data and training model...")
    df = pd.read_csv('Housing.csv')
    # Filter only necessary columns to avoid overhead
    df = df.dropna(subset=['sqft_living', 'bedrooms', 'bathrooms', 'price'])
    
    X = df[['sqft_living', 'bedrooms', 'bathrooms']]
    y = df['price']
    
    model = LinearRegression()
    model.fit(X, y)
    print(f"Model Trained! R^2 Score: {model.score(X, y):.4f}")
    return model

model = train_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        # Extract features
        sqft = float(data.get('sqft_living', 0))
        beds = float(data.get('bedrooms', 0))
        baths = float(data.get('bathrooms', 0))
        
        # Predict using the trained model
        # The input features must be in the same order: sqft_living, bedrooms, bathrooms
        prediction = model.predict([[sqft, beds, baths]])[0]
        
        # We don't want negative prices, though linear regression might output them,
        # so let's clip it at $0 just in case.
        prediction = max(0, prediction) 

        return jsonify({'success': True, 'prediction': round(prediction, 2)})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=8080)
