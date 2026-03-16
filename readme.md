# 🏪 Walmart Sales Intelligence Dashboard
**B.Tech Final Year Project | Lovely Professional University**

An end-to-end Machine Learning solution designed to predict weekly departmental sales for Walmart stores using historical data. This project features a live interactive dashboard with automated deployment.

---

## 🚀 Live Demo
🔗 **[https://bit.ly/47zhbB2]**

---

## 🛠 Technical Stack
- **Machine Learning:** XGBoost Regressor (Extreme Gradient Boosting)
- **Data Processing:** Pandas, NumPy, Scikit-Learn
- **Interface:** Streamlit (Python-based Web Framework)
- **Styling:** Custom CSS & HTML Injection
- **Version Control:** Git & GitHub
- **Deployment:** Streamlit Cloud (CI/CD Pipeline)

---

## ⚙️ CI/CD Pipeline Architecture
This project implements a professional **Continuous Integration and Continuous Deployment** workflow:
1. **Development:** Code written and tested in VS Code.
2. **Integration:** Git pushes code to the central GitHub repository.
3. **Deployment Trigger:** GitHub Webhooks notify Streamlit Cloud of updates.
4. **Automated Build:** Streamlit Cloud installs dependencies from `requirements.txt` and updates the live site.



---

## 📈 Key Features
- **Predictive Analytics:** Uses a trained XGBoost model to provide high-accuracy sales forecasts.
- **Scenario Simulation:** Interactive sidebar to test "What-if" scenarios (e.g., How much do sales spike during holidays?).
- **Data Visualization:** Real-time trend analysis and holiday impact comparison charts.
- **Corporate UI:** Styled with Walmart's brand colors (Corporate Blue & Spark Yellow).

---

## 📂 Project Structure
- `app.py`: The main entry point for the Streamlit dashboard.
- `walmart_model.pkl`: The trained XGBoost model file.
- `model_columns.pkl`: Saved feature columns to ensure input consistency.
- `requirements.txt`: List of dependencies for the cloud environment.
- `style.css`: Custom styling for the dashboard.
