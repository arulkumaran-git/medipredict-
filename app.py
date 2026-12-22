from flask import Flask, render_template

app = Flask(__name__)

@app.route("/")
def home():
    return """
    <h1>Welcome to MediPredict AI</h1>
    <p>AI-Powered Healthcare Prediction Platform</p>
    """

if __name__ == "__main__":
    app.run(debug=True)

