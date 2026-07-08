from flask import Flask, request, render_template
from src.Heart.pipeline.Prediction_pipeline import CustomData, PredictPipeline

print("Imports successful")

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():

    print(f"Request Method: {request.method}")

    if request.method == "POST":
        try:
            data = CustomData(
                age=request.form.get("age"),
                sex=request.form.get("sex"),
                cp=request.form.get("cp"),
                trestbps=request.form.get("trestbps"),
                chol=request.form.get("chol"),
                fbs=request.form.get("fbs"),
                restecg=request.form.get("restecg"),
                thalach=request.form.get("thalach"),
                exang=request.form.get("exang"),
                oldpeak=request.form.get("oldpeak"),
                slope=request.form.get("slope"),
                ca=request.form.get("ca"),
                thal=request.form.get("thal")
            )

            print("CustomData object created")

            final_data = data.get_data_as_dataframe()
            print(final_data)

            predict_pipeline = PredictPipeline()

            pred = predict_pipeline.predict(final_data)

            result = round(float(pred[0]), 2)

            print("Prediction:", result)

            return render_template(
                "result.html",
                final_result=result
            )

        except Exception as e:
            print("Prediction Error:", e)
            return render_template(
                "error.html",
                error_message=str(e)
            )

    print("Loading index.html")
    return render_template("index.html")


if __name__ == "__main__":
    print("Starting Flask Server...")
    app.run(
    host="127.0.0.1",
    port=5000,
    debug=False,
    use_reloader=False
)